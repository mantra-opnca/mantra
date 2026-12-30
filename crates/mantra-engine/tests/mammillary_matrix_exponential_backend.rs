//! Issue #92: the matrix-exponential backend of `mammillary_linear` against the analytical
//! spectral backend, on the models both execute (one to three peripherals).
//!
//! `ExecutableModelPlan::with_mammillary_backend` forces the backend compilation would infer only
//! past three peripherals onto a plan the analytical kernel executes, so the same model, events
//! and parameters run through two algorithms that share nothing below the event loop: Sylvester
//! projectors over radical eigenvalues, and a Padé scaling-and-squaring exponential of the
//! augmented generator. Every dosing form a `mammillary_linear` component accepts is covered —
//! central bolus and infusion, overlapping infusions, depots by bolus and zero-order with fitted
//! fractions, a route set, each absorption-history family with lag and bioavailability, an
//! initial state with partial and full resets — at the value and at every derivative order the
//! kernel offers (first, joint second, joint third and fourth).
//!
//! A backend that drops a depot's forcing, mis-indexes a peripheral, freezes an elapsed-time
//! derivative or skips the `central / V` read-out disagrees with the analytical one by far more
//! than the tolerance; the tolerance is the agreement two exact algorithms reach in floating
//! point on well-separated spectra.
use mantra_types::math;

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, CompiledMammillaryBackend, ExecutableModelPlan, GenericOdeSolverPolicy,
    GradingPolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};

/// Normwise relative agreement two exact algorithms reach on these models.
const TOLERANCE: f64 = 1e-9;

fn parameter(id: &str, value: f64, unit: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": "positive",
           "role": "structural"})
}

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn with_eta(id: &str, eta: &str) -> Value {
    json!({"op": "multiply", "args": [fixed(id),
        {"op": "exp", "arg": {"op": "random_effect", "id": eta}}]})
}

/// Peripheral `(Q, V)` pairs whose spectra are well separated.
const PERIPHERALS: [(f64, f64); 11] = [
    (3.0, 8.0),
    (1.2, 30.0),
    (0.4, 90.0),
    (2.0, 5.0),
    (0.8, 20.0),
    (0.25, 60.0),
    (5.0, 3.0),
    (1.6, 12.0),
    (0.6, 45.0),
    (0.15, 120.0),
    (4.0, 15.0),
];

/// A `mammillary_linear` package with `peripherals` of [`PERIPHERALS`], IIV on CL, V and the first
/// peripheral's Q, the given `dosing` block and `extra` structural parameters (each its own
/// individual parameter `<id>_i`, the ones named in `extra_etas` with an eta of their own).
fn model(
    peripherals: usize,
    dosing: Value,
    extra: &[(&str, f64, &str)],
    extra_etas: &[&str],
    initial_state: Option<Value>,
) -> ExecutableModelPlan {
    let mut parameters = vec![parameter("CL", 2.0, "L/h"), parameter("V", 12.0, "L")];
    let mut individuals = vec![
        json!({"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": with_eta("CL", "ETA_CL")}),
        json!({"id": "V_i", "unit": {"symbol": "L"}, "expression": with_eta("V", "ETA_V")}),
    ];
    let mut effects = vec!["ETA_CL".to_string(), "ETA_V".to_string()];
    let mut component_peripherals = Vec::new();
    for (index, (q, v)) in PERIPHERALS.iter().take(peripherals).enumerate() {
        let (q_id, v_id) = (format!("Q{index}"), format!("VP{index}"));
        parameters.push(parameter(&q_id, *q, "L/h"));
        parameters.push(parameter(&v_id, *v, "L"));
        let q_expression = if index == 0 {
            effects.push("ETA_Q".into());
            with_eta(&q_id, "ETA_Q")
        } else {
            fixed(&q_id)
        };
        individuals.push(json!({"id": format!("{q_id}_i"), "unit": {"symbol": "L/h"},
                                "expression": q_expression}));
        individuals.push(json!({"id": format!("{v_id}_i"), "unit": {"symbol": "L"},
                                "expression": fixed(&v_id)}));
        component_peripherals.push(json!({"clearance": format!("{q_id}_i"),
                                          "volume": format!("{v_id}_i")}));
    }
    for (id, value, unit) in extra {
        parameters.push(parameter(id, *value, unit));
        let expression = if extra_etas.contains(id) {
            let eta = format!("ETA_{id}");
            effects.push(eta.clone());
            with_eta(id, &eta)
        } else {
            fixed(id)
        };
        individuals.push(json!({"id": format!("{id}_i"), "unit": {"symbol": unit},
                                "expression": expression}));
    }
    parameters.push(
        json!({"id": "SIGMA_ADD", "value": 0.05, "unit": {"symbol": "mg/L"},
                           "domain": "nonnegative", "role": "residual"}),
    );
    let n = effects.len();
    let covariance: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| if i == j { 0.05 } else { 0.0 }).collect())
        .collect();
    let mut component = json!({
        "kind": "mammillary_linear", "id": "PK", "dosing": dosing,
        "central_clearance": "CL_i", "central_volume": "V_i",
        "peripherals": component_peripherals,
    });
    if let Some(initial_state) = initial_state {
        component["initial_state"] = initial_state;
    }
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "mammillary-backend", "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": effects, "covariance": covariance}],
            "individual_parameters": individuals,
            "components": [component],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    assert_eq!(
        plan.kernel.resolved_backend(),
        Some(CompiledMammillaryBackend::for_peripherals(peripherals).into())
    );
    plan
}

fn record(row: usize, time: f64, order: i32, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: Some(order),
        source_row: row,
        event,
    }
}

struct Dose {
    administration: DoseAdministration,
    amount: f64,
    duration: Option<f64>,
    lag: Option<f64>,
    bioavailability: Option<f64>,
}

fn dose(administration: DoseAdministration, amount: f64) -> Dose {
    Dose {
        administration,
        amount,
        duration: None,
        lag: None,
        bioavailability: None,
    }
}

/// One subject: the doses at their times, observations at `observed`, a reset at each of
/// `resets`; records in time order (a dose and an observation at one time keep the dose first).
fn subject(doses: Vec<(f64, Dose)>, observed: &[f64], resets: &[(f64, &[&str])]) -> SubjectEvents {
    let mut events: Vec<(f64, u8, EventKind)> = Vec::new();
    for (time, dose) in doses {
        events.push((
            time,
            0,
            EventKind::Dose {
                administration: dose.administration,
                amount: Some(dose.amount),
                rate: None,
                duration: dose.duration,
                lag: dose.lag,
                bioavailability: dose.bioavailability,
                tags: Default::default(),
            },
        ));
    }
    for (time, compartments) in resets {
        events.push((
            *time,
            1,
            EventKind::Reset {
                compartments: compartments.iter().map(|c| c.to_string()).collect(),
                assignment: None,
                steady_state: None,
            },
        ));
    }
    for time in observed {
        events.push((*time, 2, EventKind::Observation { value: 1.0 }));
    }
    events.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let records: Vec<EventRecord> = events
        .into_iter()
        .enumerate()
        .map(|(row, (time, rank, event))| record(row, time, i32::from(rank), event))
        .collect();
    compile_events(&records).unwrap().subjects.remove(0)
}

const OBSERVED: [f64; 14] = [
    0.25, 0.5, 1.0, 2.0, 3.5, 5.0, 6.5, 8.0, 10.0, 12.0, 16.0, 24.0, 36.0, 48.0,
];

fn eta(plan: &ExecutableModelPlan) -> Vec<f64> {
    (0..plan.eta_dimension())
        .map(|i| 0.12 * math::sin(i as f64 * 1.7 + 0.4) - 0.03)
        .collect()
}

/// `max |a - b| / max(|a|, |b|)` over the entries of one tensor; `0` where both are zero.
fn normwise(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = a.iter().chain(b).fold(0.0_f64, |m, x| m.max(x.abs()));
    if scale == 0.0 {
        return 0.0;
    }
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
        / scale
}

fn flat(matrix: &[Vec<f64>]) -> Vec<f64> {
    matrix.iter().flatten().copied().collect()
}

/// The worst normwise disagreement of the two backends at each order: value, first, joint
/// second, joint third, joint fourth.
fn disagreement(analytical: &ExecutableModelPlan, subject: &SubjectEvents) -> [f64; 5] {
    let exponential = analytical
        .with_mammillary_backend(CompiledMammillaryBackend::MatrixExponential)
        .unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let eta = eta(analytical);
    let mut worst = [0.0_f64; 5];

    let a = simulate_subject(analytical, subject, &eta, solver).unwrap();
    let b = simulate_subject(&exponential, subject, &eta, solver).unwrap();
    assert_eq!(a.len(), b.len());
    let values =
        |p: &[mantra_engine::Prediction]| p.iter().map(|p| p.prediction).collect::<Vec<_>>();
    for (x, y) in a.iter().zip(&b) {
        assert_eq!((x.time, x.source_row), (y.time, y.source_row));
        assert_eq!(x.record_state, y.record_state);
    }
    worst[0] = normwise(&values(&a), &values(&b));
    assert!(
        values(&a).iter().any(|v| v.abs() > 1e-3),
        "the scenario must produce a visible signal"
    );

    let a = simulate_subject_with_sensitivities(analytical, subject, &eta, solver).unwrap();
    let b = simulate_subject_with_sensitivities(&exponential, subject, &eta, solver).unwrap();
    for (x, y) in a.iter().zip(&b) {
        let row = |p: &mantra_engine::PredictionSensitivity| {
            p.fixed_log_derivatives
                .iter()
                .chain(&p.eta_derivatives)
                .copied()
                .collect::<Vec<_>>()
        };
        worst[1] = worst[1].max(normwise(&row(x), &row(y)));
    }

    let a =
        simulate_subject_with_joint_second_order_sensitivities(analytical, subject, &eta, solver)
            .unwrap();
    let b =
        simulate_subject_with_joint_second_order_sensitivities(&exponential, subject, &eta, solver)
            .unwrap();
    for (x, y) in a.iter().zip(&b) {
        worst[1] = worst[1].max(normwise(&x.gradient, &y.gradient));
        worst[2] = worst[2].max(normwise(&flat(&x.hessian), &flat(&y.hessian)));
    }

    let a = simulate_subject_with_joint_higher_order_sensitivities(
        analytical,
        subject,
        &eta,
        GradingPolicy::Dense,
        solver,
    )
    .unwrap();
    let b = simulate_subject_with_joint_higher_order_sensitivities(
        &exponential,
        subject,
        &eta,
        GradingPolicy::Dense,
        solver,
    )
    .unwrap();
    for (x, y) in a.iter().zip(&b) {
        let n = x.dual.dimension();
        let (mut third, mut third_other, mut fourth, mut fourth_other) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            for j in i..n {
                for k in j..n {
                    third.push(x.dual.d3[[i, j, k]]);
                    third_other.push(y.dual.d3[[i, j, k]]);
                    for l in k..n {
                        fourth.push(x.dual.d4[[i, j, k, l]]);
                        fourth_other.push(y.dual.d4[[i, j, k, l]]);
                    }
                }
            }
        }
        worst[0] = worst[0].max(normwise(&[x.dual.value], &[y.dual.value]));
        worst[3] = worst[3].max(normwise(&third, &third_other));
        worst[4] = worst[4].max(normwise(&fourth, &fourth_other));
    }
    worst
}

/// Writes `rows` to `mammillary_backend_<table>.json` under `MANTRA_MAMMILLARY_BACKEND_TABLE_DIR`
/// when it is set: the measured numbers `validation/mammillary/README.md` renders, from the same
/// runs these tests assert on (`just validation`).
fn write_table(table: &str, rows: Vec<Value>) {
    let Ok(directory) = std::env::var("MANTRA_MAMMILLARY_BACKEND_TABLE_DIR") else {
        return;
    };
    let path = std::path::Path::new(&directory).join(format!("mammillary_backend_{table}.json"));
    let report = json!({"issue": 92, "table": table, "rows": rows});
    std::fs::write(path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
}

fn orders(errors: &[f64; 5]) -> Value {
    json!({"value": errors[0], "first": errors[1], "second": errors[2], "third": errors[3],
           "fourth": errors[4]})
}

/// Asserts the two backends agree on `subject` at every order, and returns the row it measured.
fn assert_agree(label: &str, analytical: &ExecutableModelPlan, subject: &SubjectEvents) -> Value {
    let worst = disagreement(analytical, subject);
    for (order, error) in worst.iter().enumerate() {
        assert!(
            *error < TOLERANCE,
            "{label}: order {order} disagrees by {error:e} (every order: {worst:?})"
        );
    }
    json!({"case": label, "tolerance": TOLERANCE, "disagreement": orders(&worst)})
}

fn source(kind: &str) -> Value {
    match kind.split_once(':') {
        None => json!({"source": kind}),
        Some(("individual", id)) => json!({"source": "individual", "id": id}),
        Some(("literal", value)) => {
            json!({"source": "literal", "value": value.parse::<f64>().unwrap()})
        }
        Some(_) => panic!("unknown source {kind}"),
    }
}

#[test]
fn central_bolus_and_overlapping_infusions_agree_on_every_peripheral_count() {
    let mut rows = Vec::new();
    for peripherals in 1..=3 {
        let plan = model(
            peripherals,
            json!({"mode": "routes", "iv": {}}),
            &[],
            &[],
            None,
        );
        let infusion = |amount: f64, duration: f64| Dose {
            duration: Some(duration),
            ..dose(DoseAdministration::Iv, amount)
        };
        let subject = subject(
            vec![
                (0.0, dose(DoseAdministration::Iv, 100.0)),
                (3.0, infusion(60.0, 4.0)),
                (5.0, infusion(30.0, 2.5)),
                (12.0, dose(DoseAdministration::Iv, 40.0)),
            ],
            &OBSERVED,
            &[],
        );
        rows.push(assert_agree(
            &format!("central, {peripherals} peripherals"),
            &plan,
            &subject,
        ));
    }
    write_table("central", rows);
}

#[test]
fn depots_by_bolus_and_zero_order_with_fitted_fractions_agree() {
    let mut rows = Vec::new();
    for peripherals in [1, 3] {
        let dosing = json!({"mode": "depot", "depots": [
            {"rate_constant": "KA1_i", "dosing": "both", "dose_fraction": "FR1_i"},
            {"rate_constant": "KA2_i", "dosing": "both", "dose_fraction": "FR2_i"},
            {"rate_constant": "KA3_i", "dosing": "bolus", "dose_fraction": "FR3_i"}]});
        let plan = model(
            peripherals,
            dosing,
            &[
                ("KA1", 1.3, "1/h"),
                ("KA2", 0.25, "1/h"),
                ("KA3", 3.1, "1/h"),
                ("FR1", 0.45, "1"),
                ("FR2", 0.35, "1"),
                ("FR3", 0.2, "1"),
            ],
            &["KA1", "FR2"],
            None,
        );
        let subject = subject(
            vec![
                (0.0, dose(DoseAdministration::Extravascular, 200.0)),
                (
                    4.0,
                    Dose {
                        duration: Some(5.0),
                        ..dose(DoseAdministration::Extravascular, 150.0)
                    },
                ),
                (6.0, dose(DoseAdministration::Extravascular, 80.0)),
            ],
            &OBSERVED,
            &[],
        );
        rows.push(assert_agree(
            &format!("depots, {peripherals} peripherals"),
            &plan,
            &subject,
        ));
    }
    write_table("depots", rows);
}

#[test]
fn a_route_set_agrees_dose_by_dose() {
    let mut rows = Vec::new();
    let dosing = json!({"mode": "routes", "iv": {}, "extravascular": {"kind": "depot", "depots": [
        {"rate_constant": "KA_i", "dosing": "both", "dose_fraction": null}]}});
    let plan = model(2, dosing, &[("KA", 0.9, "1/h")], &["KA"], None);
    let subject = subject(
        vec![
            (0.0, dose(DoseAdministration::Iv, 100.0)),
            (2.0, dose(DoseAdministration::Extravascular, 120.0)),
            (
                6.0,
                Dose {
                    duration: Some(3.0),
                    ..dose(DoseAdministration::Iv, 50.0)
                },
            ),
            (
                7.0,
                Dose {
                    duration: Some(2.0),
                    ..dose(DoseAdministration::Extravascular, 60.0)
                },
            ),
        ],
        &OBSERVED,
        &[],
    );
    rows.push(assert_agree("route set", &plan, &subject));
    write_table("route_set", rows);
}

#[test]
fn an_initial_state_with_partial_and_full_resets_agrees() {
    let mut rows = Vec::new();
    let dosing = json!({"mode": "depot", "depots": [
        {"rate_constant": "KA_i", "dosing": "bolus", "dose_fraction": null}]});
    let initial = json!({
        "central": {"source": "individual", "id": "A0_i"},
        "peripheral_1": {"source": "literal", "value": 15.0},
        "depot_1": {"source": "literal", "value": 40.0}});
    let plan = model(
        2,
        dosing,
        &[("KA", 1.1, "1/h"), ("A0", 30.0, "mg")],
        &["A0"],
        Some(initial),
    );
    let subject = subject(
        vec![
            (2.0, dose(DoseAdministration::Extravascular, 100.0)),
            (14.0, dose(DoseAdministration::Extravascular, 60.0)),
        ],
        &OBSERVED,
        &[(6.5, &["peripheral_1", "depot_1"]), (11.0, &[])],
    );
    rows.push(assert_agree("initial state and resets", &plan, &subject));
    write_table("initial_state", rows);
}

/// Every absorption-history family, with a fitted lag, rate and duration and event-supplied lag
/// and bioavailability, on overlapping doses. `KA` is well away from every disposition eigenvalue:
/// near one, the spectral form `(exp(λt) - exp(-ka t)) / (λ + ka)` cancels and the analytical
/// backend loses digits at the third and fourth orders, which
/// [`absorption_near_a_disposition_eigenvalue_against_the_reference`] measures against an
/// independent oracle instead.
#[test]
fn every_absorption_history_family_agrees() {
    every_absorption_history_family_agrees_with(1);
}

/// [`every_absorption_history_family_agrees`] with three peripherals, whose joint fourth-order
/// tensors take most of a minute in a debug build.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn every_absorption_history_family_agrees_with_three_peripherals() {
    every_absorption_history_family_agrees_with(3);
}

fn every_absorption_history_family_agrees_with(peripherals: usize) {
    let mut rows = Vec::new();
    let s = source;
    let families: Vec<(&str, Value, bool)> = vec![
        (
            "first_order",
            json!({"model": "first_order", "amount": s("event"), "rate": s("individual:KA_i"),
                   "lag": s("individual:TLAG_i"), "bioavailability": s("individual:F_i")}),
            false,
        ),
        (
            "zero_order",
            json!({"model": "zero_order", "amount": s("event"), "duration": s("individual:TK0_i"),
                   "lag": s("event"), "bioavailability": s("event")}),
            true,
        ),
        (
            "parallel",
            json!({"model": "parallel", "amount": s("event"), "bioavailability": s("individual:F_i"),
                   "pathways": [
                       {"kind": "zero_order", "fraction": s("individual:FK0_i"),
                        "duration": s("individual:TK0_i"), "lag": s("individual:TLAG_i")},
                       {"kind": "first_order", "fraction": s("literal:0.35"),
                        "rate": s("individual:KA_i"), "lag": s("literal:1.2")}]}),
            false,
        ),
        (
            "k0ka",
            json!({"model": "k0ka", "amount": s("event"),
                   "zero_order_fraction": s("individual:FK0_i"),
                   "duration": s("individual:TK0_i"), "rate": s("individual:KA_i"),
                   "lag": s("individual:TLAG_i"), "bioavailability": s("individual:F_i")}),
            false,
        ),
        (
            "k0ka_star",
            json!({"model": "k0ka_star", "amount": s("event"),
                   "zero_order_fraction": s("individual:FK0_i"),
                   "duration": s("individual:TK0_i"),
                   "lag": s("event"), "bioavailability": s("event")}),
            true,
        ),
    ];
    for (name, absorption, supplied) in families {
        {
            let plan = model(
                peripherals,
                json!({"mode": "absorption", "model": absorption}),
                &[
                    ("KA", 1.7, "1/h"),
                    ("TK0", 2.5, "h"),
                    ("TLAG", 0.6, "h"),
                    ("F", 0.8, "1"),
                    ("FK0", 0.65, "1"),
                ],
                &["KA", "TK0", "TLAG"],
                None,
            );
            let oral = |amount: f64, lag: f64, bioavailability: f64| Dose {
                lag: supplied.then_some(lag),
                bioavailability: supplied.then_some(bioavailability),
                ..dose(DoseAdministration::Extravascular, amount)
            };
            let subject = subject(
                vec![
                    (0.0, oral(100.0, 0.4, 0.9)),
                    (3.0, oral(80.0, 0.6, 0.8)),
                    (4.5, oral(120.0, 0.5, 0.85)),
                    (24.0, oral(90.0, 0.3, 0.95)),
                ],
                &OBSERVED,
                &[(20.0, &[])],
            );
            rows.push(assert_agree(
                &format!("{name}, {peripherals} peripherals"),
                &plan,
                &subject,
            ));
        }
    }
    write_table(&format!("absorption_{peripherals}_peripherals"), rows);
}

/// A dose time that depends on a model parameter reaches the step as an elapsed time with a
/// derivative; the matrix-exponential backend takes it by scaling the generator. A fitted lag on
/// a depot-dosed model moves every following segment's length.
#[test]
fn a_lag_that_moves_a_segment_boundary_agrees() {
    let mut rows = Vec::new();
    let s = source;
    let absorption = json!({"model": "first_order", "amount": s("event"),
        "rate": s("individual:KA_i"), "lag": s("individual:TLAG_i"),
        "bioavailability": s("literal:1.0")});
    let plan = model(
        2,
        json!({"mode": "absorption", "model": absorption}),
        &[("KA", 1.4, "1/h"), ("TLAG", 1.3, "h")],
        &["TLAG"],
        None,
    );
    // Observations straddle each lagged start.
    let observed = [0.5, 1.2, 1.4, 2.0, 3.0, 4.2, 4.4, 6.0, 9.0];
    let subject = subject(
        vec![
            (0.0, dose(DoseAdministration::Extravascular, 100.0)),
            (3.0, dose(DoseAdministration::Extravascular, 50.0)),
        ],
        &observed,
        &[],
    );
    rows.push(assert_agree("fitted lag", &plan, &subject));
    write_table("fitted_lag", rows);
}

/// The two algorithms are compared, not assumed to agree: a matrix-exponential backend that
/// forgot the depots' first-order edge into central predicts nothing from a depot dose, so the
/// comparison above is not vacuous. Here the forced backend must differ from a plan whose depot
/// rate is changed by 1%, at a level the tolerance cannot hide.
#[test]
fn the_comparison_detects_a_one_percent_change_in_a_rate() {
    let dosing = json!({"mode": "depot", "depots": [
        {"rate_constant": "KA_i", "dosing": "bolus", "dose_fraction": null}]});
    let plan = model(2, dosing.clone(), &[("KA", 1.0, "1/h")], &[], None);
    let moved = model(2, dosing, &[("KA", 1.01, "1/h")], &[], None)
        .with_mammillary_backend(CompiledMammillaryBackend::MatrixExponential)
        .unwrap();
    let subject = subject(
        vec![(0.0, dose(DoseAdministration::Extravascular, 100.0))],
        &OBSERVED,
        &[],
    );
    let solver = GenericOdeSolverPolicy::default();
    let eta = eta(&plan);
    let a: Vec<f64> = simulate_subject(&plan, &subject, &eta, solver)
        .unwrap()
        .iter()
        .map(|p| p.prediction)
        .collect();
    let b: Vec<f64> = simulate_subject(&moved, &subject, &eta, solver)
        .unwrap()
        .iter()
        .map(|p| p.prediction)
        .collect();
    assert!(normwise(&a, &b) > 1e3 * TOLERANCE, "{}", normwise(&a, &b));
}

/// The reference's coordinates: `log CL`, the first peripheral's `log Q` and the last
/// peripheral's `log V`, with their indices in the joint `[fixed_log; eta]` coordinate.
fn reference_coordinates(peripherals: usize) -> [usize; 3] {
    [0, 2, 3 + 2 * (peripherals - 1)]
}

/// `d^|orders| A / d(log CL)^a d(log Q_0)^b d(log V_last)^c` of the mammillary rate matrix
/// `A[0][0] = -(k10 + sum k0j)`, `A[0][j] = kj0`, `A[j][0] = k0j`, `A[j][j] = -kj0`, from the
/// closed forms `k10 = CL/V`, `k0j = Q_j/V`, `kj0 = Q_j/V_j` (each a monomial in the parameters, so
/// its log-coordinate derivatives are itself times the power of its exponent).
fn rate_matrix_derivative(peripherals: usize, orders: &[u32]) -> Vec<Vec<f64>> {
    let (cl, v) = (2.0, 12.0);
    let n = peripherals + 1;
    let mut a = vec![vec![0.0; n]; n];
    // The factor a monomial `exp(sum e_i x_i)` takes under `orders`, or none where it does not
    // depend on a differentiated coordinate.
    let factor = |exponents: [i32; 3]| -> Option<f64> {
        let mut product = 1.0;
        for (exponent, order) in exponents.iter().zip(orders) {
            if *order > 0 {
                if *exponent == 0 {
                    return None;
                }
                product *= f64::from(*exponent).powi(*order as i32);
            }
        }
        Some(product)
    };
    if let Some(f) = factor([1, 0, 0]) {
        a[0][0] -= f * cl / v;
    }
    for (j, (q, vj)) in PERIPHERALS.iter().take(peripherals).enumerate() {
        let q_exponent = i32::from(j == 0);
        let v_exponent = if j == peripherals - 1 { -1 } else { 0 };
        if let Some(f) = factor([0, q_exponent, 0]) {
            a[0][0] -= f * q / v;
            a[j + 1][0] += f * q / v;
        }
        if let Some(f) = factor([0, q_exponent, v_exponent]) {
            a[0][j + 1] += f * q / vj;
            a[j + 1][j + 1] -= f * q / vj;
        }
    }
    a
}

/// Per order, the worst normwise error of `plan`'s central concentration and its derivatives in
/// the reference coordinates against the reference, over a single bolus's trajectory.
fn reference_error(plan: &ExecutableModelPlan, peripherals: usize, observed: &[f64]) -> [f64; 5] {
    reference_error_in(plan, peripherals, observed, 3)
}

/// [`reference_error`] in the first `differentiated` of the three reference coordinates: each one
/// fewer divides the reference system's size by about two at the fourth order.
fn reference_error_in(
    plan: &ExecutableModelPlan,
    peripherals: usize,
    observed: &[f64],
    differentiated: usize,
) -> [f64; 5] {
    const DOSE: f64 = 100.0;
    let subject = subject(
        vec![(0.0, dose(DoseAdministration::Iv, DOSE))],
        observed,
        &[],
    );
    let eta = vec![0.0; plan.eta_dimension()];
    let passes = simulate_subject_with_joint_higher_order_sensitivities(
        plan,
        &subject,
        &eta,
        GradingPolicy::Dense,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let coordinates = reference_coordinates(peripherals);
    let a0 = rate_matrix_derivative(peripherals, &[0, 0, 0]);
    let mut y0 = vec![0.0; peripherals + 1];
    y0[0] = DOSE;
    let mut worst = [0.0_f64; 5];
    for (pass, t) in passes.iter().zip(observed) {
        let reference = mantra_reference::ode::linear_ode_state_and_higher_order_sensitivity(
            &a0,
            differentiated,
            4,
            &|orders| {
                let mut all = [0; 3];
                all[..differentiated].copy_from_slice(orders);
                rate_matrix_derivative(peripherals, &all)
            },
            &y0,
            *t,
        );
        let mut per_order: [(Vec<f64>, Vec<f64>); 5] = Default::default();
        for (index, block) in &reference {
            let expected = block[0] / 12.0;
            let at: Vec<usize> = index.iter().map(|i| coordinates[*i]).collect();
            let actual = match at.as_slice() {
                [] => pass.dual.value,
                [i] => pass.dual.d1[*i],
                [i, j] => pass.dual.d2[*i][*j],
                [i, j, k] => pass.dual.d3[[*i, *j, *k]],
                [i, j, k, l] => pass.dual.d4[[*i, *j, *k, *l]],
                _ => unreachable!(),
            };
            per_order[at.len()].0.push(actual);
            per_order[at.len()].1.push(expected);
        }
        for (order, (actual, expected)) in per_order.iter().enumerate() {
            worst[order] = worst[order].max(normwise(actual, expected));
        }
    }
    worst
}

/// What the reference allows either backend at every order, normwise relative: the agreement
/// two exact algorithms reach in floating point on these spectra.
const REFERENCE_TOLERANCE: f64 = 1e-11;

/// Both backends through the fourth order against
/// `mantra_reference::ode::linear_ode_state_and_higher_order_sensitivity` — a Taylor exponential of
/// the block-augmented sensitivity system, sharing nothing with either — on one to seven
/// peripherals; past three only the matrix-exponential backend executes.
#[test]
fn both_backends_against_the_reference_through_fourth_order() {
    against_the_reference(&[1, 2, 3, 4, 7], "reference");
}

/// [`both_backends_against_the_reference_through_fourth_order`] at eleven peripherals, a
/// twelve-compartment disposition, in `(log CL, log Q_0)` at three reads so the reference system
/// has 180 states rather than 420.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_matrix_exponential_backend_against_the_reference_at_eleven_peripherals() {
    let plan = model(11, json!({"mode": "routes", "iv": {}}), &[], &[], None);
    let errors = reference_error_in(&plan, 11, &[1.0, 8.0, 48.0], 2);
    assert!(
        errors.iter().all(|error| *error < REFERENCE_TOLERANCE),
        "{errors:?}"
    );
    write_table(
        "reference_eleven_peripherals",
        vec![json!({"peripherals": 11, "backend": "matrix exponential",
                    "tolerance": REFERENCE_TOLERANCE, "error": orders(&errors)})],
    );
}

fn against_the_reference(peripheral_counts: &[usize], table: &str) {
    let mut rows = Vec::new();
    let observed = [0.25, 1.0, 3.0, 8.0, 24.0, 48.0];
    for &peripherals in peripheral_counts {
        let plan = model(
            peripherals,
            json!({"mode": "routes", "iv": {}}),
            &[],
            &[],
            None,
        );
        let mut checked = vec![(
            "matrix exponential",
            plan.with_mammillary_backend(CompiledMammillaryBackend::MatrixExponential)
                .unwrap(),
        )];
        if peripherals <= 3 {
            checked.push(("analytical", plan));
        }
        for (backend, plan) in checked {
            let errors = reference_error(&plan, peripherals, &observed);
            assert!(
                errors.iter().all(|error| *error < REFERENCE_TOLERANCE),
                "{backend}, {peripherals} peripherals: {errors:?}"
            );
            rows.push(json!({"peripherals": peripherals, "backend": backend,
                             "tolerance": REFERENCE_TOLERANCE, "error": orders(&errors)}));
        }
    }
    write_table(table, rows);
}

/// `d^|orders| K / d(log CL)^a d(log Q_0)^b d(log KA)^c` of the disposition augmented by a
/// first-order input state: `K[0][n] = ka`, `K[n][n] = -ka` beside the rate matrix.
fn augmented_rate_derivative(peripherals: usize, ka: f64, orders: &[u32]) -> Vec<Vec<f64>> {
    let n = peripherals + 1;
    let disposition = if orders[2] > 0 {
        vec![vec![0.0; n]; n]
    } else {
        // The disposition does not depend on ka; `rate_matrix_derivative`'s third coordinate is
        // the last peripheral's volume, which these orders never differentiate.
        rate_matrix_derivative(peripherals, &[orders[0], orders[1], 0])
    };
    let mut k = vec![vec![0.0; n + 1]; n + 1];
    for (row, block) in k.iter_mut().zip(&disposition) {
        row[..n].copy_from_slice(block);
    }
    if orders[0] == 0 && orders[1] == 0 {
        k[0][n] = ka;
        k[n][n] = -ka;
    }
    k
}

/// Per order, the worst normwise error of a first-order absorption model's central
/// concentration against the reference, in `(log CL, log Q_0, log KA)`.
fn absorption_reference_error(plan: &ExecutableModelPlan, peripherals: usize, ka: f64) -> [f64; 5] {
    const DOSE: f64 = 100.0;
    let observed = [0.25, 1.0, 3.0, 8.0, 24.0, 48.0];
    let subject = subject(
        vec![(0.0, dose(DoseAdministration::Extravascular, DOSE))],
        &observed,
        &[],
    );
    let eta = vec![0.0; plan.eta_dimension()];
    let passes = simulate_subject_with_joint_higher_order_sensitivities(
        plan,
        &subject,
        &eta,
        GradingPolicy::Dense,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    // `log KA` follows every disposition parameter in the fixed-effect order.
    let coordinates = [0, 2, 2 + 2 * peripherals];
    let a0 = augmented_rate_derivative(peripherals, ka, &[0, 0, 0]);
    let mut y0 = vec![0.0; peripherals + 2];
    y0[peripherals + 1] = DOSE;
    let mut worst = [0.0_f64; 5];
    for (pass, t) in passes.iter().zip(observed) {
        let reference = mantra_reference::ode::linear_ode_state_and_higher_order_sensitivity(
            &a0,
            3,
            4,
            &|orders| augmented_rate_derivative(peripherals, ka, orders),
            &y0,
            t,
        );
        let mut per_order: [(Vec<f64>, Vec<f64>); 5] = Default::default();
        for (index, block) in &reference {
            let at: Vec<usize> = index.iter().map(|i| coordinates[*i]).collect();
            let actual = match at.as_slice() {
                [] => pass.dual.value,
                [i] => pass.dual.d1[*i],
                [i, j] => pass.dual.d2[*i][*j],
                [i, j, k] => pass.dual.d3[[*i, *j, *k]],
                [i, j, k, l] => pass.dual.d4[[*i, *j, *k, *l]],
                _ => unreachable!(),
            };
            per_order[at.len()].0.push(actual);
            per_order[at.len()].1.push(block[0] / 12.0);
        }
        for (order, (actual, expected)) in per_order.iter().enumerate() {
            worst[order] = worst[order].max(normwise(actual, expected));
        }
    }
    worst
}

/// A first-order input whose rate is near, or on, the negative of a disposition eigenvalue (a
/// near-repeated eigenvalue of the system with the input as a state). The matrix-exponential
/// backend has no such case; the analytical backend's convolution
/// `(exp(λt) - exp(-ka t)) / (λ + ka)` is taken in its stable series form only within `1e-4` of the
/// singularity, so near it the analytical backend loses digits at the third and fourth orders
/// (`validation/mammillary/README.md` reports how many), and on it the analytical backend must
/// still be right at every order.
#[test]
fn absorption_near_a_disposition_eigenvalue_against_the_reference() {
    let mut rows = Vec::new();
    let s = source;
    // The fastest disposition eigenvalue of the three-peripheral model is -0.7845...
    for (ka, label) in [
        (2.5, "separated"),
        (0.8, "near"),
        (0.784_500_244_050_842_8, "on"),
    ] {
        let absorption = json!({"model": "first_order", "amount": s("event"),
            "rate": s("individual:KA_i"), "lag": s("literal:0.0"),
            "bioavailability": s("literal:1.0")});
        let plan = model(
            3,
            json!({"mode": "absorption", "model": absorption}),
            &[("KA", ka, "1/h")],
            &[],
            None,
        );
        let exponential = plan
            .with_mammillary_backend(CompiledMammillaryBackend::MatrixExponential)
            .unwrap();
        let errors = absorption_reference_error(&exponential, 3, ka);
        assert!(
            errors.iter().all(|error| *error < REFERENCE_TOLERANCE),
            "matrix exponential, ka {label}: {errors:?}"
        );
        rows.push(
            json!({"ka": ka, "placement": label, "backend": "matrix exponential",
                         "tolerance": REFERENCE_TOLERANCE, "error": orders(&errors)}),
        );
        let errors = absorption_reference_error(&plan, 3, ka);
        // Before issue #285 the analytical response took `t exp(λt)` within `1e-8` of the
        // singularity, which is its value but not its derivative in `λ + ka`: the first
        // derivatives on it were wrong by 89%.
        let tolerance = 1e-9;
        assert!(
            errors.iter().all(|error| *error < tolerance),
            "analytical, ka {label}: {errors:?}"
        );
        rows.push(
            json!({"ka": ka, "placement": label, "backend": "analytical",
                         "tolerance": tolerance, "error": orders(&errors)}),
        );
    }
    // K0KA*: the first-order rate is derived, `f / ((1 - f) D) = 0.65 / (0.35 x 2.5) = 0.743`,
    // within 0.05 of the same eigenvalue. No reference here: the two backends' disagreement is
    // recorded, and the first-order rows above say which of them to believe.
    let absorption = json!({"model": "k0ka_star", "amount": s("event"),
        "zero_order_fraction": s("individual:FK0_i"), "duration": s("individual:TK0_i"),
        "lag": s("literal:0.6"), "bioavailability": s("literal:0.8")});
    let plan = model(
        3,
        json!({"mode": "absorption", "model": absorption}),
        &[("TK0", 2.5, "h"), ("FK0", 0.65, "1")],
        &["TK0"],
        None,
    );
    let subject = subject(
        vec![
            (0.0, dose(DoseAdministration::Extravascular, 100.0)),
            (4.5, dose(DoseAdministration::Extravascular, 120.0)),
        ],
        &OBSERVED,
        &[],
    );
    let worst = disagreement(&plan, &subject);
    assert!(worst.iter().all(|error| error.is_finite()));
    rows.push(
        json!({"ka": 0.65 / (0.35 * 2.5), "placement": "k0ka_star near",
                     "backend": "analytical vs matrix exponential",
                     "disagreement": orders(&worst)}),
    );
    write_table("near_resonance", rows);
}

/// `LaplaceContinuous` reads the plan, not the source graph: the population objective, every
/// conditional mode and every Laplace log-determinant of the checked-in three-compartment model
/// are the analytical backend's on the matrix-exponential one.
#[test]
fn the_laplace_population_objective_is_the_same_on_either_backend() {
    let read = |name: &str| {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(name);
        std::fs::read(path).unwrap()
    };
    let analytical = load_model_package(&read("mammillary_three_compartment.model.json"))
        .unwrap()
        .package
        .compile()
        .unwrap();
    let exponential = analytical
        .with_mammillary_backend(CompiledMammillaryBackend::MatrixExponential)
        .unwrap();
    let events =
        mantra_data::load_event_document(&read("mammillary_three_compartment.events.json"))
            .unwrap();
    let population = mantra_data::compile_event_document(&events.document).unwrap();
    let policy = mantra_model::RuntimePolicy::default();
    let a = mantra_engine::evaluate_population(&analytical, &population, &policy).unwrap();
    let b = mantra_engine::evaluate_population(&exponential, &population, &policy).unwrap();
    let (x, y) = (a.objective.unwrap(), b.objective.unwrap());
    assert!((x - y).abs() < 1e-10 * x.abs().max(1.0), "{x} vs {y}");
    assert_eq!(a.subjects.len(), b.subjects.len());
    for (s, t) in a.subjects.iter().zip(&b.subjects) {
        assert!(s.converged && t.converged);
        assert!(
            normwise(&s.eta, &t.eta) < 1e-8,
            "{:?} vs {:?}",
            s.eta,
            t.eta
        );
        assert!((s.hessian_log_determinant - t.hessian_log_determinant).abs() < 1e-9);
    }
}

/// A zero-order input of `DOSE` over `duration` into the three-peripheral disposition, on both
/// backends through the fourth order. The slowest mode is `-0.0036`, so `λ t` is small at every
/// read and the modal quotient `(exp(λ t) - 1) / λ` cancels in its value; a quotient by one rate
/// does not compound that loss order by order the way a difference of two rates does
/// ([`absorption_near_a_disposition_eigenvalue_against_the_reference`]), and the analytical
/// backend keeps its digits. Reads stay inside the input, where the reference is the disposition
/// with the inflow as an augmented column.
#[test]
fn a_zero_order_input_under_a_slow_mode_against_the_reference() {
    const DOSE: f64 = 100.0;
    let duration = 10.0;
    let s = source;
    let absorption = json!({"model": "zero_order", "amount": s("event"),
        "duration": s("individual:TK0_i"), "lag": s("literal:0.0"),
        "bioavailability": s("literal:1.0")});
    let plan = model(
        3,
        json!({"mode": "absorption", "model": absorption}),
        &[("TK0", duration, "h")],
        &[],
        None,
    );
    let observed = [0.25, 1.0, 3.0, 6.0, 9.5];
    let subject = subject(
        vec![(0.0, dose(DoseAdministration::Extravascular, DOSE))],
        &observed,
        &[],
    );
    let rate = DOSE / duration;
    let augmented = |orders: &[u32]| {
        let disposition = rate_matrix_derivative(3, orders);
        let mut k = vec![vec![0.0; 5]; 5];
        for (row, block) in k.iter_mut().zip(&disposition) {
            row[..4].copy_from_slice(block);
        }
        if orders.iter().all(|order| *order == 0) {
            k[0][4] = rate;
        }
        k
    };
    let mut rows = Vec::new();
    for (backend, plan) in [
        ("analytical", plan.clone()),
        (
            "matrix exponential",
            plan.with_mammillary_backend(CompiledMammillaryBackend::MatrixExponential)
                .unwrap(),
        ),
    ] {
        let passes = simulate_subject_with_joint_higher_order_sensitivities(
            &plan,
            &subject,
            &vec![0.0; plan.eta_dimension()],
            GradingPolicy::Dense,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let coordinates = reference_coordinates(3);
        let mut worst = [0.0_f64; 5];
        for (pass, t) in passes.iter().zip(observed) {
            let reference = mantra_reference::ode::linear_ode_state_and_higher_order_sensitivity(
                &augmented(&[0, 0, 0]),
                3,
                4,
                &augmented,
                &[0.0, 0.0, 0.0, 0.0, 1.0],
                t,
            );
            let mut per_order: [(Vec<f64>, Vec<f64>); 5] = Default::default();
            for (index, block) in &reference {
                let at: Vec<usize> = index.iter().map(|i| coordinates[*i]).collect();
                let actual = match at.as_slice() {
                    [] => pass.dual.value,
                    [i] => pass.dual.d1[*i],
                    [i, j] => pass.dual.d2[*i][*j],
                    [i, j, k] => pass.dual.d3[[*i, *j, *k]],
                    [i, j, k, l] => pass.dual.d4[[*i, *j, *k, *l]],
                    _ => unreachable!(),
                };
                per_order[at.len()].0.push(actual);
                per_order[at.len()].1.push(block[0] / 12.0);
            }
            for (order, (actual, expected)) in per_order.iter().enumerate() {
                worst[order] = worst[order].max(normwise(actual, expected));
            }
        }
        assert!(
            worst.iter().all(|error| *error < 1e-9),
            "{backend}: {worst:?}"
        );
        rows.push(json!({"backend": backend, "error": orders(&worst)}));
    }
    write_table("zero_order_slow_mode", rows);
}

// ---------------------------------------------------------------------------------------------
// Post-dose sensitivities across a whole multi-dose trajectory. The single-dose references above
// start from a state with no derivative, so they check only the first segment. Here the reference
// is `mantra_reference::jet`: dense third-order jets of the parameters, a jet-valued Taylor
// exponential per segment and the dose accounting written out, so every derivative a state
// carries into a later segment — and the one a fitted dose fraction gives a post-dose state — is
// propagated by an algorithm sharing nothing with either backend.
// ---------------------------------------------------------------------------------------------

use mantra_reference::jet::{expm_jet, jet_mat_vec, jet_mat_zeros, Jet3, JetMat};

/// A parameter's jet in the log coordinate `coordinate` of `m`, or a constant one.
fn log_jet(m: usize, coordinate: Option<usize>, value: f64) -> Jet3 {
    match coordinate {
        Some(index) => Jet3::variable(m, index, math::ln(value)).exp(),
        None => Jet3::constant(m, value),
    }
}

/// One reference trajectory: the state `[central, peripherals, depots]` under `rates` with the
/// constant `inflow` into central while an infusion runs, advanced segment by segment.
struct JetTrajectory {
    rates: JetMat,
    state: Vec<Jet3>,
    time: f64,
}

impl JetTrajectory {
    fn advance(&mut self, to: f64, inflow: &Jet3) {
        let dt = to - self.time;
        if dt > 0.0 {
            let n = self.state.len();
            let m = inflow.m;
            let mut generator = jet_mat_zeros(n + 1, m);
            for (row, rates) in generator.iter_mut().zip(&self.rates) {
                row[..n].clone_from_slice(rates);
            }
            generator[0][n] = inflow.clone();
            let mut augmented = self.state.clone();
            augmented.push(Jet3::constant(m, 1.0));
            let advanced = jet_mat_vec(&expm_jet(&generator, dt), &augmented);
            self.state = advanced[..n].to_vec();
        }
        self.time = to;
    }
}

/// The mammillary rate matrix of jets, with each depot's edge into central.
fn jet_rates(cl: &Jet3, v: &Jet3, peripherals: &[(Jet3, Jet3)], depots: &[Jet3]) -> JetMat {
    let m = cl.m;
    let size = 1 + peripherals.len();
    let n = size + depots.len();
    let mut a = jet_mat_zeros(n, m);
    a[0][0] = cl.div(v).neg();
    for (j, (q, vj)) in peripherals.iter().enumerate() {
        let out = q.div(v);
        let back = q.div(vj);
        a[0][0] = a[0][0].sub(&out);
        a[j + 1][0] = out;
        a[0][j + 1] = back.clone();
        a[j + 1][j + 1] = back.neg();
    }
    for (d, ka) in depots.iter().enumerate() {
        a[0][size + d] = ka.clone();
        a[size + d][size + d] = ka.neg();
    }
    a
}

/// Per order through the third, the worst normwise error of `plan`'s concentrations against the
/// jet reference `expected`, in the joint coordinates `coordinates`.
fn jet_error(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    coordinates: &[usize],
    expected: &[Jet3],
) -> [f64; 4] {
    let passes = mantra_engine::simulate_subject_with_joint_third_order_sensitivities(
        plan,
        subject,
        &vec![0.0; plan.eta_dimension()],
        GradingPolicy::Dense,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    assert_eq!(passes.len(), expected.len());
    let m = coordinates.len();
    let mut worst = [0.0_f64; 4];
    for (pass, jet) in passes.iter().zip(expected) {
        let mut per_order: [(Vec<f64>, Vec<f64>); 4] = Default::default();
        per_order[0] = (vec![pass.dual.value], vec![jet.v]);
        for i in 0..m {
            per_order[1].0.push(pass.dual.d1[coordinates[i]]);
            per_order[1].1.push(jet.g[i]);
            for j in 0..m {
                per_order[2]
                    .0
                    .push(pass.dual.d2[coordinates[i]][coordinates[j]]);
                per_order[2].1.push(jet.h_at(i, j));
                for k in 0..m {
                    per_order[3]
                        .0
                        .push(pass.dual.d3[[coordinates[i], coordinates[j], coordinates[k]]]);
                    per_order[3].1.push(jet.t_at(i, j, k));
                }
            }
        }
        for (order, (actual, wanted)) in per_order.iter().enumerate() {
            worst[order] = worst[order].max(normwise(actual, wanted));
        }
    }
    worst
}

#[test]
fn post_dose_sensitivities_across_a_multi_dose_trajectory_against_jet_reference() {
    let mut rows = Vec::new();
    // Central dosing: a bolus, an infusion overlapping nothing, a second bolus; in
    // `(log CL, log V, log Q_0)`.
    for peripherals in [2, 4, 7] {
        let plan = model(
            peripherals,
            json!({"mode": "routes", "iv": {}}),
            &[],
            &[],
            None,
        );
        let m = 3;
        let cl = log_jet(m, Some(0), 2.0);
        let v = log_jet(m, Some(1), 12.0);
        let pairs: Vec<(Jet3, Jet3)> = PERIPHERALS
            .iter()
            .take(peripherals)
            .enumerate()
            .map(|(j, (q, vj))| (log_jet(m, (j == 0).then_some(2), *q), log_jet(m, None, *vj)))
            .collect();
        let mut trajectory = JetTrajectory {
            rates: jet_rates(&cl, &v, &pairs, &[]),
            state: vec![Jet3::constant(m, 0.0); peripherals + 1],
            time: 0.0,
        };
        let none = Jet3::constant(m, 0.0);
        let infusion = Jet3::constant(m, 60.0 / 4.0);
        let mut expected = Vec::new();
        trajectory.state[0] = trajectory.state[0].add_constant(100.0);
        for t in OBSERVED {
            for (start, stop, at) in [(3.0, 7.0, 12.0)] {
                // Segment boundaries before this read: the infusion's start and stop, the bolus.
                for boundary in [start, stop, at] {
                    if trajectory.time < boundary && boundary <= t {
                        let running = trajectory.time >= start && trajectory.time < stop;
                        trajectory.advance(boundary, if running { &infusion } else { &none });
                        if boundary == at {
                            trajectory.state[0] = trajectory.state[0].add_constant(40.0);
                        }
                    }
                }
                let running = trajectory.time >= start && trajectory.time < stop;
                trajectory.advance(t, if running { &infusion } else { &none });
            }
            expected.push(trajectory.state[0].div(&v));
        }
        let subject = subject(
            vec![
                (0.0, dose(DoseAdministration::Iv, 100.0)),
                (
                    3.0,
                    Dose {
                        duration: Some(4.0),
                        ..dose(DoseAdministration::Iv, 60.0)
                    },
                ),
                (12.0, dose(DoseAdministration::Iv, 40.0)),
            ],
            &OBSERVED,
            &[],
        );
        let mut checked = vec![(
            "matrix exponential",
            plan.with_mammillary_backend(CompiledMammillaryBackend::MatrixExponential)
                .unwrap(),
        )];
        if peripherals <= 3 {
            checked.push(("analytical", plan));
        }
        for (backend, plan) in checked {
            let errors = jet_error(&plan, &subject, &[0, 1, 2], &expected);
            assert!(
                errors.iter().all(|error| *error < REFERENCE_TOLERANCE),
                "central, {peripherals} peripherals, {backend}: {errors:?}"
            );
            rows.push(
                json!({"case": "bolus, infusion, bolus", "peripherals": peripherals,
                "backend": backend, "tolerance": REFERENCE_TOLERANCE,
                "error": {"value": errors[0], "first": errors[1], "second": errors[2],
                          "third": errors[3]}}),
            );
        }
    }

    // Two depots splitting each dose by fitted fractions: a post-dose state whose derivative in
    // the fraction is the dose's own; in `(log CL, log KA1, log FR1)`.
    let peripherals = 4;
    let dosing = json!({"mode": "depot", "depots": [
        {"rate_constant": "KA1_i", "dosing": "bolus", "dose_fraction": "FR1_i"},
        {"rate_constant": "KA2_i", "dosing": "bolus", "dose_fraction": "FR2_i"}]});
    let plan = model(
        peripherals,
        dosing,
        &[
            ("KA1", 1.3, "1/h"),
            ("KA2", 0.2, "1/h"),
            ("FR1", 0.6, "1"),
            ("FR2", 0.4, "1"),
        ],
        &[],
        None,
    );
    let m = 3;
    let (ka1_index, fr1_index) = (2 + 2 * peripherals, 4 + 2 * peripherals);
    let cl = log_jet(m, Some(0), 2.0);
    let v = log_jet(m, None, 12.0);
    let pairs: Vec<(Jet3, Jet3)> = PERIPHERALS
        .iter()
        .take(peripherals)
        .map(|(q, vj)| (log_jet(m, None, *q), log_jet(m, None, *vj)))
        .collect();
    let (ka1, ka2) = (log_jet(m, Some(1), 1.3), log_jet(m, None, 0.2));
    let (fr1, fr2) = (log_jet(m, Some(2), 0.6), log_jet(m, None, 0.4));
    let mut trajectory = JetTrajectory {
        rates: jet_rates(&cl, &v, &pairs, &[ka1, ka2]),
        state: vec![Jet3::constant(m, 0.0); peripherals + 3],
        time: 0.0,
    };
    let none = Jet3::constant(m, 0.0);
    let give = |trajectory: &mut JetTrajectory, amount: f64| {
        let depot = peripherals + 1;
        trajectory.state[depot] = trajectory.state[depot].add(&fr1.scale(amount));
        trajectory.state[depot + 1] = trajectory.state[depot + 1].add(&fr2.scale(amount));
    };
    give(&mut trajectory, 100.0);
    let mut expected = Vec::new();
    for t in OBSERVED {
        if trajectory.time < 6.0 && 6.0 <= t {
            trajectory.advance(6.0, &none);
            give(&mut trajectory, 80.0);
        }
        trajectory.advance(t, &none);
        expected.push(trajectory.state[0].div(&v));
    }
    let subject = subject(
        vec![
            (0.0, dose(DoseAdministration::Extravascular, 100.0)),
            (6.0, dose(DoseAdministration::Extravascular, 80.0)),
        ],
        &OBSERVED,
        &[],
    );
    let errors = jet_error(&plan, &subject, &[0, ka1_index, fr1_index], &expected);
    assert!(
        errors.iter().all(|error| *error < REFERENCE_TOLERANCE),
        "depots with fitted fractions: {errors:?}"
    );
    rows.push(
        json!({"case": "two depots, fitted fractions", "peripherals": peripherals,
        "backend": "matrix exponential", "tolerance": REFERENCE_TOLERANCE,
        "error": {"value": errors[0], "first": errors[1], "second": errors[2],
                  "third": errors[3]}}),
    );
    write_table("post_dose_reference", rows);
}
