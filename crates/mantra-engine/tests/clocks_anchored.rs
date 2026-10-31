//! Issue #303, Stage 3: anchored clocks, `time_since`/`time_until` a typed anchor and
//! `has_time_anchor`.
//!
//! Expected values are closed forms derived by hand here, never through a MANTRA kernel. Each test
//! fails under a plausible wrong clock: the literal event time where a dose clock is meant, a dose
//! clock that ignores a later dose, an anchor at the evaluation's own instant counted on the wrong
//! side, a clock that never sees a reset or a record, or an undefined clock read as zero.

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::{
    custom_likelihood::evaluate_custom_nll, simulate_subject,
    simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    GradingPolicy, ResidualError,
};
use mantra_types::math;
use serde_json::{json, Value};

const SINE_MODEL: &[u8] =
    include_bytes!("../../../validation/clocks/fixtures/sine_elimination.model.json");
const SINE_EVENTS: &[u8] =
    include_bytes!("../../../validation/clocks/fixtures/sine_elimination.events.json");
const DELAYED_MODEL: &[u8] =
    include_bytes!("../../../validation/clocks/fixtures/delayed_input.model.json");
const ONE_VALUE_MODEL: &[u8] =
    include_bytes!("../../../validation/clocks/fixtures/one_value.model.json");

fn compile_value(value: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    load_model_package(&serde_json::to_vec(value).unwrap())?
        .package
        .compile()
}

fn subject_of(document: &Value) -> SubjectEvents {
    let document: CanonicalEventDocument = serde_json::from_value(document.clone()).unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn events(records: Vec<Value>) -> Value {
    let records: Vec<Value> = records
        .into_iter()
        .enumerate()
        .map(|(row, mut record)| {
            record["subject"] = json!("1");
            record["source_row"] = json!(row);
            record
        })
        .collect();
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records
    })
}

fn dose(time: f64, order: i32, amount: f64) -> Value {
    json!({"time": time, "order": order, "kind": "dose", "administration": "iv", "amount": amount})
}

fn observation(time: f64, order: i32) -> Value {
    json!({"time": time, "order": order, "kind": "observation", "value": 1.0})
}

fn policy(method: GenericOdeSolverMethod) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        second_order: method,
        higher_order: method,
        ..GenericOdeSolverPolicy::default()
    }
}

fn h() -> Value {
    json!({"symbol": "h"})
}

fn clock(op: &str, anchor: Value, select: Value, side: &str) -> Value {
    json!({"op": op, "anchor": anchor, "select": select, "side": side, "unit": h()})
}

fn since_last_dose() -> Value {
    clock(
        "time_since",
        json!({"kind": "dose", "basis": "record"}),
        json!("last"),
        "after",
    )
}

fn guarded(clock: Value, otherwise: f64) -> Value {
    json!({
        "op": "select", "cmp": "ge",
        "lhs": {"op": "has_time_anchor", "clock": clock},
        "rhs": {"op": "constant", "value": 1.0},
        "then": clock, "otherwise": {"op": "constant", "value": otherwise}
    })
}

fn set_derivative(document: &mut Value, derivative: Value) {
    document["scientific_model"]["components"][0]["derivatives"][0] = derivative;
}

#[track_caller]
fn assert_close(values: &[f64], expected: &[f64]) {
    assert_eq!(
        values.len(),
        expected.len(),
        "{values:?} against {expected:?}"
    );
    for (value, want) in values.iter().zip(expected) {
        assert!(
            (value - want).abs() < 1e-12,
            "{values:?} against {expected:?}"
        );
    }
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-12)
}

fn assert_err<T>(result: mantra_types::Result<T>, needle: &str) {
    let message = match result {
        Ok(_) => panic!("expected an error containing {needle:?}"),
        Err(error) => error.to_string(),
    };
    assert!(message.contains(needle), "`{message}` lacks `{needle}`");
}

// --- 1. A clock in the dynamics: an input switched on 2 h after each dose -------------------

// dA/dt = R H(time_since(last dose) - 2) - k A, boluses of 10 at 0 and 12, R = 5.
const K_DELAYED: f64 = 0.3;
const R: f64 = 5.0;

/// The amount, from boluses at 0 and 12 and the input on `windows`.
fn windowed_amount(t: f64, eta: f64, windows: &[(f64, f64)]) -> f64 {
    let k = K_DELAYED * math::exp(eta);
    let mut amount = 0.0;
    for dose in [0.0, 12.0] {
        if dose <= t {
            amount += 10.0 * math::exp(-k * (t - dose));
        }
    }
    for &(a, b) in windows {
        if t > a {
            let end = t.min(b);
            amount += R / k * (math::exp(-k * (t - end)) - math::exp(-k * (t - a)));
        }
    }
    amount
}

/// The input is on from 2 h after each dose until the next dose.
fn after_dose_oracle(t: f64, eta: f64) -> f64 {
    windowed_amount(t, eta, &[(2.0, 12.0), (14.0, f64::INFINITY)])
}

/// The wrong clock: the literal event time, on from 2 h for good.
fn literal_time_control(t: f64, eta: f64) -> f64 {
    windowed_amount(t, eta, &[(2.0, f64::INFINITY)])
}

fn after_dose_model() -> Value {
    let mut document: Value = serde_json::from_slice(DELAYED_MODEL).unwrap();
    set_derivative(
        &mut document,
        json!({
            "op": "subtract",
            "left": {
                "op": "select", "cmp": "ge",
                "lhs": since_last_dose(),
                "rhs": {"op": "constant", "value": 2.0},
                "then": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "R"},
                    {"op": "exp", "arg": {"op": "multiply", "args": [
                        {"op": "constant", "value": 0.0}, {"op": "fixed", "id": "C"},
                        since_last_dose()]}}]},
                "otherwise": {"op": "constant", "value": 0.0}
            },
            "right": {"op": "multiply", "args": [
                {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}
        }),
    );
    document
}

fn after_dose_events() -> Value {
    events(vec![
        dose(0.0, 0, 10.0),
        observation(1.0, 1),
        observation(3.0, 1),
        observation(8.0, 1),
        dose(12.0, 0, 10.0),
        observation(12.0, 1),
        observation(13.0, 1),
        observation(15.0, 1),
        observation(24.0, 1),
    ])
}

#[test]
fn a_dose_clock_switches_the_dynamics_after_every_dose_not_once() {
    let plan = compile_value(&after_dose_model()).unwrap();
    let subject = subject_of(&after_dose_events());
    let eta = 0.1;
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Rodas4,
    ] {
        let rows =
            simulate_subject_with_sensitivities(&plan, &subject, &[eta], policy(method)).unwrap();
        let mut separated = false;
        for row in rows {
            let t = row.prediction.time;
            let exact = after_dose_oracle(t, eta);
            let step = 1e-5;
            let slope = (after_dose_oracle(t, eta + step) - after_dose_oracle(t, eta - step))
                / (2.0 * step);
            assert!(
                relative(row.prediction.prediction, exact) < 2e-6,
                "{method:?} t={t}: {} against {exact}",
                row.prediction.prediction
            );
            assert!(
                (row.eta_derivatives[0] - slope).abs() < 2e-5 * exact.abs(),
                "{method:?} d/deta at t={t}: {} against {slope}",
                row.eta_derivatives[0]
            );
            if relative(literal_time_control(t, eta), exact) > 1e-2 {
                separated = true;
            }
        }
        assert!(separated, "the literal-time control never differs");
    }
}

// --- 2. A clock's value in the dynamics: elimination re-timed at every dose -----------------

const K_SINE: f64 = 0.2;
const AMP: f64 = 0.5;
const W: f64 = std::f64::consts::PI / 12.0;

/// `int_0^x (1 + a sin(w s)) ds`.
fn integral(x: f64) -> f64 {
    x + AMP / W * (1.0 - math::cos(W * x))
}

/// `u = k J` for each dose given at or before `t`, `J` the clock's integral since that dose,
/// with the clock restarting at every later dose.
fn redosed_exponents(t: f64, eta: f64) -> Vec<f64> {
    let k = K_SINE * math::exp(eta);
    let mut out = Vec::new();
    if t >= 0.0 {
        let j = if t > 12.0 {
            integral(12.0) + integral(t - 12.0)
        } else {
            integral(t)
        };
        out.push(k * j);
    }
    if t >= 12.0 {
        out.push(k * integral(t - 12.0));
    }
    out
}

/// The amount and its eta derivatives of orders 1-4.
fn redosed_oracle(t: f64, eta: f64) -> [f64; 5] {
    let mut out = [0.0; 5];
    for u in redosed_exponents(t, eta) {
        let amount = 100.0 * math::exp(-u);
        let polys = [
            1.0,
            -u,
            u * u - u,
            -u.powi(3) + 3.0 * u * u - u,
            u.powi(4) - 6.0 * u.powi(3) + 7.0 * u * u - u,
        ];
        for (slot, poly) in out.iter_mut().zip(polys) {
            *slot += amount * poly;
        }
    }
    out
}

/// The wrong clock: each dose's own clock, never restarted by the next dose.
fn per_dose_control(t: f64, eta: f64) -> f64 {
    let k = K_SINE * math::exp(eta);
    [0.0, 12.0]
        .iter()
        .filter(|&&dose| dose <= t)
        .map(|&dose| 100.0 * math::exp(-k * integral(t - dose)))
        .sum()
}

fn redosed_model() -> Value {
    let mut document: Value = serde_json::from_slice(SINE_MODEL).unwrap();
    set_derivative(
        &mut document,
        json!({"op": "negate", "arg": {"op": "multiply", "args": [
            {"op": "individual", "id": "K_i"},
            {"op": "add", "args": [
                {"op": "constant", "value": 1.0},
                {"op": "multiply", "args": [
                    {"op": "fixed", "id": "AMP"},
                    {"op": "sin", "arg": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "W"}, since_last_dose()]}}]}]},
            {"op": "state", "id": "A"}]}}),
    );
    document
}

#[test]
fn a_clock_restarts_at_every_anchor_at_every_derivative_order() {
    let plan = compile_value(&redosed_model()).unwrap();
    let subject = subject_of(&serde_json::from_slice(SINE_EVENTS).unwrap());
    let eta = 0.25;
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Rodas4,
        GenericOdeSolverMethod::Rodas4Jet,
    ] {
        let rows =
            simulate_subject_with_sensitivities(&plan, &subject, &[eta], policy(method)).unwrap();
        let mut separated = false;
        for row in rows {
            let t = row.prediction.time;
            let exact = redosed_oracle(t, eta);
            assert!(
                relative(row.prediction.prediction, exact[0]) < 2e-6,
                "{method:?} t={t}: {} against {}",
                row.prediction.prediction,
                exact[0]
            );
            assert!(
                (row.eta_derivatives[0] - exact[1]).abs() < 2e-5 * exact[0].abs(),
                "{method:?} d/deta at t={t}: {} against {}",
                row.eta_derivatives[0],
                exact[1]
            );
            if relative(per_dose_control(t, eta), exact[0]) > 1e-3 {
                separated = true;
            }
        }
        assert!(separated, "the per-dose control never differs");
    }
    let second = simulate_subject_with_second_order_sensitivities(
        &plan,
        &subject,
        &[eta],
        policy(GenericOdeSolverMethod::Bdf),
    )
    .unwrap();
    for row in second {
        let exact = redosed_oracle(row.prediction.time, eta);
        assert!(
            (row.eta_hessian[0][0] - exact[2]).abs() < 5e-5 * exact[0].abs(),
            "d2/deta2 at t={}: {} against {}",
            row.prediction.time,
            row.eta_hessian[0][0],
            exact[2]
        );
    }
    let e = plan.fixed_parameter_ids.len();
    let higher = simulate_subject_with_joint_higher_order_sensitivities(
        &plan,
        &subject,
        &[eta],
        GradingPolicy::Dense,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    for row in higher {
        let exact = redosed_oracle(row.prediction.time, eta);
        let d3 = row.dual.d3[[e, e, e]];
        let d4 = row.dual.d4[[e, e, e, e]];
        assert!(
            (d3 - exact[3]).abs() < 1e-4 * exact[0].abs(),
            "d3 {d3} {}",
            exact[3]
        );
        assert!(
            (d4 - exact[4]).abs() < 2e-4 * exact[0].abs(),
            "d4 {d4} {}",
            exact[4]
        );
    }
}

// --- 3. Clocks at records: selection, side, definedness ------------------------------------

/// The one-value fixture with its `DV` likelihood's observed term replaced by `nll`, so that the
/// likelihood's value at each record is the clock itself.
fn record_model(nll: Value) -> Value {
    let mut document: Value = serde_json::from_slice(ONE_VALUE_MODEL).unwrap();
    let endpoints = &mut document["scientific_model"]["endpoints"];
    let dv = endpoints
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|endpoint| endpoint["id"] == "DV")
        .unwrap();
    // `SLOPE * nll / SIG`: dimensionless, as the fixture's own term is, and `SCALE` times the
    // clock.
    dv["likelihood"]["observed_nll"] = json!({"op": "divide",
        "numerator": {"op": "multiply", "args": [{"op": "fixed", "id": "SLOPE"}, nll]},
        "denominator": {"op": "fixed", "id": "SIG"}});
    document
}

/// `SLOPE / SIG` of the one-value fixture: the likelihood at a record is this times its clock.
const SCALE: f64 = 2.0 / 1.5;

fn record_events() -> Value {
    // The one-value fixture's doses carry no amount: the model supplies it.
    let model_dose = |time: f64, order: i32| json!({"time": time, "order": order, "kind": "dose", "administration": "iv"});
    let dv = |time: f64, order: i32| json!({"time": time, "order": order, "kind": "observation", "endpoint": "DV", "value": 1.0});
    events(vec![
        dv(1.0, 1),
        model_dose(2.0, 0),
        dv(2.0, 1),
        dv(5.0, 1),
        // An observation ordered before the dose at its own instant.
        dv(12.0, 0),
        model_dose(12.0, 1),
        dv(15.0, 1),
    ])
}

/// The likelihood value at each `DV` record, in record order.
fn record_values(clock: Value) -> Vec<f64> {
    let plan = compile_value(&record_model(guarded(clock, -1.0))).unwrap();
    let subject = subject_of(&record_events());
    let predictions =
        simulate_subject(&plan, &subject, &[0.0], GenericOdeSolverPolicy::default()).unwrap();
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        panic!("DV is a custom likelihood");
    };
    predictions
        .iter()
        .filter(|prediction| prediction.endpoint == 0)
        .map(|prediction| evaluate_custom_nll(prediction, custom).unwrap() / SCALE)
        .collect()
}

#[test]
fn a_record_reads_its_clock_with_its_selection_and_its_side() {
    let dose_anchor = || json!({"kind": "dose", "basis": "record"});
    // DV records at 1, 2 (after the dose at 2), 5, 12 (before the dose at 12 in canonical
    // order) and 15. Undefined reads -1.
    let cases: Vec<(&str, Value, [f64; 5])> = vec![
        (
            "since last dose, after",
            clock("time_since", dose_anchor(), json!("last"), "after"),
            [-1.0, 0.0, 3.0, 0.0, 3.0],
        ),
        (
            "since last dose, before",
            clock("time_since", dose_anchor(), json!("last"), "before"),
            [-1.0, -1.0, 3.0, 10.0, 3.0],
        ),
        (
            "until next dose, before",
            clock("time_until", dose_anchor(), json!("next"), "before"),
            [1.0, 0.0, 7.0, 0.0, -1.0],
        ),
        (
            "until next dose, after",
            clock("time_until", dose_anchor(), json!("next"), "after"),
            [1.0, 10.0, 7.0, -1.0, -1.0],
        ),
        (
            "since first dose",
            clock("time_since", dose_anchor(), json!("first"), "after"),
            [-1.0, 0.0, 3.0, 10.0, 13.0],
        ),
        (
            "since the second dose",
            clock("time_since", dose_anchor(), json!({"index": 2}), "after"),
            [-1.0, -1.0, -1.0, 0.0, 3.0],
        ),
        (
            "until the second dose",
            clock("time_until", dose_anchor(), json!({"index": 2}), "before"),
            [11.0, 10.0, 7.0, 0.0, -1.0],
        ),
        (
            "since the previous record",
            clock(
                "time_since",
                json!({"kind": "previous_record"}),
                json!("last"),
                "after",
            ),
            [-1.0, 0.0, 3.0, 7.0, 3.0],
        ),
        (
            "since the previous observation",
            clock(
                "time_since",
                json!({"kind": "previous_observation", "endpoint": "DV"}),
                json!("last"),
                "after",
            ),
            [-1.0, 1.0, 3.0, 7.0, 3.0],
        ),
        (
            "since the state start",
            clock(
                "time_since",
                json!({"kind": "state_start"}),
                json!("last"),
                "after",
            ),
            [1.0, 2.0, 5.0, 12.0, 15.0],
        ),
    ];
    for (name, clock, expected) in cases {
        let values = record_values(clock);
        assert_eq!(values.len(), expected.len(), "{name}");
        for (value, want) in values.iter().zip(expected) {
            assert!(
                (value - want).abs() < 1e-12,
                "{name}: {values:?} against {expected:?}"
            );
        }
    }
}

#[test]
fn infusion_reset_and_marker_anchors_come_from_their_own_records() {
    let dv = |time: f64| json!({"time": time, "order": 1, "kind": "observation", "endpoint": "DV", "value": 1.0});
    let document = |extra: Vec<Value>| {
        let mut records = vec![
            json!({"time": 1.0, "order": 0, "kind": "dose", "administration": "iv",
                   "amount": 10.0, "duration": 3.0, "lag": 0.5}),
            json!({"time": 6.0, "order": 0, "kind": "reset", "compartments": ["A"]}),
            json!({"time": 9.0, "order": 0, "kind": "reset"}),
        ];
        records.extend(extra);
        records.extend([dv(2.0), dv(5.0), dv(8.0), dv(10.0)]);
        records.sort_by(|a, b| {
            a["time"]
                .as_f64()
                .unwrap()
                .total_cmp(&b["time"].as_f64().unwrap())
        });
        events(records)
    };
    let values = |clock: Value, events: &Value| -> Vec<f64> {
        // The dose's amount is its own here, so that it may also carry its duration.
        let mut document = record_model(guarded(clock, -1.0));
        document["scientific_model"]["components"][0]["dosing"]["iv"]["dose_values"] =
            json!({"amount": {"source": "event"}});
        document["scientific_model"]["individual_parameters"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["id"] != "DOSE_i");
        let plan = compile_value(&document).unwrap();
        let subject = subject_of(events);
        let predictions =
            simulate_subject(&plan, &subject, &[0.0], GenericOdeSolverPolicy::default()).unwrap();
        let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
            panic!("DV is a custom likelihood");
        };
        predictions
            .iter()
            .filter(|p| p.endpoint == 0)
            .map(|p| evaluate_custom_nll(p, custom).unwrap() / SCALE)
            .collect()
    };
    let plain = document(Vec::new());
    let since = |anchor: Value| clock("time_since", anchor, json!("last"), "after");
    // The infusion starts at its administration instant 1.5 and ends 3 h later, at 4.5.
    let start = values(since(json!({"kind": "infusion_start"})), &plain);
    assert_close(&start, &[0.5, 3.5, 6.5, 8.5]);
    let end = values(since(json!({"kind": "infusion_end"})), &plain);
    assert_close(&end, &[-1.0, 0.5, 3.5, 5.5]);
    // The record basis ignores the lag; the administration basis adds it.
    let record = values(since(json!({"kind": "dose", "basis": "record"})), &plain);
    assert_close(&record, &[1.0, 4.0, 7.0, 9.0]);
    let administered = values(
        since(json!({"kind": "dose", "basis": "administration"})),
        &plain,
    );
    assert_close(&administered, &[0.5, 3.5, 6.5, 8.5]);
    // A reset of `A` alone restarts a clock on `A`, never one on every compartment.
    let any = values(
        since(json!({"kind": "reset", "compartments": ["A"]})),
        &plain,
    );
    assert_close(&any, &[-1.0, -1.0, 2.0, 1.0]);
    let full = values(
        since(json!({"kind": "reset", "compartments": "all"})),
        &plain,
    );
    assert_close(&full, &[-1.0, -1.0, -1.0, 1.0]);
    // A marker series: occurrences at 3 and 7.
    let mut marked = document(vec![
        json!({"time": 3.0, "order": 0, "kind": "series_event", "series": "ADA"}),
        json!({"time": 7.0, "order": 0, "kind": "series_event", "series": "ADA"}),
    ]);
    marked["series"] = json!([{"id": "ADA", "value": {"type": "marker"},
                               "missingness": {"policy": "forbidden"}}]);
    let marker = values(since(json!({"kind": "marker", "series": "ADA"})), &marked);
    assert_close(&marker, &[-1.0, 2.0, 1.0, 3.0]);
    let first = values(
        clock(
            "time_since",
            json!({"kind": "marker", "series": "ADA"}),
            json!("first"),
            "after",
        ),
        &marked,
    );
    assert_close(&first, &[-1.0, 2.0, 5.0, 7.0]);
    // A route filter: no extravascular dose, so no anchor.
    let oral = values(
        since(json!({"kind": "dose", "basis": "record", "administration": "extravascular"})),
        &plain,
    );
    assert_close(&oral, &[-1.0; 4]);
}

// --- 4. Definedness: an unguarded read is refused per subject, by name --------------------

#[test]
fn an_unguarded_clock_without_an_anchor_is_refused_by_subject_and_time() {
    // At a record: the observation at 1 precedes the first dose.
    let plan = compile_value(&record_model(since_last_dose())).unwrap();
    let subject = subject_of(&record_events());
    assert_err(
        simulate_subject(&plan, &subject, &[0.0], GenericOdeSolverPolicy::default()),
        "subject 1 reads `time_since {",
    );
    assert_err(
        simulate_subject(&plan, &subject, &[0.0], GenericOdeSolverPolicy::default()),
        "at event time 1 (at an observation record)",
    );
    // The same read guarded runs (section 3), and so does the subject with no record before
    // its first dose.
    let mut shifted = record_events();
    shifted["records"].as_array_mut().unwrap().remove(0);
    simulate_subject(
        &plan,
        &subject_of(&shifted),
        &[0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();

    // In the dynamics: time until the next dose has none after the last dose.
    let mut document = after_dose_model();
    set_derivative(
        &mut document,
        json!({"op": "subtract",
            "left": {"op": "multiply", "args": [
                {"op": "fixed", "id": "R"}, {"op": "fixed", "id": "C"},
                clock("time_until", json!({"kind": "dose", "basis": "record"}),
                      json!("next"), "before")]},
            "right": {"op": "multiply", "args": [
                {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}}),
    );
    let plan = compile_value(&document).unwrap();
    assert_err(
        simulate_subject(
            &plan,
            &subject_of(&after_dose_events()),
            &[0.0],
            GenericOdeSolverPolicy::default(),
        ),
        "at event time 12 (inside generic_ode dynamics)",
    );
}

// --- 5. An initial value reads its clock where it is applied ------------------------------

#[test]
fn an_initial_value_reads_its_clock_at_the_state_start_and_at_each_reset() {
    let mut document: Value = serde_json::from_slice(SINE_MODEL).unwrap();
    set_derivative(
        &mut document,
        json!({"op": "negate", "arg": {"op": "multiply", "args": [
            {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"},
            {"op": "add", "args": [{"op": "constant", "value": 1.0}, {"op": "multiply", "args": [
                {"op": "fixed", "id": "AMP"},
                {"op": "sin", "arg": {"op": "multiply", "args": [
                    {"op": "constant", "value": 0.0}, {"op": "fixed", "id": "W"},
                    {"op": "time", "unit": h()}]}}]}]}]}}),
    );
    let model = &mut document["scientific_model"];
    model["parameters"].as_array_mut().unwrap().push(json!({
        "id": "G", "value": 10.0, "unit": {"symbol": "mg/h"},
        "domain": "positive", "role": "structural"}));
    model["individual_parameters"].as_array_mut().unwrap().push(
        json!({"id": "A0_i", "unit": {"symbol": "mg"}, "expression": {"op": "add", "args": [
            {"op": "constant", "value": 100.0},
            {"op": "multiply", "args": [{"op": "fixed", "id": "G"},
                clock("time_since", json!({"kind": "state_start"}), json!("last"), "after")]}]}}),
    );
    model["components"][0]["initial_state"] = json!({"A": {"source": "individual", "id": "A0_i"}});
    let plan = compile_value(&document).unwrap();
    let events = events(vec![
        observation(1.0, 1),
        observation(4.0, 1),
        json!({"time": 5.0, "order": 0, "kind": "reset"}),
        observation(6.0, 1),
        observation(9.0, 1),
    ]);
    let k = K_SINE;
    for method in [GenericOdeSolverMethod::Bdf, GenericOdeSolverMethod::Rodas4] {
        let predictions =
            simulate_subject(&plan, &subject_of(&events), &[0.0], policy(method)).unwrap();
        for prediction in predictions {
            let t = prediction.time;
            // 100 at the state start; 100 + 10 * 5 at the reset at 5, not 100 again.
            let exact = if t < 5.0 {
                100.0 * math::exp(-k * t)
            } else {
                150.0 * math::exp(-k * (t - 5.0))
            };
            assert!(
                relative(prediction.prediction, exact) < 2e-6,
                "{method:?} t={t}: {} against {exact}",
                prediction.prediction
            );
        }
    }
}

// --- 6. Refusals by name ---------------------------------------------------------------------

#[test]
fn a_clock_that_cannot_mean_one_thing_is_refused_by_name() {
    let dose_anchor = json!({"kind": "dose", "basis": "record"});
    let in_dynamics = |clock: Value| {
        let mut document = after_dose_model();
        set_derivative(
            &mut document,
            json!({"op": "subtract",
                "left": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "R"}, {"op": "fixed", "id": "C"}, guarded(clock, 0.0)]},
                "right": {"op": "multiply", "args": [
                    {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}}),
        );
        compile_value(&document)
    };
    assert_err(
        in_dynamics(clock(
            "time_since",
            dose_anchor.clone(),
            json!("next"),
            "after",
        )),
        "selects `next`",
    );
    assert_err(
        in_dynamics(clock(
            "time_until",
            dose_anchor.clone(),
            json!("last"),
            "after",
        )),
        "selects `last`",
    );
    assert_err(
        in_dynamics(clock(
            "time_since",
            dose_anchor.clone(),
            json!({"index": 0}),
            "after",
        )),
        "index 0",
    );
    assert_err(
        in_dynamics(clock(
            "time_since",
            json!({"kind": "previous_record"}),
            json!("last"),
            "after",
        )),
        "inside generic_ode dynamics, where it has no value",
    );
    let mut wrong_unit = clock("time_since", dose_anchor.clone(), json!("last"), "after");
    wrong_unit["unit"] = json!({"symbol": "mg"});
    assert_err(in_dynamics(wrong_unit), "which is not a time");
    // `has_time_anchor` wraps a clock, nothing else.
    let mut document = after_dose_model();
    set_derivative(
        &mut document,
        json!({"op": "subtract",
            "left": {"op": "multiply", "args": [
                {"op": "fixed", "id": "R"},
                {"op": "has_time_anchor", "clock": {"op": "time", "unit": h()}},
                {"op": "exp", "arg": {"op": "multiply", "args": [
                    {"op": "constant", "value": 0.0}, {"op": "fixed", "id": "C"},
                    {"op": "time", "unit": h()}]}}]},
            "right": {"op": "multiply", "args": [
                {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}}),
    );
    assert_err(compile_value(&document), "`has_time_anchor` takes a clock");

    // At binding: a reset of a compartment the model does not declare.
    let mut document = after_dose_model();
    set_derivative(
        &mut document,
        json!({"op": "subtract",
            "left": {"op": "multiply", "args": [
                {"op": "fixed", "id": "R"}, {"op": "fixed", "id": "C"},
                guarded(clock("time_since", json!({"kind": "reset", "compartments": ["GUT"]}),
                              json!("last"), "after"), 0.0)]},
            "right": {"op": "multiply", "args": [
                {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}}),
    );
    let plan = compile_value(&document).unwrap();
    assert_err(
        simulate_subject(
            &plan,
            &subject_of(&after_dose_events()),
            &[0.0],
            GenericOdeSolverPolicy::default(),
        ),
        "compartment GUT, which the model does not declare",
    );
    // An administration instant the model's own lag would move: a directly dosed generic_ode
    // refuses a model lag outright, so the rule is held on the model alone. A slot sourced
    // `event` is the record's own value.
    let mut document: Value = serde_json::from_slice(ONE_VALUE_MODEL).unwrap();
    let package = |document: &Value| -> mantra_model::ScientificModel {
        serde_json::from_value(document["scientific_model"].clone()).unwrap()
    };
    assert!(!mantra_model::clocks::model_sources_dose_field(
        &package(&document),
        "lag"
    ));
    let dose_values =
        &mut document["scientific_model"]["components"][0]["dosing"]["iv"]["dose_values"];
    dose_values["lag"] = json!({"source": "event"});
    assert!(!mantra_model::clocks::model_sources_dose_field(
        &package(&document),
        "lag"
    ));
    document["scientific_model"]["components"][0]["dosing"]["iv"]["dose_values"]["lag"] =
        json!({"source": "literal", "value": 0.25});
    assert!(mantra_model::clocks::model_sources_dose_field(
        &package(&document),
        "lag"
    ));
    // A clock is read only in the events' time unit: a `time_since` in hours against events
    // in minutes is refused, with no `time` leaf anywhere in the model.
    use mantra_data::CanonicalEventUnits;
    use mantra_engine::unit_boundary::validate_clock_units;
    let mut document = record_model(guarded(since_last_dose(), -1.0));
    document["scientific_model"]["components"][0]["dosing"]["iv"]["dose_values"]["amount"] =
        json!({"source": "literal", "value": 10.0});
    let plan = compile_value(&document).unwrap();
    let units = |time: &str| CanonicalEventUnits {
        time: time.into(),
        amount: "mg".into(),
        concentration: "mg/L".into(),
    };
    assert!(validate_clock_units(&plan, Some(&units("h"))).is_ok());
    let refused = validate_clock_units(&plan, Some(&units("min")))
        .unwrap_err()
        .to_string();
    assert!(refused.contains("units.time"), "{refused}");
}

// --- Clocks in a dose value (Stage 6) ---------------------------------------------------------

/// The one-value fixture with its dose amount `DRATE * x`, `x` the given expression.
fn dose_value_model(x: Value) -> Value {
    let mut document: Value = serde_json::from_slice(ONE_VALUE_MODEL).unwrap();
    let dose_i = document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|p| p["id"] == "DOSE_i")
        .unwrap();
    dose_i["expression"]["args"][1] = x;
    document
}

fn since_previous_dose() -> Value {
    clock(
        "time_since",
        json!({"kind": "dose", "basis": "record"}),
        json!("last"),
        "before",
    )
}

#[test]
fn a_dose_value_reads_its_clock_at_its_own_dose_record() {
    // Each amount is DRATE (10 mg/h) times the interval since the previous dose, the first dose
    // (none before it) 10 mg: 10, 40 and 60 mg at 0, 4 and 10 h.
    let plan = compile_value(&dose_value_model(guarded(since_previous_dose(), 1.0))).unwrap();
    assert!(plan.dose_values_read_clocks());
    let doses = [(0.0, 10.0), (4.0, 40.0), (10.0, 60.0)];
    let subject = subject_of(&events(vec![
        json!({"time": 0.0, "order": 0, "kind": "dose", "administration": "iv"}),
        json!({"time": 2.0, "order": 1, "kind": "observation", "endpoint": "DV", "value": 1.0}),
        json!({"time": 4.0, "order": 0, "kind": "dose", "administration": "iv"}),
        json!({"time": 6.0, "order": 1, "kind": "observation", "endpoint": "DV", "value": 1.0}),
        json!({"time": 10.0, "order": 0, "kind": "dose", "administration": "iv"}),
        json!({"time": 12.0, "order": 1, "kind": "observation", "endpoint": "DV", "value": 1.0}),
    ]));
    let eta = 0.2;
    let k = 0.2 * math::exp(eta);
    let oracle = |t: f64, amounts: &[(f64, f64)]| -> (f64, f64) {
        amounts
            .iter()
            .filter(|(at, _)| *at <= t)
            .fold((0.0, 0.0), |(a, d), (at, amount)| {
                let decay = amount * math::exp(-k * (t - at));
                (a + decay, d - k * (t - at) * decay)
            })
    };
    // The plausible wrong clocks: the literal time (0, 40, 100 mg) and the dose's own instant
    // counted as its previous dose (10 mg each).
    let literal = [(0.0, 0.0), (4.0, 40.0), (10.0, 100.0)];
    let own_instant = [(0.0, 10.0), (4.0, 10.0), (10.0, 10.0)];
    let rows = simulate_subject_with_sensitivities(
        &plan,
        &subject,
        &[eta],
        policy(GenericOdeSolverMethod::Bdf),
    )
    .unwrap();
    let dv: Vec<_> = rows.iter().filter(|r| r.prediction.endpoint == 0).collect();
    assert_eq!(dv.len(), 3);
    for row in dv {
        let t = row.prediction.time;
        let (value, derivative) = oracle(t, &doses);
        assert!(relative(row.prediction.prediction, value) < 1e-6, "t={t}");
        assert!(
            (row.eta_derivatives[0] - derivative).abs() < 1e-5 * value,
            "d/deta at t={t}: {} against {derivative}",
            row.eta_derivatives[0]
        );
        if t > 4.0 {
            assert!(relative(oracle(t, &literal).0, value) > 1e-3);
            assert!(relative(oracle(t, &own_instant).0, value) > 1e-3);
        }
    }
    let plain =
        simulate_subject(&plan, &subject, &[eta], GenericOdeSolverPolicy::default()).unwrap();
    for row in plain.iter().filter(|r| r.endpoint == 0) {
        assert!(relative(row.prediction, oracle(row.time, &doses).0) < 1e-6);
    }
}

#[test]
fn an_unguarded_dose_clock_without_an_anchor_is_refused_at_that_dose() {
    let plan = compile_value(&dose_value_model(since_previous_dose())).unwrap();
    let subject = subject_of(&events(vec![
        json!({"time": 0.0, "order": 0, "kind": "dose", "administration": "iv"}),
        json!({"time": 2.0, "order": 1, "kind": "observation", "endpoint": "DV", "value": 1.0}),
    ]));
    assert_err(
        simulate_subject(&plan, &subject, &[0.0], GenericOdeSolverPolicy::default()),
        "without a value at event time 0 (in a dose value)",
    );
}

// --- 6. Two named clocks in one model: postnatal age and time after dose ----------------------

// dA/dt = -K_i (age / TREF) m A, with age = time_since(the BIRTH marker) and m = 2 from 2 h after
// each dose until the next (1 otherwise, and before the first dose, where the dose clock has no
// anchor). Born at -30 h (the state start), boluses of 10 at 0 and 12. Each clock keeps its own
// anchor: the worked example's maturation and dose clocks, side by side.
const BORN: f64 = -30.0;
const TREF: f64 = 300.0;

/// Which time the elimination's maturation term reads.
#[derive(Clone, Copy)]
enum AgeReads {
    /// The birth clock: the model as written.
    Birth,
    /// The literal event time: a clock re-origined at the first dose.
    Literal,
    /// The dose clock: one slot handed to the other clock's read.
    DoseClock,
}

/// `A(t)` in closed form: each dose decays by `exp(-int k)`, `k` piecewise linear in time.
fn two_clock_oracle(t: f64, eta: f64, age: AgeReads) -> f64 {
    let k = K_DELAYED * math::exp(eta) / TREF;
    // (start, end, m, last dose) of every interval on which the integrand is one linear piece.
    let pieces: [(f64, f64, f64, f64); 4] = [
        (0.0, 2.0, 1.0, 0.0),
        (2.0, 12.0, 2.0, 0.0),
        (12.0, 14.0, 1.0, 12.0),
        (14.0, f64::INFINITY, 2.0, 12.0),
    ];
    let exposure = |from: f64| -> f64 {
        pieces
            .iter()
            .map(|&(lo, hi, m, last)| {
                let (a, b) = (lo.max(from), hi.min(t));
                if b <= a {
                    return 0.0;
                }
                let shift = match age {
                    AgeReads::Birth => -BORN,
                    AgeReads::Literal => 0.0,
                    AgeReads::DoseClock => -last,
                };
                m * k * ((b + shift) * (b + shift) - (a + shift) * (a + shift)) / 2.0
            })
            .sum()
    };
    [0.0, 12.0]
        .into_iter()
        .filter(|&dose| dose <= t)
        .map(|dose| 10.0 * math::exp(-exposure(dose)))
        .sum()
}

fn two_clock_model() -> Value {
    let mut document: Value = serde_json::from_slice(DELAYED_MODEL).unwrap();
    let model = &mut document["scientific_model"];
    let parameters = model["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["id"] != "R" && p["id"] != "C");
    parameters.push(
        json!({"id": "TREF", "value": TREF, "unit": h(), "domain": "positive",
                           "role": "structural"}),
    );
    let age = clock(
        "time_since",
        json!({"kind": "marker", "series": "BIRTH"}),
        json!("first"),
        "after",
    );
    let one = json!({"op": "constant", "value": 1.0});
    let induced = json!({
        "op": "select", "cmp": "ge",
        "lhs": {"op": "has_time_anchor", "clock": since_last_dose()},
        "rhs": one,
        "then": {
            "op": "select", "cmp": "ge",
            "lhs": since_last_dose(),
            "rhs": {"op": "constant", "value": 2.0},
            "then": {"op": "constant", "value": 2.0},
            "otherwise": one
        },
        "otherwise": one
    });
    set_derivative(
        &mut document,
        json!({"op": "negate", "arg": {"op": "multiply", "args": [
            {"op": "individual", "id": "K_i"},
            {"op": "divide", "numerator": age, "denominator": {"op": "fixed", "id": "TREF"}},
            induced,
            {"op": "state", "id": "A"}]}}),
    );
    document
}

fn two_clock_events() -> Value {
    let mut document = events(vec![
        json!({"time": BORN, "order": -1, "kind": "state_start"}),
        json!({"time": BORN, "order": 0, "kind": "series_event", "series": "BIRTH"}),
        dose(0.0, 0, 10.0),
        observation(1.0, 1),
        observation(3.0, 1),
        observation(8.0, 1),
        dose(12.0, 0, 10.0),
        observation(12.0, 1),
        observation(13.0, 1),
        observation(15.0, 1),
        observation(24.0, 1),
    ]);
    document["timeline"] = json!({"origin": {"name": "first_dose"}});
    document["series"] = json!([{"id": "BIRTH", "value": {"type": "marker"},
                                 "missingness": {"policy": "forbidden"}}]);
    document
}

#[test]
fn a_maturation_clock_and_a_dose_clock_each_keep_their_own_anchor() {
    let plan = compile_value(&two_clock_model()).unwrap();
    let subject = subject_of(&two_clock_events());
    let eta = 0.1;
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Rodas4,
    ] {
        let rows =
            simulate_subject_with_sensitivities(&plan, &subject, &[eta], policy(method)).unwrap();
        assert_eq!(rows.len(), 7);
        for row in rows {
            let t = row.prediction.time;
            let exact = two_clock_oracle(t, eta, AgeReads::Birth);
            let step = 1e-5;
            let slope = (two_clock_oracle(t, eta + step, AgeReads::Birth)
                - two_clock_oracle(t, eta - step, AgeReads::Birth))
                / (2.0 * step);
            assert!(
                relative(row.prediction.prediction, exact) < 2e-6,
                "{method:?} t={t}: {} against {exact}",
                row.prediction.prediction
            );
            assert!(
                (row.eta_derivatives[0] - slope).abs() < 2e-5 * exact.abs(),
                "{method:?} d/deta at t={t}: {} against {slope}",
                row.eta_derivatives[0]
            );
            for wrong in [AgeReads::Literal, AgeReads::DoseClock] {
                assert!(
                    relative(two_clock_oracle(t, eta, wrong), exact) > 1e-2,
                    "t={t}: a wrong clock is not told apart"
                );
            }
        }
    }
}
