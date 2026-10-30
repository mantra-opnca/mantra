//! Issue #303, Stage 4: declared and periodic clocks. A domain origin read through a marker
//! series on a signed timeline, a dose clock filtered by a declared tag, the record's declared
//! `nominal_time`, a declared regimen's `regimen_cycle_time`, the `phase` of a clock, and the
//! starts of the model's occasions and periods.
//!
//! Expected values are closed forms derived by hand here, never through a MANTRA kernel. Each test
//! fails under a plausible wrong clock: the literal time where an age is meant, an unfiltered
//! dose clock, the actual time where the nominal one is meant, `time mod period` from the wrong
//! origin, a phase that never wraps, an occasion start where a period start is meant.

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::{
    clocks::SubjectClocks, custom_likelihood::evaluate_custom_nll, simulate_subject,
    simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    ResidualError,
};
use mantra_types::math;
use serde_json::{json, Value};

const DELAYED_MODEL: &[u8] =
    include_bytes!("../../../validation/clocks/fixtures/delayed_input.model.json");
const ONE_VALUE_MODEL: &[u8] =
    include_bytes!("../../../validation/clocks/fixtures/one_value.model.json");
const PERIOD_MODEL: &[u8] = include_bytes!(
    "../../../validation/nested_random_effects/fixtures/one_compartment_period_recovery.model.json"
);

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

fn h() -> Value {
    json!({"symbol": "h"})
}

fn time() -> Value {
    json!({"op": "time", "unit": h()})
}

fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}

fn guarded(clock: Value, otherwise: f64) -> Value {
    json!({
        "op": "select", "cmp": "ge",
        "lhs": {"op": "has_time_anchor", "clock": clock},
        "rhs": constant(1.0),
        "then": clock, "otherwise": constant(otherwise)
    })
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

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-12)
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
            (value - want).abs() < 1e-9 * want.abs().max(1.0),
            "{values:?} against {expected:?}"
        );
    }
}

#[track_caller]
fn assert_err<T>(result: mantra_types::Result<T>, needle: &str) {
    let message = match result {
        Ok(_) => panic!("expected an error containing {needle:?}"),
        Err(error) => error.to_string(),
    };
    assert!(message.contains(needle), "`{message}` lacks `{needle}`");
}

// --- 1. Clocks in the dynamics: a phase, a regimen cycle, an age ---------------------------

/// The delayed-input fixture with `dA/dt = R * exp(eta) * input`, `input` dimensionless: no
/// elimination, so `A` is the dose plus `R exp(eta)` times the input's integral.
fn input_model(input: Value) -> Value {
    let mut document: Value = serde_json::from_slice(DELAYED_MODEL).unwrap();
    document["scientific_model"]["components"][0]["derivatives"][0] = json!({
        "op": "multiply", "args": [
            {"op": "fixed", "id": "R"}, input,
            {"op": "divide", "numerator": {"op": "individual", "id": "K_i"},
             "denominator": {"op": "fixed", "id": "K"}}]});
    document
}

const R: f64 = 5.0;
const C: f64 = 0.05;

/// The amount at `t` after a dose of 10 at 0 under an input whose integral from 0 is `integral`.
fn amount(t: f64, eta: f64, integral: f64) -> f64 {
    let dose = if t >= 0.0 { 10.0 } else { 0.0 };
    dose + R * math::exp(eta) * integral
}

/// Checks a simulation with first-order sensitivities against `integral` (of the input from the
/// subject's state start) at every record, under three steppers.
#[track_caller]
fn check_input(plan: &ExecutableModelPlan, subject: &SubjectEvents, integral: impl Fn(f64) -> f64) {
    let eta = 0.1;
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Rodas4,
    ] {
        let rows =
            simulate_subject_with_sensitivities(plan, subject, &[eta], policy(method)).unwrap();
        for row in rows {
            let t = row.prediction.time;
            let exact = amount(t, eta, integral(t));
            assert!(
                relative(row.prediction.prediction, exact) < 2e-6,
                "{method:?} t={t}: {} against {exact}",
                row.prediction.prediction
            );
            let slope = R * math::exp(eta) * integral(t);
            assert!(
                (row.eta_derivatives[0] - slope).abs() < 2e-5 * exact.abs(),
                "{method:?} d/deta at t={t}: {} against {slope}",
                row.eta_derivatives[0]
            );
        }
    }
}

fn input_events(times: &[f64]) -> Value {
    let mut records = vec![json!({"time": 0.0, "order": 0, "kind": "dose",
                                  "administration": "iv", "amount": 10.0})];
    records.extend(
        times
            .iter()
            .map(|&t| json!({"time": t, "order": 1, "kind": "observation", "value": 1.0})),
    );
    events(records)
}

/// The integral of `frac((s - origin) / period)` from `origin`: `period (n + f^2) / 2` with
/// `n + f = (t - origin) / period`.
fn sawtooth_integral(t: f64, period: f64, origin: f64) -> f64 {
    let u = (t - origin) / period;
    let n = u.floor();
    let f = u - n;
    period * (n + f * f) / 2.0
}

#[test]
fn a_phase_wraps_where_its_clock_crosses_each_period() {
    const PERIOD: f64 = 6.0;
    const ORIGIN: f64 = 1.0;
    let phase = |range: &str| {
        json!({"op": "phase", "clock": time(), "period": PERIOD, "origin": ORIGIN,
               "range": range})
    };
    let subject = subject_of(&input_events(&[0.5, 3.0, 7.0, 12.5, 20.0]));
    let integral =
        |t: f64| sawtooth_integral(t, PERIOD, ORIGIN) - sawtooth_integral(0.0, PERIOD, ORIGIN);
    let plan = compile_value(&input_model(phase("unit"))).unwrap();
    check_input(&plan, &subject, integral);
    // A turn of 2 pi scales the same input.
    let radians = compile_value(&input_model(phase("radians"))).unwrap();
    check_input(&radians, &subject, |t| std::f64::consts::TAU * integral(t));
    // The solve stops at every wrap, 1, 7, 13 and 19, inside the subject's window.
    let pieces = SubjectClocks::resolve(&plan, &subject).unwrap().pieces();
    let starts: Vec<f64> = pieces.iter().map(|piece| piece.start).collect();
    assert_close(&starts, &[0.0, 1.0, 7.0, 13.0, 19.0]);
    // The wrong clock, the same ramp never wrapped, `(t - 1) / 6`, differs.
    let ramp = compile_value(&input_model(json!({"op": "subtract",
        "left": {"op": "multiply", "args": [
            {"op": "fixed", "id": "C"}, time(), constant(1.0 / (C * PERIOD))]},
        "right": constant(ORIGIN / PERIOD)})))
    .unwrap();
    let rows =
        simulate_subject(&ramp, &subject, &[0.1], GenericOdeSolverPolicy::default()).unwrap();
    let last = rows.last().unwrap();
    assert!(relative(last.prediction, amount(20.0, 0.1, integral(20.0))) > 0.5);
}

/// `dA/dt = R exp(eta) C cycle`: the input is the declared regimen's time within its cycle,
/// scaled to be dimensionless.
fn regimen_input() -> Value {
    json!({"op": "multiply", "args": [{"op": "fixed", "id": "C"},
        guarded(json!({"op": "regimen_cycle_time", "series": "MAINT", "unit": h()}), 0.0)]})
}

/// Regimen starts `(start, period)`: cycles of 6 h from 1, then of 4 h from 14.
const CYCLES: [(f64, f64); 2] = [(1.0, 6.0), (14.0, 4.0)];

/// The integral of `C * cycle_time` from 0 to `t`, cycle by cycle.
fn cycle_integral(t: f64) -> f64 {
    let mut total = 0.0;
    for (index, &(start, period)) in CYCLES.iter().enumerate() {
        let stop = CYCLES
            .get(index + 1)
            .map_or(f64::INFINITY, |next| next.0)
            .min(t);
        let mut begin = start;
        while begin < stop {
            let end = (begin + period).min(stop);
            total += (end - begin) * (end - begin) / 2.0;
            begin += period;
        }
    }
    C * total
}

fn regimen_events(observations: &[f64]) -> Value {
    let mut document = input_events(observations);
    let records = document["records"].as_array_mut().unwrap();
    for (start, period) in CYCLES {
        records.push(
            json!({"subject": "1", "time": start, "order": 0, "source_row": 100 + start as usize,
                            "kind": "series_event", "series": "MAINT", "value": period}),
        );
    }
    records.sort_by(|a, b| {
        a["time"]
            .as_f64()
            .unwrap()
            .total_cmp(&b["time"].as_f64().unwrap())
    });
    document["series"] = json!([{"id": "MAINT", "value": {"type": "numeric", "unit": "h", "lower": 0.0},
                                 "missingness": {"policy": "forbidden"}}]);
    document
}

#[test]
fn a_regimen_cycle_restarts_at_every_cycle_and_at_every_declared_start() {
    let plan = compile_value(&input_model(regimen_input())).unwrap();
    let subject = subject_of(&regimen_events(&[0.5, 5.0, 13.5, 15.0, 22.0, 27.0]));
    check_input(&plan, &subject, cycle_integral);
    // The stops: the first start, its cycles, the second start (not 1 + 3 * 6 = 19) and its
    // cycles.
    let starts: Vec<f64> = SubjectClocks::resolve(&plan, &subject)
        .unwrap()
        .pieces()
        .iter()
        .map(|piece| piece.start)
        .collect();
    assert_close(&starts, &[0.0, 1.0, 7.0, 13.0, 14.0, 18.0, 22.0, 26.0]);
    // A start without a period is refused by name.
    let mut bad = regimen_events(&[5.0]);
    for record in bad["records"].as_array_mut().unwrap() {
        if record["kind"] == "series_event" && record["time"] == 14.0 {
            record["value"] = json!(-4.0);
        }
    }
    bad["series"][0]["value"] = json!({"type": "numeric", "unit": "h"});
    assert_err(
        simulate_subject(
            &plan,
            &subject_of(&bad),
            &[0.0],
            GenericOdeSolverPolicy::default(),
        ),
        "carries no positive numeric period",
    );
}

#[test]
fn an_age_is_read_from_a_declared_birth_on_a_signed_timeline() {
    // dA/dt = R exp(eta) C age, age = time since birth; birth and the state start at -10, an
    // observation before time zero, a dose at zero.
    let age = json!({"op": "time_since", "anchor": {"kind": "marker", "series": "BIRTH"},
                     "select": "first", "side": "after", "unit": h()});
    let input = json!({"op": "multiply", "args": [{"op": "fixed", "id": "C"}, age]});
    let plan = compile_value(&input_model(input)).unwrap();
    let mut document = input_events(&[-5.0, 0.0, 5.0, 12.0]);
    let records = document["records"].as_array_mut().unwrap();
    records.insert(
        0,
        json!({"subject": "1", "time": -10.0, "order": 0, "source_row": 90,
                             "kind": "series_event", "series": "BIRTH"}),
    );
    records.insert(
        0,
        json!({"subject": "1", "time": -10.0, "order": -1, "source_row": 91,
                             "kind": "state_start"}),
    );
    records.sort_by(|a, b| {
        a["time"]
            .as_f64()
            .unwrap()
            .total_cmp(&b["time"].as_f64().unwrap())
    });
    document["series"] = json!([{"id": "BIRTH", "value": {"type": "marker"},
                                 "missingness": {"policy": "forbidden"}}]);
    document["timeline"] = json!({"origin": {"name": "first_dose"}});
    let subject = subject_of(&document);
    check_input(&plan, &subject, |t| C * (t + 10.0) * (t + 10.0) / 2.0);
    // The literal time, the wrong clock for an age, gives a different amount at zero.
    let literal = compile_value(&input_model(json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "C"}, time()]})))
    .unwrap();
    let rows = simulate_subject(
        &literal,
        &subject,
        &[0.1],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let at_zero = rows.iter().find(|row| row.time == 0.0).unwrap();
    assert!(relative(at_zero.prediction, amount(0.0, 0.1, C * 50.0)) > 0.05);
}

// --- 2. Clocks at records: nominal time, a tagged dose, a phase of a dose clock ------------

/// The one-value fixture with its `DV` likelihood's observed term replaced by `nll`, so that the
/// likelihood's value at each record is `SCALE` times the clock.
fn record_model(nll: Value) -> Value {
    let mut document: Value = serde_json::from_slice(ONE_VALUE_MODEL).unwrap();
    let endpoints = &mut document["scientific_model"]["endpoints"];
    let dv = endpoints
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|endpoint| endpoint["id"] == "DV")
        .unwrap();
    dv["likelihood"]["observed_nll"] = json!({"op": "divide",
        "numerator": {"op": "multiply", "args": [{"op": "fixed", "id": "SLOPE"}, nll]},
        "denominator": {"op": "fixed", "id": "SIG"}});
    // Doses carry their own amounts here.
    document["scientific_model"]["components"][0]["dosing"]["iv"]["dose_values"] =
        json!({"amount": {"source": "event"}});
    document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "DOSE_i");
    document
}

const SCALE: f64 = 2.0 / 1.5;

fn record_values(nll: Value, document: &Value) -> Vec<f64> {
    let plan = compile_value(&record_model(nll)).unwrap();
    let subject = subject_of(document);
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

fn dv(time: f64, nominal: Option<f64>) -> Value {
    let mut record = json!({"time": time, "order": 1, "kind": "observation", "endpoint": "DV",
                            "value": 1.0});
    if let Some(nominal) = nominal {
        record["nominal_time"] = json!(nominal);
    }
    record
}

fn tagged_dose(time: f64, formulation: &str) -> Value {
    json!({"time": time, "order": 0, "kind": "dose", "administration": "iv", "amount": 1.0,
           "tags": {"formulation": formulation}})
}

fn record_events() -> Value {
    let mut document = events(vec![
        tagged_dose(0.0, "tablet"),
        dv(1.1, Some(1.0)),
        dv(2.2, None),
        tagged_dose(4.0, "solution"),
        dv(5.9, Some(6.0)),
        tagged_dose(8.0, "tablet"),
        dv(8.0, Some(8.0)),
        dv(13.5, Some(12.0)),
    ]);
    document["dose_tags"] = json!([{"id": "formulation", "levels": ["tablet", "solution"],
                                    "missingness": {"policy": "forbidden"}}]);
    document
}

#[test]
fn a_record_reads_its_nominal_time_never_its_actual_time() {
    let nominal = json!({"op": "nominal_time", "unit": h()});
    let values = record_values(guarded(nominal.clone(), -1.0), &record_events());
    assert_close(&values, &[1.0, -1.0, 6.0, 8.0, 12.0]);
    // The actual time, the wrong clock, differs wherever the record was off schedule.
    let actual = record_values(time(), &record_events());
    assert_close(&actual, &[1.1, 2.2, 5.9, 8.0, 13.5]);
    // Unguarded at a record without one: refused by name.
    let plan = compile_value(&record_model(nominal.clone())).unwrap();
    assert_err(
        simulate_subject(
            &plan,
            &subject_of(&record_events()),
            &[0.0],
            GenericOdeSolverPolicy::default(),
        ),
        "at event time 2.2 (at an observation record); read it inside a `select` on its \
`has_time_anchor`, or declare the record's nominal_time",
    );
    // In the dynamics it has no value: refused at compilation.
    let mut document: Value = serde_json::from_slice(DELAYED_MODEL).unwrap();
    document["scientific_model"]["components"][0]["derivatives"][0] = json!({
        "op": "multiply", "args": [{"op": "fixed", "id": "R"}, {"op": "fixed", "id": "C"},
            guarded(nominal, 0.0)]});
    assert_err(
        compile_value(&document),
        "is read inside generic_ode dynamics",
    );
    // A nominal time on a record kind that has no schedule is refused by the events.
    let mut bad = record_events();
    bad["records"][0]["kind"] = json!("reset");
    bad["records"][0]["nominal_time"] = json!(0.0);
    for field in ["administration", "amount", "tags"] {
        bad["records"][0].as_object_mut().unwrap().remove(field);
    }
    assert!(serde_json::from_value::<CanonicalEventDocument>(bad).is_err());
}

#[test]
fn a_dose_clock_filtered_by_a_tag_sees_only_doses_at_that_level() {
    let since = |anchor: Value| {
        guarded(
            json!({"op": "time_since", "anchor": anchor, "select": "last", "side": "after",
                   "unit": h()}),
            -1.0,
        )
    };
    let tablet = record_values(
        since(json!({"kind": "dose", "basis": "record", "tag": "formulation", "level": "tablet"})),
        &record_events(),
    );
    assert_close(&tablet, &[1.1, 2.2, 5.9, 0.0, 5.5]);
    let solution = record_values(
        since(
            json!({"kind": "dose", "basis": "record", "tag": "formulation",
                     "level": "solution"}),
        ),
        &record_events(),
    );
    assert_close(&solution, &[-1.0, -1.0, 1.9, 4.0, 9.5]);
    // The unfiltered clock, the wrong one, restarts at the solution dose.
    let any = record_values(
        since(json!({"kind": "dose", "basis": "record"})),
        &record_events(),
    );
    assert_close(&any, &[1.1, 2.2, 1.9, 0.0, 5.5]);
    // A tag without a level is refused by name.
    assert_err(
        compile_value(&record_model(since(
            json!({"kind": "dose", "basis": "record", "tag": "formulation"}),
        ))),
        "names a dose tag without a level",
    );
}

#[test]
fn a_phase_of_a_dose_clock_wraps_from_the_selected_dose_in_either_direction() {
    let dose = json!({"kind": "dose", "basis": "record"});
    let since = json!({"op": "time_since", "anchor": dose, "select": "last", "side": "after",
                       "unit": h()});
    let until = json!({"op": "time_until", "anchor": dose, "select": "next", "side": "before",
                       "unit": h()});
    let phase = |clock: Value| {
        guarded(
            json!({"op": "phase", "clock": clock, "period": 2.0, "origin": 0.5, "range": "unit"}),
            -1.0,
        )
    };
    // A phase is dimensionless: the likelihood reads it times the record's own time, which is
    // divided out again.
    let in_hours = |nll: Value| json!({"op": "multiply", "args": [nll, time()]});
    let values = |nll: Value| -> Vec<f64> {
        record_values(in_hours(nll), &record_events())
            .iter()
            .zip([1.1, 2.2, 5.9, 8.0, 13.5])
            .map(|(value, t)| value / t)
            .collect()
    };
    // Since: 1.1, 2.2, 1.9, 0, 5.5 -> frac((x - 0.5) / 2).
    let values_since = values(phase(since));
    assert_close(&values_since, &[0.3, 0.85, 0.7, 0.75, 0.5]);
    // Until: 2.9, 1.8, 2.1, 0 (on `side: before` the dose at the record's own instant is still
    // to come), none after the last dose.
    let values_until = values(phase(until));
    assert_close(&values_until, &[0.2, 0.65, 0.8, 0.75, -1.0]);
    // `has_time_anchor` of the phase guards its clock: the guarded phase above ran, and an
    // unguarded one is refused where its clock has no value.
    let plan = compile_value(&record_model(in_hours(
        json!({"op": "phase", "clock": json!({
        "op": "time_until", "anchor": {"kind": "dose", "basis": "record"}, "select": "next",
        "side": "before", "unit": h()}), "period": 2.0, "origin": 0.5, "range": "unit"}),
    )))
    .unwrap();
    assert_err(
        simulate_subject(
            &plan,
            &subject_of(&record_events()),
            &[0.0],
            GenericOdeSolverPolicy::default(),
        ),
        "subject 1 reads `phase {",
    );
    // A phase of a phase, and a phase of anything but a clock, are refused.
    let nested = json!({"op": "phase", "clock": {"op": "phase", "clock": time(), "period": 2.0,
        "origin": 0.0, "range": "unit"}, "period": 2.0, "origin": 0.0, "range": "unit"});
    assert_err(
        compile_value(&record_model(in_hours(nested))),
        "a phase is of a clock",
    );
    let not_clock = json!({"op": "phase", "clock": constant(3.0), "period": 2.0, "origin": 0.0,
                           "range": "unit"});
    assert_err(
        compile_value(&record_model(in_hours(not_clock))),
        "`phase` takes a clock",
    );
    let bad_period =
        json!({"op": "phase", "clock": time(), "period": 0.0, "origin": 0.0, "range": "unit"});
    assert_err(
        compile_value(&record_model(in_hours(bad_period))),
        "a period that is not a positive number",
    );
}

// --- 3. Occasion and period starts ---------------------------------------------------------

#[test]
fn an_occasion_start_and_a_period_start_come_from_their_own_rules() {
    // Occasions open at every second dose (0, 20) and periods at every dose (0, 10, 20, 30).
    let mut document: Value = serde_json::from_slice(PERIOD_MODEL).unwrap();
    let since = |kind: &str| {
        guarded(
            json!({"op": "time_since", "anchor": {"kind": kind}, "select": "last",
                   "side": "after", "unit": h()}),
            -1.0,
        )
    };
    let parameters = document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap();
    for (id, kind) in [("OCC_T", "occasion_start"), ("PER_T", "period_start")] {
        parameters.push(json!({"id": id, "unit": h(), "expression": since(kind)}));
    }
    let plan = compile_value(&document).unwrap();
    let mut records = Vec::new();
    for dose in [0.0, 10.0, 20.0, 30.0] {
        records.push(json!({"time": dose, "order": 0, "kind": "dose",
                            "administration": "extravascular", "amount": 100.0}));
        records.push(
            json!({"time": dose + 5.0, "order": 1, "kind": "observation",
                            "value": 1.0}),
        );
    }
    let subject = subject_of(&events(records));
    let clocks = SubjectClocks::resolve(&plan, &subject).unwrap();
    let value_at = |kind: &str| -> Vec<f64> {
        let compiled = plan
            .clocks
            .iter()
            .find(|clock| clock.describe().contains(kind))
            .unwrap();
        let (a, b, scale) = compiled.leaf.formula();
        subject
            .events
            .iter()
            .enumerate()
            .filter(|(_, record)| record.event.is_observation())
            .map(|(index, record)| {
                let slots = clocks.at_record(&subject, index);
                scale * (a * record.time + b * slots[&compiled.offset_id])
            })
            .collect()
    };
    assert_close(&value_at("occasion_start"), &[5.0, 15.0, 5.0, 15.0]);
    assert_close(&value_at("period_start"), &[5.0, 5.0, 5.0, 5.0]);
    // A model with no occasion-level block has no occasions to start.
    let mut plain: Value = serde_json::from_slice(PERIOD_MODEL).unwrap();
    plain["scientific_model"]["random_effects"]
        .as_array_mut()
        .unwrap()
        .truncate(1);
    for parameter in plain["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
    {
        parameter["expression"] = replace_kappas(&parameter["expression"]);
    }
    plain["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "OCC_T", "unit": h(), "expression": since("occasion_start")}));
    let plan = compile_value(&plain).unwrap();
    assert_err(
        SubjectClocks::resolve(&plan, &subject),
        "declares no occasion-level random-effect block",
    );
}

/// `expression` with every occasion or period effect read as zero.
fn replace_kappas(expression: &Value) -> Value {
    match expression {
        Value::Object(map) => {
            if map.get("op") == Some(&json!("random_effect"))
                && map["id"].as_str().is_some_and(|id| id.starts_with("KAPPA"))
            {
                return constant(0.0);
            }
            Value::Object(
                map.iter()
                    .map(|(key, value)| (key.clone(), replace_kappas(value)))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.iter().map(replace_kappas).collect()),
        other => other.clone(),
    }
}

// --- 4. Calendar clocks --------------------------------------------------------------------

/// Event time 0 is 20:00 EDT on Saturday 2 November 2024 in New York, which falls back from
/// 02:00 EDT to 01:00 EST at event time 6; local midnights are at 4 and 29 (Sunday has 25 hours).
fn calendar_origin() -> Value {
    json!({"time": 0.0, "order": 0, "kind": "calendar_origin",
           "instant": "2024-11-03T00:00:00Z", "time_zone": "America/New_York"})
}

fn calendar(projection: &str) -> Value {
    json!({"op": "calendar", "projection": projection, "unit": h()})
}

#[test]
fn a_calendar_clock_reads_civil_time_in_the_declared_zone() {
    let times = [1.0, 4.5, 5.5, 6.5, 28.0, 30.0];
    let mut records = vec![
        calendar_origin(),
        json!({"time": 0.0, "order": 1, "kind": "dose", "administration": "iv", "amount": 1.0}),
    ];
    records.extend(times.iter().map(|&t| dv(t, None)));
    let document = events(records);
    let hours = |nll: Value| record_values(guarded(nll, -1.0), &document);
    // 21:00 EDT, 00:30, 01:30 EDT, 01:30 EST (the fold), 23:00 EST, 01:00 EST on Monday.
    assert_close(
        &hours(calendar("time_of_day")),
        &[21.0, 0.5, 1.5, 1.5, 23.0, 1.0],
    );
    // The wrong clock, `(20 + time) mod 24`, is an hour off from the fold on.
    let naive: Vec<f64> = times.iter().map(|t| (20.0 + t) % 24.0).collect();
    assert_close(&naive, &[21.0, 0.5, 1.5, 2.5, 0.0, 2.0]);
    // The day counts are dimensionless: read times the record's own time, divided out.
    let counted = |projection: &str| -> Vec<f64> {
        record_values(
            json!({"op": "multiply", "args": [guarded(calendar(projection), -1.0), time()]}),
            &document,
        )
        .iter()
        .zip(times)
        .map(|(value, t)| value / t)
        .collect()
    };
    assert_close(&counted("day_of_week"), &[6.0, 7.0, 7.0, 7.0, 7.0, 1.0]);
    assert_close(
        &counted("day_of_year"),
        &[307.0, 308.0, 308.0, 308.0, 308.0, 309.0],
    );
    assert_close(
        &counted("date_ordinal"),
        &[20029.0, 20030.0, 20030.0, 20030.0, 20030.0, 20031.0],
    );
    // A subject without a calendar origin has no calendar: an unguarded read is refused.
    let plan = compile_value(&record_model(calendar("time_of_day"))).unwrap();
    let mut bare = document.clone();
    bare["records"].as_array_mut().unwrap().remove(0);
    assert_err(
        simulate_subject(
            &plan,
            &subject_of(&bare),
            &[0.0],
            GenericOdeSolverPolicy::default(),
        ),
        "or declare the subject's calendar_origin",
    );
}

/// The integral from 0 of the time of day in hours: 20 + t to the first midnight at 4, t - 4 to
/// the transition at 6, t - 5 (an hour repeated) to the next midnight at 29, t - 29 after.
fn time_of_day_integral(t: f64) -> f64 {
    let pieces = [
        (0.0, 4.0, -20.0),
        (4.0, 6.0, 4.0),
        (6.0, 29.0, 5.0),
        (29.0, 48.0, 29.0),
    ];
    pieces
        .iter()
        .map(|&(from, to, offset)| {
            let end = t.min(to);
            if end <= from {
                0.0
            } else {
                let antiderivative = |x: f64| x * x / 2.0 - offset * x;
                antiderivative(end) - antiderivative(from)
            }
        })
        .sum()
}

#[test]
fn a_time_of_day_input_stops_at_every_midnight_and_transition() {
    let input = json!({"op": "multiply", "args": [{"op": "fixed", "id": "C"},
        guarded(calendar("time_of_day"), 0.0)]});
    let plan = compile_value(&input_model(input)).unwrap();
    let mut document = input_events(&[2.0, 5.0, 7.0, 20.0, 30.0, 36.0]);
    document["records"].as_array_mut().unwrap().insert(
        0,
        json!({"subject": "1", "source_row": 99, "time": 0.0, "order": -1,
                          "kind": "calendar_origin", "instant": "2024-11-03T00:00:00Z",
                          "time_zone": "America/New_York"}),
    );
    let subject = subject_of(&document);
    check_input(&plan, &subject, |t| C * time_of_day_integral(t));
    let starts: Vec<f64> = SubjectClocks::resolve(&plan, &subject)
        .unwrap()
        .pieces()
        .iter()
        .map(|piece| piece.start)
        .collect();
    assert_close(&starts, &[0.0, 4.0, 6.0, 29.0]);
}
