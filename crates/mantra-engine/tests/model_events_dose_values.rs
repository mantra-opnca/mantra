//! Issue #326: model-triggered events beside the model's own dose values, spread doses and
//! processed values.
//!
//! The model is the #194 rescue fixture, `dA/dt = -k A` with `k = K exp(ETA_K)`. Three things are
//! checked against closed forms, finite differences and the explicit table:
//!
//! - a rule triggered by the administration of a dose whose lag the model supplies,
//!   `L = LAG exp(ETA_T)`, fires at that moving instant, so its event moves with the lag;
//! - a generated dose inside a spread dose's arrival window (`lag_spread`) jumps exactly;
//! - a processed value whose maximum, crossings and stretch sit on a generated dose's moving jump
//!   carries the jump's motion. A value read at the jump's instant as data has the wrong
//!   derivative: the maximum `10 exp(-k tau) + 5` would move as `5 k tau` instead of
//!   `-10 k tau exp(-k tau)`.

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_second_order_sensitivities,
    simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GenericOdeTolerances,
};
use mantra_types::math;
use serde_json::{json, Value};

const MODEL: &[u8] = include_bytes!("../../../validation/model_events/fixtures/rescue.model.json");
const EVENTS: &[u8] =
    include_bytes!("../../../validation/model_events/fixtures/rescue.events.json");
const ETA: [f64; 2] = [0.1, 0.1];

fn document() -> Value {
    serde_json::from_slice(MODEL).unwrap()
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subject_of(records: Vec<Value>) -> SubjectEvents {
    let records: Vec<Value> = records
        .into_iter()
        .enumerate()
        .map(|(row, mut r)| {
            r["subject"] = json!("1");
            r["source_row"] = json!(row);
            r
        })
        .collect();
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records
    }))
    .unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

/// The rescue fixture's records with `extra` added.
fn rescue_subject(extra: Vec<Value>) -> SubjectEvents {
    let document: Value = serde_json::from_slice(EVENTS).unwrap();
    let mut records: Vec<Value> = document["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let mut r = r.clone();
            r.as_object_mut().unwrap().remove("source_row");
            r.as_object_mut().unwrap().remove("subject");
            r
        })
        .collect();
    records.extend(extra);
    subject_of(records)
}

fn policy() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        tolerances: GenericOdeTolerances {
            rtol: 1e-12,
            atol: 1e-14,
            ..GenericOdeTolerances::default()
        },
        ..GenericOdeSolverPolicy::default()
    }
}

fn literal_dose(delay: f64, amount: f64) -> Value {
    json!({"delay": {"source": "literal", "value": delay}, "unit": {"symbol": "h"},
           "action": {"kind": "dose", "administration": "iv",
                      "amount": {"source": "literal", "value": amount}}})
}

fn moving_dose(amount: f64) -> Value {
    json!({"delay": {"source": "individual", "id": "TRES_i"}, "unit": {"symbol": "h"},
           "action": {"kind": "dose", "administration": "iv",
                      "amount": {"source": "literal", "value": amount}}})
}

fn rule(id: &str, trigger: Value, events: Value) -> Value {
    json!({"id": id, "trigger": trigger, "events": events})
}

fn shifted(eta: [f64; 2], index: usize, h: f64) -> [f64; 2] {
    let mut out = eta;
    out[index] += h;
    out
}

fn k_of(eta: [f64; 2]) -> f64 {
    0.3 * math::exp(eta[0])
}

/// Every value of `rows` (per record) against `exact`, and its first derivatives in both effects
/// against central differences of `exact`.
fn check_first_order(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    exact: &dyn Fn(usize, f64, [f64; 2]) -> f64,
    value_tolerance: f64,
    derivative_tolerance: f64,
) {
    let rows = simulate_subject_with_sensitivities(plan, subject, &ETA, policy()).unwrap();
    assert!(!rows.is_empty());
    for (index, row) in rows.iter().enumerate() {
        let t = row.prediction.time;
        let value = exact(index, t, ETA);
        assert!(
            (row.prediction.prediction - value).abs() <= value_tolerance * (1.0 + value.abs()),
            "row {index} at {t}: {} against {value}",
            row.prediction.prediction
        );
        let h = 1e-5;
        for effect in 0..2 {
            let fd = (exact(index, t, shifted(ETA, effect, h))
                - exact(index, t, shifted(ETA, effect, -h)))
                / (2.0 * h);
            let got = row.eta_derivatives[effect];
            assert!(
                (got - fd).abs() <= derivative_tolerance * (1.0 + fd.abs()),
                "row {index} at {t}: d/dETA[{effect}] {got} against {fd}"
            );
        }
    }
}

/// The diagonal second derivatives against second differences of `exact`.
fn check_second_order(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    exact: &dyn Fn(usize, f64, [f64; 2]) -> f64,
    tolerance: f64,
) {
    let rows =
        simulate_subject_with_second_order_sensitivities(plan, subject, &ETA, policy()).unwrap();
    for (index, row) in rows.iter().enumerate() {
        let t = row.prediction.time;
        let h = 1e-3;
        for effect in 0..2 {
            let fd = (exact(index, t, shifted(ETA, effect, h)) - 2.0 * exact(index, t, ETA)
                + exact(index, t, shifted(ETA, effect, -h)))
                / (h * h);
            let got = row.eta_hessian[effect][effect];
            assert!(
                (got - fd).abs() <= tolerance * (1.0 + fd.abs()),
                "row {index} at {t}: d2/dETA[{effect}]2 {got} against {fd}"
            );
        }
    }
}

// ---- A rule triggered by a dose whose lag the model supplies ----

/// The fixture with model-level `dose_values` giving every dose the lag `lag`.
fn lagged(lag: Value, rules: Value) -> Value {
    let mut document = document();
    let model = &mut document["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "LAG", "value": 0.5, "unit": {"symbol": "h"},
                     "domain": "positive", "role": "structural"}));
    model["individual_parameters"].as_array_mut().unwrap().push(
        json!({"id": "LAG_i", "unit": {"symbol": "h"},
               "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "LAG"},
                   {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_T"}}]}}),
    );
    model["dose_values"] = json!({"lag": lag});
    model["model_events"] = rules;
    document
}

/// `A` for the dose of 10 administered at `L = 0.5 exp(ETA_T)` and the rescue of 5 two hours
/// after it.
fn lagged_amount(t: f64, eta: [f64; 2]) -> f64 {
    let k = k_of(eta);
    let lag = 0.5 * math::exp(eta[1]);
    let mut a = 0.0;
    if t >= lag {
        a += 10.0 * math::exp(-k * (t - lag));
    }
    if t >= lag + 2.0 {
        a += 5.0 * math::exp(-k * (t - lag - 2.0));
    }
    a
}

fn after_administration() -> Value {
    json!([rule(
        "after_administration",
        json!({"kind": "record", "anchor": {"kind": "dose", "basis": "administration"},
               "select": "each"}),
        json!([literal_dose(2.0, 5.0)])
    )])
}

#[test]
fn a_rule_triggered_by_a_model_lagged_dose_moves_with_the_lag() {
    let plan = compile(&lagged(
        json!({"source": "individual", "id": "LAG_i"}),
        after_administration(),
    ));
    let subject = rescue_subject(vec![]);
    let exact = |_: usize, t: f64, eta: [f64; 2]| lagged_amount(t, eta);
    check_first_order(&plan, &subject, &exact, 1e-9, 1e-6);
    check_second_order(&plan, &subject, &exact, 1e-4);

    // The explicit twin: the same rescue as a supplied dose at 2 h, which the model lags too, so
    // it is administered at `2 + L`, the generated rescue's `L + 2`. The supplied dose adds a
    // solver stop at its record, so the two agree to the integrator's rounding, not bitwise.
    let twin = compile(&lagged(
        json!({"source": "individual", "id": "LAG_i"}),
        json!([]),
    ));
    let table = rescue_subject(vec![
        json!({"time": 2.0, "order": 0, "kind": "dose", "administration": "iv", "amount": 5.0}),
    ]);
    let generated = simulate_subject_with_sensitivities(&plan, &subject, &ETA, policy()).unwrap();
    let explicit = simulate_subject_with_sensitivities(&twin, &table, &ETA, policy()).unwrap();
    assert_eq!(generated.len(), explicit.len());
    for (g, e) in generated.iter().zip(&explicit) {
        assert_eq!(g.prediction.time, e.prediction.time);
        assert!(
            (g.prediction.prediction - e.prediction.prediction).abs()
                <= 1e-11 * e.prediction.prediction.abs(),
            "A({}) generated {} explicit {}",
            g.prediction.time,
            g.prediction.prediction,
            e.prediction.prediction
        );
        for (a, b) in g.eta_derivatives.iter().zip(&e.eta_derivatives) {
            assert!((a - b).abs() <= 1e-10 * (1.0 + b.abs()), "{a} against {b}");
        }
    }
}

#[test]
fn a_generated_event_at_a_model_lagged_doses_instant_is_refused_by_name() {
    // The model lags every dose by 0.5 h; the rule doses 0.5 h after the state start, at the
    // first dose's administration. The tie is found when the solve resolves the dose.
    let plan = compile(&lagged(
        json!({"source": "literal", "value": 0.5}),
        json!([rule(
            "at_the_administration",
            json!({"kind": "state_start"}),
            json!([literal_dose(0.5, 5.0)])
        )]),
    ));
    let message = simulate_subject(&plan, &rescue_subject(vec![]), &ETA, policy())
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("a dose at its shifted time") && message.contains("a generated event"),
        "{message}"
    );
}

#[test]
fn a_trigger_on_a_lag_that_reads_the_state_is_refused_by_name() {
    let mut document = lagged(
        json!({"source": "individual", "id": "LAG_S"}),
        after_administration(),
    );
    document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "LAG_S", "unit": {"symbol": "h"},
                     "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "LAG"},
                         {"op": "exp", "arg": {"op": "multiply", "args": [
                             {"op": "constant", "value": 0.0},
                             {"op": "divide", "numerator": {"op": "state", "id": "A"},
                              "denominator": {"op": "state", "id": "A"}}]}}]}}));
    let plan = compile(&document);
    let message = simulate_subject(&plan, &rescue_subject(vec![]), &ETA, policy())
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("reads the state or the event time"),
        "{message}"
    );
}

// ---- A generated dose inside a spread dose's arrival window ----

const W: f64 = 1.0;

/// The fixture with every dose lagged by 1 h and spread over `W`, and a rescue dose `TRES_i` after
/// the state start, `TRES = 1.2`, inside the first dose's arrival window `[0.5, 1.5]`.
fn spread_plan(rules: Value) -> ExecutableModelPlan {
    let mut document = document();
    let model = &mut document["scientific_model"];
    model["parameters"][1]["value"] = json!(1.2);
    model["dose_values"] = json!({"lag": {"source": "literal", "value": 1.0},
                                  "lag_spread": {"width": W, "unit": {"symbol": "h"}}});
    model["model_events"] = rules;
    compile(&document)
}

/// The dose of 10 arriving as a triangle on `[0.5, 1.5]` (`clocks_switch_jumps.rs` derives it)
/// plus the instantaneous rescue of 5 at `tau = 1.2 exp(ETA_T)`.
fn spread_amount(t: f64, eta: [f64; 2]) -> f64 {
    let k = k_of(eta);
    let tau = 1.2 * math::exp(eta[1]);
    let (a, c, b) = (1.0 - W / 2.0, 1.0, 1.0 + W / 2.0);
    let height = 4.0 * 10.0 / (W * W);
    let p = |s: f64| math::exp(k * s) * ((s - a) / k - 1.0 / (k * k));
    let q = |s: f64| math::exp(k * s) * ((b - s) / k + 1.0 / (k * k));
    let mut amount = 0.0;
    if t > a {
        let rise = p(t.min(c)) - p(a);
        let fall = if t > c { q(t.min(b)) - q(c) } else { 0.0 };
        amount += height * math::exp(-k * t) * (rise + fall);
    }
    if t >= tau {
        amount += 5.0 * math::exp(-k * (t - tau));
    }
    amount
}

#[test]
fn a_generated_dose_inside_a_spread_window_jumps_exactly() {
    let plan = spread_plan(json!([rule(
        "rescue",
        json!({"kind": "state_start"}),
        json!([moving_dose(5.0)])
    )]));
    let subject = rescue_subject(vec![]);
    let exact = |_: usize, t: f64, eta: [f64; 2]| spread_amount(t, eta);
    check_first_order(&plan, &subject, &exact, 1e-9, 1e-6);
    check_second_order(&plan, &subject, &exact, 1e-4);
}

#[test]
fn a_generated_event_at_a_spread_corner_is_refused_by_name() {
    // The last corner of the first dose's triangle is at 1.5 h.
    let plan = spread_plan(json!([rule(
        "at_the_corner",
        json!({"kind": "state_start"}),
        json!([literal_dose(1.5, 5.0)])
    )]));
    let message = simulate_subject(&plan, &rescue_subject(vec![]), &ETA, policy())
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("a corner of a spread dose") && message.contains("a generated event"),
        "{message}"
    );
}

// ---- Processed values whose reads sit on a generated dose's moving jump ----

const THRESHOLD: f64 = 5.5;
const START: f64 = 3.0;

const METRICS: &[(&str, &str, &str)] = &[
    ("CMAX", r#"{"kind": "maximum"}"#, "mg"),
    (
        "TMAX",
        r#"{"kind": "time_of_maximum", "tie": "first"}"#,
        "h",
    ),
    (
        "TRISE",
        r#"{"kind": "first_crossing", "threshold": 5.5, "direction": "rising"}"#,
        "h",
    ),
    (
        "TFALL",
        r#"{"kind": "last_crossing", "threshold": 5.5, "direction": "falling"}"#,
        "h",
    ),
    (
        "TABOVE",
        r#"{"kind": "duration_above", "threshold": 5.5, "boundary": "strict"}"#,
        "h",
    ),
    ("AUC", r#"{"kind": "integral"}"#, "mg.h"),
];

/// The rescue fixture with each metric of `A` over `[3, 24]` read by its own endpoint at 30 h.
fn processed_plan() -> ExecutableModelPlan {
    let mut document = processed_document();
    document["scientific_model"]["model_events"] = json!([rule(
        "rescue",
        json!({"kind": "state_start"}),
        json!([moving_dose(5.0)])
    )]);
    compile(&document)
}

fn processed_document() -> Value {
    let mut document = document();
    let model = &mut document["scientific_model"];
    let mut outputs = Vec::new();
    let mut endpoints = Vec::new();
    let mut processed = Vec::new();
    for (id, metric, unit) in METRICS {
        model["parameters"].as_array_mut().unwrap().push(
            json!({"id": format!("SIGMA_{id}"), "value": 0.1, "unit": {"symbol": unit},
                   "domain": "positive", "role": "residual"}),
        );
        outputs.push(json!({"id": format!("OUT_{id}"), "unit": {"symbol": unit},
                            "expression": {"op": "processed", "id": id}}));
        endpoints.push(json!({"id": id, "component": "PK",
                              "prediction": {"output": {"id": format!("OUT_{id}")}},
                              "likelihood": {"kind": "additive_normal",
                                             "sigma_add": format!("SIGMA_{id}")}}));
        processed.push(json!({
            "id": id,
            "source": {"expression": {"op": "state", "id": "A"}, "unit": {"symbol": "mg"},
                       "estimand": "continuous_prediction"},
            "metric": serde_json::from_str::<Value>(metric).unwrap(),
            "window": {"kind": "literal", "start": START, "end": 24.0,
                       "start_side": "after", "end_side": "before"},
            "availability": {"kind": "after_window", "before": {"kind": "refused"}},
            "unit": {"symbol": unit}
        }));
    }
    model["endpoints"] = Value::Array(endpoints);
    model["interface"] = json!({"outputs": outputs});
    model["processed_values"] = Value::Array(processed);
    document
}

fn processed_subject() -> SubjectEvents {
    processed_subject_with(vec![])
}

fn processed_subject_with(doses: Vec<Value>) -> SubjectEvents {
    let mut records =
        vec![json!({"time": 0.0, "kind": "dose", "administration": "iv", "amount": 10.0})];
    records.extend(doses);
    for (id, _, _) in METRICS {
        records.push(json!({"time": 30.0, "kind": "observation", "value": 1.0, "endpoint": id}));
    }
    subject_of(records)
}

/// Metric `index` of `METRICS` in closed form: the rescue at `tau = 6 exp(ETA_T)` jumps `A` from
/// `10 exp(-k tau)` (below the threshold) to `A+ = 10 exp(-k tau) + 5` (above it), the window's
/// maximum, which then decays below the threshold at `tau + ln(A+ / 5.5) / k`.
fn processed_exact(index: usize, eta: [f64; 2]) -> f64 {
    let k = k_of(eta);
    let tau = 6.0 * math::exp(eta[1]);
    let before = 10.0 * math::exp(-k * tau);
    let after = before + 5.0;
    let above = math::ln(after / THRESHOLD) / k;
    match METRICS[index].0 {
        "CMAX" => after,
        "TMAX" | "TRISE" => tau - START,
        "TFALL" => tau + above - START,
        "TABOVE" => above,
        "AUC" => {
            let end = 24.0;
            10.0 * (math::exp(-k * START) - math::exp(-k * end)) / k
                + 5.0 * (1.0 - math::exp(-k * (end - tau))) / k
        }
        _ => unreachable!(),
    }
}

#[test]
fn a_processed_value_on_a_generated_jump_moves_with_it() {
    let plan = processed_plan();
    let subject = processed_subject();
    // The jump is inside the window and below-to-above the threshold at the declared point.
    let tau = 6.0 * math::exp(ETA[1]);
    assert!(10.0 * math::exp(-k_of(ETA) * tau) < THRESHOLD);
    assert!(10.0 * math::exp(-k_of(ETA) * START) < 10.0 * math::exp(-k_of(ETA) * tau) + 5.0);
    let exact = |index: usize, _: f64, eta: [f64; 2]| processed_exact(index, eta);
    check_first_order(&plan, &subject, &exact, 1e-7, 1e-5);
    check_second_order(&plan, &subject, &exact, 1e-3);
}

/// The same reads on a supplied dose's jump that moves because the model supplies its lag (issue
/// #317's path, found under #326): the second dose of 5 at 6 h, every dose lagged by
/// `L = 0.5 exp(ETA_T)`. The jump is at `tau = 6 + L` and the state just after it is
/// `10 exp(-6 k) + 5` whatever the lag, so the maximum does not move with `ETA_T` while its time
/// moves by `L`; a jump read as data gives the maximum the derivative `10 k L exp(-6 k) + 5 k L`.
#[test]
fn a_processed_value_on_a_model_lagged_doses_jump_moves_with_it() {
    let mut document = processed_document();
    let model = &mut document["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "LAG", "value": 0.5, "unit": {"symbol": "h"},
                     "domain": "positive", "role": "structural"}));
    model["individual_parameters"].as_array_mut().unwrap().push(
        json!({"id": "LAG_i", "unit": {"symbol": "h"},
               "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "LAG"},
                   {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_T"}}]}}),
    );
    model["dose_values"] = json!({"lag": {"source": "individual", "id": "LAG_i"}});
    model.as_object_mut().unwrap().remove("model_events");
    let plan = compile(&document);
    let subject = processed_subject_with(vec![
        json!({"time": 6.0, "kind": "dose", "administration": "iv", "amount": 5.0}),
    ]);
    let exact = |index: usize, _: f64, eta: [f64; 2]| {
        let k = k_of(eta);
        let lag = 0.5 * math::exp(eta[1]);
        let tau = 6.0 + lag;
        let after = 10.0 * math::exp(-6.0 * k) + 5.0;
        let above = math::ln(after / THRESHOLD) / k;
        match METRICS[index].0 {
            "CMAX" => after,
            "TMAX" | "TRISE" => tau - START,
            "TFALL" => tau + above - START,
            "TABOVE" => above,
            "AUC" => {
                let end = 24.0;
                10.0 * (math::exp(-k * (START - lag)) - math::exp(-k * (end - lag))) / k
                    + 5.0 * (1.0 - math::exp(-k * (end - tau))) / k
            }
            _ => unreachable!(),
        }
    };
    check_first_order(&plan, &subject, &exact, 1e-7, 1e-5);
    check_second_order(&plan, &subject, &exact, 1e-3);
}

/// What reads a processed value before the solve has made it available is refused by name: a
/// threshold's expression (directly or through an individual parameter) and an event's delay.
#[test]
fn a_threshold_or_a_delay_reading_a_processed_value_is_refused_by_name() {
    let refusal = |rules: Value, individual: Option<Value>| -> String {
        let mut document = processed_document();
        if let Some(individual) = individual {
            document["scientific_model"]["individual_parameters"]
                .as_array_mut()
                .unwrap()
                .push(individual);
        }
        document["scientific_model"]["model_events"] = rules;
        match load_model_package(&serde_json::to_vec(&document).unwrap()) {
            Ok(loaded) => loaded.package.compile().unwrap_err().to_string(),
            Err(error) => error.to_string(),
        }
    };
    let threshold = |expression: Value| {
        json!([{"id": "watch",
                "trigger": {"kind": "threshold", "expression": expression,
                            "threshold": {"source": "literal", "value": 2.0},
                            "direction": "falling"},
                "events": [literal_dose(1.0, 5.0)]}])
    };
    let direct = refusal(
        threshold(json!({"op": "add", "args": [{"op": "state", "id": "A"},
                                                {"op": "processed", "id": "CMAX"}]})),
        None,
    );
    assert!(direct.contains("reads processed value CMAX"), "{direct}");
    let through = refusal(
        threshold(json!({"op": "add", "args": [{"op": "state", "id": "A"},
                                                {"op": "individual", "id": "SHIFT"}]})),
        Some(json!({"id": "SHIFT", "unit": {"symbol": "mg"},
                    "expression": {"op": "processed", "id": "CMAX"}})),
    );
    assert!(through.contains("reads processed value CMAX"), "{through}");
    let delay = refusal(
        json!([rule(
            "late",
            json!({"kind": "state_start"}),
            json!([{"delay": {"source": "individual", "id": "WAIT"}, "unit": {"symbol": "h"},
                    "action": {"kind": "dose", "administration": "iv",
                               "amount": {"source": "literal", "value": 5.0}}}])
        )]),
        Some(json!({"id": "WAIT", "unit": {"symbol": "h"},
                    "expression": {"op": "processed", "id": "TMAX"}})),
    );
    assert!(delay.contains("reads processed value TMAX"), "{delay}");
}

// ---- An infusion whose duration the model supplies (issue #326) ----

/// The fixture with every dose an infusion of duration `D = 8 exp(ETA_K)` the model supplies, after
/// a lag of `lag` hours, and a rescue of 5 at `TRES_i` inside it.
fn infused_plan(lag: f64) -> ExecutableModelPlan {
    let mut document = document();
    let model = &mut document["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "DUR", "value": 8.0, "unit": {"symbol": "h"},
                     "domain": "positive", "role": "structural"}));
    model["individual_parameters"].as_array_mut().unwrap().push(
        json!({"id": "DUR_i", "unit": {"symbol": "h"},
               "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "DUR"},
                   {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}}),
    );
    let mut values = json!({"duration": {"source": "individual", "id": "DUR_i"}});
    if lag > 0.0 {
        values["lag"] = json!({"source": "literal", "value": lag});
    }
    model["dose_values"] = values;
    model["model_events"] = json!([rule(
        "rescue",
        json!({"kind": "state_start"}),
        json!([moving_dose(5.0)])
    )]);
    compile(&document)
}

/// The infusion of 10 over `[lag, lag + D]` into `dA/dt = -k A`, and the rescue at `tau`.
fn infused_amount(t: f64, eta: [f64; 2], lag: f64) -> f64 {
    let k = k_of(eta);
    let duration = 8.0 * math::exp(eta[0]);
    let tau = 6.0 * math::exp(eta[1]);
    let rate = 10.0 / duration;
    let mut a = 0.0;
    if t > lag {
        let within = (t - lag).min(duration);
        a += rate / k * (1.0 - math::exp(-k * within)) * math::exp(-k * (t - lag - within));
    }
    if t >= tau {
        a += 5.0 * math::exp(-k * (t - tau));
    }
    a
}

#[test]
fn an_infusion_whose_duration_the_model_supplies_ends_at_its_moving_instant() {
    for lag in [0.0, 0.5] {
        let plan = infused_plan(lag);
        let subject = rescue_subject(vec![]);
        let tau = 6.0 * math::exp(ETA[1]);
        let end = lag + 8.0 * math::exp(ETA[0]);
        assert!(tau < end, "the rescue lands inside the infusion");
        let exact = move |_: usize, t: f64, eta: [f64; 2]| infused_amount(t, eta, lag);
        check_first_order(&plan, &subject, &exact, 1e-9, 1e-6);
        check_second_order(&plan, &subject, &exact, 1e-4);
    }
}
