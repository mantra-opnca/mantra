//! Issue #326: rule memory (registers and `set`), guards that read what an endpoint assesses, and
//! generated values that read the state.
//!
//! The model is the #194 rescue fixture, `dA/dt = -k A` with `k = K exp(ETA_K)`, observed as `A`.
//!
//! - A monitored regimen: doses every 12 h of `10 (1 - 0.25 count)` given with bioavailability
//!   `1 - hold` (model dose values reading two registers; a dose amount is positive, so a held
//!   dose is one given with bioavailability 0), and a visit every 24 h, before the dose at its
//!   time, where a hold from the previous visit is lifted with the dose stepped down, and then, if
//!   the amount is above a limit, the next doses are held. Checked against
//!   `mantra_reference::model_events::held_decay`, an independent visit loop over the closed
//!   form, in value, first and second derivative, and in the decisions and register values the
//!   trace records.
//! - A guard decided within rounding of its limit is refused by name.
//! - A generated dose whose amount reads the state, `before_application` (at its own moving
//!   instant) and `at_trigger` (a marker, a dose record and a generated parent), against closed
//!   forms and finite differences.
//! - What a register or an assessment may not be read by is refused when the model compiles.

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::{
    model_events::trace_population, simulate_subject,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GenericOdeTolerances,
};
use mantra_reference::model_events::held_decay;
use mantra_types::math;
use serde_json::{json, Value};

const MODEL: &[u8] = include_bytes!("../../../validation/model_events/fixtures/rescue.model.json");
const ETA: [f64; 2] = [0.1, 0.1];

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

fn load(document: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    load_model_package(&serde_json::to_vec(document).unwrap())?
        .package
        .compile()
}

fn document_of(document: &CanonicalEventDocument) -> SubjectEvents {
    compile_event_document(document).unwrap().subjects.remove(0)
}

fn events(records: Vec<Value>) -> CanonicalEventDocument {
    let records: Vec<Value> = records
        .into_iter()
        .enumerate()
        .map(|(row, mut r)| {
            r["subject"] = json!("1");
            r["source_row"] = json!(row);
            r
        })
        .collect();
    serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "VISIT", "value": {"type": "marker"},
                    "missingness": {"policy": "forbidden"}}],
        "records": records
    }))
    .unwrap()
}

fn set(register: &str, value: Value) -> Value {
    json!({"delay": {"source": "literal", "value": 0.0}, "unit": {"symbol": "h"},
           "action": {"kind": "set", "register": register, "value": value}})
}

fn register(id: &str) -> Value {
    json!({"op": "register", "id": id})
}

fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}

fn at_visit() -> Value {
    json!({"kind": "record", "anchor": {"kind": "marker", "series": "VISIT"}, "select": "each"})
}

// ---- The monitored regimen ----

const K0: f64 = 0.05;
const DOSE: f64 = 10.0;
const STEP: f64 = 0.25;
const LIMIT: f64 = 10.0;

fn doses() -> Vec<f64> {
    (0..12).map(|i| 12.0 * f64::from(i)).collect()
}

fn visits() -> Vec<f64> {
    (1..6).map(|i| 24.0 * f64::from(i)).collect()
}

fn observations() -> Vec<f64> {
    vec![6.0, 30.0, 66.0, 78.0, 90.0, 102.0, 114.0, 126.0, 140.0]
}

fn held_model(limit: f64) -> Value {
    let mut document: Value = serde_json::from_slice(MODEL).unwrap();
    let model = &mut document["scientific_model"];
    model["parameters"][0]["value"] = json!(K0);
    model["model_event_registers"] = json!([{"id": "hold", "initial": 0.0},
                                            {"id": "count", "initial": 0.0}]);
    // A dose amount is positive (issue #99): a held dose is one whose bioavailability is 0.
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
        "id": "DOSE_i", "unit": {"symbol": "mg"},
        "expression": {"op": "multiply", "args": [
            constant(DOSE),
            {"op": "subtract", "left": constant(1.0),
             "right": {"op": "multiply", "args": [constant(STEP), register("count")]}}]}}));
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
        "id": "GIVEN_i", "unit": {"symbol": "1"},
        "expression": {"op": "subtract", "left": constant(1.0), "right": register("hold")}}));
    model["dose_values"] = json!({"amount": {"source": "individual", "id": "DOSE_i"},
                                  "bioavailability": {"source": "individual", "id": "GIVEN_i"}});
    model["model_events"] = json!([
        {"id": "resume", "priority": 0, "trigger": at_visit(),
         "guard": {"any": [{"all": [{"cmp": "eq", "lhs": register("hold"), "rhs": constant(1.0)}]}]},
         "events": [set("hold", constant(0.0)),
                    set("count", json!({"op": "add", "args": [register("count"), constant(1.0)]}))]},
        {"id": "hold", "priority": 1, "trigger": at_visit(),
         "guard": {"any": [{"all": [
             {"cmp": "gt", "lhs": {"op": "assessed", "endpoint": "DV"}, "rhs": constant(limit)},
             {"cmp": "eq", "lhs": register("hold"), "rhs": constant(0.0)}]}]},
         "events": [set("hold", constant(1.0))]}
    ]);
    document
}

fn held_events() -> CanonicalEventDocument {
    let mut records = Vec::new();
    for t in visits() {
        records.push(json!({"time": t, "order": 0, "kind": "series_event", "series": "VISIT"}));
    }
    for t in doses() {
        records.push(json!({"time": t, "order": 1, "kind": "dose", "administration": "iv"}));
    }
    for t in observations() {
        records.push(json!({"time": t, "order": 2, "kind": "observation", "value": 1.0}));
    }
    events(records)
}

#[test]
fn a_monitored_regimen_holds_and_resumes_as_the_oracle_does() {
    let plan = load(&held_model(LIMIT)).unwrap();
    let document = held_events();
    let subject = document_of(&document);
    let (expected, timeline) = held_decay(
        K0,
        ETA[0],
        DOSE,
        STEP,
        LIMIT,
        &doses(),
        &visits(),
        &observations(),
    );
    // The scenario holds once and resumes at a lower dose.
    assert!(timeline.iter().any(|visit| visit.hold == 1.0));
    assert_eq!(timeline.last().unwrap().count, 1.0);

    let first = simulate_subject_with_sensitivities(&plan, &subject, &ETA, policy()).unwrap();
    let second =
        simulate_subject_with_second_order_sensitivities(&plan, &subject, &ETA, policy()).unwrap();
    assert_eq!(first.len(), expected.len());
    for ((row, hessian), want) in first.iter().zip(&second).zip(&expected) {
        let t = row.prediction.time;
        let tolerance = |x: f64| 1e-8 * (1.0 + x.abs());
        assert!(
            (row.prediction.prediction - want.value).abs() <= tolerance(want.value),
            "A({t}) = {} against {}",
            row.prediction.prediction,
            want.value
        );
        assert!(
            (row.eta_derivatives[0] - want.d1).abs() <= tolerance(want.d1),
            "dA/dETA_K({t}) = {} against {}",
            row.eta_derivatives[0],
            want.d1
        );
        assert!(
            (hessian.eta_hessian[0][0] - want.d2).abs() <= 1e-6 * (1.0 + want.d2.abs()),
            "d2A/dETA_K2({t}) = {} against {}",
            hessian.eta_hessian[0][0],
            want.d2
        );
        assert_eq!(row.eta_derivatives[1], 0.0, "nothing reads ETA_T");
    }

    // The trace: every guard's decision and every register value, against the oracle's visits.
    let population = compile_event_document(&document).unwrap();
    let trace = trace_population(
        &plan,
        &population,
        &[("1".to_string(), ETA.to_vec())].into_iter().collect(),
    )
    .unwrap();
    let traced = &trace.subjects[0];
    assert_eq!(traced.status, "resolved", "{:?}", traced.refusal);
    let mut hold = 0.0;
    for visit in &timeline {
        let resumed = traced
            .guards
            .iter()
            .find(|guard| guard.rule == "resume" && guard.time == visit.time)
            .unwrap();
        let held = traced
            .guards
            .iter()
            .find(|guard| guard.rule == "hold" && guard.time == visit.time)
            .unwrap();
        assert_eq!(resumed.outcome, hold == 1.0, "resume at {}", visit.time);
        assert_eq!(held.outcome, visit.hold == 1.0, "hold at {}", visit.time);
        // Only the hold's comparison with the assessment moves with the parameters.
        let margin = held.margin.expect("the assessment moves");
        let exact = (visit.amount - LIMIT).abs() / visit.amount.abs().max(LIMIT).max(1.0);
        assert!((margin - exact).abs() <= 1e-8, "{margin} against {exact}");
        hold = visit.hold;
    }
    let sets: Vec<(f64, String, f64)> = traced
        .events
        .iter()
        .filter(|event| event.kind == "set")
        .map(|event| {
            (
                event.time,
                event.register.clone().unwrap(),
                event.value.unwrap(),
            )
        })
        .collect();
    let held_at: Vec<f64> = timeline
        .iter()
        .filter(|visit| visit.hold == 1.0)
        .map(|visit| visit.time)
        .collect();
    assert!(held_at
        .iter()
        .all(|t| sets.contains(&(*t, "hold".into(), 1.0))));
    assert!(sets.contains(&(96.0, "count".into(), 1.0)), "{sets:?}");
}

#[test]
fn a_guard_decided_within_rounding_of_its_limit_is_refused_by_name() {
    let (_, timeline) = held_decay(
        K0,
        ETA[0],
        DOSE,
        STEP,
        LIMIT,
        &doses(),
        &visits(),
        &observations(),
    );
    let at_72 = timeline.iter().find(|visit| visit.time == 72.0).unwrap();
    let plan = load(&held_model(at_72.amount * (1.0 + 1e-9))).unwrap();
    let message = simulate_subject(&plan, &document_of(&held_events()), &ETA, policy())
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("within rounding of zero") && message.contains("rule hold"),
        "{message}"
    );
}

// ---- Generated values that read the state ----

/// The rescue fixture with a marker at 2 h and `rules`.
fn state_model(rules: Value) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(MODEL).unwrap();
    document["scientific_model"]["model_events"] = rules;
    load(&document).unwrap()
}

fn state_events() -> SubjectEvents {
    let mut records = vec![
        json!({"time": 0.0, "order": 0, "kind": "dose", "administration": "iv", "amount": 10.0}),
        json!({"time": 2.0, "order": 0, "kind": "series_event", "series": "VISIT"}),
    ];
    for t in [1.0, 3.0, 5.0, 9.5, 12.0, 15.0, 20.0] {
        records.push(json!({"time": t, "order": 1, "kind": "observation", "value": 1.0}));
    }
    document_of(&events(records))
}

fn state_dose(read: &str, delay: Value, amount: Value) -> Value {
    json!({"delay": delay, "unit": {"symbol": "h"}, "state_read": read,
           "action": {"kind": "dose", "administration": "iv",
                      "amount": {"source": "expression", "expression": amount}}})
}

fn half_of_a_plus(offset: f64) -> Value {
    json!({"op": "add", "args": [constant(offset),
        {"op": "multiply", "args": [constant(0.5), {"op": "state", "id": "A"}]}]})
}

fn rates(eta: [f64; 2]) -> (f64, f64) {
    (0.3 * math::exp(eta[0]), 6.0 * math::exp(eta[1]))
}

/// Values and first derivatives of every row against `exact` and its central differences.
fn check(plan: &ExecutableModelPlan, exact: &dyn Fn(f64, [f64; 2]) -> f64) {
    let subject = state_events();
    let rows = simulate_subject_with_sensitivities(plan, &subject, &ETA, policy()).unwrap();
    let hessians =
        simulate_subject_with_second_order_sensitivities(plan, &subject, &ETA, policy()).unwrap();
    for (row, hessian) in rows.iter().zip(&hessians) {
        let t = row.prediction.time;
        let value = exact(t, ETA);
        assert!(
            (row.prediction.prediction - value).abs() <= 1e-9 * (1.0 + value.abs()),
            "A({t}) = {} against {value}",
            row.prediction.prediction
        );
        for effect in 0..2 {
            let shifted = |h: f64| {
                let mut eta = ETA;
                eta[effect] += h;
                exact(t, eta)
            };
            let h = 1e-5;
            let fd = (shifted(h) - shifted(-h)) / (2.0 * h);
            assert!(
                (row.eta_derivatives[effect] - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
                "dA/dETA[{effect}]({t}) = {} against {fd}",
                row.eta_derivatives[effect]
            );
            let h = 1e-3;
            let fd2 = (shifted(h) - 2.0 * value + shifted(-h)) / (h * h);
            assert!(
                (hessian.eta_hessian[effect][effect] - fd2).abs() <= 1e-4 * (1.0 + fd2.abs()),
                "d2A/dETA[{effect}]2({t}) = {} against {fd2}",
                hessian.eta_hessian[effect][effect]
            );
        }
    }
}

#[test]
fn a_value_read_before_application_reads_the_state_at_its_moving_instant() {
    // `5 + A/2` at `tau = TRES_i` after the state start, from the state just before it.
    let plan = state_model(json!([{"id": "top_up", "trigger": {"kind": "state_start"},
        "events": [state_dose("before_application",
                              json!({"source": "individual", "id": "TRES_i"}),
                              half_of_a_plus(5.0))]}]));
    check(&plan, &|t, eta| {
        let (k, tau) = rates(eta);
        let before = 10.0 * math::exp(-k * t);
        if t < tau {
            return before;
        }
        let given = 5.0 + 0.5 * 10.0 * math::exp(-k * tau);
        before + given * math::exp(-k * (t - tau))
    });
}

#[test]
fn a_value_read_at_its_trigger_reads_the_state_the_trigger_leaves() {
    // At the visit marker at 2 h: `A/2` from `10 exp(-2k)`, given `TRES_i` later.
    let plan = state_model(json!([{"id": "after_visit", "trigger": at_visit(),
        "events": [state_dose("at_trigger",
                              json!({"source": "individual", "id": "TRES_i"}),
                              half_of_a_plus(0.0))]}]));
    check(&plan, &|t, eta| {
        let (k, tau) = rates(eta);
        let mut a = 10.0 * math::exp(-k * t);
        if t >= 2.0 + tau {
            a += 5.0 * math::exp(-2.0 * k) * math::exp(-k * (t - 2.0 - tau));
        }
        a
    });
    // At the dose record at 0, as its own action leaves the state: `A/2` of 10, the #194 rescue.
    let plan = state_model(json!([{"id": "after_dose",
        "trigger": {"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                    "select": "first"},
        "events": [state_dose("at_trigger",
                              json!({"source": "individual", "id": "TRES_i"}),
                              half_of_a_plus(0.0))]}]));
    check(&plan, &|t, eta| {
        let (k, tau) = rates(eta);
        let mut a = 10.0 * math::exp(-k * t);
        if t >= tau {
            a += 5.0 * math::exp(-k * (t - tau));
        }
        a
    });
    // At a generated parent, as its jump at its moving instant leaves the state: a rescue of 5 at
    // `tau`, then a tenth of the amount just after it, 1 h later.
    let plan = state_model(json!([
        {"id": "rescue", "trigger": {"kind": "state_start"},
         "events": [{"delay": {"source": "individual", "id": "TRES_i"}, "unit": {"symbol": "h"},
                     "action": {"kind": "dose", "administration": "iv",
                                "amount": {"source": "literal", "value": 5.0}}}]},
        {"id": "follow", "trigger": {"kind": "event", "rule": "rescue", "ordinal": 0},
         "events": [state_dose("at_trigger", json!({"source": "literal", "value": 1.0}),
                               json!({"op": "multiply", "args": [constant(0.1),
                                      {"op": "state", "id": "A"}]}))]}
    ]));
    check(&plan, &|t, eta| {
        let (k, tau) = rates(eta);
        let mut a = 10.0 * math::exp(-k * t);
        if t >= tau {
            a += 5.0 * math::exp(-k * (t - tau));
        }
        if t >= tau + 1.0 {
            let after = 10.0 * math::exp(-k * tau) + 5.0;
            a += 0.1 * after * math::exp(-k * (t - tau - 1.0));
        }
        a
    });
}

// ---- What the compiler refuses ----

/// One edit of the monitored model.
type Change = Box<dyn FnOnce(&mut Value)>;

fn refused(change: impl FnOnce(&mut Value)) -> String {
    let mut document = held_model(LIMIT);
    change(&mut document);
    match load(&document) {
        Ok(_) => panic!("compiled"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn what_a_register_or_an_assessment_may_not_be_read_by_is_refused_by_name() {
    let cases: Vec<(&str, Change)> = vec![
        (
            "does not declare",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_event_registers"] =
                    json!([{"id": "hold", "initial": 0.0}]);
            }),
        ),
        (
            "never by the dynamics",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["components"][0]["derivatives"][0] = json!({
                    "op": "multiply", "args": [register("hold"), {"op": "state", "id": "A"}]});
            }),
        ),
        (
            "reads a register and is reached from",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["components"][0]["derivatives"][0] = json!({
                    "op": "negate", "arg": {"op": "multiply", "args": [
                        {"op": "individual", "id": "K_i"},
                        {"op": "individual", "id": "GIVEN_i"},
                        {"op": "state", "id": "A"}]}});
            }),
        ),
        (
            "outside a rule's guard",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][0]["events"][0]["action"]["value"] =
                    json!({"op": "assessed", "endpoint": "DV"});
            }),
        ),
        (
            "a register's value is an expression of literals and registers",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][0]["events"][0]["action"]["value"] =
                    json!({"op": "fixed", "id": "K"});
            }),
        ),
        (
            "`eq` compares literals and registers only",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][1]["guard"]["any"][0]["all"][0]["cmp"] =
                    json!("eq");
            }),
        ),
        (
            "reads a compartment amount (`state`) directly",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][1]["guard"]["any"][0]["all"][0]["lhs"] =
                    json!({"op": "state", "id": "A"});
            }),
        ),
        (
            "declares `state_read`, but none of its values",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][0]["events"][0]["state_read"] =
                    json!("at_trigger");
            }),
        ),
        (
            "it declares which state it reads",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][0]["events"][0] = json!({
                    "delay": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"},
                    "action": {"kind": "dose", "administration": "iv", "amount":
                        {"source": "expression", "expression": {"op": "state", "id": "A"}}}});
            }),
        ),
        (
            "an event's time is a function of the parameters only",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][0]["events"][0]["delay"] =
                    json!({"source": "individual", "id": "DOSE_i"});
            }),
        ),
    ];
    for (expected, change) in cases {
        let message = refused(change);
        assert!(message.contains(expected), "{expected}: {message}");
    }
}
