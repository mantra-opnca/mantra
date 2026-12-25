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

/// Issue #326: a group's effects are constant over each member, so the guards decide the member's
/// regimen on its one flow. With `K_i = K exp(ETA_K + KAPPA_SITE)`, a member at `(ETA_K, KAPPA) =
/// (a, b)` follows the single-level regimen at `ETA_K = a + b`: the same decisions, predictions and
/// derivative in the shared direction.
#[test]
fn a_group_effect_moves_the_guarded_regimen_as_the_subject_effect_does() {
    use mantra_engine::{conditional_nll_with_group, simulate_subject_with_group};
    let single = load(&held_model(LIMIT)).unwrap();
    let mut grouped = held_model(LIMIT);
    let science = &mut grouped["scientific_model"];
    science["random_effects"].as_array_mut().unwrap().push(
        json!({"id": "IOG_SITE", "effects": ["KAPPA_SITE"], "covariance": [[0.04]],
                     "level": {"group": {"covariate": "SITE", "parent": null}}}),
    );
    science["individual_parameters"][0]["expression"] = json!(
        {"op": "multiply", "args": [{"op": "fixed", "id": "K"},
         {"op": "exp", "arg": {"op": "add", "args": [
             {"op": "random_effect", "id": "ETA_K"},
             {"op": "random_effect", "id": "KAPPA_SITE"}]}}]});
    let grouped = load(&grouped).unwrap();
    let subject = document_of(&held_events());
    let (a, b) = (0.06, 0.04);
    let expected = simulate_subject(&single, &subject, &[a + b, ETA[1]], policy()).unwrap();
    let got =
        simulate_subject_with_group(&grouped, &subject, &[a, ETA[1]], &[b], policy()).unwrap();
    assert_eq!(got.len(), expected.len());
    for (got, want) in got.iter().zip(&expected) {
        assert!(
            (got.prediction - want.prediction).abs() <= 1e-9 * (1.0 + want.prediction.abs()),
            "A({}) = {} against {}",
            got.time,
            got.prediction,
            want.prediction
        );
    }
    // The group coordinate's gradient equals the subject coordinate's, and central differences.
    let (_, gradient, _) = mantra_engine::conditional_nll_with_group_joint_gradient_hessian(
        &grouped,
        &subject,
        &[a, ETA[1]],
        &[b],
        policy(),
    )
    .unwrap();
    let h = 1e-6;
    let at = |kappa: f64| {
        conditional_nll_with_group(&grouped, &subject, &[a, ETA[1]], &[kappa], policy()).unwrap()
    };
    let fd = (at(b + h) - at(b - h)) / (2.0 * h);
    let last = gradient[gradient.len() - 1];
    assert!(
        (last - fd).abs() <= 1e-5 * (1.0 + fd.abs()),
        "d nll / d KAPPA_SITE: {last} against {fd}"
    );
}

/// Issue #326: on an occasion-level plan the decisions are made on the occasion-aware loop. With
/// `K_i = K exp(ETA_K + KAPPA)` and an occasion per dose, a subject whose every occasion is at
/// `KAPPA = b` follows the single-level regimen at `ETA_K = a + b`; with the last occasions'
/// effect moved, the regimen before them is unchanged.
#[test]
fn an_occasion_level_plan_decides_its_guards_on_the_occasion_aware_loop() {
    use mantra_engine::occasion_execution::simulate_subject_occasion_aware;
    use mantra_engine::occasions::build_subject_schedule;
    let single = load(&held_model(LIMIT)).unwrap();
    let mut occasion = held_model(LIMIT);
    let science = &mut occasion["scientific_model"];
    science["random_effects"].as_array_mut().unwrap().push(
        json!({"id": "IOV", "effects": ["KAPPA"], "covariance": [[0.04]],
                     "level": {"occasion": {"trigger": {"kind": "dose"},
                                            "sharing": {"mode": "independent"},
                                            "before_first_boundary": "own_occasion"}}}),
    );
    science["individual_parameters"][0]["expression"] = json!(
        {"op": "multiply", "args": [{"op": "fixed", "id": "K"},
         {"op": "exp", "arg": {"op": "add", "args": [
             {"op": "random_effect", "id": "ETA_K"},
             {"op": "random_effect", "id": "KAPPA"}]}}]});
    let occasion = load(&occasion).unwrap();
    let subject = document_of(&held_events());
    let schedule = build_subject_schedule(
        occasion
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        &subject,
    )
    .unwrap();
    let k = schedule.group_count();
    assert_eq!(k, doses().len());
    let (a, b) = (0.06, 0.04);
    let expected = simulate_subject(&single, &subject, &[a + b, ETA[1]], policy()).unwrap();
    let mut latent = vec![a, ETA[1]];
    latent.extend(std::iter::repeat_n(b, k));
    let got =
        simulate_subject_occasion_aware(&occasion, &subject, &schedule, &latent, policy()).unwrap();
    assert_eq!(got.len(), expected.len());
    for (got, want) in got.iter().zip(&expected) {
        assert!(
            (got.prediction - want.prediction).abs() <= 1e-9 * (1.0 + want.prediction.abs()),
            "A({}) = {} against {}",
            got.time,
            got.prediction,
            want.prediction
        );
    }
    // Moving the last two occasions' effect leaves everything before them as it was.
    let switch = doses()[k - 2];
    latent[2 + k - 2] = b + 0.3;
    latent[2 + k - 1] = b + 0.3;
    let moved =
        simulate_subject_occasion_aware(&occasion, &subject, &schedule, &latent, policy()).unwrap();
    let mut changed = false;
    for (moved, want) in moved.iter().zip(&expected) {
        if moved.time <= switch {
            assert_eq!(moved.prediction, want.prediction, "A({})", moved.time);
        } else {
            changed |= moved.prediction != want.prediction;
        }
    }
    assert!(changed, "the last occasions' effect moved nothing");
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
        message.contains("within the runtime policy's guard margin")
            && message.contains("rule hold"),
        "{message}"
    );
    // The margin is runtime policy (decision gate 1): a limit 1e-4 from the amount is decided at
    // the default and refused under a margin of 1e-3.
    let plan = load(&held_model(at_72.amount * (1.0 + 1e-4))).unwrap();
    let subject = document_of(&held_events());
    assert!(simulate_subject(&plan, &subject, &ETA, policy()).is_ok());
    let wide = GenericOdeSolverPolicy {
        guard_margin: 1e-3,
        ..policy()
    };
    let message = simulate_subject(&plan, &subject, &ETA, wide)
        .unwrap_err()
        .to_string();
    assert!(message.contains("guard margin 0.001"), "{message}");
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
        (
            "a guard has at least one clause",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][1]["guard"] = json!({"any": []});
            }),
        ),
        (
            "a guard reads the event time or a processed value",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][1]["guard"]["any"][0]["all"][0]["lhs"] =
                    json!({"op": "time", "unit": {"symbol": "h"}});
            }),
        ),
        (
            "sets register nowhere, which `model_event_registers` does not declare",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][0]["events"][0]["action"]["register"] =
                    json!("nowhere");
            }),
        ),
        (
            "sets register hold to a value that reads the event time",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][0]["events"][0]["action"]["value"] =
                    json!({"op": "time", "unit": {"symbol": "h"}});
            }),
        ),
        (
            "occurrences are counted from 1",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][0]["trigger"]["select"] = json!({"index": 0});
            }),
        ),
        (
            "an id is non-empty and has no `::`",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][0]["id"] = json!("re::sume");
            }),
        ),
        (
            "dose amount -1 is negative",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][0]["events"][0] = json!({
                    "delay": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"},
                    "action": {"kind": "dose", "administration": "iv",
                               "amount": {"source": "literal", "value": -1.0}}});
            }),
        ),
        (
            "reads the event time, a processed value or an assessment",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][0]["events"][0] = json!({
                    "delay": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"},
                    "action": {"kind": "dose", "administration": "iv", "amount":
                        {"source": "expression",
                         "expression": {"op": "time", "unit": {"symbol": "h"}}}}});
            }),
        ),
        (
            "a threshold trigger reads a register or an assessment",
            Box::new(|d: &mut Value| {
                d["scientific_model"]["model_events"][0]["trigger"] = json!({
                    "kind": "threshold", "direction": "falling",
                    "threshold": {"source": "literal", "value": 1.0},
                    "expression": {"op": "add", "args": [
                        {"op": "state", "id": "A"}, register("hold")]}});
            }),
        ),
    ];
    for (expected, change) in cases {
        let message = refused(change);
        assert!(message.contains(expected), "{expected}: {message}");
    }
}

// ---- Measured reads (issue #326, `mantra_engine::simulation_draws`) ----

use mantra_engine::simulation_draws::{DrawsRequest, GuardReads, SimulationDraws};

const SIGMA_PROP: f64 = 0.1;

fn simulate_drawn(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    draws: &DrawsRequest,
) -> Vec<mantra_engine::SimulatedRecord> {
    let config = mantra_engine::SimulationConfig {
        seed: 7,
        generic_ode_solver: policy(),
        ..mantra_engine::SimulationConfig::default()
    };
    mantra_engine::simulate_subject_stochastic_drawn(plan, subject, 0, &config, Some(draws))
        .unwrap()
}

/// The supplied random effects `ETA` and standardized draws `z` at the visits.
fn supplied(z: &[f64]) -> SimulationDraws {
    serde_json::from_value(json!({
        "schema": "mantra.simulation-draws/v1alpha1",
        "subjects": [{
            "subject": "1",
            "random_effects": {"ETA_K": ETA[0], "ETA_T": ETA[1]},
            "residuals": visits().iter().zip(z).map(|(t, z)| json!({
                "time": t, "endpoint": "DV", "kind": "standardized", "value": z}))
                .collect::<Vec<_>>()
        }]
    }))
    .unwrap()
}

#[test]
fn a_measured_guard_reads_the_supplied_draw_and_the_regimen_follows_it() {
    let plan = load(&held_model(LIMIT)).unwrap();
    let subject = document_of(&held_events());
    // At 48 h the amount, 9.88 mg, is below the limit; measured 5% high it is above it.
    let z = [0.0, 0.5, 0.0, 0.0, 0.0];
    let errors: Vec<f64> = z.iter().map(|z| SIGMA_PROP * z).collect();
    let run = |reads: GuardReads| {
        simulate_drawn(
            &plan,
            &subject,
            &DrawsRequest {
                guard_reads: reads,
                supplied: Some(supplied(&z)),
            },
        )
    };
    for (reads, errors) in [
        (GuardReads::Prediction, vec![]),
        (GuardReads::Measured, errors.clone()),
    ] {
        let (expected, timeline) = mantra_reference::model_events::held_decay_measured(
            K0,
            ETA[0],
            DOSE,
            STEP,
            LIMIT,
            &doses(),
            &visits(),
            &observations(),
            &errors,
        );
        let records = run(reads);
        assert_eq!(records.len(), expected.len());
        for (record, want) in records.iter().zip(&expected) {
            assert!(
                (record.prediction - want.value).abs() <= 1e-8 * (1.0 + want.value.abs()),
                "{reads:?}: A({}) = {} against {}",
                record.time,
                record.prediction,
                want.value
            );
        }
        let held_at_48 = timeline.iter().any(|v| v.time == 48.0 && v.hold == 1.0);
        assert_eq!(held_at_48, reads == GuardReads::Measured, "{timeline:?}");
    }
}

#[test]
fn a_measured_guard_and_the_record_at_its_instant_read_one_draw() {
    // An observation at each visit: in measured mode its draw is the guard's.
    let plan = load(&held_model(LIMIT)).unwrap();
    let mut records = Vec::new();
    for t in visits() {
        records.push(json!({"time": t, "order": 0, "kind": "series_event", "series": "VISIT"}));
        records.push(json!({"time": t, "order": 1, "kind": "observation", "value": 1.0}));
    }
    for t in doses() {
        records.push(json!({"time": t, "order": 2, "kind": "dose", "administration": "iv"}));
    }
    records.push(json!({"time": 140.0, "order": 3, "kind": "observation", "value": 1.0}));
    let subject = document_of(&events(records));
    let draws = DrawsRequest {
        guard_reads: GuardReads::Measured,
        supplied: Some(supplied(&[])),
    };
    let simulated = simulate_drawn(&plan, &subject, &draws);
    // Replay the regimen from the drawn observations: the guard read each of them.
    let observed: Vec<(f64, f64, f64)> = simulated
        .iter()
        .filter(|record| visits().contains(&record.time))
        .map(|record| {
            (
                record.time,
                record.prediction,
                record.simulated_observation.unwrap(),
            )
        })
        .collect();
    let errors: Vec<f64> = observed.iter().map(|(_, f, y)| y / f - 1.0).collect();
    let (expected, timeline) = mantra_reference::model_events::held_decay_measured(
        K0,
        ETA[0],
        DOSE,
        STEP,
        LIMIT,
        &doses(),
        &visits(),
        &[140.0],
        &errors,
    );
    // The amount each visit read, before the dose at its time, and the regimen after the last.
    for ((time, prediction, measured), visit) in observed.iter().zip(&timeline) {
        assert_eq!(*time, visit.time);
        assert!(
            (measured - visit.amount).abs() <= 1e-8 * visit.amount,
            "the guard at {time} read {} where its record drew {measured}",
            visit.amount
        );
        assert!(prediction.is_finite());
    }
    let last = simulated.last().unwrap();
    assert!(
        (last.prediction - expected[0].value).abs() <= 1e-8 * expected[0].value,
        "A(140) = {} against {} ({timeline:?})",
        last.prediction,
        expected[0].value
    );
    // The same simulation reading predictions decides by the prediction.
    let by_prediction = simulate_drawn(
        &plan,
        &subject,
        &DrawsRequest {
            guard_reads: GuardReads::Prediction,
            supplied: Some(supplied(&[])),
        },
    );
    let (predicted, _) = held_decay(K0, ETA[0], DOSE, STEP, LIMIT, &doses(), &visits(), &[140.0]);
    let last = by_prediction.last().unwrap();
    assert!((last.prediction - predicted[0].value).abs() <= 1e-8 * predicted[0].value);
}

// ---- State reads at a start and at a crossing; guards past the horizon and on a dose ----

/// At the state start, before the supplied dose at its instant, the amount is the declared
/// starting one (zero): `2 + A` given with bioavailability `0.5 + A / 100`, so 1 at `TRES_i`. The
/// trace names the state-read dose and its context.
#[test]
fn a_value_read_at_the_state_start_reads_the_starting_amounts() {
    let mut event = state_dose(
        "at_trigger",
        json!({"source": "individual", "id": "TRES_i"}),
        json!({"op": "add", "args": [constant(2.0), {"op": "state", "id": "A"}]}),
    );
    event["action"]["bioavailability"] = json!({"source": "expression", "expression":
        {"op": "add", "args": [constant(0.5),
            {"op": "multiply", "args": [constant(0.01), {"op": "state", "id": "A"}]}]}});
    let plan = state_model(json!([{"id": "opening", "trigger": {"kind": "state_start"},
                                   "events": [event]}]));
    check(&plan, &|t, eta| {
        let (k, tau) = rates(eta);
        let mut a = 10.0 * math::exp(-k * t);
        if t >= tau {
            a += math::exp(-k * (t - tau));
        }
        a
    });
    let population = compile_event_document(&events(vec![
        json!({"time": 0.0, "order": 0, "kind": "dose", "administration": "iv", "amount": 10.0}),
        json!({"time": 20.0, "order": 1, "kind": "observation", "value": 1.0}),
    ]))
    .unwrap();
    let trace = trace_population(&plan, &population, &Default::default()).unwrap();
    let generated = serde_json::to_value(&trace.subjects[0].events[0]).unwrap();
    assert_eq!(generated["kind"], "dose");
    assert_eq!(generated["state_read"], "at_trigger");
}

/// Once `A` first falls to 4 (at `t* = ln(10 / 4) / k`), half of the amount there (2, whatever
/// the parameters) is given 1 h later, and a chained rule gives 1 more 2 h after that: the
/// crossing's instant carries the derivatives of both.
#[test]
fn a_value_read_at_a_crossing_and_a_chain_from_it_move_with_the_crossing() {
    let plan = state_model(json!([
        {"id": "low", "lifecycle": "once",
         "trigger": {"kind": "threshold", "expression": {"op": "state", "id": "A"},
                     "threshold": {"source": "literal", "value": 4.0}, "direction": "falling"},
         "events": [state_dose("at_trigger", json!({"source": "literal", "value": 1.0}),
                               json!({"op": "multiply", "args": [constant(0.5),
                                      {"op": "state", "id": "A"}]}))]},
        {"id": "then", "trigger": {"kind": "event", "rule": "low", "ordinal": 0},
         "events": [{"delay": {"source": "literal", "value": 2.0}, "unit": {"symbol": "h"},
                     "action": {"kind": "dose", "administration": "iv",
                                "amount": {"source": "literal", "value": 1.0}}}]}
    ]));
    check(&plan, &|t, eta| {
        let (k, _) = rates(eta);
        let crossing = math::ln(10.0 / 4.0) / k;
        let mut a = 10.0 * math::exp(-k * t);
        if t >= crossing + 1.0 {
            a += 2.0 * math::exp(-k * (t - crossing - 1.0));
        }
        if t >= crossing + 3.0 {
            a += math::exp(-k * (t - crossing - 3.0));
        }
        a
    });
}

/// Two rules whose events coincide at `ETA_T = 0` while only one moves with it (`TRES_i` against
/// the fixed `TRES`): the derivative there is one-sided, refused by name.
#[test]
fn coincident_events_that_move_differently_are_refused_by_name() {
    let mut document: Value = serde_json::from_slice(MODEL).unwrap();
    let model = &mut document["scientific_model"];
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "TFIX_i", "unit": {"symbol": "h"},
                     "expression": {"op": "fixed", "id": "TRES"}}));
    let dose_after = |id: &str| {
        json!({"delay": {"source": "individual", "id": id}, "unit": {"symbol": "h"},
               "action": {"kind": "dose", "administration": "iv",
                          "amount": {"source": "literal", "value": 1.0}}})
    };
    model["model_events"] = json!([
        {"id": "moving", "trigger": {"kind": "state_start"}, "events": [dose_after("TRES_i")]},
        {"id": "still", "priority": 1, "trigger": {"kind": "state_start"},
         "events": [dose_after("TFIX_i")]}
    ]);
    let plan = load(&document).unwrap();
    let error = simulate_subject_with_sensitivities(&plan, &state_events(), &[0.0, 0.0], policy())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("coincide at") && error.contains("moving differently"),
        "{error}"
    );
}

/// A guard on a dose record reads the state the dose leaves (10, above 5: a rescue of 1 is given
/// 1 h later); a guarded child of an event past the last record is recorded beyond the horizon,
/// undecided.
#[test]
fn guards_on_a_dose_record_and_past_the_horizon() {
    let above = |limit: f64| {
        json!({"any": [{"all": [{"cmp": "gt", "lhs": {"op": "assessed", "endpoint": "DV"},
                                 "rhs": constant(limit)}]}]})
    };
    let one_after = |delay: f64| {
        json!({"delay": {"source": "literal", "value": delay}, "unit": {"symbol": "h"},
               "action": {"kind": "dose", "administration": "iv",
                          "amount": {"source": "literal", "value": 1.0}}})
    };
    let plan = state_model(json!([
        {"id": "dosed", "guard": above(5.0),
         "trigger": {"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                     "select": "first"},
         "events": [one_after(1.5)]},
        {"id": "late", "trigger": {"kind": "state_start"},
         "events": [{"delay": {"source": "literal", "value": 30.0}, "unit": {"symbol": "h"},
                     "action": {"kind": "breakpoint"}}]},
        {"id": "after_late", "guard": above(0.0),
         "trigger": {"kind": "event", "rule": "late", "ordinal": 0},
         "events": [one_after(1.0)]}
    ]));
    check(&plan, &|t, eta| {
        let (k, _) = rates(eta);
        let mut a = 10.0 * math::exp(-k * t);
        if t >= 1.5 {
            a += math::exp(-k * (t - 1.5));
        }
        a
    });
    let population = compile_event_document(&events(vec![
        json!({"time": 0.0, "order": 0, "kind": "dose", "administration": "iv", "amount": 10.0}),
        json!({"time": 20.0, "order": 1, "kind": "observation", "value": 1.0}),
    ]))
    .unwrap();
    let trace = trace_population(&plan, &population, &Default::default()).unwrap();
    let guards: Vec<(String, bool, String)> = trace.subjects[0]
        .guards
        .iter()
        .map(|guard| (guard.rule.clone(), guard.outcome, guard.status.clone()))
        .collect();
    assert!(
        guards.contains(&("after_late".into(), false, "beyond_horizon".into())),
        "{guards:?}"
    );
    assert!(
        guards
            .iter()
            .any(|(rule, outcome, _)| rule == "dosed" && *outcome),
        "{guards:?}"
    );
}

/// Two doses at one instant, 10 then 4. A value read `at_trigger` on the first reads the state its
/// own action leaves (10: 5 is given 1 h later). A guard there would read the state between the two
/// actions, which the decision pass does not see: refused by name.
#[test]
fn a_record_between_two_actions_at_one_instant() {
    let subject = document_of(&events(vec![
        json!({"time": 0.0, "order": 0, "kind": "dose", "administration": "iv", "amount": 10.0}),
        json!({"time": 0.0, "order": 1, "kind": "dose", "administration": "iv", "amount": 4.0}),
        json!({"time": 5.0, "order": 2, "kind": "observation", "value": 1.0}),
    ]));
    let first_dose = json!({"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                            "select": "first"});
    let plan = state_model(json!([{"id": "own", "trigger": first_dose.clone(),
        "events": [state_dose("at_trigger", json!({"source": "literal", "value": 1.0}),
                              half_of_a_plus(0.0))]}]));
    let rows = simulate_subject(&plan, &subject, &ETA, policy()).unwrap();
    let (k, _) = rates(ETA);
    let exact = 14.0 * math::exp(-k * 5.0) + 5.0 * math::exp(-k * 4.0);
    assert!(
        (rows[0].prediction - exact).abs() <= 1e-9 * exact,
        "{} against {exact}",
        rows[0].prediction
    );
    let plan = state_model(json!([{"id": "guarded", "trigger": first_dose,
        "guard": {"any": [{"all": [{"cmp": "gt", "lhs": {"op": "assessed", "endpoint": "DV"},
                                    "rhs": constant(5.0)}]}]},
        "events": [{"delay": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"},
                    "action": {"kind": "dose", "administration": "iv",
                               "amount": {"source": "literal", "value": 1.0}}}]}]));
    let error = simulate_subject(&plan, &subject, &ETA, policy())
        .unwrap_err()
        .to_string();
    assert!(error.contains("between two actions"), "{error}");
}

/// A threshold on an expression of the state, `2 A` falling to 8, is the crossing of `A` at 4: the
/// reader evaluates the expression rather than reading a bare state.
#[test]
fn a_threshold_on_an_expression_of_the_state_crosses_where_its_value_does() {
    let plan = state_model(json!([{"id": "low", "lifecycle": "once",
        "trigger": {"kind": "threshold", "direction": "falling",
                    "expression": {"op": "multiply", "args": [constant(2.0),
                                                              {"op": "state", "id": "A"}]},
                    "threshold": {"source": "literal", "value": 8.0}},
        "events": [{"delay": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"},
                    "action": {"kind": "dose", "administration": "iv",
                               "amount": {"source": "literal", "value": 2.0}}}]}]));
    check(&plan, &|t, eta| {
        let (k, _) = rates(eta);
        let crossing = math::ln(10.0 / 4.0) / k;
        let mut a = 10.0 * math::exp(-k * t);
        if t >= crossing + 1.0 {
            a += 2.0 * math::exp(-k * (t - crossing - 1.0));
        }
        a
    });
}

/// A guard on a generated parent reads the state the parent's jump leaves (a rescue of 5 at
/// `TRES_i`, then 1 more 1 h later where the amount is above 1). Where another rule's dose at the
/// parent's instant follows the guard in the total order, the state the guard would read is not
/// the one the solve leaves there: refused by name.
#[test]
fn a_guard_on_a_generated_parent_reads_its_jump_or_is_refused_by_name() {
    let one_after = json!({"delay": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"},
                           "action": {"kind": "dose", "administration": "iv",
                                      "amount": {"source": "literal", "value": 1.0}}});
    let rules = |with_other: bool| {
        let mut rules = vec![
            json!({"id": "rescue", "trigger": {"kind": "state_start"},
                   "events": [{"delay": {"source": "individual", "id": "TRES_i"},
                               "unit": {"symbol": "h"},
                               "action": {"kind": "dose", "administration": "iv",
                                          "amount": {"source": "literal", "value": 5.0}}}]}),
            json!({"id": "check", "priority": 1,
                   "trigger": {"kind": "event", "rule": "rescue", "ordinal": 0},
                   "guard": {"any": [{"all": [{"cmp": "gt",
                       "lhs": {"op": "assessed", "endpoint": "DV"}, "rhs": constant(1.0)}]}]},
                   "events": [one_after.clone()]}),
        ];
        if with_other {
            rules.push(
                json!({"id": "other", "priority": 2, "trigger": {"kind": "state_start"},
                "events": [{"delay": {"source": "individual", "id": "TRES_i"},
                            "unit": {"symbol": "h"},
                            "action": {"kind": "dose", "administration": "iv",
                                       "amount": {"source": "literal", "value": 2.0}}}]}),
            );
        }
        json!(rules)
    };
    check(&state_model(rules(false)), &|t, eta| {
        let (k, tau) = rates(eta);
        let mut a = 10.0 * math::exp(-k * t);
        if t >= tau {
            a += 5.0 * math::exp(-k * (t - tau));
        }
        if t >= tau + 1.0 {
            a += math::exp(-k * (t - tau - 1.0));
        }
        a
    });
    let error = simulate_subject(&state_model(rules(true)), &state_events(), &ETA, policy())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("another rule's dose or reset at the same instant follows it"),
        "{error}"
    );
}

/// The crossing is located the same way whichever stepper the value-only solve takes: under
/// Rodas4, Tsit45, ESDIRK34 and the automatic choice, the located dose and the solution agree with
/// the closed form as under the default BDF.
#[test]
fn a_crossing_is_located_under_every_value_only_stepper() {
    use mantra_model::GenericOdeSolverMethod;
    let plan = state_model(json!([{"id": "low", "lifecycle": "once",
        "trigger": {"kind": "threshold", "direction": "falling",
                    "expression": {"op": "state", "id": "A"},
                    "threshold": {"source": "literal", "value": 4.0}},
        "events": [{"delay": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"},
                    "action": {"kind": "dose", "administration": "iv",
                               "amount": {"source": "literal", "value": 2.0}}}]}]));
    let (k, _) = rates(ETA);
    let crossing = math::ln(10.0 / 4.0) / k;
    for method in [
        GenericOdeSolverMethod::Rodas4,
        GenericOdeSolverMethod::Rodas4Jet,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Esdirk34,
        GenericOdeSolverMethod::Auto,
    ] {
        let solver = GenericOdeSolverPolicy {
            value_only: method,
            ..policy()
        };
        let rows = simulate_subject(&plan, &state_events(), &ETA, solver)
            .unwrap_or_else(|error| panic!("{method:?}: {error}"));
        for row in rows {
            let t = row.time;
            let mut want = 10.0 * math::exp(-k * t);
            if t >= crossing + 1.0 {
                want += 2.0 * math::exp(-k * (t - crossing - 1.0));
            }
            assert!(
                (row.prediction - want).abs() <= 1e-7 * (1.0 + want),
                "{method:?}: A({t}) = {} against {want}",
                row.prediction
            );
        }
    }
}
