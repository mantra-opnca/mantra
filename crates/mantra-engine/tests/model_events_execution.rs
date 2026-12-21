//! Issue #194: a `generic_ode` whose model rule emits a dose at a model-computed time.
//!
//! The fixture is `dA/dt = -k A`, a dose of 10 at 0 and a rescue dose of 5 at `TRES_i = TRES
//! exp(ETA_T)` after the state start, so `A(t) = 10 exp(-k t) + H(t - tau) 5 exp(-k (t - tau))`
//! with `k = K exp(ETA_K)`. The derivatives in `ETA_T` are `5 k tau exp(-k (t - tau))` after the
//! dose (the timing derivative `dA/dtau = k * 5 exp(-k (t - tau))`, `dtau/dETA_T = tau`), exact at
//! every order by the moving-instant jump, and zero before it. A solver that treats the generated
//! instant as data returns zero for every derivative in `ETA_T`.

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_second_order_sensitivities,
    simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
};
use mantra_types::math;

const MODEL: &[u8] = include_bytes!("../../../validation/model_events/fixtures/rescue.model.json");
const EVENTS: &[u8] =
    include_bytes!("../../../validation/model_events/fixtures/rescue.events.json");
const ETA: [f64; 2] = [0.1, 0.1];

fn compile(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subject() -> SubjectEvents {
    let document: CanonicalEventDocument = serde_json::from_slice(EVENTS).unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn rates(eta: [f64; 2]) -> (f64, f64) {
    (0.3 * math::exp(eta[0]), 6.0 * math::exp(eta[1]))
}

fn amount(t: f64, eta: [f64; 2]) -> f64 {
    let (k, tau) = rates(eta);
    let mut a = 10.0 * math::exp(-k * t);
    if t >= tau {
        a += 5.0 * math::exp(-k * (t - tau));
    }
    a
}

fn shifted(eta: [f64; 2], index: usize, h: f64) -> [f64; 2] {
    let mut out = eta;
    out[index] += h;
    out
}

#[test]
fn a_generated_dose_is_applied_at_the_model_computed_time() {
    let plan = compile(MODEL);
    let predictions =
        simulate_subject(&plan, &subject(), &ETA, GenericOdeSolverPolicy::default()).unwrap();
    assert_eq!(predictions.len(), 7);
    for prediction in predictions {
        let exact = amount(prediction.time, ETA);
        assert!(
            (prediction.prediction - exact).abs() <= 2e-6 * exact,
            "A({}) = {} against {exact}",
            prediction.time,
            prediction.prediction
        );
    }
}

#[test]
fn the_timing_derivative_is_exact_and_zero_before_the_dose() {
    let plan = compile(MODEL);
    let rows = simulate_subject_with_sensitivities(
        &plan,
        &subject(),
        &ETA,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let (k, tau) = rates(ETA);
    for row in rows {
        let t = row.prediction.time;
        let h = 1e-5;
        for index in 0..2 {
            let fd = (amount(t, shifted(ETA, index, h)) - amount(t, shifted(ETA, index, -h)))
                / (2.0 * h);
            let got = row.eta_derivatives[index];
            assert!(
                (got - fd).abs() <= 2e-5 * (1.0 + fd.abs()),
                "dA/dETA[{index}] at {t}: {got} against {fd}"
            );
        }
        if t >= tau {
            let exact = 5.0 * k * tau * math::exp(-k * (t - tau));
            assert!((row.eta_derivatives[1] - exact).abs() <= 2e-5 * exact);
        } else {
            assert_eq!(row.eta_derivatives[1], 0.0, "no timing effect before {tau}");
        }
    }
}

#[test]
fn the_second_order_timing_derivative_is_exact() {
    let plan = compile(MODEL);
    let rows = simulate_subject_with_second_order_sensitivities(
        &plan,
        &subject(),
        &ETA,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    for row in rows {
        let t = row.prediction.time;
        let h = 1e-3;
        let fd = (amount(t, shifted(ETA, 1, h)) - 2.0 * amount(t, ETA)
            + amount(t, shifted(ETA, 1, -h)))
            / (h * h);
        let got = row.eta_hessian[1][1];
        assert!(
            (got - fd).abs() <= 2e-4 * (1.0 + fd.abs()),
            "d2A/dETA_T2 at {t}: {got} against {fd}"
        );
        // The mixed derivative (the rate and the timing together) and the other diagonal entry.
        let mixed = (amount(t, [ETA[0] + h, ETA[1] + h])
            - amount(t, [ETA[0] + h, ETA[1] - h])
            - amount(t, [ETA[0] - h, ETA[1] + h])
            + amount(t, [ETA[0] - h, ETA[1] - h]))
            / (4.0 * h * h);
        assert!(
            (row.eta_hessian[0][1] - mixed).abs() <= 5e-4 * (1.0 + mixed.abs()),
            "d2A/dETA_K dETA_T at {t}: {} against {mixed}",
            row.eta_hessian[0][1]
        );
        let kk = (amount(t, shifted(ETA, 0, h)) - 2.0 * amount(t, ETA)
            + amount(t, shifted(ETA, 0, -h)))
            / (h * h);
        assert!(
            (row.eta_hessian[0][0] - kk).abs() <= 5e-4 * (1.0 + kk.abs()),
            "d2A/dETA_K2 at {t}: {} against {kk}",
            row.eta_hessian[0][0]
        );
    }
}

// ---- Ordering, ties and the explicit-table equivalence ----

use serde_json::{json, Value};

fn model_with(rules: Value) -> ExecutableModelPlan {
    let mut model: Value = serde_json::from_slice(MODEL).unwrap();
    model["scientific_model"]["model_events"] = rules;
    load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn rule(id: &str, trigger: Value, events: Value) -> Value {
    json!({"id": id, "trigger": trigger, "events": events})
}

fn literal_dose(delay: f64, amount: f64) -> Value {
    json!({"delay": {"source": "literal", "value": delay}, "unit": {"symbol": "h"},
           "action": {"kind": "dose", "administration": "iv",
                      "amount": {"source": "literal", "value": amount}}})
}

fn events_with(extra: Vec<Value>, drop_times: &[f64]) -> SubjectEvents {
    let mut document: Value = serde_json::from_slice(EVENTS).unwrap();
    let records = document["records"].as_array_mut().unwrap();
    records.retain(|r| !drop_times.contains(&r["time"].as_f64().unwrap()));
    records.extend(extra);
    let document: CanonicalEventDocument = serde_json::from_value(document).unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn dose_record(time: f64, amount: f64, row: usize) -> Value {
    json!({"subject": "1", "time": time, "order": 0, "source_row": row, "kind": "dose",
           "administration": "iv", "amount": amount})
}

/// Both sides on the integrator: a plan with model events always is, and the explicit table of a
/// plan proved affine would otherwise take the matrix exponential.
fn integrator() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    }
}

fn values(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Vec<(f64, f64)> {
    simulate_subject(plan, subject, &ETA, integrator())
        .unwrap()
        .iter()
        .map(|p| (p.time, p.prediction))
        .collect()
}

fn refused(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> String {
    simulate_subject(plan, subject, &ETA, GenericOdeSolverPolicy::default())
        .unwrap_err()
        .to_string()
}

#[test]
fn generated_doses_at_fixed_times_equal_the_explicit_table_bitwise() {
    // A chain: a dose 3 h after the state start, and another 4 h after that one.
    let plan = model_with(json!([
        rule(
            "first",
            json!({"kind": "state_start"}),
            json!([literal_dose(2.5, 5.0)])
        ),
        rule(
            "second",
            json!({"kind": "event", "rule": "first", "ordinal": 0}),
            json!([literal_dose(4.0, 2.0)])
        ),
    ]));
    let generated = values(&plan, &events_with(vec![], &[]));
    let explicit_plan = model_with(json!([]));
    let table = events_with(
        vec![dose_record(2.5, 5.0, 100), dose_record(6.5, 2.0, 101)],
        &[],
    );
    let explicit = values(&explicit_plan, &table);
    assert_eq!(generated.len(), explicit.len());
    for (g, e) in generated.iter().zip(&explicit) {
        assert_eq!(g.0, e.0);
        assert_eq!(
            g.1.to_bits(),
            e.1.to_bits(),
            "A({}) generated {} explicit {}",
            g.0,
            g.1,
            e.1
        );
    }
}

#[test]
fn a_record_trigger_fires_once_per_matching_dose() {
    let plan = model_with(json!([rule(
        "after_each",
        json!({"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
               "select": "each"}),
        json!([literal_dose(2.5, 1.0)])
    )]));
    let subject = events_with(vec![dose_record(9.0, 4.0, 100)], &[]);
    let generated = values(&plan, &subject);
    let explicit = values(
        &model_with(json!([])),
        &events_with(
            vec![
                dose_record(9.0, 4.0, 100),
                dose_record(2.5, 1.0, 101),
                dose_record(11.5, 1.0, 102),
            ],
            &[],
        ),
    );
    for (g, e) in generated.iter().zip(&explicit) {
        assert_eq!(g.1.to_bits(), e.1.to_bits(), "A({})", g.0);
    }
}

#[test]
fn a_repeat_series_emits_the_batch_in_order() {
    let mut spec = literal_dose(2.5, 1.0);
    spec["repeat"] = json!({"count": 3, "interval": {"source": "literal", "value": 4.0}});
    let plan = model_with(json!([rule(
        "series",
        json!({"kind": "state_start"}),
        json!([spec])
    )]));
    let generated = values(&plan, &events_with(vec![], &[]));
    let explicit = values(
        &model_with(json!([])),
        &events_with(
            vec![
                dose_record(2.5, 1.0, 100),
                dose_record(6.5, 1.0, 101),
                dose_record(10.5, 1.0, 102),
            ],
            &[],
        ),
    );
    for (g, e) in generated.iter().zip(&explicit) {
        assert_eq!(g.1.to_bits(), e.1.to_bits(), "A({})", g.0);
    }
}

#[test]
fn identical_doses_at_one_time_are_both_applied() {
    let plan = model_with(json!([rule(
        "twice",
        json!({"kind": "state_start"}),
        json!([literal_dose(2.5, 1.0), literal_dose(2.5, 1.0)])
    )]));
    let generated = values(&plan, &events_with(vec![], &[]));
    let explicit = values(
        &model_with(json!([])),
        &events_with(vec![dose_record(2.5, 2.0, 100)], &[]),
    );
    for (g, e) in generated.iter().zip(&explicit) {
        assert!(
            (g.1 - e.1).abs() <= 1e-12 * e.1.abs().max(1.0),
            "A({}): {} vs {}",
            g.0,
            g.1,
            e.1
        );
    }
}

#[test]
fn a_reset_and_a_dose_at_one_time_apply_in_priority_order() {
    let reset = json!({"delay": {"source": "literal", "value": 7.5}, "unit": {"symbol": "h"},
                       "action": {"kind": "reset", "compartments": "all"}});
    let build = |reset_priority: i32, dose_priority: i32| {
        let mut a = rule(
            "clear",
            json!({"kind": "state_start"}),
            json!([reset.clone()]),
        );
        a["priority"] = json!(reset_priority);
        let mut b = rule(
            "dose",
            json!({"kind": "state_start"}),
            json!([literal_dose(7.5, 20.0)]),
        );
        b["priority"] = json!(dose_priority);
        model_with(json!([a, b]))
    };
    let subject = events_with(vec![], &[]);
    let reset_first = values(&build(0, 1), &subject);
    let dose_first = values(&build(1, 0), &subject);
    let at_8 = |v: &[(f64, f64)]| v.iter().find(|p| p.0 == 8.0).unwrap().1;
    let (k, _) = rates(ETA);
    // Reset then dose: only the new 20 remains. Dose then reset: nothing remains.
    assert!((at_8(&reset_first) - 20.0 * math::exp(-k * 0.5)).abs() < 1e-6);
    assert!(at_8(&dose_first).abs() < 1e-12);
}

#[test]
fn two_rules_at_one_time_and_priority_are_refused_by_name() {
    let plan = model_with(json!([
        rule(
            "a",
            json!({"kind": "state_start"}),
            json!([literal_dose(7.5, 1.0)])
        ),
        rule(
            "b",
            json!({"kind": "state_start"}),
            json!([literal_dose(7.5, 2.0)])
        ),
    ]));
    let error = refused(&plan, &events_with(vec![], &[]));
    assert!(
        error.contains("share priority 0") && error.contains("rule b"),
        "{error}"
    );
}

#[test]
fn a_tie_with_a_supplied_record_is_refused_by_name() {
    let plan = model_with(json!([rule(
        "r",
        json!({"kind": "state_start"}),
        json!([literal_dose(8.0, 1.0)])
    )]));
    let error = refused(&plan, &events_with(vec![], &[]));
    assert!(
        error.contains("source row") && error.contains("is not declared"),
        "{error}"
    );
    assert!(
        error.contains("#194") || error.contains("issue #194"),
        "{error}"
    );
}

#[test]
fn an_event_after_the_last_record_is_not_applied() {
    let plan = model_with(json!([rule(
        "late",
        json!({"kind": "state_start"}),
        json!([literal_dose(500.0, 1.0)])
    )]));
    let with_rule = values(&plan, &events_with(vec![], &[]));
    let without = values(&model_with(json!([])), &events_with(vec![], &[]));
    for (g, e) in with_rule.iter().zip(&without) {
        assert_eq!(g.1.to_bits(), e.1.to_bits());
    }
}

#[test]
fn a_delay_that_evaluates_to_zero_or_less_is_refused_for_the_subject() {
    let mut model: Value = serde_json::from_slice(MODEL).unwrap();
    let scientific = &mut model["scientific_model"];
    scientific["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "DEL", "value": -1.0, "unit": {"symbol": "h"}, "domain": "real",
            "role": "structural"
        }));
    scientific["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "DEL_i", "unit": {"symbol": "h"}, "expression": {"op": "fixed", "id": "DEL"}
        }));
    scientific["model_events"][0]["events"][0]["delay"] =
        json!({"source": "individual", "id": "DEL_i"});
    let plan = load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let error = refused(&plan, &subject());
    assert!(error.contains("strictly after its trigger"), "{error}");
}

// ---- The independent oracle (`mantra_reference::model_events`) ----

use mantra_model::model_events::ModelEventRule;
use mantra_reference::model_events as oracle;

fn rules_of(rules: &Value) -> Vec<ModelEventRule> {
    serde_json::from_value(rules.clone()).unwrap()
}

#[test]
fn the_oracle_matches_the_engine_in_value_and_timing_derivatives() {
    let declared: Value =
        serde_json::from_slice::<Value>(MODEL).unwrap()["scientific_model"]["model_events"].clone();
    let rules = rules_of(&declared);
    let (k, tau) = rates(ETA);
    // TRES_i = 6 exp(ETA_T): value, d/dETA_T and d2/dETA_T2 are all tau.
    let individual = |id: &str| {
        assert_eq!(id, "TRES_i");
        oracle::Jet {
            value: tau,
            d1: tau,
            d2: tau,
        }
    };
    let subject = subject();
    let supplied: Vec<f64> = subject.events.iter().map(|r| r.time).collect();
    let no_anchors = |_: &mantra_model::clocks::TimeAnchor| Vec::new();
    let generated = oracle::schedule(
        &rules,
        &oracle::Inputs {
            state_start: 0.0,
            anchors: &no_anchors,
            individual: &individual,
            supplied: &supplied,
            last_record: 20.0,
        },
    )
    .unwrap();
    assert_eq!(generated.len(), 1);
    let plan = compile(MODEL);
    let rows = simulate_subject_with_second_order_sensitivities(
        &plan,
        &subject,
        &ETA,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let values = std::collections::BTreeMap::new();
    for row in rows {
        let t = row.prediction.time;
        let expected = oracle::decay(
            k,
            0.0,
            0.0,
            &[oracle::Supplied::Dose {
                time: 0.0,
                amount: 10.0,
            }],
            &generated,
            &values,
            t,
        );
        let got = row.prediction.prediction;
        assert!(
            (got - expected.value).abs() <= 2e-6 * expected.value,
            "value at {t}"
        );
        // The oracle's derivative is that of the dose term only (K is not moved here), which is
        // the engine's derivative in ETA_T because ETA_K enters nothing else in this direction.
        let g1 = row.eta_gradient[1];
        let g2 = row.eta_hessian[1][1];
        assert!(
            (g1 - expected.d1).abs() <= 2e-5 * (1.0 + expected.d1.abs()),
            "dA/dETA_T at {t}: {g1} against oracle {}",
            expected.d1
        );
        assert!(
            (g2 - expected.d2).abs() <= 2e-4 * (1.0 + expected.d2.abs()),
            "d2A/dETA_T2 at {t}: {g2} against oracle {}",
            expected.d2
        );
    }
}

#[test]
fn the_oracle_refuses_what_the_engine_refuses() {
    let rules = rules_of(&json!([
        rule(
            "a",
            json!({"kind": "state_start"}),
            json!([literal_dose(7.5, 1.0)])
        ),
        rule(
            "b",
            json!({"kind": "state_start"}),
            json!([literal_dose(7.5, 2.0)])
        ),
    ]));
    let individual = |_: &str| oracle::Jet::constant(1.0);
    let no_anchors = |_: &mantra_model::clocks::TimeAnchor| Vec::new();
    let error = oracle::schedule(
        &rules,
        &oracle::Inputs {
            state_start: 0.0,
            anchors: &no_anchors,
            individual: &individual,
            supplied: &[],
            last_record: 20.0,
        },
    )
    .unwrap_err();
    assert!(error.contains("one priority"), "{error}");
    let tied = oracle::schedule(
        &rules_of(&json!([rule(
            "a",
            json!({"kind": "state_start"}),
            json!([literal_dose(8.0, 1.0)])
        )])),
        &oracle::Inputs {
            state_start: 0.0,
            anchors: &no_anchors,
            individual: &individual,
            supplied: &[8.0],
            last_record: 20.0,
        },
    )
    .unwrap_err();
    assert!(tied.contains("ties with a supplied record"), "{tied}");
}

// ---- The `model_event_reached` leaf ----

const REACHED: &[u8] =
    include_bytes!("../../../validation/model_events/fixtures/reached.model.json");

/// `dA/dt = -k (1 + C H(t - tau)) A`, a dose of 10 at 0 and a rescue dose of 5 at `tau`:
/// `A = 10 exp(-k t)` before it and `(10 exp(-k tau) + 5) exp(-k (1 + C) (t - tau))` after.
fn reached_amount(t: f64, eta: [f64; 2]) -> f64 {
    let (k, tau) = rates(eta);
    if t < tau {
        10.0 * math::exp(-k * t)
    } else {
        (10.0 * math::exp(-k * tau) + 5.0) * math::exp(-k * 2.0 * (t - tau))
    }
}

#[test]
fn a_model_event_reached_switch_and_its_dose_share_one_exact_instant() {
    let plan = compile(REACHED);
    let subject = subject();
    let rows =
        simulate_subject_with_second_order_sensitivities(&plan, &subject, &ETA, integrator())
            .unwrap();
    assert_eq!(rows.len(), 7);
    for row in rows {
        let t = row.prediction.time;
        let exact = reached_amount(t, ETA);
        assert!(
            (row.prediction.prediction - exact).abs() <= 2e-6 * exact,
            "A({t}) = {} against {exact}",
            row.prediction.prediction
        );
        let h = 1e-5;
        for index in 0..2 {
            let fd = (reached_amount(t, shifted(ETA, index, h))
                - reached_amount(t, shifted(ETA, index, -h)))
                / (2.0 * h);
            let got = row.eta_gradient[index];
            assert!(
                (got - fd).abs() <= 5e-5 * (1.0 + fd.abs()),
                "dA/dETA[{index}] at {t}: {got} against {fd}"
            );
        }
        let h2 = 1e-3;
        let fd2 = (reached_amount(t, shifted(ETA, 1, h2)) - 2.0 * reached_amount(t, ETA)
            + reached_amount(t, shifted(ETA, 1, -h2)))
            / (h2 * h2);
        let got2 = row.eta_hessian[1][1];
        assert!(
            (got2 - fd2).abs() <= 5e-4 * (1.0 + fd2.abs()),
            "d2A/dETA_T2 at {t}: {got2} against {fd2}"
        );
    }
}

#[test]
fn a_reached_leaf_naming_nothing_is_refused_by_name() {
    let mut model: Value = serde_json::from_slice(REACHED).unwrap();
    let text = serde_json::to_string(&model)
        .unwrap()
        .replace("\"rule\":\"rescue\"", "\"rule\":\"nope\"");
    model = serde_json::from_str(&text).unwrap();
    let error = match load_model_package(&serde_json::to_vec(&model).unwrap()) {
        Err(error) => error.to_string(),
        Ok(loaded) => loaded.package.compile().unwrap_err().to_string(),
    };
    assert!(error.contains("no such rule is declared"), "{error}");
}

// ---- The entry-point sweep ----

/// Every public subject-level solve either takes the generated events into its result (equal to the
/// explicit table's, which here carries the same dose at the same time) or refuses a plan with
/// rules by name. None may run and ignore them.
#[test]
fn every_public_entry_point_carries_the_events_or_refuses_by_name() {
    let rules_plan = compile(MODEL);
    let (_, tau) = rates(ETA);
    // The explicit twin: the plan without rules and the rescue dose in the table at the same time.
    let mut twin_plan_model: Value = serde_json::from_slice(MODEL).unwrap();
    twin_plan_model["scientific_model"]["model_events"] = json!([]);
    let twin_plan = load_model_package(&serde_json::to_vec(&twin_plan_model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let twin_subject = events_with(vec![dose_record(tau, 5.0, 100)], &[]);

    sweep_entries(&rules_plan, &subject(), &twin_plan, &twin_subject, 2);
}

/// Every public subject-level solve run on `rules_plan` either equals the same solve of the
/// explicit twin, or refuses by name; at least `refusals` of them must refuse.
fn sweep_entries(
    rules_plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    twin_plan: &ExecutableModelPlan,
    twin_subject: &SubjectEvents,
    refusals: usize,
) {
    let policy = integrator();
    let eta = ETA.to_vec();
    let directions = vec![vec![1.0, 0.0], vec![0.0, 1.0]];

    type Run = Box<dyn Fn(&ExecutableModelPlan, &SubjectEvents) -> mantra_types::Result<Vec<f64>>>;
    let solve_policy = policy;
    let entries: Vec<(&str, Run)> = vec![
        (
            "simulate_subject",
            Box::new(move |p, s| {
                Ok(mantra_engine::simulate_subject(p, s, &ETA, solve_policy)?
                    .iter()
                    .map(|r| r.prediction)
                    .collect())
            }),
        ),
        (
            "simulate_subject_with_sensitivities",
            Box::new(move |p, s| {
                Ok(
                    mantra_engine::simulate_subject_with_sensitivities(p, s, &ETA, solve_policy)?
                        .iter()
                        .map(|r| r.prediction.prediction)
                        .collect(),
                )
            }),
        ),
        (
            "simulate_subject_with_second_order_sensitivities",
            Box::new(move |p, s| {
                Ok(
                    mantra_engine::simulate_subject_with_second_order_sensitivities(
                        p,
                        s,
                        &ETA,
                        solve_policy,
                    )?
                    .iter()
                    .map(|r| r.prediction.prediction)
                    .collect(),
                )
            }),
        ),
        (
            "simulate_subject_with_joint_second_order_sensitivities",
            Box::new(move |p, s| {
                Ok(
                    mantra_engine::simulate_subject_with_joint_second_order_sensitivities(
                        p,
                        s,
                        &ETA,
                        solve_policy,
                    )?
                    .iter()
                    .map(|r| r.prediction.prediction)
                    .collect(),
                )
            }),
        ),
        (
            "simulate_subject_with_joint_third_order_sensitivities",
            Box::new(move |p, s| {
                Ok(
                    mantra_engine::simulate_subject_with_joint_third_order_sensitivities(
                        p,
                        s,
                        &ETA,
                        GradingPolicy::Dense,
                        solve_policy,
                    )?
                    .iter()
                    .map(|r| r.prediction.prediction)
                    .collect(),
                )
            }),
        ),
        (
            "simulate_subject_with_directional_sensitivities",
            Box::new({
                let directions = directions.clone();
                move |p, s| {
                    Ok(
                        mantra_engine::simulate_subject_with_directional_sensitivities(
                            p,
                            s,
                            &ETA,
                            &directions,
                            solve_policy,
                        )?
                        .iter()
                        .map(|r| r.prediction.prediction)
                        .collect(),
                    )
                }
            }),
        ),
        // The checkpointed adjoint carries model events since #451. Its gradient includes the
        // generated dose's timing term, which the explicit twin's fixed dose lacks, so it is
        // checked against the dense gradient and central differences in `adjoint_events_clocks.rs`
        // instead of against the twin here.
        (
            "conditional_nll_directional_derivative",
            Box::new({
                let directions = directions.clone();
                move |p, s| {
                    mantra_engine::conditional_nll_directional_derivative(
                        p,
                        s,
                        &ETA,
                        &directions,
                        solve_policy,
                    )
                }
            }),
        ),
    ];
    let _ = eta;
    let mut refused_by_name = 0;
    for (name, run) in &entries {
        match run(rules_plan, subject) {
            Err(error) => {
                assert!(
                    error.to_string().contains("model-triggered events"),
                    "{name} failed without naming model-triggered events: {error}"
                );
                refused_by_name += 1;
            }
            Ok(with_rules) => {
                let explicit = run(twin_plan, twin_subject)
                    .unwrap_or_else(|e| panic!("{name}'s explicit twin failed: {e}"));
                assert_eq!(with_rules.len(), explicit.len(), "{name}");
                for (a, b) in with_rules.iter().zip(&explicit) {
                    assert!(
                        (a - b).abs() <= 1e-6 * (1.0 + b.abs()),
                        "{name} ran but ignored the generated events: {a} against the table's {b}"
                    );
                }
            }
        }
    }
    // The primitives that solve segments without a generated stop must be among the refusals.
    assert!(
        refused_by_name >= refusals,
        "only {refused_by_name} entry points refused"
    );
}

// ---- Thread invariance and the population objective ----

#[test]
fn a_population_objective_with_events_is_bitwise_thread_invariant() {
    use mantra_engine::evaluate_population;
    use mantra_model::RuntimePolicy;
    // Eight subjects: the fixture's records, each with its own rescue timing through the doses.
    let mut document: Value = serde_json::from_slice(EVENTS).unwrap();
    let template: Vec<Value> = document["records"].as_array().unwrap().clone();
    let mut records = Vec::new();
    for subject in 1..=8 {
        for (row, record) in template.iter().enumerate() {
            let mut record = record.clone();
            record["subject"] = json!(subject.to_string());
            record["source_row"] = json!(subject * 100 + row);
            if record["kind"] == "observation" {
                let value = record["value"].as_f64().unwrap();
                record["value"] = json!(value * (1.0 + 0.05 * subject as f64));
            }
            records.push(record);
        }
    }
    document["records"] = json!(records);
    let document: CanonicalEventDocument = serde_json::from_value(document).unwrap();
    let population = compile_event_document(&document).unwrap();
    let plan = compile(MODEL);
    let run = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            generic_ode_solver: integrator(),
            ..RuntimePolicy::default()
        };
        evaluate_population(&plan, &population, &policy).unwrap()
    };
    let one = run(1);
    let four = run(4);
    assert_eq!(
        one.objective.unwrap().to_bits(),
        four.objective.unwrap().to_bits()
    );
    assert_eq!(one.failed_subjects, 0);
    assert_eq!(one.evaluated_subjects, 8);
}

// ---- Orders three and four, jointly in the parameters and the effects ----

/// `d^n A / d ETA_T^n` of the rescue term `5 exp(-k (t - tau))` with `tau = TRES exp(ETA_T)`: with
/// `g = k tau` (every derivative of `g` in `ETA_T` is `g`) it is `5 exp(-k (t - tau))` times the
/// Touchard polynomial `T_n(g) = sum_m S(n, m) g^m`.
fn touchard(n: usize, g: f64) -> f64 {
    match n {
        1 => g,
        2 => g * g + g,
        3 => g.powi(3) + 3.0 * g * g + g,
        4 => g.powi(4) + 6.0 * g.powi(3) + 7.0 * g * g + g,
        _ => unreachable!(),
    }
}

#[test]
fn third_and_fourth_order_timing_derivatives_are_exact() {
    let plan = compile(MODEL);
    let rows = mantra_engine::simulate_subject_with_joint_higher_order_sensitivities(
        &plan,
        &subject(),
        &ETA,
        GradingPolicy::Dense,
        integrator(),
    )
    .unwrap();
    let (k, tau) = rates(ETA);
    // The joint coordinate is [fixed log coordinates; eta]: K, TRES, then ETA_K, ETA_T.
    let e = 3;
    for row in rows {
        let t = row.prediction.time;
        if t < tau {
            for n in [3usize, 4] {
                let got = if n == 3 {
                    row.dual.d3[[e, e, e]]
                } else {
                    row.dual.d4[[e, e, e, e]]
                };
                assert_eq!(got, 0.0, "d{n}A/dETA_T{n} before the dose at {t}");
            }
            continue;
        }
        let f = 5.0 * math::exp(-k * (t - tau));
        let g = k * tau;
        let third = f * touchard(3, g);
        let fourth = f * touchard(4, g);
        let got3 = row.dual.d3[[e, e, e]];
        let got4 = row.dual.d4[[e, e, e, e]];
        assert!(
            (got3 - third).abs() <= 1e-4 * (1.0 + third.abs()),
            "d3A/dETA_T3 at {t}: {got3} against {third}"
        );
        assert!(
            (got4 - fourth).abs() <= 5e-4 * (1.0 + fourth.abs()),
            "d4A/dETA_T4 at {t}: {got4} against {fourth}"
        );
    }
}

// ---- Group-level random effects (stage 3) ----

/// The rescue model with one group-level effect `KAPPA_SITE` added to the rescue time, `tau = TRES
/// exp(ETA_T + KAPPA_SITE)`: every subject of a site shares the draw, the schedule is resolved with
/// it, and its derivative joins the joint `[fixed_log; residual_log; eta; group]` coordinate.
fn group_plan() -> ExecutableModelPlan {
    let mut model: Value = serde_json::from_slice(MODEL).unwrap();
    let scientific = &mut model["scientific_model"];
    scientific["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "IOG_SITE", "effects": ["KAPPA_SITE"], "covariance": [[0.04]],
            "level": {"group": {"covariate": "SITE", "parent": null}}
        }));
    let individuals = scientific["individual_parameters"].as_array_mut().unwrap();
    for individual in individuals.iter_mut() {
        if individual["id"] == "TRES_i" {
            individual["expression"] = json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "TRES"},
                {"op": "exp", "arg": {"op": "add", "args": [
                    {"op": "random_effect", "id": "ETA_T"},
                    {"op": "random_effect", "id": "KAPPA_SITE"}]}}]});
        }
    }
    load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

#[test]
fn a_group_effect_moves_the_generated_time_and_its_gradient_is_exact() {
    use mantra_engine::{conditional_nll_with_group, simulate_subject_with_group};
    let plan = group_plan();
    let subject = subject();
    let kappa = 0.15;
    let tau = 6.0 * math::exp(ETA[1] + kappa);
    let (k, _) = rates(ETA);
    let predictions =
        simulate_subject_with_group(&plan, &subject, &ETA, &[kappa], integrator()).unwrap();
    for prediction in &predictions {
        let t = prediction.time;
        let mut exact = 10.0 * math::exp(-k * t);
        if t >= tau {
            exact += 5.0 * math::exp(-k * (t - tau));
        }
        assert!(
            (prediction.prediction - exact).abs() <= 2e-6 * exact,
            "A({t}) = {} against {exact}",
            prediction.prediction
        );
    }
    // The joint gradient in the group coordinate against central differences of the value.
    let (_, gradient, _) = mantra_engine::conditional_nll_with_group_joint_gradient_hessian(
        &plan,
        &subject,
        &ETA,
        &[kappa],
        integrator(),
    )
    .unwrap();
    let last = gradient.len() - 1;
    let h = 1e-5;
    let up = conditional_nll_with_group(&plan, &subject, &ETA, &[kappa + h], integrator()).unwrap();
    let down =
        conditional_nll_with_group(&plan, &subject, &ETA, &[kappa - h], integrator()).unwrap();
    let fd = (up - down) / (2.0 * h);
    assert!(
        (gradient[last] - fd).abs() <= 1e-4 * (1.0 + fd.abs()),
        "d nll / d KAPPA_SITE: {} against {fd}",
        gradient[last]
    );
}

// ---- Occasion-level random effects (stage 3) ----

/// The rescue model with an occasion-level effect on the rescue time: `tau = TRES exp(ETA_T +
/// KAPPA_T)`, a new occasion at each dose, and a rule that follows every dose with a 5 mg rescue
/// dose `tau` hours later (each under its own dose's occasion).
fn occasion_plan() -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&occasion_model()).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn occasion_model() -> Value {
    let mut model: Value = serde_json::from_slice(MODEL).unwrap();
    let scientific = &mut model["scientific_model"];
    scientific["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "IOV", "effects": ["KAPPA_T"], "covariance": [[0.04]],
            "level": {"occasion": {"trigger": {"kind": "dose"},
                                   "sharing": {"mode": "independent"},
                                   "before_first_boundary": "own_occasion"}}
        }));
    for individual in scientific["individual_parameters"].as_array_mut().unwrap() {
        if individual["id"] == "TRES_i" {
            individual["expression"] = json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "TRES"},
                {"op": "exp", "arg": {"op": "add", "args": [
                    {"op": "random_effect", "id": "ETA_T"},
                    {"op": "random_effect", "id": "KAPPA_T"}]}}]});
        }
    }
    scientific["model_events"] = json!([{
        "id": "rescue",
        "trigger": {"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                    "select": "each"},
        "events": [{"delay": {"source": "individual", "id": "TRES_i"}, "unit": {"symbol": "h"},
                    "action": {"kind": "dose", "administration": "iv",
                               "amount": {"source": "literal", "value": 5.0}}}]
    }]);
    model
}

fn occasion_subject() -> SubjectEvents {
    let mut document: Value = serde_json::from_slice(EVENTS).unwrap();
    let mut records = vec![dose_record(0.0, 10.0, 0), dose_record(12.0, 10.0, 100)];
    for (row, time) in [1.0, 3.0, 5.0, 8.0, 14.0, 16.0, 20.0, 24.0]
        .iter()
        .enumerate()
    {
        records.push(
            json!({"subject": "1", "time": time, "order": 1, "source_row": row + 1,
                            "kind": "observation", "value": 5.0}),
        );
    }
    document["records"] = json!(records);
    let document: CanonicalEventDocument = serde_json::from_value(document).unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

/// `A(t)` for the two occasions' doses and their rescues under `latent = [ETA_K, ETA_T, KAPPA_1,
/// KAPPA_2]`.
fn occasion_amount(t: f64, latent: [f64; 4]) -> f64 {
    let k = 0.3 * math::exp(latent[0]);
    let tau = |kappa: f64| 6.0 * math::exp(latent[1] + kappa);
    let doses = [
        (0.0, 10.0),
        (12.0, 10.0),
        (tau(latent[2]), 5.0),
        (12.0 + tau(latent[3]), 5.0),
    ];
    doses
        .iter()
        .filter(|(at, _)| *at <= t)
        .map(|(at, a)| a * math::exp(-k * (t - at)))
        .sum()
}

#[test]
fn an_occasion_effect_moves_each_occasions_generated_dose_and_the_derivatives_are_exact() {
    use mantra_engine::occasion_execution::{
        simulate_subject_occasion_aware,
        simulate_subject_occasion_aware_with_second_order_sensitivities,
    };
    use mantra_engine::occasions::build_subject_schedule;
    let plan = occasion_plan();
    let subject = occasion_subject();
    let schedule = build_subject_schedule(
        plan.occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        &subject,
    )
    .unwrap();
    assert_eq!(schedule.group_count(), 2);
    let latent = [0.1, 0.1, 0.1, -0.2];
    let predictions =
        simulate_subject_occasion_aware(&plan, &subject, &schedule, &latent, integrator()).unwrap();
    for prediction in &predictions {
        let exact = occasion_amount(prediction.time, latent);
        assert!(
            (prediction.prediction - exact).abs() <= 2e-6 * exact,
            "A({}) = {} against {exact}",
            prediction.time,
            prediction.prediction
        );
    }
    let rows = simulate_subject_occasion_aware_with_second_order_sensitivities(
        &plan,
        &subject,
        &schedule,
        &latent,
        integrator(),
    )
    .unwrap();
    assert_eq!(rows.len(), predictions.len());
    for row in rows {
        let t = row.prediction.time;
        let h = 1e-5;
        for index in 0..4 {
            let mut up = latent;
            up[index] += h;
            let mut down = latent;
            down[index] -= h;
            let fd = (occasion_amount(t, up) - occasion_amount(t, down)) / (2.0 * h);
            let got = row.eta_gradient[index];
            assert!(
                (got - fd).abs() <= 5e-5 * (1.0 + fd.abs()),
                "dA/dlatent[{index}] at {t}: {got} against {fd}"
            );
        }
        // The occasion-2 timing's second derivative and its mixed derivative with the rate.
        let h2 = 1e-3;
        let mut up = latent;
        up[3] += h2;
        let mut down = latent;
        down[3] -= h2;
        let fd2 = (occasion_amount(t, up) - 2.0 * occasion_amount(t, latent)
            + occasion_amount(t, down))
            / (h2 * h2);
        assert!(
            (row.eta_hessian[3][3] - fd2).abs() <= 5e-4 * (1.0 + fd2.abs()),
            "d2A/dKAPPA_2^2 at {t}: {} against {fd2}",
            row.eta_hessian[3][3]
        );
    }
}

// ---- Period-level random effects nested in occasions (stage 3) ----

#[test]
fn a_period_effect_moves_each_periods_generated_dose_and_the_derivatives_are_exact() {
    use mantra_engine::occasion_execution::simulate_subject_occasion_aware_with_second_order_sensitivities_and_period;
    use mantra_engine::occasions::{build_subject_period_schedule, build_subject_schedule};
    let mut model: Value = serde_json::from_slice(MODEL).unwrap();
    let scientific = &mut model["scientific_model"];
    scientific["random_effects"]
        .as_array_mut()
        .unwrap()
        .extend([
            json!({"id": "IOV", "effects": ["KAPPA_O"], "covariance": [[0.04]],
               "level": {"occasion": {"trigger": {"every_nth": 2, "kind": "dose"},
                                      "sharing": {"mode": "independent"},
                                      "before_first_boundary": "own_occasion"}}}),
            json!({"id": "IOP", "effects": ["KAPPA_P"], "covariance": [[0.04]],
               "level": {"period": {"trigger": {"kind": "dose"},
                                    "sharing": {"mode": "independent"},
                                    "before_first_boundary": "own_occasion"}}}),
        ]);
    for individual in scientific["individual_parameters"].as_array_mut().unwrap() {
        if individual["id"] == "TRES_i" {
            individual["expression"] = json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "TRES"},
                {"op": "exp", "arg": {"op": "add", "args": [
                    {"op": "random_effect", "id": "ETA_T"},
                    {"op": "random_effect", "id": "KAPPA_O"},
                    {"op": "random_effect", "id": "KAPPA_P"}]}}]});
        }
    }
    scientific["model_events"] = json!([{
        "id": "rescue",
        "trigger": {"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                    "select": "each"},
        "events": [{"delay": {"source": "individual", "id": "TRES_i"}, "unit": {"symbol": "h"},
                    "action": {"kind": "dose", "administration": "iv",
                               "amount": {"source": "literal", "value": 5.0}}}]
    }]);
    let plan = load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let subject = occasion_subject();
    let schedule = build_subject_schedule(
        plan.occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        &subject,
    )
    .unwrap();
    let periods = build_subject_period_schedule(
        &schedule,
        &plan.period_block.as_ref().unwrap().rule,
        &subject,
    )
    .unwrap();
    assert_eq!(schedule.group_count(), 1);
    assert_eq!(periods.group_count(), 2);
    // [ETA_K, ETA_T, KAPPA_O, KAPPA_P1, KAPPA_P2]
    let amount = |t: f64, l: [f64; 5]| -> f64 {
        let k = 0.3 * math::exp(l[0]);
        let tau = |p: f64| 6.0 * math::exp(l[1] + l[2] + p);
        [
            (0.0, 10.0),
            (12.0, 10.0),
            (tau(l[3]), 5.0),
            (12.0 + tau(l[4]), 5.0),
        ]
        .iter()
        .filter(|(at, _)| *at <= t)
        .map(|(at, a)| a * math::exp(-k * (t - at)))
        .sum()
    };
    let latent = [0.1, 0.1, 0.05, 0.1, -0.2];
    let rows = simulate_subject_occasion_aware_with_second_order_sensitivities_and_period(
        &plan,
        &subject,
        &schedule,
        Some(&periods),
        &latent,
        integrator(),
    )
    .unwrap();
    for row in rows {
        let t = row.prediction.time;
        let exact = amount(t, latent);
        assert!(
            (row.prediction.prediction - exact).abs() <= 2e-6 * exact,
            "A({t}) = {} against {exact}",
            row.prediction.prediction
        );
        let h = 1e-5;
        for index in 0..5 {
            let mut up = latent;
            up[index] += h;
            let mut down = latent;
            down[index] -= h;
            let fd = (amount(t, up) - amount(t, down)) / (2.0 * h);
            let got = row.eta_gradient[index];
            assert!(
                (got - fd).abs() <= 5e-5 * (1.0 + fd.abs()),
                "dA/dlatent[{index}] at {t}: {got} against {fd}"
            );
        }
    }
}

// ---- The occasion-aware entry-point sweep ----

/// An occasion-aware entry either carries the generated events or refuses a plan with rules by
/// name. None may run and ignore them: its result must change when the rule's events are moved
/// beyond the last record (which removes them), and must be finite.
#[test]
fn every_occasion_aware_entry_point_carries_the_events_or_refuses_by_name() {
    use mantra_engine::occasion_execution as occ;
    use mantra_engine::occasions::build_subject_schedule;
    let with_events = occasion_plan();
    let removed = {
        let mut model: Value = serde_json::from_slice(MODEL).unwrap();
        // The same model with the rescue time moved far past the last record.
        let scientific = &mut model["scientific_model"];
        scientific["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "id": "IOV", "effects": ["KAPPA_T"], "covariance": [[0.04]],
                "level": {"occasion": {"trigger": {"kind": "dose"},
                                       "sharing": {"mode": "independent"},
                                       "before_first_boundary": "own_occasion"}}
            }));
        for parameter in scientific["parameters"].as_array_mut().unwrap() {
            if parameter["id"] == "TRES" {
                parameter["value"] = json!(900.0);
            }
        }
        for individual in scientific["individual_parameters"].as_array_mut().unwrap() {
            if individual["id"] == "TRES_i" {
                individual["expression"] = json!({"op": "multiply", "args": [
                    {"op": "fixed", "id": "TRES"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_T"},
                        {"op": "random_effect", "id": "KAPPA_T"}]}}]});
            }
        }
        scientific["model_events"] = json!([{
            "id": "rescue",
            "trigger": {"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                        "select": "each"},
            "events": [{"delay": {"source": "individual", "id": "TRES_i"},
                        "unit": {"symbol": "h"},
                        "action": {"kind": "dose", "administration": "iv",
                                   "amount": {"source": "literal", "value": 5.0}}}]
        }]);
        load_model_package(&serde_json::to_vec(&model).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    };
    let subject = occasion_subject();
    let schedule = build_subject_schedule(
        with_events
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        &subject,
    )
    .unwrap();
    let latent = [0.1, 0.1, 0.1, -0.2];
    let solver = integrator();
    type Run = Box<
        dyn Fn(
            &ExecutableModelPlan,
            &mantra_engine::occasions::SubjectOccasionSchedule,
        ) -> mantra_types::Result<Vec<f64>>,
    >;
    let subject_for = subject.clone();
    let entries: Vec<(&str, Run)> = vec![
        (
            "simulate_subject_occasion_aware",
            Box::new({
                let subject = subject_for.clone();
                move |p, s| {
                    Ok(
                        occ::simulate_subject_occasion_aware(p, &subject, s, &latent, solver)?
                            .iter()
                            .map(|r| r.prediction)
                            .collect(),
                    )
                }
            }),
        ),
        (
            "simulate_subject_occasion_aware_with_second_order_sensitivities",
            Box::new({
                let subject = subject_for.clone();
                move |p, s| {
                    Ok(
                        occ::simulate_subject_occasion_aware_with_second_order_sensitivities(
                            p, &subject, s, &latent, solver,
                        )?
                        .iter()
                        .flat_map(|r| {
                            std::iter::once(r.prediction.prediction)
                                .chain(r.eta_gradient.iter().copied())
                        })
                        .collect(),
                    )
                }
            }),
        ),
        (
            "simulate_subject_occasion_aware_with_joint_sensitivities",
            Box::new({
                let subject = subject_for.clone();
                move |p, s| {
                    Ok(
                        occ::simulate_subject_occasion_aware_with_joint_sensitivities(
                            p, &subject, s, &latent, solver,
                        )?
                        .iter()
                        .map(|r| r.prediction.prediction)
                        .collect(),
                    )
                }
            }),
        ),
        (
            "conditional_nll_occasion_aware_joint_gradient_hessian",
            Box::new({
                let subject = subject_for.clone();
                move |p, s| {
                    let (value, gradient, _) =
                        occ::conditional_nll_occasion_aware_joint_gradient_hessian(
                            p, &subject, s, &latent, solver,
                        )?;
                    Ok(std::iter::once(value).chain(gradient).collect())
                }
            }),
        ),
        (
            "evaluate_subject_occasion_aware_laplace",
            Box::new({
                let subject = subject_for.clone();
                move |p, s| {
                    let result = occ::evaluate_subject_occasion_aware_laplace(
                        p, &subject, s, 1e-8, 50, solver,
                    )?;
                    Ok(vec![result.laplace_nll])
                }
            }),
        ),
    ];
    let mut carried = 0;
    for (name, run) in &entries {
        let with = run(&with_events, &schedule);
        let without = run(&removed, &schedule);
        match (with, without) {
            (Err(error), _) => {
                assert!(
                    error.to_string().contains("model-triggered events"),
                    "{name} failed without naming model-triggered events: {error}"
                );
            }
            (Ok(with), Ok(without)) => {
                assert!(with.iter().all(|v| v.is_finite()), "{name}: {with:?}");
                assert_eq!(with.len(), without.len(), "{name}");
                let moved = with
                    .iter()
                    .zip(&without)
                    .any(|(a, b)| (a - b).abs() > 1e-6 * (1.0 + b.abs()));
                assert!(moved, "{name} ran and ignored the generated events");
                carried += 1;
            }
            (Ok(_), Err(error)) => panic!("{name}: the removed twin failed: {error}"),
        }
    }
    assert!(
        carried >= 3,
        "only {carried} occasion-aware entries carry events"
    );
}

/// Issue #326: block elimination's truncated scope carries a generated event inside its root
/// occasion's window (each rescue here falls 6 h after its own occasion's dose), and refuses by
/// name one applied after its root occasion left the window while it moves with that occasion's
/// effect (a rescue 15 h after a dose lands in the next dose's occasion).
#[test]
fn block_elimination_carries_events_in_their_window_and_refuses_one_that_left_it() {
    use mantra_engine::block_elimination::{
        evaluate_subject_occasion_aware_block_elimination, BlockSearchDirection,
    };
    use mantra_engine::occasions::build_subject_schedule;
    let subject = occasion_subject();
    let evaluate = |plan: &ExecutableModelPlan| {
        let schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        evaluate_subject_occasion_aware_block_elimination(
            plan,
            &subject,
            &schedule,
            None,
            BlockSearchDirection::TruncatedHessian,
            1e-8,
            50,
            integrator(),
        )
    };
    let within = evaluate(&occasion_plan()).unwrap();
    assert!(within.laplace_nll.is_finite());
    let mut model = occasion_model();
    model["scientific_model"]["parameters"][1]["value"] = json!(15.0);
    let late = load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let error = evaluate(&late)
        .err()
        .map(|e| e.to_string())
        .expect("a rescue whose root left the window was carried");
    assert!(
        error.contains("left a truncated derivative scope's window"),
        "{error}"
    );
}

// ---- Threshold triggers (stage 4) ----

const THRESHOLD: &[u8] =
    include_bytes!("../../../validation/model_events/fixtures/threshold.model.json");

fn threshold_subject() -> SubjectEvents {
    let mut records = vec![dose_record(0.0, 100.0, 0)];
    for (row, time) in [
        1.0, 2.0, 3.5, 5.0, 6.5, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0,
    ]
    .iter()
    .enumerate()
    {
        records.push(
            json!({"subject": "1", "time": time, "order": 1, "source_row": row + 1,
                            "kind": "observation", "value": 5.0}),
        );
    }
    let mut document: Value = serde_json::from_slice(EVENTS).unwrap();
    document["records"] = json!(records);
    let document: CanonicalEventDocument = serde_json::from_value(document).unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

/// `dA/dt = -k A`, 100 at 0 and a 60 mg dose each time `A` falls to 20: the crossings are at
/// `ln(5)/k` and every `ln(4)/k` after it, and `A = 80 exp(-k (t - t_n))` after the `n`th.
fn threshold_amount(t: f64, eta_k: f64) -> f64 {
    let k = 0.3 * math::exp(eta_k);
    let first = math::ln(5.0) / k;
    if t < first {
        return 100.0 * math::exp(-k * t);
    }
    let period = math::ln(4.0) / k;
    let n = ((t - first) / period).floor();
    80.0 * math::exp(-k * (t - first - n * period))
}

#[test]
fn a_threshold_crossing_is_located_and_its_derivatives_are_exact() {
    let plan = compile(THRESHOLD);
    let subject = threshold_subject();
    let rows =
        simulate_subject_with_second_order_sensitivities(&plan, &subject, &ETA, integrator())
            .unwrap();
    assert_eq!(rows.len(), 12);
    for row in rows {
        let t = row.prediction.time;
        let exact = threshold_amount(t, ETA[0]);
        assert!(
            (row.prediction.prediction - exact).abs() <= 1e-5 * exact,
            "A({t}) = {} against {exact}",
            row.prediction.prediction
        );
        let h = 1e-5;
        let fd = (threshold_amount(t, ETA[0] + h) - threshold_amount(t, ETA[0] - h)) / (2.0 * h);
        let got = row.eta_gradient[0];
        assert!(
            (got - fd).abs() <= 1e-4 * (1.0 + fd.abs()),
            "dA/dETA_K at {t}: {got} against {fd}"
        );
        let h2 = 1e-3;
        let fd2 = (threshold_amount(t, ETA[0] + h2) - 2.0 * threshold_amount(t, ETA[0])
            + threshold_amount(t, ETA[0] - h2))
            / (h2 * h2);
        assert!(
            (row.eta_hessian[0][0] - fd2).abs() <= 5e-4 * (1.0 + fd2.abs()),
            "d2A/dETA_K2 at {t}: {} against {fd2}",
            row.eta_hessian[0][0]
        );
        // ETA_T moves nothing here.
        assert_eq!(row.eta_gradient[1], 0.0);
    }
}

fn threshold_variant(change: impl FnOnce(&mut Value)) -> ExecutableModelPlan {
    let mut model: Value = serde_json::from_slice(THRESHOLD).unwrap();
    change(&mut model["scientific_model"]["model_events"][0]);
    load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn located_times(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Vec<f64> {
    let population = mantra_data::SegmentedPopulation {
        subjects: vec![subject.clone()],
        ..population_shell()
    };
    let at_eta = std::iter::once(("1".to_string(), ETA.to_vec())).collect();
    let trace = mantra_engine::model_events::trace_population(plan, &population, &at_eta).unwrap();
    assert_eq!(
        trace.subjects[0].status, "resolved",
        "{:?}",
        trace.subjects[0].refusal
    );
    // The events the solve applies; one after the last record is traced as beyond the horizon.
    trace.subjects[0]
        .events
        .iter()
        .filter(|e| e.status == mantra_engine::model_events::GeneratedStatus::Applied)
        .map(|e| e.time)
        .collect()
}

fn population_shell() -> mantra_data::SegmentedPopulation {
    let document: CanonicalEventDocument = serde_json::from_slice(EVENTS).unwrap();
    compile_event_document(&document).unwrap()
}

#[test]
fn the_located_crossings_equal_the_oracles_closed_form() {
    let subject = threshold_subject();
    let (k, _) = rates(ETA);
    for (delay, hysteresis) in [(0.0, 0.0), (3.0, 0.0), (3.0, 10.0), (3.0, 100.0)] {
        let plan = threshold_variant(|rule| {
            rule["events"][0]["delay"] = json!({"source": "literal", "value": delay});
            if hysteresis > 0.0 {
                rule["trigger"]["hysteresis"] = json!(hysteresis);
            }
        });
        // The rule's event times are the crossings plus the delay.
        let events = located_times(&plan, &subject);
        let firings = mantra_reference::model_events::threshold_decay_firings(
            k,
            (0.0, 100.0),
            20.0,
            60.0,
            delay,
            hysteresis,
            20.0,
        );
        let expected: Vec<f64> = firings
            .iter()
            .map(|t| t + delay)
            .filter(|t| *t <= 20.0)
            .collect();
        assert_eq!(
            events.len(),
            expected.len(),
            "delay {delay}, hysteresis {hysteresis}: {events:?} against {expected:?}"
        );
        for (got, want) in events.iter().zip(&expected) {
            assert!(
                (got - want).abs() <= 1e-7,
                "delay {delay}, hysteresis {hysteresis}: {got} against {want}"
            );
        }
    }
}

/// Issue #326: each decision round stops at the crossings found before it, and the solve may reach
/// such a stop a rounding short of the threshold. The round then saw no sign change there and
/// refused the subject ("a crossing located in an earlier round was not found again"); a segment
/// that begins at a known crossing is that crossing. Found by a scan of 16 800 points of the
/// decision study's threshold model, three of which failed; this is one of them.
#[test]
fn a_known_crossing_reached_a_rounding_short_of_the_threshold_is_found_again() {
    let mut model: Value = serde_json::from_slice(THRESHOLD).unwrap();
    let science = &mut model["scientific_model"];
    science["parameters"][0]["value"] = json!(0.42);
    science["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "LEV", "value": 12.0, "unit": {"symbol": "mg"},
                     "domain": "positive", "role": "structural"}));
    science["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "LEV_i", "unit": {"symbol": "mg"},
                     "expression": {"op": "multiply", "args": [
                         {"op": "fixed", "id": "LEV"},
                         {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_T"}}]}}));
    science["model_events"][0]["trigger"]["threshold"] =
        json!({"source": "individual", "id": "LEV_i"});
    let plan = load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let mut records = vec![dose_record(0.0, 100.0, 0)];
    for (row, time) in [
        0.5, 1.0, 2.0, 3.0, 4.5, 6.5, 8.5, 11.0, 13.5, 16.0, 19.0, 23.0,
    ]
    .iter()
    .enumerate()
    {
        records.push(
            json!({"subject": "1", "time": time, "order": 1, "source_row": row + 1,
                            "kind": "observation", "value": 5.0}),
        );
    }
    let mut document: Value = serde_json::from_slice(EVENTS).unwrap();
    document["records"] = json!(records);
    let document: CanonicalEventDocument = serde_json::from_value(document).unwrap();
    let subject = compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0);
    let rows = simulate_subject(
        &plan,
        &subject,
        &[-0.372, -0.344],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    assert_eq!(rows.len(), 12);
}

/// Issue #326: a crossing located a rounding after an observation (here at 1.0000000000000002 h,
/// against a record at 1 h) cannot be ordered with the record by the decision solve, whose
/// accuracy is far coarser; the second-order solve was left a segment of no length and failed with
/// the integrator's own words. It is a tie with the record, refused by name in every carrier. The
/// point is the one a grazing fit's mode search reached (`validation/model_events`, "Grazing").
#[test]
fn a_crossing_within_the_solves_accuracy_of_a_record_ties_with_it() {
    let mut model: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/model_events/fixtures/threshold_rising.model.json"
    ))
    .unwrap();
    let science = &mut model["scientific_model"];
    science["parameters"] = json!([
        {"id": "KA", "value": 1.1998847200842828, "unit": {"symbol": "1/h"},
         "domain": "positive", "role": "structural"},
        {"id": "KE", "value": 0.30001335742159296, "unit": {"symbol": "1/h"},
         "domain": "positive", "role": "structural"},
        {"id": "LEV", "value": 60.03779038385385, "unit": {"symbol": "mg"},
         "domain": "positive", "role": "structural"},
        {"id": "SIGMA_PROP", "value": 0.10001242677604906, "unit": {"symbol": "1"},
         "domain": "nonnegative", "role": "residual"}]);
    science["random_effects"] =
        json!([{"id": "IIV", "effects": ["ETA_K"], "covariance": [[0.04]]}]);
    science["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "LEV_i", "unit": {"symbol": "mg"},
                     "expression": {"op": "fixed", "id": "LEV"}}));
    science["model_events"][0]["trigger"]["threshold"] =
        json!({"source": "individual", "id": "LEV_i"});
    let plan = load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let mut records = vec![
        json!({"subject": "1", "time": 0.0, "order": 0, "source_row": 0,
                                  "kind": "dose", "administration": "extravascular",
                                  "amount": 100.0}),
    ];
    for (row, time) in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0]
        .iter()
        .enumerate()
    {
        records.push(
            json!({"subject": "1", "time": time, "order": 1, "source_row": row + 1,
                            "kind": "observation", "value": 30.0}),
        );
    }
    let mut document: Value = serde_json::from_slice(EVENTS).unwrap();
    document["records"] = json!(records);
    let document: CanonicalEventDocument = serde_json::from_value(document).unwrap();
    let subject = compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0);
    let eta = [-0.1496994882154251];
    let errors = [
        simulate_subject(&plan, &subject, &eta, GenericOdeSolverPolicy::default()).map(|_| ()),
        simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .map(|_| ()),
        simulate_subject_with_second_order_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .map(|_| ()),
    ];
    for error in errors {
        let error = error.unwrap_err().to_string();
        assert!(
            error.contains("ties with the record") && error.contains("source row 2"),
            "{error}"
        );
    }
}

/// Issue #326: a group's effects are constant over each member, so a threshold whose level moves
/// with a group-level effect is located on the member's one flow: `L = 20 exp(KAPPA_SITE)`, the
/// crossings at `ln(100 / L) / k` and every `ln((L + 60) / L) / k` after it, and the gradient in
/// the group coordinate equals central differences of the objective.
#[test]
fn a_threshold_level_that_moves_with_a_group_effect_is_located_and_differentiated() {
    use mantra_engine::{conditional_nll_with_group, simulate_subject_with_group};
    let mut model: Value = serde_json::from_slice(THRESHOLD).unwrap();
    let science = &mut model["scientific_model"];
    science["random_effects"].as_array_mut().unwrap().push(
        json!({"id": "IOG_SITE", "effects": ["KAPPA_SITE"], "covariance": [[0.04]],
                     "level": {"group": {"covariate": "SITE", "parent": null}}}),
    );
    science["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "LEV_i", "unit": {"symbol": "mg"},
                     "expression": {"op": "multiply", "args": [{"op": "constant", "value": 20.0},
                         {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_SITE"}}]}}));
    science["model_events"][0]["trigger"]["threshold"] =
        json!({"source": "individual", "id": "LEV_i"});
    let plan = load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let subject = threshold_subject();
    let kappa = 0.2;
    let amount = |t: f64, kappa: f64| {
        let k = 0.3 * math::exp(ETA[0]);
        let level = 20.0 * math::exp(kappa);
        let first = math::ln(100.0 / level) / k;
        if t < first {
            return 100.0 * math::exp(-k * t);
        }
        let period = math::ln((level + 60.0) / level) / k;
        let n = ((t - first) / period).floor();
        (level + 60.0) * math::exp(-k * (t - first - n * period))
    };
    let predictions =
        simulate_subject_with_group(&plan, &subject, &ETA, &[kappa], integrator()).unwrap();
    for prediction in &predictions {
        let exact = amount(prediction.time, kappa);
        assert!(
            (prediction.prediction - exact).abs() <= 1e-5 * exact,
            "A({}) = {} against {exact}",
            prediction.time,
            prediction.prediction
        );
    }
    let (_, gradient, _) = mantra_engine::conditional_nll_with_group_joint_gradient_hessian(
        &plan,
        &subject,
        &ETA,
        &[kappa],
        integrator(),
    )
    .unwrap();
    let h = 1e-5;
    let up = conditional_nll_with_group(&plan, &subject, &ETA, &[kappa + h], integrator()).unwrap();
    let down =
        conditional_nll_with_group(&plan, &subject, &ETA, &[kappa - h], integrator()).unwrap();
    let fd = (up - down) / (2.0 * h);
    let got = gradient[gradient.len() - 1];
    assert!(
        (got - fd).abs() <= 1e-4 * (1.0 + fd.abs()),
        "d nll / d KAPPA_SITE: {got} against {fd}"
    );
}

/// Issue #326: an occasion's effects change along a subject's flow, so a threshold whose level moves
/// with an occasion-level effect is located in the phase in force where it falls: `L_j = 20
/// exp(KAPPA_j)` in occasion `j` (a dose of 100 opens each), a 60 mg rescue each time `A` falls to
/// the level in force, against the piecewise closed form, with its derivatives in every latent
/// coordinate, the level's included, against central differences of the closed form.
#[test]
fn a_threshold_level_that_moves_with_an_occasion_effect_is_located_in_each_occasion() {
    use mantra_engine::occasion_execution::{
        simulate_subject_occasion_aware,
        simulate_subject_occasion_aware_with_second_order_sensitivities,
    };
    use mantra_engine::occasions::build_subject_schedule;
    let mut model: Value = serde_json::from_slice(THRESHOLD).unwrap();
    let science = &mut model["scientific_model"];
    science["random_effects"].as_array_mut().unwrap().push(
        json!({"id": "IOV", "effects": ["KAPPA_L"], "covariance": [[0.04]],
                     "level": {"occasion": {"trigger": {"kind": "dose"},
                                            "sharing": {"mode": "independent"},
                                            "before_first_boundary": "own_occasion"}}}),
    );
    science["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "LEV_i", "unit": {"symbol": "mg"},
                     "expression": {"op": "multiply", "args": [{"op": "constant", "value": 20.0},
                         {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_L"}}]}}));
    science["model_events"][0]["trigger"]["threshold"] =
        json!({"source": "individual", "id": "LEV_i"});
    let plan = load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let mut records = vec![dose_record(0.0, 100.0, 0), dose_record(24.0, 100.0, 100)];
    for (row, time) in [
        2.0, 4.0, 9.0, 14.0, 19.0, 23.0, 26.0, 30.0, 35.0, 40.0, 46.0,
    ]
    .iter()
    .enumerate()
    {
        records.push(
            json!({"subject": "1", "time": time, "order": 1, "source_row": row + 1,
                            "kind": "observation", "value": 5.0}),
        );
    }
    let mut document: Value = serde_json::from_slice(EVENTS).unwrap();
    document["records"] = json!(records);
    let document: CanonicalEventDocument = serde_json::from_value(document).unwrap();
    let subject = compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0);
    let schedule = build_subject_schedule(
        plan.occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        &subject,
    )
    .unwrap();
    assert_eq!(schedule.group_count(), 2);
    // [ETA_K, ETA_T, KAPPA_1, KAPPA_2]: the second occasion's level is above the first's.
    let latent = [0.1, 0.0, -0.1, 0.25];
    // `A(t)`: decay at `k`, 100 at 0 and 24, and 60 each time `A` falls to the level in force.
    let amount = |t: f64, l: [f64; 4]| -> f64 {
        let k = 0.3 * math::exp(l[0]);
        let levels = [20.0 * math::exp(l[2]), 20.0 * math::exp(l[3])];
        let (mut a, mut at) = (100.0, 0.0);
        for (occasion, end) in [(0usize, 24.0), (1, f64::INFINITY)] {
            let level = levels[occasion];
            loop {
                let crossing = at + math::ln(a / level) / k;
                let stop = end.min(t);
                if crossing > stop {
                    a *= math::exp(-k * (stop - at));
                    at = stop;
                    break;
                }
                a = level + 60.0;
                at = crossing;
            }
            if t <= end {
                return a;
            }
            a += 100.0;
        }
        a
    };
    let predictions =
        simulate_subject_occasion_aware(&plan, &subject, &schedule, &latent, integrator()).unwrap();
    for prediction in &predictions {
        let exact = amount(prediction.time, latent);
        assert!(
            (prediction.prediction - exact).abs() <= 1e-5 * exact,
            "A({}) = {} against {exact}",
            prediction.time,
            prediction.prediction
        );
    }
    let rows = simulate_subject_occasion_aware_with_second_order_sensitivities(
        &plan,
        &subject,
        &schedule,
        &latent,
        integrator(),
    )
    .unwrap();
    for row in rows {
        let t = row.prediction.time;
        let h = 1e-5;
        for index in [0, 2, 3] {
            let mut up = latent;
            up[index] += h;
            let mut down = latent;
            down[index] -= h;
            let fd = (amount(t, up) - amount(t, down)) / (2.0 * h);
            let got = row.eta_gradient[index];
            assert!(
                (got - fd).abs() <= 1e-4 * (1.0 + fd.abs()),
                "dA/dlatent[{index}] at {t}: {got} against {fd}"
            );
        }
    }
}

#[test]
fn a_once_rule_fires_at_its_first_crossing_only() {
    let plan = threshold_variant(|rule| rule["lifecycle"] = json!("once"));
    let events = located_times(&plan, &threshold_subject());
    assert_eq!(events.len(), 1, "{events:?}");
}

#[test]
fn a_function_that_jumps_across_the_threshold_at_a_record_is_refused_by_name() {
    // A rising threshold on `A` sees every supplied dose jump across it.
    let plan = threshold_variant(|rule| {
        rule["trigger"]["direction"] = json!("rising");
        rule["trigger"]["threshold"] = json!({"source": "literal", "value": 100.0});
    });
    let mut records = vec![dose_record(0.0, 100.0, 0), dose_record(6.0, 100.0, 1)];
    for (row, time) in [1.0, 3.0, 8.0, 10.0].iter().enumerate() {
        records.push(
            json!({"subject": "1", "time": time, "order": 1, "source_row": row + 2,
                            "kind": "observation", "value": 5.0}),
        );
    }
    let mut document: Value = serde_json::from_slice(EVENTS).unwrap();
    document["records"] = json!(records);
    let document: CanonicalEventDocument = serde_json::from_value(document).unwrap();
    let subject = compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0);
    let error = refused(&plan, &subject);
    assert!(
        error.contains("jumps across the threshold") && error.contains("source row 1"),
        "{error}"
    );
    // The same with no observation before the jump: what the detection sees does not depend on
    // where the subject is observed.
    let mut records = vec![dose_record(0.0, 100.0, 0), dose_record(6.0, 100.0, 1)];
    for (row, time) in [8.0, 10.0].iter().enumerate() {
        records.push(
            json!({"subject": "1", "time": time, "order": 1, "source_row": row + 2,
                            "kind": "observation", "value": 5.0}),
        );
    }
    let mut document: Value = serde_json::from_slice(EVENTS).unwrap();
    document["records"] = json!(records);
    let document: CanonicalEventDocument = serde_json::from_value(document).unwrap();
    let subject = compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0);
    let error = refused(&plan, &subject);
    assert!(
        error.contains("jumps across the threshold") && error.contains("source row 1"),
        "{error}"
    );
}

// A depot and a central compartment: `A0' = -ka A0`, `A1' = ka A0 - ke A1`, `ke = KE exp(ETA_K)`,
// 100 into the depot at 0, and a rule that gives 10 into the central compartment each time it
// rises through 20.
const TWO_COMPARTMENT: &[u8] =
    include_bytes!("../../../validation/model_events/fixtures/threshold_rising.model.json");

fn two_compartment_subject() -> SubjectEvents {
    // 100 mg extravascular into the depot.
    let mut records = vec![
        json!({"subject": "1", "time": 0.0, "order": 0, "source_row": 0,
                                  "kind": "dose", "administration": "extravascular",
                                  "amount": 100.0}),
    ];
    for (row, time) in [0.25, 0.5, 2.0, 4.0, 6.0, 9.0, 12.0].iter().enumerate() {
        records.push(
            json!({"subject": "1", "time": time, "order": 1, "source_row": row + 1,
                            "kind": "observation", "value": 5.0}),
        );
    }
    let mut document: Value = serde_json::from_slice(EVENTS).unwrap();
    document["records"] = json!(records);
    let document: CanonicalEventDocument = serde_json::from_value(document).unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

/// The central amount `A1(t)` of the two-compartment course, with the rescue of 10 at the rising
/// crossing of 20, in closed form for `eta_k`.
fn rising_amount(t: f64, eta_k: f64) -> f64 {
    let ka = 1.2;
    let ke = 0.3 * math::exp(eta_k);
    let central = |t: f64| 100.0 * ka / (ka - ke) * (math::exp(-ke * t) - math::exp(-ka * t));
    // The crossing: the first time the central amount reaches 20, by bisection to rounding.
    let (mut lo, mut hi) = (0.0, math::ln(ka / ke) / (ka - ke));
    for _ in 0..200 {
        let middle = 0.5 * (lo + hi);
        if central(middle) < 20.0 {
            lo = middle;
        } else {
            hi = middle;
        }
    }
    let crossing = 0.5 * (lo + hi);
    let mut value = central(t);
    if t >= crossing {
        value += 10.0 * math::exp(-ke * (t - crossing));
    }
    value
}

/// `vern7_jet` (issue #437) has no continuous extension, so a threshold located inside a step is
/// refused by name at the value-only solve, never stepped past.
#[test]
fn vern7_jet_refuses_a_threshold_by_name() {
    let plan = compile(TWO_COMPARTMENT);
    let policy = GenericOdeSolverPolicy {
        value_only: mantra_model::GenericOdeSolverMethod::Vern7Jet,
        ..integrator()
    };
    let error = simulate_subject(&plan, &two_compartment_subject(), &[0.1, 0.1], policy)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("Vern7Jet") && error.contains("continuous extension"),
        "{error}"
    );
}

#[test]
fn a_rising_threshold_is_located_and_its_derivatives_are_exact() {
    let plan = compile(TWO_COMPARTMENT);
    let subject = two_compartment_subject();
    let eta = [0.1, 0.1];
    let rows =
        simulate_subject_with_second_order_sensitivities(&plan, &subject, &eta, integrator())
            .unwrap();
    for row in rows {
        let t = row.prediction.time;
        let exact = rising_amount(t, eta[0]);
        assert!(
            (row.prediction.prediction - exact).abs() <= 1e-5 * (1.0 + exact),
            "A1({t}) = {} against {exact}",
            row.prediction.prediction
        );
        let h = 1e-5;
        let fd = (rising_amount(t, eta[0] + h) - rising_amount(t, eta[0] - h)) / (2.0 * h);
        assert!(
            (row.eta_gradient[0] - fd).abs() <= 1e-4 * (1.0 + fd.abs()),
            "dA1/dETA_K at {t}: {} against {fd}",
            row.eta_gradient[0]
        );
        let h2 = 1e-3;
        let fd2 = (rising_amount(t, eta[0] + h2) - 2.0 * rising_amount(t, eta[0])
            + rising_amount(t, eta[0] - h2))
            / (h2 * h2);
        assert!(
            (row.eta_hessian[0][0] - fd2).abs() <= 1e-3 * (1.0 + fd2.abs()),
            "d2A1/dETA_K2 at {t}: {} against {fd2}",
            row.eta_hessian[0][0]
        );
    }
}

#[test]
fn every_public_entry_point_also_carries_a_located_threshold_or_refuses_by_name() {
    let rules_plan = compile(THRESHOLD);
    let (k, _) = rates(ETA);
    let mut twin_model: Value = serde_json::from_slice(THRESHOLD).unwrap();
    twin_model["scientific_model"]["model_events"] = json!([]);
    let twin_plan = load_model_package(&serde_json::to_vec(&twin_model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    // The twin lists the rescue doses at the closed-form crossings.
    let firings = mantra_reference::model_events::threshold_decay_firings(
        k,
        (0.0, 100.0),
        20.0,
        60.0,
        0.0,
        0.0,
        20.0,
    );
    let mut document: Value =
        serde_json::to_value(serde_json::from_slice::<Value>(EVENTS).unwrap()).unwrap();
    let mut records = vec![dose_record(0.0, 100.0, 0)];
    for (row, time) in [
        1.0, 2.0, 3.5, 5.0, 6.5, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0,
    ]
    .iter()
    .enumerate()
    {
        records.push(
            json!({"subject": "1", "time": time, "order": 1, "source_row": row + 1,
                            "kind": "observation", "value": 5.0}),
        );
    }
    for (index, time) in firings.iter().enumerate() {
        records.push(dose_record(*time, 60.0, 500 + index));
    }
    document["records"] = json!(records);
    let document: CanonicalEventDocument = serde_json::from_value(document).unwrap();
    let twin_subject = compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0);
    sweep_entries(
        &rules_plan,
        &threshold_subject(),
        &twin_plan,
        &twin_subject,
        2,
    );
}

#[test]
fn a_tie_with_an_infusion_end_or_a_data_lagged_administration_is_refused_by_name() {
    let plan = model_with(json!([rule(
        "r",
        json!({"kind": "state_start"}),
        json!([literal_dose(2.0, 1.0)])
    )]));
    let with_dose = |extra: Value| {
        let mut document: Value = serde_json::from_slice(EVENTS).unwrap();
        let records = document["records"].as_array_mut().unwrap();
        records.retain(|r| r["kind"] != "dose");
        let mut dose = json!({"subject": "1", "time": 0.0, "order": 0, "source_row": 0,
                              "kind": "dose", "administration": "iv", "amount": 10.0});
        for (key, value) in extra.as_object().unwrap() {
            dose[key] = value.clone();
        }
        records.push(dose);
        let document: CanonicalEventDocument = serde_json::from_value(document).unwrap();
        compile_event_document(&document)
            .unwrap()
            .subjects
            .remove(0)
    };
    let infusion = refused(&plan, &with_dose(json!({"duration": 2.0})));
    assert!(infusion.contains("the end of the infusion"), "{infusion}");
    let lagged = refused(&plan, &with_dose(json!({"lag": 2.0})));
    assert!(lagged.contains("data-lagged administration"), "{lagged}");
}

#[test]
fn a_generated_event_at_an_occasion_boundary_is_refused_by_name() {
    use mantra_engine::occasion_execution::simulate_subject_occasion_aware;
    use mantra_engine::occasions::build_subject_schedule;
    // The second occasion starts at the dose at 12 h; a rescue 12 h after the first dose lands on
    // it.
    let mut model: Value = serde_json::from_slice(MODEL).unwrap();
    {
        let scientific = &mut model["scientific_model"];
        scientific["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "id": "IOV", "effects": ["KAPPA_T"], "covariance": [[0.04]],
                "level": {"occasion": {"trigger": {"kind": "dose"},
                                       "sharing": {"mode": "independent"},
                                       "before_first_boundary": "own_occasion"}}
            }));
        for individual in scientific["individual_parameters"].as_array_mut().unwrap() {
            if individual["id"] == "TRES_i" {
                individual["expression"] = json!({"op": "multiply", "args": [
                    {"op": "fixed", "id": "TRES"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_T"},
                        {"op": "random_effect", "id": "KAPPA_T"}]}}]});
            }
        }
        scientific["model_events"] = json!([{
            "id": "rescue",
            "trigger": {"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                        "select": "first"},
            "events": [{"delay": {"source": "literal", "value": 12.0},
                        "unit": {"symbol": "h"},
                        "action": {"kind": "dose", "administration": "iv",
                                   "amount": {"source": "literal", "value": 5.0}}}]
        }]);
    }
    let plan = load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let subject = occasion_subject();
    let schedule = build_subject_schedule(
        plan.occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        &subject,
    )
    .unwrap();
    let error = simulate_subject_occasion_aware(
        &plan,
        &subject,
        &schedule,
        &[0.1, 0.1, 0.1, -0.2],
        integrator(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("is not declared") && error.contains("source row 100"),
        "{error}"
    );
}

// ---------------------------------------------------------------------------------------------
// Issue #326: crossings are located inside the solve, on each accepted step's dense output, so
// what the uniform scan of #194 could not see (a pair of crossings within one cell, a crossing
// within the first cell after a jump) is found, and a turning point at rounding is refused.

/// The two-compartment course with `rules` in place of its own: each a `breakpoint` at the
/// crossing of the central amount, so the trajectory is the closed-form course.
fn two_compartment_with(rules: Value) -> ExecutableModelPlan {
    let mut model: Value = serde_json::from_slice(TWO_COMPARTMENT).unwrap();
    model["scientific_model"]["model_events"] = rules;
    compile(&serde_json::to_vec(&model).unwrap())
}

fn crossing_rule(id: &str, direction: &str, level: f64) -> Value {
    json!({"id": id,
           "trigger": {"kind": "threshold", "expression": {"op": "state", "id": "Central"},
                       "threshold": {"source": "literal", "value": level},
                       "direction": direction},
           "events": [{"delay": {"source": "literal", "value": 0.0}, "unit": {"symbol": "h"},
                       "action": {"kind": "breakpoint"}}]})
}

/// The two-compartment course's rates at [`ETA`]: `(ka, ke)`.
fn course_rates() -> (f64, f64) {
    (1.2, 0.3 * math::exp(ETA[0]))
}

#[test]
fn a_pair_of_crossings_closer_than_the_old_scan_cell_is_located() {
    let (ka, ke) = course_rates();
    let peak = math::ln(ka / ke) / (ka - ke);
    let level = oracle::bateman_central(ka, ke, 100.0, peak) * (1.0 - 1e-5);
    let (rising, falling) = oracle::bateman_crossings(ka, ke, 100.0, level).unwrap();
    // Closer together than the cell of #194's default scan of this subject's 12 h.
    assert!(falling - rising < 12.0 / 256.0, "{rising} {falling}");
    let plan = two_compartment_with(json!([
        crossing_rule("up", "rising", level),
        crossing_rule("down", "falling", level)
    ]));
    let located = located_times(&plan, &two_compartment_subject());
    assert_eq!(located.len(), 2, "{located:?}");
    // Near the peak the root is ill conditioned (the slope is small against the amount), so each
    // located time is judged by the closed-form amount there: the integrator's own accuracy.
    for (found, exact) in located.iter().zip([rising, falling]) {
        let residual = oracle::bateman_central(ka, ke, 100.0, *found) - level;
        assert!(
            residual.abs() <= 1e-8 * level && (found - exact).abs() <= 1e-5,
            "{found} against {exact}: residual {residual:e}"
        );
    }
}

#[test]
fn a_turning_point_within_rounding_of_the_threshold_is_refused_by_name() {
    let (ka, ke) = course_rates();
    let peak = math::ln(ka / ke) / (ka - ke);
    let level = oracle::bateman_central(ka, ke, 100.0, peak) * (1.0 - 1e-12);
    let plan = two_compartment_with(json!([crossing_rule("up", "rising", level)]));
    let error = refused(&plan, &two_compartment_subject());
    assert!(
        error.contains("touches the threshold") && error.contains("rule up"),
        "{error}"
    );
}

#[test]
fn a_crossing_just_after_a_jump_is_located() {
    // 6.3 into the central compartment at 6 h lifts the amount just above 25, from which it falls
    // back through 25 within about 0.012 h, inside the first cell of #194's scan after the jump.
    let (ka, ke) = course_rates();
    let mut document: Value = serde_json::from_slice(EVENTS).unwrap();
    let mut records = vec![
        json!({"subject": "1", "time": 0.0, "order": 0, "source_row": 0,
               "kind": "dose", "administration": "extravascular", "amount": 100.0}),
        json!({"subject": "1", "time": 6.0, "order": 0, "source_row": 1,
               "kind": "dose", "administration": "iv", "amount": 6.3}),
    ];
    for (row, time) in [2.0, 4.0, 9.0, 12.0].iter().enumerate() {
        records.push(
            json!({"subject": "1", "time": time, "order": 1, "source_row": row + 2,
                            "kind": "observation", "value": 5.0}),
        );
    }
    document["records"] = json!(records);
    let document: CanonicalEventDocument = serde_json::from_value(document).unwrap();
    let subject = compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0);
    let plan = two_compartment_with(json!([crossing_rule("down", "falling", 25.0)]));
    let located = located_times(&plan, &subject);
    let (_, first) = oracle::bateman_crossings(ka, ke, 100.0, 25.0).unwrap();
    let after = |t: f64| {
        oracle::bateman_central(ka, ke, 100.0, t) + 6.3 * math::exp(-ke * (t - 6.0)) - 25.0
    };
    assert!(after(6.0) > 0.0);
    let (mut lo, mut hi) = (6.0, 7.0);
    for _ in 0..200 {
        let middle = 0.5 * (lo + hi);
        if after(middle) > 0.0 {
            lo = middle;
        } else {
            hi = middle;
        }
    }
    let second = 0.5 * (lo + hi);
    assert!(second - 6.0 < 12.0 / 256.0, "{second}");
    assert_eq!(located.len(), 2, "{located:?}");
    assert!((located[0] - first).abs() <= 1e-8, "{located:?} {first}");
    assert!((located[1] - second).abs() <= 1e-8, "{located:?} {second}");
}

/// The leaf over a chain: `parent` fires once at the first dose (a record trigger with `each` and
/// `once`), `child` follows its event 0 with a series `0.25 + j TRES` (`j = 0, 1, 2`), and the
/// dynamics switch at the child's event 2, `tau = 1.5 + 0.25 + 2 TRES`, an anchored clock the leaf
/// lowers to with every delay of the chain summed (issue #326).
fn chained_amount(t: f64, eta: [f64; 2]) -> f64 {
    let (k, tres) = rates(eta);
    let tau = 1.75 + 2.0 * tres;
    if t < tau {
        10.0 * math::exp(-k * t)
    } else {
        10.0 * math::exp(-k * tau) * math::exp(-k * 2.0 * (t - tau))
    }
}

#[test]
fn a_reached_leaf_over_a_chain_of_rules_lowers_every_delay_in_it() {
    fn retarget(value: &mut Value) {
        match value {
            Value::Object(map) if map.get("op") == Some(&json!("model_event_reached")) => {
                map.insert("rule".into(), json!("child"));
                map.insert("ordinal".into(), json!(2));
            }
            Value::Object(map) => map.values_mut().for_each(retarget),
            Value::Array(items) => items.iter_mut().for_each(retarget),
            _ => {}
        }
    }
    let mut model: Value = serde_json::from_slice(REACHED).unwrap();
    retarget(&mut model);
    let breakpoint = |delay: Value| json!({"delay": delay, "unit": {"symbol": "h"}, "action": {"kind": "breakpoint"}});
    let mut series = breakpoint(json!({"source": "literal", "value": 0.25}));
    series["repeat"] = json!({"count": 3, "interval": {"source": "individual", "id": "TRES_i"}});
    model["scientific_model"]["model_events"] = json!([
        {"id": "parent", "lifecycle": "once",
         "trigger": {"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                     "select": "each"},
         "events": [breakpoint(json!({"source": "literal", "value": 1.5}))]},
        {"id": "child", "trigger": {"kind": "event", "rule": "parent", "ordinal": 0},
         "events": [series]}
    ]);
    let plan = load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let rows =
        simulate_subject_with_second_order_sensitivities(&plan, &subject(), &ETA, integrator())
            .unwrap();
    for row in rows {
        let t = row.prediction.time;
        let exact = chained_amount(t, ETA);
        assert!(
            (row.prediction.prediction - exact).abs() <= 2e-6 * exact,
            "A({t}) = {} against {exact}",
            row.prediction.prediction
        );
        let h = 1e-5;
        for index in 0..2 {
            let fd = (chained_amount(t, shifted(ETA, index, h))
                - chained_amount(t, shifted(ETA, index, -h)))
                / (2.0 * h);
            let got = row.eta_gradient[index];
            assert!(
                (got - fd).abs() <= 5e-5 * (1.0 + fd.abs()),
                "dA/dETA[{index}] at {t}: {got} against {fd}"
            );
        }
    }
}
