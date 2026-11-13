//! Issue #326: the trace and decision paths of model-triggered events, each against what it must
//! report. The model is the #194 rescue fixture, `dA/dt = -k A` with `k = K exp(ETA_K)`, given a
//! route set so a rule may dose by either route.
//!
//! - An indexed record trigger, an event-triggered chain, an extravascular dose with a
//!   bioavailability, a reset and an event after the last record, against the closed form and the
//!   trace's kinds and statuses.
//! - `decision_differences` names a subject whose crossings differ between two points, and only it.
//! - A guard read at the state start and at a located crossing.

use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::model_events::{decision_differences, trace_population, GeneratedStatus};
use mantra_engine::simulate_subject;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GenericOdeTolerances,
};
use mantra_types::math;
use serde_json::{json, Value};
use std::collections::BTreeMap;

const MODEL: &[u8] = include_bytes!("../../../validation/model_events/fixtures/rescue.model.json");
const THRESHOLD: &[u8] =
    include_bytes!("../../../validation/model_events/fixtures/threshold.model.json");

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

fn plan(model: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(subjects: &[(&str, Vec<Value>)]) -> SegmentedPopulation {
    let mut records = Vec::new();
    for (subject, rows) in subjects {
        for row in rows {
            let mut row = row.clone();
            row["subject"] = json!(subject);
            row["source_row"] = json!(records.len());
            records.push(row);
        }
    }
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records}))
    .unwrap();
    compile_event_document(&document).unwrap()
}

fn dose(time: f64, amount: f64) -> Value {
    json!({"time": time, "order": 0, "kind": "dose", "administration": "iv", "amount": amount})
}

fn observation(time: f64) -> Value {
    json!({"time": time, "order": 1, "kind": "observation", "value": 1.0})
}

fn routed_rescue(rules: Value) -> Value {
    let mut model: Value = serde_json::from_slice(MODEL).unwrap();
    let science = &mut model["scientific_model"];
    science["components"][0]["dosing"] = json!({"mode": "routes", "iv": {"compartment": "A"},
        "extravascular": {"kind": "direct", "compartment": "A"}});
    science["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "F_i", "unit": {"symbol": "1"},
                     "expression": {"op": "constant", "value": 0.5}}));
    science["model_events"] = rules;
    model
}

/// An indexed record trigger (the second dose), an event of it (a reset two hours later) and an
/// event after the last record: `A` decays from each supplied dose, takes `3 * 0.5` mg at 13 h,
/// returns to its starting amount (zero) at 15 h, and the trace says so.
#[test]
fn an_indexed_trigger_a_chain_a_reset_and_an_event_past_the_horizon() {
    let model = routed_rescue(json!([
        {"id": "second",
         "trigger": {"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                     "select": {"index": 2}},
         "events": [{"delay": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"},
                     "action": {"kind": "dose", "administration": "extravascular",
                                "amount": {"source": "literal", "value": 3.0},
                                "bioavailability": {"source": "individual", "id": "F_i"}}}]},
        {"id": "follow",
         "trigger": {"kind": "event", "rule": "second", "ordinal": 0},
         "events": [{"delay": {"source": "literal", "value": 2.0}, "unit": {"symbol": "h"},
                     "action": {"kind": "reset", "compartments": "all"}}]},
        {"id": "late", "trigger": {"kind": "state_start"},
         "events": [{"delay": {"source": "literal", "value": 100.0}, "unit": {"symbol": "h"},
                     "action": {"kind": "breakpoint"}}]}
    ]));
    let plan = plan(&model);
    let mut rows = vec![dose(0.0, 10.0), dose(12.0, 10.0)];
    rows.extend([1.0, 5.0, 12.5, 14.0, 16.0, 20.0].map(observation));
    let population = population(&[("1", rows)]);
    let eta = [0.1, 0.0];
    let k = 0.3 * math::exp(eta[0]);
    let exact = |t: f64| -> f64 {
        if t >= 15.0 {
            return 0.0;
        }
        let mut a = 10.0 * math::exp(-k * t) + 10.0 * math::exp(-k * (t - 12.0)).min(f64::MAX);
        if t < 12.0 {
            a = 10.0 * math::exp(-k * t);
        }
        if t >= 13.0 {
            a += 1.5 * math::exp(-k * (t - 13.0));
        }
        a
    };
    let predictions = simulate_subject(&plan, &population.subjects[0], &eta, policy()).unwrap();
    for prediction in &predictions {
        let want = exact(prediction.time);
        assert!(
            (prediction.prediction - want).abs() <= 1e-8 * (1.0 + want),
            "A({}) = {} against {want}",
            prediction.time,
            prediction.prediction
        );
    }
    let modes = std::iter::once(("1".to_string(), eta.to_vec())).collect();
    let trace = trace_population(&plan, &population, &modes).unwrap();
    let subject = &trace.subjects[0];
    assert_eq!(subject.status, "resolved", "{:?}", subject.refusal);
    let events: Vec<(String, String, GeneratedStatus)> = subject
        .events
        .iter()
        .map(|event| {
            let value = serde_json::to_value(event).unwrap();
            (
                event.rule.clone(),
                value["kind"].as_str().unwrap().to_string(),
                event.status,
            )
        })
        .collect();
    assert_eq!(
        events,
        vec![
            ("second".into(), "dose".into(), GeneratedStatus::Applied),
            ("follow".into(), "reset".into(), GeneratedStatus::Applied),
            (
                "late".into(),
                "breakpoint".into(),
                GeneratedStatus::BeyondHorizon
            ),
        ]
    );
    assert_eq!(subject.applied, 2);
    assert_eq!(subject.beyond_horizon, 1);
    let dose_event = serde_json::to_value(&subject.events[0]).unwrap();
    assert_eq!(dose_event["administration"], "extravascular");
}

/// `decision_differences` compares two traces of one population subject by subject: a falling
/// threshold at 20 mg fires twice within 20 h at `k = 0.3` and three times at `k = 0.3 e^0.5`, for
/// the subject whose random effects move; the subject left at zero in both is not named.
#[test]
fn decision_differences_names_the_subject_whose_crossings_change() {
    let threshold: Value = serde_json::from_slice(THRESHOLD).unwrap();
    let plan = plan(&threshold);
    let mut rows = vec![dose(0.0, 100.0)];
    rows.extend([2.0, 6.0, 10.0, 14.0, 20.0].map(observation));
    let population = population(&[("moves", rows.clone()), ("stays", rows)]);
    let zero = BTreeMap::new();
    let moved: BTreeMap<String, Vec<f64>> =
        std::iter::once(("moves".to_string(), vec![0.5, 0.0])).collect();
    let first = trace_population(&plan, &population, &zero).unwrap();
    let second = trace_population(&plan, &population, &moved).unwrap();
    assert!(decision_differences(&first, &first).is_empty());
    let differences = decision_differences(&first, &second);
    assert_eq!(differences.len(), 1, "{differences:?}");
    let difference = &differences[0];
    assert_eq!(difference.subject, "moves");
    assert_eq!(difference.rules, vec!["rescue".to_string()]);
    assert!(
        difference.crossings[1] > difference.crossings[0],
        "{difference:?}"
    );
    assert!(
        difference.applied[1] > difference.applied[0],
        "{difference:?}"
    );
}

/// A guard at the state start reads the declared initial state (here zero: the guard does not
/// hold, and nothing is emitted); a guard at a located crossing reads the state the flow reaches
/// there (the amount at the threshold, which holds).
#[test]
fn guards_read_the_initial_state_and_the_state_at_a_crossing() {
    let mut threshold: Value = serde_json::from_slice(THRESHOLD).unwrap();
    let science = &mut threshold["scientific_model"];
    let assessed_above = |limit: f64| {
        json!({"any": [{"all": [{"cmp": "gt", "lhs": {"op": "assessed", "endpoint": "DV"},
                                 "rhs": {"op": "constant", "value": limit}}]}]})
    };
    science["model_events"][0]["guard"] = assessed_above(10.0);
    science["model_events"].as_array_mut().unwrap().push(
        json!({"id": "opening", "trigger": {"kind": "state_start"},
                     "guard": assessed_above(1.0),
                     "events": [{"delay": {"source": "literal", "value": 0.5},
                                 "unit": {"symbol": "h"},
                                 "action": {"kind": "dose", "administration": "iv",
                                            "amount": {"source": "literal", "value": 7.0}}}]}),
    );
    let plan = plan(&threshold);
    let mut rows = vec![dose(0.0, 100.0)];
    rows.extend([2.0, 6.0, 10.0, 14.0, 20.0].map(observation));
    let population = population(&[("1", rows)]);
    let trace = trace_population(&plan, &population, &BTreeMap::new()).unwrap();
    let subject = &trace.subjects[0];
    assert_eq!(subject.status, "resolved", "{:?}", subject.refusal);
    let outcomes: Vec<(String, bool)> = subject
        .guards
        .iter()
        .map(|guard| (guard.rule.clone(), guard.outcome))
        .collect();
    let opening: Vec<bool> = outcomes
        .iter()
        .filter(|(rule, _)| rule == "opening")
        .map(|(_, outcome)| *outcome)
        .collect();
    assert_eq!(opening, vec![false], "{outcomes:?}");
    assert!(
        outcomes
            .iter()
            .filter(|(rule, _)| rule == "rescue")
            .all(|(_, outcome)| *outcome),
        "{outcomes:?}"
    );
    assert!(subject.events.iter().all(|event| event.rule == "rescue"));
    assert!(subject.applied >= 2);
}

/// What a generated event computes at run time is checked per subject, each refusal by name: a
/// negative dose or bioavailability, and a value read at a parent that may not stop the solve.
#[test]
fn what_an_event_computes_at_run_time_is_checked_by_name() {
    let individual = |id: &str, expression: Value| json!({"id": id, "unit": {"symbol": "1"}, "expression": expression});
    let breakpoint = |delay: Value| json!({"delay": delay, "unit": {"symbol": "h"}, "action": {"kind": "breakpoint"}});
    let dose = |amount: Value, bioavailability: Option<Value>| {
        let mut action = json!({"kind": "dose", "administration": "iv", "amount": amount});
        if let Some(factor) = bioavailability {
            action["bioavailability"] = factor;
        }
        json!({"delay": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"},
               "action": action})
    };
    let start = |events: Value| {
        json!([{"id": "r", "trigger": {"kind": "state_start"},
                                        "events": events}])
    };
    let negative = json!({"op": "constant", "value": -0.5});
    let cases: Vec<(&str, Value, Vec<Value>)> = vec![
        (
            "a generated dose of -0.5",
            start(json!([dose(
                json!({"source": "individual", "id": "NEG_i"}),
                None
            )])),
            vec![individual("NEG_i", negative.clone())],
        ),
        (
            "bioavailability is -0.5",
            start(json!([dose(
                json!({"source": "literal", "value": 1.0}),
                Some(json!({"source": "individual", "id": "NEG_i"}))
            )])),
            vec![individual("NEG_i", negative.clone())],
        ),
        (
            "where the solve need not stop",
            json!([
                {"id": "mark", "trigger": {"kind": "state_start"},
                 "events": [breakpoint(json!({"source": "literal", "value": 1.0}))]},
                {"id": "mark_now", "priority": 1,
                 "trigger": {"kind": "event", "rule": "mark", "ordinal": 0},
                 "events": [breakpoint(json!({"source": "literal", "value": 0.0}))]},
                {"id": "read", "trigger": {"kind": "event", "rule": "mark_now", "ordinal": 0},
                 "events": [{"delay": {"source": "literal", "value": 1.0},
                             "unit": {"symbol": "h"}, "state_read": "at_trigger",
                             "action": {"kind": "dose", "administration": "iv", "amount":
                                 {"source": "expression",
                                  "expression": {"op": "state", "id": "A"}}}}]}
            ]),
            vec![],
        ),
    ];
    let mut rows = vec![
        json!({"time": 0.0, "order": 0, "kind": "dose", "administration": "iv",
                               "amount": 10.0}),
    ];
    rows.extend([5.0, 12.5, 20.0].map(observation));
    let population = population(&[("1", rows)]);
    for (expected, rules, individuals) in cases {
        let mut model: Value = serde_json::from_slice(MODEL).unwrap();
        let science = &mut model["scientific_model"];
        science["individual_parameters"]
            .as_array_mut()
            .unwrap()
            .extend(individuals);
        science["model_events"] = rules;
        let error = match load_model_package(&serde_json::to_vec(&model).unwrap())
            .and_then(|loaded| loaded.package.compile())
        {
            Err(error) => error.to_string(),
            Ok(plan) => simulate_subject(&plan, &population.subjects[0], &[0.0, 0.0], policy())
                .expect_err(expected)
                .to_string(),
        };
        assert!(error.contains(expected), "{expected}: {error}");
    }
}

/// Supplied draws are checked against the model before any is used, each by name.
#[test]
fn supplied_draws_are_checked_by_name() {
    use mantra_engine::simulation_draws::SimulationDraws;
    let plan = plan(&serde_json::from_slice::<Value>(MODEL).unwrap());
    let draws = |subjects: Value| -> SimulationDraws {
        serde_json::from_value(json!({"schema": "mantra.simulation-draws/v1alpha1",
                                      "subjects": subjects}))
        .unwrap()
    };
    let residual = |endpoint: &str, kind: &str| json!({"time": 1.0, "endpoint": endpoint, "kind": kind, "value": 0.5});
    let check = |draws: SimulationDraws, expected: &str| {
        let error = draws.validate(&plan).unwrap_err().to_string();
        assert!(error.contains(expected), "{expected}: {error}");
    };
    let mut wrong = draws(json!([]));
    wrong.schema = "mantra.simulation-draws/v0".into();
    check(wrong, "supplied draws declare schema");
    check(
        draws(json!([{"subject": "1"}, {"subject": "1"}])),
        "more than once",
    );
    check(
        draws(json!([{"subject": "1", "random_effects": {"ETA_K": 0.1}}])),
        "name every effect of the model",
    );
    let mut infinite = draws(json!([{"subject": "1",
                                     "random_effects": {"ETA_K": 0.1, "ETA_T": 0.0}}]));
    infinite.subjects[0]
        .random_effects
        .insert("ETA_T".into(), f64::INFINITY);
    check(infinite, "random effect ETA_T is inf");
    check(
        draws(json!([{"subject": "1", "residuals": [residual("NOPE", "measured")]}])),
        "endpoint NOPE, which the model does not declare",
    );
    let mut nan = draws(json!([{"subject": "1", "residuals": [residual("DV", "measured")]}]));
    nan.subjects[0].residuals[0].value = f64::NAN;
    check(nan, "is not finite");
    assert!(draws(json!([{"subject": "1",
                          "random_effects": {"ETA_K": 0.1, "ETA_T": 0.0},
                          "residuals": [residual("DV", "standardized")]}]))
    .validate(&plan)
    .is_ok());
}

/// Triggers on an infusion's end (its duration from its rate) and on a model-lagged dose's
/// administration: `A` takes 10 mg over 2 h, then 3 mg 1 h after the infusion ends; with a model
/// lag of 0.5 h on a bolus, 3 mg 1 h after it is administered. A lag the model computes as
/// negative is refused for the subject by name.
#[test]
fn triggers_on_an_infusion_end_and_a_model_lagged_administration() {
    let three_after = json!({"delay": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"},
                             "action": {"kind": "dose", "administration": "iv",
                                        "amount": {"source": "literal", "value": 3.0}}});
    let eta = [0.1, 0.0];
    let k = 0.3 * math::exp(eta[0]);
    let close = |got: f64, want: f64| (got - want).abs() <= 1e-8 * (1.0 + want);

    let mut model: Value = serde_json::from_slice(MODEL).unwrap();
    model["scientific_model"]["model_events"] = json!([{"id": "after_infusion",
        "trigger": {"kind": "record", "anchor": {"kind": "infusion_end"}, "select": "each"},
        "events": [three_after.clone()]}]);
    let infusion = plan(&model);
    let mut rows = vec![
        json!({"time": 0.0, "order": 0, "kind": "dose", "administration": "iv",
                               "amount": 10.0, "rate": 5.0}),
    ];
    rows.extend([1.0, 2.5, 5.0, 8.0].map(observation));
    let infused = population(&[("1", rows)]);
    let at_end = 5.0 / k * (1.0 - math::exp(-k * 2.0));
    for row in simulate_subject(&infusion, &infused.subjects[0], &eta, policy()).unwrap() {
        let t = row.time;
        let want = if t < 2.0 {
            5.0 / k * (1.0 - math::exp(-k * t))
        } else {
            at_end * math::exp(-k * (t - 2.0))
                + if t >= 3.0 {
                    3.0 * math::exp(-k * (t - 3.0))
                } else {
                    0.0
                }
        };
        assert!(
            close(row.prediction, want),
            "A({t}) = {} against {want}",
            row.prediction
        );
    }

    let lagged = |lag: f64| {
        let mut model: Value = serde_json::from_slice(MODEL).unwrap();
        let science = &mut model["scientific_model"];
        science["individual_parameters"]
            .as_array_mut()
            .unwrap()
            .push(json!({"id": "LAG_i", "unit": {"symbol": "h"},
                         "expression": {"op": "constant", "value": lag}}));
        science["dose_values"] = json!({"lag": {"source": "individual", "id": "LAG_i"}});
        science["model_events"] = json!([{"id": "after_administration",
            "trigger": {"kind": "record",
                        "anchor": {"kind": "dose", "basis": "administration"},
                        "select": "first"},
            "events": [three_after.clone()]}]);
        plan(&model)
    };
    let mut rows = vec![dose(0.0, 10.0)];
    rows.extend([1.0, 2.5, 5.0].map(observation));
    let population = population(&[("1", rows)]);
    for row in simulate_subject(&lagged(0.5), &population.subjects[0], &eta, policy()).unwrap() {
        let t = row.time;
        let want = 10.0 * math::exp(-k * (t - 0.5))
            + if t >= 1.5 {
                3.0 * math::exp(-k * (t - 1.5))
            } else {
                0.0
            };
        assert!(
            close(row.prediction, want),
            "A({t}) = {} against {want}",
            row.prediction
        );
    }
    let error = simulate_subject(&lagged(-0.5), &population.subjects[0], &eta, policy())
        .unwrap_err()
        .to_string();
    assert!(error.contains("-0.5"), "{error}");
}

/// What a trigger or a state read cannot be told from the data alone is refused by name: an
/// infusion's end where the model may supply its duration or lag, a value read `at_trigger` at a
/// dose the model lags past its record, and one read at a marker after another record's action at
/// its instant.
#[test]
fn triggers_and_reads_the_data_cannot_place_are_refused_by_name() {
    let three_after = json!({"delay": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"},
                             "action": {"kind": "dose", "administration": "iv",
                                        "amount": {"source": "literal", "value": 3.0}}});
    let half_after = json!({"delay": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"},
                            "state_read": "at_trigger",
                            "action": {"kind": "dose", "administration": "iv", "amount":
                                {"source": "expression", "expression": {"op": "multiply",
                                 "args": [{"op": "constant", "value": 0.5},
                                          {"op": "state", "id": "A"}]}}}});
    let model_with = |dose_values: Value, trigger: Value, event: Value| {
        let mut model: Value = serde_json::from_slice(MODEL).unwrap();
        let science = &mut model["scientific_model"];
        science["individual_parameters"]
            .as_array_mut()
            .unwrap()
            .extend([
                json!({"id": "DUR_i", "unit": {"symbol": "h"},
                       "expression": {"op": "constant", "value": 2.0}}),
                json!({"id": "LAG_i", "unit": {"symbol": "h"},
                       "expression": {"op": "constant", "value": 0.5}}),
            ]);
        if !dose_values.is_null() {
            science["dose_values"] = dose_values;
        }
        science["model_events"] = json!([{"id": "r", "trigger": trigger, "events": [event]}]);
        plan(&model)
    };
    let infusion_end =
        json!({"kind": "record", "anchor": {"kind": "infusion_end"}, "select": "each"});
    let refusal = |plan: &ExecutableModelPlan, rows: Vec<Value>| {
        let population = population(&[("1", rows)]);
        simulate_subject(plan, &population.subjects[0], &[0.0, 0.0], policy())
            .unwrap_err()
            .to_string()
    };
    let observed = |rows: Vec<Value>| {
        let mut rows = rows;
        rows.extend([2.75, 5.0].map(observation));
        rows
    };

    let error = refusal(
        &model_with(
            json!({"duration": {"source": "individual", "id": "DUR_i"}}),
            infusion_end.clone(),
            three_after.clone(),
        ),
        observed(vec![dose(0.0, 10.0)]),
    );
    assert!(
        error.contains("dose `duration or rate` may supply"),
        "{error}"
    );

    let error = refusal(
        &model_with(
            json!({"lag": {"source": "individual", "id": "LAG_i"}}),
            infusion_end,
            three_after,
        ),
        observed(vec![json!({"time": 0.0, "order": 0, "kind": "dose",
                             "administration": "iv", "amount": 10.0, "rate": 5.0})]),
    );
    assert!(error.contains("dose `lag` may supply"), "{error}");

    let error = refusal(
        &model_with(
            json!({"lag": {"source": "individual", "id": "LAG_i"}}),
            json!({"kind": "record", "anchor": {"kind": "dose", "basis": "administration"},
                   "select": "first"}),
            half_after.clone(),
        ),
        observed(vec![dose(0.0, 10.0)]),
    );
    assert!(
        error.contains("which the model lags past its record"),
        "{error}"
    );

    let mut rows = vec![
        dose(0.0, 10.0),
        json!({"time": 0.0, "order": 1, "kind": "series_event", "series": "VISIT"}),
    ];
    rows.extend([2.75, 5.0].map(observation));
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "VISIT", "value": {"type": "marker"},
                    "missingness": {"policy": "forbidden"}}],
        "records": rows.into_iter().enumerate().map(|(row, mut r)| {
            r["subject"] = json!("1");
            r["source_row"] = json!(row);
            r
        }).collect::<Vec<_>>()}))
    .unwrap();
    let marker_plan = model_with(
        Value::Null,
        json!({"kind": "record", "anchor": {"kind": "marker", "series": "VISIT"},
               "select": "first"}),
        half_after,
    );
    let error = simulate_subject(
        &marker_plan,
        &compile_event_document(&document).unwrap().subjects[0],
        &[0.0, 0.0],
        policy(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("after another record's action at its instant"),
        "{error}"
    );
}

/// A standardized residual draw is a standard normal of an additive or proportional error only.
#[test]
fn a_standardized_draw_on_a_combined_error_is_refused_by_name() {
    use mantra_engine::simulation_draws::SimulationDraws;
    let mut model: Value = serde_json::from_slice(MODEL).unwrap();
    let science = &mut model["scientific_model"];
    science["parameters"].as_array_mut().unwrap().push(json!({
        "id": "SIGMA_ADD", "value": 0.1, "unit": {"symbol": "mg"},
        "domain": "nonnegative", "role": "residual"}));
    science["endpoints"][0]["likelihood"] = json!({"kind": "combined_normal",
        "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"});
    let plan = plan(&model);
    let draws: SimulationDraws = serde_json::from_value(json!({
        "schema": "mantra.simulation-draws/v1alpha1",
        "subjects": [{"subject": "1", "residuals": [
            {"time": 1.0, "endpoint": "DV", "kind": "standardized", "value": 0.5}]}]}))
    .unwrap();
    let error = draws.validate(&plan).unwrap_err().to_string();
    assert!(error.contains("supply the measured value"), "{error}");
}
