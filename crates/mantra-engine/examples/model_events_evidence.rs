//! The engine side of `validation/model_events` (issue #194): what MANTRA computes for the page's
//! closed-form systems, written to `validation/model_events/reports/engine.json`.
//!
//! This writes only engine output (predictions and their `eta` derivatives on the observation grid,
//! the explicit-table twin of each fixed-time scenario, the generated schedule's trace and the
//! refusal messages). Every expected value is computed independently by
//! `validation/scripts/model_events_evidence.py`, which compares, draws and renders the README.
//!
//!     cargo run --release -p mantra-engine --example model_events_evidence [-- ROOT]

use std::path::{Path, PathBuf};

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::{
    model_events::trace_population, simulate_subject,
    simulate_subject_with_second_order_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverPolicy,
};
use serde_json::{json, Value};

const ETA: [f64; 2] = [0.1, 0.1];

fn integrator() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    }
}

fn read(root: &Path, name: &str) -> Value {
    let path = root.join("validation/model_events/fixtures").join(name);
    serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|e| panic!("{path:?}: {e}")))
        .unwrap()
}

fn compile(document: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    load_model_package(&serde_json::to_vec(document).unwrap())?
        .package
        .compile()
}

fn subject(document: &Value) -> SubjectEvents {
    let document: CanonicalEventDocument = serde_json::from_value(document.clone()).unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn with_rules(model: &Value, rules: Value) -> Value {
    let mut model = model.clone();
    model["scientific_model"]["model_events"] = rules;
    model
}

fn dose_record(time: f64, amount: f64, row: usize) -> Value {
    json!({"subject": "1", "time": time, "order": 0, "source_row": row, "kind": "dose",
           "administration": "iv", "amount": amount})
}

fn with_records(events: &Value, extra: Vec<Value>) -> Value {
    let mut events = events.clone();
    events["records"].as_array_mut().unwrap().extend(extra);
    events
}

fn literal_dose(delay: f64, amount: f64) -> Value {
    json!({"delay": {"source": "literal", "value": delay}, "unit": {"symbol": "h"},
           "action": {"kind": "dose", "administration": "iv",
                      "amount": {"source": "literal", "value": amount}}})
}

fn rule(id: &str, trigger: Value, events: Vec<Value>, priority: Option<i32>) -> Value {
    let mut rule = json!({"id": id, "trigger": trigger, "events": events});
    if let Some(priority) = priority {
        rule["priority"] = json!(priority);
    }
    rule
}

/// Predictions and their `eta` derivatives, one row per observation.
fn solve(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Value {
    let rows = simulate_subject_with_second_order_sensitivities(plan, subject, &ETA, integrator())
        .unwrap();
    json!({
        "time": rows.iter().map(|r| r.prediction.time).collect::<Vec<_>>(),
        "value": rows.iter().map(|r| r.prediction.prediction).collect::<Vec<_>>(),
        "gradient": rows.iter().map(|r| r.eta_gradient.clone()).collect::<Vec<_>>(),
        "hessian": rows.iter().map(|r| r.eta_hessian.clone()).collect::<Vec<_>>(),
    })
}

fn values_only(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Vec<f64> {
    simulate_subject(plan, subject, &ETA, integrator())
        .unwrap()
        .iter()
        .map(|p| p.prediction)
        .collect()
}

fn refusal(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> String {
    simulate_subject(plan, subject, &ETA, integrator())
        .unwrap_err()
        .to_string()
}

fn main() {
    let root: PathBuf = std::env::args_os()
        .nth(1)
        .map_or_else(|| PathBuf::from("."), PathBuf::from);
    let rescue = read(&root, "rescue.model.json");
    let reached = read(&root, "reached.model.json");
    let events = read(&root, "rescue.events.json");
    let none = with_rules(&rescue, json!([]));

    // 1. A rescue dose at a model-computed time, and its timing derivatives.
    let rescue_plan = compile(&rescue).unwrap();
    let timing = solve(&rescue_plan, &subject(&events));

    // 2. A chain, an each-dose trigger and a repeat series against their explicit tables.
    let explicit = |extra: Vec<Value>| {
        values_only(
            &compile(&none).unwrap(),
            &subject(&with_records(&events, extra)),
        )
    };
    let generated = |rules: Value, extra: Vec<Value>| {
        values_only(
            &compile(&with_rules(&rescue, rules)).unwrap(),
            &subject(&with_records(&events, extra)),
        )
    };
    let mut series = literal_dose(2.5, 1.0);
    series["repeat"] = json!({"count": 3, "interval": {"source": "literal", "value": 4.0}});
    let state_start = json!({"kind": "state_start"});
    let twins = json!([
        {
            "id": "chain",
            "description": "a dose 2.5 h after the state start and another 4 h after that one",
            "generated": generated(json!([
                rule("first", state_start.clone(), vec![literal_dose(2.5, 5.0)], None),
                rule("second", json!({"kind": "event", "rule": "first", "ordinal": 0}),
                     vec![literal_dose(4.0, 2.0)], None),
            ]), vec![]),
            "explicit": explicit(vec![dose_record(2.5, 5.0, 100), dose_record(6.5, 2.0, 101)]),
        },
        {
            "id": "each_dose",
            "description": "a 1 mg dose 2.5 h after every supplied dose (a follow-up dose per supplied dose)",
            "generated": generated(json!([rule(
                "after_each",
                json!({"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                       "select": "each"}),
                vec![literal_dose(2.5, 1.0)], None)]),
                vec![dose_record(9.0, 4.0, 100)]),
            "explicit": explicit(vec![dose_record(9.0, 4.0, 100), dose_record(2.5, 1.0, 101),
                                      dose_record(11.5, 1.0, 102)]),
        },
        {
            "id": "series",
            "description": "a batch of three 1 mg doses 4 h apart, the first 2.5 h after the state start",
            "generated": generated(json!([rule("series", state_start.clone(), vec![series], None)]),
                                   vec![]),
            "explicit": explicit(vec![dose_record(2.5, 1.0, 100), dose_record(6.5, 1.0, 101),
                                      dose_record(10.5, 1.0, 102)]),
        },
    ]);

    // 3. Ties of different priority: a reset and a dose at one time, in both orders.
    let reset = json!({"delay": {"source": "literal", "value": 7.5}, "unit": {"symbol": "h"},
                       "action": {"kind": "reset", "compartments": "all"}});
    let priority_case = |reset_priority: i32, dose_priority: i32| {
        let rules = json!([
            rule(
                "clear",
                state_start.clone(),
                vec![reset.clone()],
                Some(reset_priority)
            ),
            rule(
                "dose",
                state_start.clone(),
                vec![literal_dose(7.5, 20.0)],
                Some(dose_priority)
            ),
        ]);
        let plan = compile(&with_rules(&rescue, rules)).unwrap();
        let s = subject(&events);
        json!({"time": s.events.iter().filter(|r| matches!(r.event, mantra_data::EventKind::Observation { .. })).map(|r| r.time).collect::<Vec<_>>(),
               "value": values_only(&plan, &s)})
    };
    let priorities = json!({"reset_first": priority_case(0, 1), "dose_first": priority_case(1, 0)});

    // 4. The `model_event_reached` leaf: the switch and the dose share one exact instant.
    let reached_plan = compile(&reached).unwrap();
    let reached_solution = solve(&reached_plan, &subject(&events));

    // 4b. Threshold triggers: a falling and a rising crossing located on the flow, their timing
    // derivatives, and the located times of a rescue dose under delay and hysteresis.
    let threshold = read(&root, "threshold.model.json");
    let rising = read(&root, "threshold_rising.model.json");
    let threshold_events = {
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
        let mut document = events.clone();
        document["records"] = json!(records);
        document
    };
    let falling = solve(&compile(&threshold).unwrap(), &subject(&threshold_events));
    let rising_events = {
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
        let mut document = events.clone();
        document["records"] = json!(records);
        document
    };
    let rising_solution = solve(&compile(&rising).unwrap(), &subject(&rising_events));
    let located = |delay: f64, hysteresis: f64| {
        let mut model = threshold.clone();
        let rule = &mut model["scientific_model"]["model_events"][0];
        rule["events"][0]["delay"] = json!({"source": "literal", "value": delay});
        if hysteresis > 0.0 {
            rule["trigger"]["hysteresis"] = json!(hysteresis);
        }
        let population = {
            let document: CanonicalEventDocument =
                serde_json::from_value(threshold_events.clone()).unwrap();
            compile_event_document(&document).unwrap()
        };
        let at_eta = std::iter::once(("1".to_string(), ETA.to_vec())).collect();
        let trace = trace_population(&compile(&model).unwrap(), &population, &at_eta).unwrap();
        let times: Vec<f64> = trace.subjects[0]
            .events
            .iter()
            .filter(|e| e.status == mantra_engine::model_events::GeneratedStatus::Applied)
            .map(|e| e.time)
            .collect();
        json!({"delay": delay, "hysteresis": hysteresis, "times": times})
    };
    let located_cases = json!([
        located(0.0, 0.0),
        located(3.0, 0.0),
        located(3.0, 10.0),
        located(3.0, 100.0)
    ]);

    // 4d. Issue #326: crossings located inside the solve, on each accepted step's dense output. A
    // pair of crossings of a level just below the central amount's peak (closer than #194's scan
    // cell of 12/256 h), a crossing within about 0.012 h after an IV dose lifts the amount past a
    // falling level, and a level within rounding of the peak, refused. Each rule's event is a
    // breakpoint at the crossing, so the trajectory is the closed-form course.
    let applied_times = |model: &Value, document: &Value| -> Value {
        let population = {
            let document: CanonicalEventDocument =
                serde_json::from_value(document.clone()).unwrap();
            compile_event_document(&document).unwrap()
        };
        let at_eta = std::iter::once(("1".to_string(), ETA.to_vec())).collect();
        let trace = trace_population(&compile(model).unwrap(), &population, &at_eta).unwrap();
        let subject = &trace.subjects[0];
        match &subject.refusal {
            Some(refusal) => json!({"refused": refusal}),
            None => json!({"times": subject
                .events
                .iter()
                .filter(|e| e.status == mantra_engine::model_events::GeneratedStatus::Applied)
                .map(|e| e.time)
                .collect::<Vec<f64>>()}),
        }
    };
    let crossing = |id: &str, direction: &str, level: f64| {
        json!({"id": id,
               "trigger": {"kind": "threshold", "expression": {"op": "state", "id": "Central"},
                           "threshold": {"source": "literal", "value": level},
                           "direction": direction},
               "events": [{"delay": {"source": "literal", "value": 0.0}, "unit": {"symbol": "h"},
                           "action": {"kind": "breakpoint"}}]})
    };
    // The peak of `100 ka / (ka - ke) (exp(-ke t) - exp(-ka t))` at ETA, ka = 1.2, ke = 0.3 e^0.1.
    use mantra_types::math::{exp, ln};
    let (ka, ke) = (1.2_f64, 0.3 * exp(ETA[0]));
    let peak_time = ln(ka / ke) / (ka - ke);
    let peak = 100.0 * ka / (ka - ke) * (exp(-ke * peak_time) - exp(-ka * peak_time));
    let close_level = peak * (1.0 - 1e-5);
    let close_pair = applied_times(
        &with_rules(
            &rising,
            json!([
                crossing("up", "rising", close_level),
                crossing("down", "falling", close_level)
            ]),
        ),
        &rising_events,
    );
    let jump_events = {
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
        let mut document = events.clone();
        document["records"] = json!(records);
        document
    };
    let after_jump = applied_times(
        &with_rules(&rising, json!([crossing("down", "falling", 25.0)])),
        &jump_events,
    );
    let rounding = applied_times(
        &with_rules(
            &rising,
            json!([crossing("up", "rising", peak * (1.0 - 1e-12))]),
        ),
        &rising_events,
    );
    let detection = json!({
        "close_pair": {"level": close_level, "located": close_pair},
        "after_jump": {"level": 25.0, "dose_time": 6.0, "dose": 6.3, "located": after_jump},
        "at_rounding": {"level": peak * (1.0 - 1e-12), "located": rounding},
    });

    // 4c. The timelines of the mrgsolve modeled-events guide's kind: a stop at a fixed time with no
    // dose or observation (`mtime(14.12)`), a stop 8.2 h after every dose (`TIME + 8.2`), and a
    // retimed series of doses (75 mg from 48 h, every 24 h). Each is solved by the engine and by an
    // independent closed form; the series also against its explicit event table.
    let observation = |row: usize, time: f64| {
        json!({"subject": "1", "time": time, "order": 1, "source_row": row, "kind": "observation",
               "value": 5.0})
    };
    let timeline = |records: Vec<Value>| {
        let mut document = events.clone();
        document["records"] = json!(records);
        document
    };
    let stop_rule = |trigger: Value, delay: f64| {
        json!([{"id": "rescue", "trigger": trigger,
                "events": [{"delay": {"source": "literal", "value": delay},
                            "unit": {"symbol": "h"}, "action": {"kind": "breakpoint"}}]}])
    };
    let mtime_events = {
        let mut records = vec![dose_record(0.0, 10.0, 0)];
        for (row, time) in [1.0, 5.0, 10.0, 14.0, 14.5, 16.0, 20.0, 24.0]
            .iter()
            .enumerate()
        {
            records.push(observation(row + 1, *time));
        }
        timeline(records)
    };
    let mtime = solve(
        &compile(&with_rules(&reached, stop_rule(state_start.clone(), 14.12))).unwrap(),
        &subject(&mtime_events),
    );
    let time_plus_events = {
        let mut records = vec![dose_record(0.0, 10.0, 0), dose_record(12.0, 10.0, 1)];
        for (row, time) in [2.0, 6.0, 9.0, 11.0, 13.0, 17.0, 19.0, 21.0, 24.0]
            .iter()
            .enumerate()
        {
            records.push(observation(row + 2, *time));
        }
        timeline(records)
    };
    let time_plus = solve(
        &compile(&with_rules(
            &reached,
            stop_rule(
                json!({"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                       "select": "each"}),
                8.2,
            ),
        ))
        .unwrap(),
        &subject(&time_plus_events),
    );
    let cohort_events = {
        let mut records = vec![dose_record(0.0, 100.0, 0)];
        for (row, time) in [24.0, 47.5, 49.0, 60.0, 70.0, 80.0, 100.0, 130.0, 150.0]
            .iter()
            .enumerate()
        {
            records.push(observation(row + 1, *time));
        }
        timeline(records)
    };
    let mut cohort_spec = json!({"delay": {"source": "literal", "value": 48.0},
                                 "unit": {"symbol": "h"},
                                 "action": {"kind": "dose", "administration": "iv",
                                            "amount": {"source": "literal", "value": 75.0}}});
    cohort_spec["repeat"] = json!({"count": 4, "interval": {"source": "literal", "value": 24.0}});
    let cohort_generated = values_only(
        &compile(&with_rules(
            &rescue,
            json!([rule("cohort", state_start.clone(), vec![cohort_spec], None)]),
        ))
        .unwrap(),
        &subject(&cohort_events),
    );
    let cohort_explicit = values_only(
        &compile(&none).unwrap(),
        &subject(&with_records(
            &cohort_events,
            [48.0, 72.0, 96.0, 120.0]
                .iter()
                .enumerate()
                .map(|(i, t)| dose_record(*t, 75.0, 100 + i))
                .collect(),
        )),
    );
    let timelines = json!({
        "mtime": mtime, "time_plus": time_plus,
        "cohort": {"generated": cohort_generated, "explicit": cohort_explicit,
                   "time": subject(&cohort_events).events.iter()
                       .filter(|r| matches!(r.event, mantra_data::EventKind::Observation { .. }))
                       .map(|r| r.time).collect::<Vec<_>>()},
    });

    // 4e. Beside the model's own dose values and processed values (issue #326). A rescue dose 2 h
    // after each dose's administration, which the model lags by `LAG_i = 0.5 exp(ETA_T)`; and the
    // window `[3, 24]`'s maximum, its time and the time above 5.5 mg, which the generated rescue at
    // `TRES_i` makes, each read at 30 h by an endpoint of its own.
    let lagged = {
        let mut document = with_rules(
            &rescue,
            json!([rule(
                "after_administration",
                json!({"kind": "record", "anchor": {"kind": "dose", "basis": "administration"},
                       "select": "each"}),
                vec![literal_dose(2.0, 5.0)],
                None
            )]),
        );
        let model = &mut document["scientific_model"];
        model["parameters"].as_array_mut().unwrap().push(
            json!({"id": "LAG", "value": 0.5, "unit": {"symbol": "h"}, "domain": "positive",
                   "role": "structural"}),
        );
        model["individual_parameters"].as_array_mut().unwrap().push(
            json!({"id": "LAG_i", "unit": {"symbol": "h"},
                   "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "LAG"},
                       {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_T"}}]}}),
        );
        model["dose_values"] = json!({"lag": {"source": "individual", "id": "LAG_i"}});
        solve(&compile(&document).unwrap(), &subject(&events))
    };
    let metrics = [
        ("CMAX", json!({"kind": "maximum"}), "mg"),
        (
            "TMAX",
            json!({"kind": "time_of_maximum", "tie": "first"}),
            "h",
        ),
        (
            "TABOVE",
            json!({"kind": "duration_above", "threshold": 5.5, "boundary": "strict"}),
            "h",
        ),
    ];
    let processed_on_jump = {
        let mut document = with_rules(
            &rescue,
            json!([rule(
                "rescue",
                state_start.clone(),
                vec![json!({"delay": {"source": "individual", "id": "TRES_i"},
                            "unit": {"symbol": "h"},
                            "action": {"kind": "dose", "administration": "iv",
                                       "amount": {"source": "literal", "value": 5.0}}})],
                None
            )]),
        );
        let model = &mut document["scientific_model"];
        let (mut outputs, mut endpoints, mut processed) = (vec![], vec![], vec![]);
        for (id, metric, unit) in &metrics {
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
                "metric": metric,
                "window": {"kind": "literal", "start": 3.0, "end": 24.0,
                           "start_side": "after", "end_side": "before"},
                "availability": {"kind": "after_window", "before": {"kind": "refused"}},
                "unit": {"symbol": unit}
            }));
        }
        model["endpoints"] = json!(endpoints);
        model["interface"] = json!({"outputs": outputs});
        model["processed_values"] = json!(processed);
        let mut records = vec![dose_record(0.0, 10.0, 0)];
        for (row, (id, _, _)) in metrics.iter().enumerate() {
            records.push(json!({"subject": "1", "time": 30.0, "order": row + 1,
                                "source_row": row + 1, "kind": "observation", "value": 1.0,
                                "endpoint": id}));
        }
        let mut block = solve(&compile(&document).unwrap(), &subject(&timeline(records)));
        block["metric"] = json!(metrics.iter().map(|(id, _, _)| *id).collect::<Vec<_>>());
        block
    };
    let beside = json!({"lagged_trigger": lagged, "processed_on_jump": processed_on_jump});

    // 4f. Rule memory, guards and state reads (issue #326). A monitored regimen: 10 mg every 12 h
    // at `10 (1 - 0.25 count)` with bioavailability `1 - hold`, a visit every 24 h (before the dose
    // at its time) that lifts a hold from the previous visit and steps the dose down, then holds
    // the next doses where the amount is above 10 mg. And a top-up of `5 + A/2` at `TRES_i`, read
    // from the state just before it.
    let register = |id: &str| json!({"op": "register", "id": id});
    let constant = |value: f64| json!({"op": "constant", "value": value});
    let set = |register: &str, value: Value| {
        json!({"delay": {"source": "literal", "value": 0.0}, "unit": {"symbol": "h"},
               "action": {"kind": "set", "register": register, "value": value}})
    };
    let at_visit = json!({"kind": "record", "anchor": {"kind": "marker", "series": "VISIT"}, "select": "each"});
    let monitored = {
        let mut document = with_rules(
            &rescue,
            json!([
                {"id": "resume", "priority": 0, "trigger": at_visit,
                 "guard": {"any": [{"all": [{"cmp": "eq", "lhs": register("hold"),
                                             "rhs": constant(1.0)}]}]},
                 "events": [set("hold", constant(0.0)),
                            set("count", json!({"op": "add",
                                                "args": [register("count"), constant(1.0)]}))]},
                {"id": "hold", "priority": 1, "trigger": at_visit,
                 "guard": {"any": [{"all": [
                     {"cmp": "gt", "lhs": {"op": "assessed", "endpoint": "DV"},
                      "rhs": constant(10.0)},
                     {"cmp": "eq", "lhs": register("hold"), "rhs": constant(0.0)}]}]},
                 "events": [set("hold", constant(1.0))]}
            ]),
        );
        let model = &mut document["scientific_model"];
        model["parameters"][0]["value"] = json!(0.05);
        model["model_event_registers"] =
            json!([{"id": "hold", "initial": 0.0}, {"id": "count", "initial": 0.0}]);
        let individuals = model["individual_parameters"].as_array_mut().unwrap();
        individuals.push(json!({"id": "DOSE_i", "unit": {"symbol": "mg"},
            "expression": {"op": "multiply", "args": [constant(10.0),
                {"op": "subtract", "left": constant(1.0),
                 "right": {"op": "multiply", "args": [constant(0.25), register("count")]}}]}}));
        individuals.push(json!({"id": "GIVEN_i", "unit": {"symbol": "1"},
            "expression": {"op": "subtract", "left": constant(1.0), "right": register("hold")}}));
        model["dose_values"] = json!({"amount": {"source": "individual", "id": "DOSE_i"},
            "bioavailability": {"source": "individual", "id": "GIVEN_i"}});
        let mut records = Vec::new();
        for i in 1..6 {
            records.push(json!({"time": 24.0 * f64::from(i), "order": 0,
                                "kind": "series_event", "series": "VISIT"}));
        }
        for i in 0..12 {
            records.push(
                json!({"time": 12.0 * f64::from(i), "order": 1, "kind": "dose",
                                "administration": "iv"}),
            );
        }
        for t in [6.0, 30.0, 66.0, 78.0, 90.0, 102.0, 114.0, 126.0, 140.0] {
            records.push(json!({"time": t, "order": 2, "kind": "observation", "value": 1.0}));
        }
        let records: Vec<Value> = records
            .into_iter()
            .enumerate()
            .map(|(row, mut r)| {
                r["subject"] = json!("1");
                r["source_row"] = json!(row);
                r
            })
            .collect();
        let mut events_document = events.clone();
        events_document["records"] = json!(records);
        events_document["series"] = json!([{"id": "VISIT", "value": {"type": "marker"},
                                            "missingness": {"policy": "forbidden"}}]);
        let plan = compile(&document).unwrap();
        let mut block = solve(&plan, &subject(&events_document));
        let population = {
            let parsed: CanonicalEventDocument =
                serde_json::from_value(events_document.clone()).unwrap();
            compile_event_document(&parsed).unwrap()
        };
        let trace = trace_population(
            &plan,
            &population,
            &[("1".to_string(), ETA.to_vec())].into_iter().collect(),
        )
        .unwrap();
        let traced = &trace.subjects[0];
        block["guards"] = json!(traced
            .guards
            .iter()
            .map(
                |g| json!({"rule": g.rule, "time": g.time, "outcome": g.outcome,
                            "margin": g.margin})
            )
            .collect::<Vec<_>>());
        block["sets"] = json!(traced
            .events
            .iter()
            .filter(|e| e.kind == "set")
            .map(|e| json!({"time": e.time, "register": e.register, "value": e.value}))
            .collect::<Vec<_>>());
        block
    };
    let top_up = solve(
        &compile(&with_rules(
            &rescue,
            json!([{"id": "top_up", "trigger": {"kind": "state_start"},
                    "events": [{"delay": {"source": "individual", "id": "TRES_i"},
                                "unit": {"symbol": "h"}, "state_read": "before_application",
                                "action": {"kind": "dose", "administration": "iv",
                                    "amount": {"source": "expression", "expression":
                                        {"op": "add", "args": [constant(5.0),
                                            {"op": "multiply", "args": [constant(0.5),
                                                {"op": "state", "id": "A"}]}]}}}}]}]),
        ))
        .unwrap(),
        &subject(&events),
    );
    let memory = json!({"monitored": monitored, "top_up": top_up});

    // 5. Refusals, each with the message it gives.
    let tied = compile(&with_rules(
        &rescue,
        json!([rule(
            "r",
            state_start.clone(),
            vec![literal_dose(8.0, 1.0)],
            None
        )]),
    ))
    .unwrap();
    let both = compile(&with_rules(
        &rescue,
        json!([
            rule("a", state_start.clone(), vec![literal_dose(7.5, 1.0)], None),
            rule("b", state_start.clone(), vec![literal_dose(7.5, 2.0)], None),
        ]),
    ))
    .unwrap();
    let late = compile(&with_rules(
        &rescue,
        json!([rule(
            "late",
            state_start.clone(),
            vec![literal_dose(500.0, 1.0)],
            None
        )]),
    ))
    .unwrap();
    let population = {
        let document: CanonicalEventDocument = serde_json::from_value(events.clone()).unwrap();
        compile_event_document(&document).unwrap()
    };
    let trace = trace_population(&late, &population, &Default::default()).unwrap();
    let refusals = json!({
        "tie_with_record": refusal(&tied, &subject(&events)),
        "two_rules_one_priority": refusal(&both, &subject(&events)),
    });

    let report = json!({
        "schema": "mantra.validation.model-events-engine/v1",
        "eta": ETA,
        "timing": timing,
        "twins": twins,
        "priorities": priorities,
        "reached": reached_solution,
        "threshold_falling": falling,
        "threshold_rising": rising_solution,
        "threshold_located": located_cases,
        "threshold_detection": detection,
        "timelines": timelines,
        "beside_dose_values": beside,
        "memory": memory,
        "refusals": refusals,
        "beyond_horizon": {
            "emitted": trace.counts.emitted,
            "applied": trace.counts.applied,
            "beyond_horizon": trace.counts.beyond_horizon,
            "values": values_only(&late, &subject(&events)),
            "without_rule": values_only(&compile(&none).unwrap(), &subject(&events)),
        },
    });
    let path = root.join("validation/model_events/reports/engine.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", path.display());
}
