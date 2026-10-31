//! The engine side of `validation/clocks` (issue #303): what MANTRA computes for the page's
//! closed-form systems, written to `validation/clocks/reports/engine.json`.
//!
//! This writes only engine output (predictions and their `eta` derivatives on dense grids, the
//! clocks a likelihood reads at each record, and refusal messages). Every expected value is
//! computed independently by `validation/scripts/clocks_evidence.py`, which compares, draws and
//! renders the README.
//!
//!     cargo run --release -p mantra-engine --example clocks_evidence [-- ROOT]

use std::path::{Path, PathBuf};

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::{
    clocks::SubjectClocks, custom_likelihood::evaluate_custom_nll, simulate_subject,
    simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    GradingPolicy, ResidualError,
};
use mantra_types::Result;
use serde_json::{json, Value};

const STEPPERS: [(&str, GenericOdeSolverMethod); 4] = [
    ("bdf", GenericOdeSolverMethod::Bdf),
    ("tsit45", GenericOdeSolverMethod::Tsit45),
    ("rodas4", GenericOdeSolverMethod::Rodas4),
    ("rodas4_jet", GenericOdeSolverMethod::Rodas4Jet),
];

fn policy(method: GenericOdeSolverMethod) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        second_order: method,
        higher_order: method,
        ..GenericOdeSolverPolicy::default()
    }
}

fn fixture(root: &Path, name: &str) -> Value {
    let path = root.join("validation/clocks/fixtures").join(name);
    serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|e| panic!("{path:?}: {e}")))
        .unwrap()
}

fn compile(document: &Value) -> Result<ExecutableModelPlan> {
    load_model_package(&serde_json::to_vec(document).unwrap())?
        .package
        .compile()
}

fn subject(document: &Value) -> Result<SubjectEvents> {
    let document: CanonicalEventDocument = serde_json::from_value(document.clone()).unwrap();
    Ok(compile_event_document(&document)?.subjects.remove(0))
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

/// An events document for one subject: `records` in order, with a declared timeline when any
/// record is before zero.
fn events(records: Vec<Value>) -> Value {
    let negative = records
        .iter()
        .any(|record| record["time"].as_f64().unwrap() < 0.0);
    let records: Vec<Value> = records
        .into_iter()
        .enumerate()
        .map(|(row, mut record)| {
            record["subject"] = json!("1");
            record["source_row"] = json!(row);
            record
        })
        .collect();
    let mut document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records
    });
    if negative {
        document["timeline"] = json!({"origin": {"name": "first_dose"}});
    }
    document
}

/// Doses of `amount` at `doses` and an observation every quarter hour to 24 h, each shifted by
/// `shift`, with a state start at `shift` when it is not zero.
fn grid_events(doses: &[f64], amount: f64, shift: f64) -> Value {
    let mut records = Vec::new();
    if shift != 0.0 {
        records.push(json!({"time": shift, "kind": "state_start"}));
    }
    let grid: Vec<f64> = (1..=96).map(|i| f64::from(i) * 0.25).collect();
    let mut times: Vec<(f64, i32, Value)> = Vec::new();
    for &dose in doses {
        times.push((
            dose,
            0,
            json!({"kind": "dose", "administration": "iv", "amount": amount}),
        ));
    }
    for &t in &grid {
        times.push((t, 1, json!({"kind": "observation", "value": 1.0})));
    }
    times.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    for (time, order, mut body) in times {
        body["time"] = json!(time + shift);
        body["order"] = json!(order);
        records.push(body);
    }
    events(records)
}

/// Values and first `eta` derivatives under every stepper, and orders 2-4 from the default
/// integrator, on `subject`'s observation records.
fn curves(plan: &ExecutableModelPlan, subject: &SubjectEvents, eta: f64) -> Result<Value> {
    let mut steppers = serde_json::Map::new();
    let mut times = Vec::new();
    for (name, method) in STEPPERS {
        let rows = simulate_subject_with_sensitivities(plan, subject, &[eta], policy(method))?;
        times = rows.iter().map(|row| row.prediction.time).collect();
        steppers.insert(
            name.into(),
            json!({
                "value": rows.iter().map(|r| r.prediction.prediction).collect::<Vec<_>>(),
                "d1": rows.iter().map(|r| r.eta_derivatives[0]).collect::<Vec<_>>(),
            }),
        );
    }
    let second = simulate_subject_with_second_order_sensitivities(
        plan,
        subject,
        &[eta],
        policy(GenericOdeSolverMethod::Bdf),
    )?;
    let e = plan.fixed_parameter_ids.len();
    let higher = simulate_subject_with_joint_higher_order_sensitivities(
        plan,
        subject,
        &[eta],
        GradingPolicy::Dense,
        GenericOdeSolverPolicy::default(),
    )?;
    Ok(json!({
        "eta": eta,
        "time": times,
        "steppers": steppers,
        "d2": second.iter().map(|r| r.eta_hessian[0][0]).collect::<Vec<_>>(),
        "d3": higher.iter().map(|r| r.dual.d3[[e, e, e]]).collect::<Vec<_>>(),
        "d4": higher.iter().map(|r| r.dual.d4[[e, e, e, e]]).collect::<Vec<_>>(),
    }))
}

fn values(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Result<Vec<f64>> {
    Ok(
        simulate_subject(plan, subject, &[0.25], GenericOdeSolverPolicy::default())?
            .iter()
            .map(|p| p.prediction)
            .collect(),
    )
}

fn after_dose_model(root: &Path) -> Value {
    let mut document = fixture(root, "delayed_input.model.json");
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

fn redosed_model(root: &Path) -> Value {
    let mut document = fixture(root, "sine_elimination.model.json");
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

/// The one-value fixture with its `DV` observed term `SLOPE * clock / SIG`, so that the
/// likelihood at a record is a known multiple of the clock.
fn record_model(root: &Path, clock: Value, event_amounts: bool) -> Value {
    let mut document = fixture(root, "one_value.model.json");
    let model = &mut document["scientific_model"];
    let dv = model["endpoints"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|endpoint| endpoint["id"] == "DV")
        .unwrap();
    dv["likelihood"]["observed_nll"] = json!({"op": "divide",
        "numerator": {"op": "multiply", "args": [{"op": "fixed", "id": "SLOPE"}, clock]},
        "denominator": {"op": "fixed", "id": "SIG"}});
    if event_amounts {
        model["components"][0]["dosing"]["iv"]["dose_values"] =
            json!({"amount": {"source": "event"}});
        model["individual_parameters"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["id"] != "DOSE_i");
    }
    document
}

const SLOPE_OVER_SIG: f64 = 2.0 / 1.5;

fn record_clocks(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Result<Vec<f64>> {
    let predictions = simulate_subject(plan, subject, &[0.0], GenericOdeSolverPolicy::default())?;
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        panic!("DV is a custom likelihood");
    };
    predictions
        .iter()
        .filter(|p| p.endpoint == 0)
        .map(|p| Ok(evaluate_custom_nll(p, custom)? / SLOPE_OVER_SIG))
        .collect()
}

fn dv(time: f64, order: i32) -> Value {
    json!({"time": time, "order": order, "kind": "observation", "endpoint": "DV", "value": 1.0})
}

fn selection_events() -> Value {
    let model_dose = |time: f64, order: i32| json!({"time": time, "order": order, "kind": "dose", "administration": "iv"});
    events(vec![
        dv(1.0, 1),
        model_dose(2.0, 0),
        dv(2.0, 1),
        dv(5.0, 1),
        dv(12.0, 0),
        model_dose(12.0, 1),
        dv(15.0, 1),
    ])
}

fn anchor_events() -> Value {
    let mut document = events(vec![
        json!({"time": 1.0, "order": 0, "kind": "dose", "administration": "iv",
               "amount": 10.0, "duration": 3.0, "lag": 0.5}),
        dv(2.0, 1),
        json!({"time": 3.0, "order": 0, "kind": "series_event", "series": "ADA"}),
        dv(5.0, 1),
        json!({"time": 6.0, "order": 0, "kind": "reset", "compartments": ["A"]}),
        json!({"time": 7.0, "order": 0, "kind": "series_event", "series": "ADA"}),
        dv(8.0, 1),
        json!({"time": 9.0, "order": 0, "kind": "reset"}),
        dv(10.0, 1),
    ]);
    document["series"] = json!([{"id": "ADA", "value": {"type": "marker"},
                                 "missingness": {"policy": "forbidden"}}]);
    document
}

fn record_section(root: &Path) -> Result<Value> {
    let dose = || json!({"kind": "dose", "basis": "record"});
    let selection: Vec<(&str, Value)> = vec![
        (
            "since_last_dose_after",
            clock("time_since", dose(), json!("last"), "after"),
        ),
        (
            "since_last_dose_before",
            clock("time_since", dose(), json!("last"), "before"),
        ),
        (
            "until_next_dose_before",
            clock("time_until", dose(), json!("next"), "before"),
        ),
        (
            "until_next_dose_after",
            clock("time_until", dose(), json!("next"), "after"),
        ),
        (
            "since_first_dose",
            clock("time_since", dose(), json!("first"), "after"),
        ),
        (
            "since_second_dose",
            clock("time_since", dose(), json!({"index": 2}), "after"),
        ),
        (
            "until_second_dose",
            clock("time_until", dose(), json!({"index": 2}), "before"),
        ),
        (
            "since_previous_record",
            clock(
                "time_since",
                json!({"kind": "previous_record"}),
                json!("last"),
                "after",
            ),
        ),
        (
            "since_previous_observation",
            clock(
                "time_since",
                json!({"kind": "previous_observation", "endpoint": "DV"}),
                json!("last"),
                "after",
            ),
        ),
        (
            "since_state_start",
            clock(
                "time_since",
                json!({"kind": "state_start"}),
                json!("last"),
                "after",
            ),
        ),
    ];
    let since = |anchor: Value| clock("time_since", anchor, json!("last"), "after");
    let anchors: Vec<(&str, Value)> = vec![
        ("dose_record", since(dose())),
        (
            "dose_administration",
            since(json!({"kind": "dose", "basis": "administration"})),
        ),
        ("infusion_start", since(json!({"kind": "infusion_start"}))),
        ("infusion_end", since(json!({"kind": "infusion_end"}))),
        (
            "reset_of_a",
            since(json!({"kind": "reset", "compartments": ["A"]})),
        ),
        (
            "reset_of_all",
            since(json!({"kind": "reset", "compartments": "all"})),
        ),
        (
            "marker_last",
            since(json!({"kind": "marker", "series": "ADA"})),
        ),
        (
            "marker_first",
            clock(
                "time_since",
                json!({"kind": "marker", "series": "ADA"}),
                json!("first"),
                "after",
            ),
        ),
        (
            "extravascular_dose",
            since(json!({"kind": "dose", "basis": "record", "administration": "extravascular"})),
        ),
    ];
    let mut out = Vec::new();
    for (table, cases, event_amounts, document) in [
        ("selection", &selection, false, selection_events()),
        ("anchors", &anchors, true, anchor_events()),
    ] {
        let subject = subject(&document)?;
        let times: Vec<f64> = subject
            .events
            .iter()
            .filter(|r| r.event.is_observation())
            .map(|r| r.time)
            .collect();
        for (name, clock) in cases.iter() {
            let plan = compile(&record_model(
                root,
                guarded(clock.clone(), -1.0),
                event_amounts,
            ))?;
            out.push(json!({
                "table": table,
                "name": name,
                "clock": clock,
                "times": times,
                "values": record_clocks(&plan, &subject)?,
            }));
        }
    }
    Ok(Value::Array(out))
}

// --- Stage 4: declared and periodic clocks -------------------------------------------------

/// The delayed-input fixture with `dA/dt = R exp(eta) input` (`input` dimensionless, no
/// elimination): `A` is the dose plus `R exp(eta)` times the input's integral.
fn input_model(root: &Path, input: Value) -> Value {
    let mut document = fixture(root, "delayed_input.model.json");
    set_derivative(
        &mut document,
        json!({"op": "multiply", "args": [
            {"op": "fixed", "id": "R"}, input,
            {"op": "divide", "numerator": {"op": "individual", "id": "K_i"},
             "denominator": {"op": "fixed", "id": "K"}}]}),
    );
    document
}

fn time() -> Value {
    json!({"op": "time", "unit": h()})
}

fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}

/// The regimen of the page: cycles of 6 h from 1 h, then of 4 h from 14 h.
const REGIMEN: [(f64, f64); 2] = [(1.0, 6.0), (14.0, 4.0)];

/// A dose of 10 at 0 and an observation every quarter hour from `from` to 24 h, with `extra`
/// records (a regimen's occurrences, a birth, a state start) in their place.
fn declared_events(from: f64, extra: Vec<(f64, i32, Value)>) -> Value {
    declared_events_to(from, 24.0, extra)
}

fn declared_events_to(from: f64, to: f64, extra: Vec<(f64, i32, Value)>) -> Value {
    let mut times: Vec<(f64, i32, Value)> = extra;
    times.push((
        0.0,
        0,
        json!({"kind": "dose", "administration": "iv", "amount": 10.0}),
    ));
    let mut t = from + 0.25;
    while t <= to + 1e-9 {
        times.push((t, 1, json!({"kind": "observation", "value": 1.0})));
        t += 0.25;
    }
    times.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    events(
        times
            .into_iter()
            .map(|(time, order, mut body)| {
                body["time"] = json!(time);
                body["order"] = json!(order);
                body
            })
            .collect(),
    )
}

fn declared_section(root: &Path) -> Result<Value> {
    let phase = json!({"op": "phase", "clock": time(), "period": 6.0, "origin": 1.0,
                       "range": "unit"});
    let phase_events = declared_events(0.0, Vec::new());
    let regimen = json!({"op": "multiply", "args": [{"op": "fixed", "id": "C"},
        guarded(json!({"op": "regimen_cycle_time", "series": "MAINT", "unit": h()}), 0.0)]});
    let mut regimen_events = declared_events(
        0.0,
        REGIMEN
            .iter()
            .map(|&(start, period)| {
                (
                    start,
                    0,
                    json!({"kind": "series_event", "series": "MAINT", "value": period}),
                )
            })
            .collect(),
    );
    regimen_events["series"] = json!([{"id": "MAINT",
        "value": {"type": "numeric", "unit": "h", "lower": 0.0},
        "missingness": {"policy": "forbidden"}}]);
    let age = json!({"op": "multiply", "args": [{"op": "fixed", "id": "C"},
        {"op": "time_since", "anchor": {"kind": "marker", "series": "BIRTH"}, "select": "first",
         "side": "after", "unit": h()}]});
    let mut age_events = declared_events(
        -10.0,
        vec![
            (-10.0, -1, json!({"kind": "state_start"})),
            (-10.0, 0, json!({"kind": "series_event", "series": "BIRTH"})),
        ],
    );
    age_events["series"] = json!([{"id": "BIRTH", "value": {"type": "marker"},
                                   "missingness": {"policy": "forbidden"}}]);
    age_events["timeline"] = json!({"origin": {"name": "first_dose"}});
    let time_of_day = json!({"op": "multiply", "args": [{"op": "fixed", "id": "C"},
        guarded(json!({"op": "calendar", "projection": "time_of_day", "unit": h()}), 0.0)]});
    let calendar_events = declared_events_to(0.0, 36.0, vec![(0.0, -1, calendar_origin())]);
    Ok(json!({
        "phase_input": curves(&compile(&input_model(root, phase))?, &subject(&phase_events)?, 0.1)?,
        "calendar_input": curves(
            &compile(&input_model(root, time_of_day))?,
            &subject(&calendar_events)?,
            0.1,
        )?,
        "regimen_input":
            curves(&compile(&input_model(root, regimen))?, &subject(&regimen_events)?, 0.1)?,
        "age_input": curves(&compile(&input_model(root, age))?, &subject(&age_events)?, 0.1)?,
    }))
}

/// Event time 0 is 2024-11-03T00:00:00Z (20:00 EDT on Saturday 2 November) in New York.
fn calendar_origin() -> Value {
    json!({"kind": "calendar_origin", "instant": "2024-11-03T00:00:00Z",
           "time_zone": "America/New_York"})
}

const CALENDAR_RECORD_TIMES: [f64; 6] = [1.0, 4.5, 5.5, 6.5, 28.0, 30.0];

/// Each calendar projection at records across New York's fall-back fold.
fn calendar_record_section(root: &Path) -> Result<Value> {
    let mut records = vec![
        {
            let mut origin = calendar_origin();
            origin["time"] = json!(0.0);
            origin["order"] = json!(0);
            origin
        },
        json!({"time": 0.0, "order": 1, "kind": "dose", "administration": "iv", "amount": 1.0}),
    ];
    records.extend(CALENDAR_RECORD_TIMES.iter().map(|&t| nominal_dv(t, None)));
    let subject = subject(&events(records))?;
    let mut out = Vec::new();
    for projection in ["time_of_day", "day_of_week", "day_of_year", "date_ordinal"] {
        let clock = json!({"op": "calendar", "projection": projection, "unit": h()});
        let counted = projection != "time_of_day";
        let read = guarded(clock, -1.0);
        let read = if counted {
            json!({"op": "multiply", "args": [read, time()]})
        } else {
            read
        };
        let mut values = record_clocks(&compile(&record_model(root, read, true))?, &subject)?;
        if counted {
            for (value, t) in values.iter_mut().zip(CALENDAR_RECORD_TIMES) {
                *value /= t;
            }
        }
        out.push(
            json!({"projection": projection, "times": CALENDAR_RECORD_TIMES,
                        "values": values}),
        );
    }
    Ok(json!({"origin": calendar_origin(), "records": out}))
}

/// A CSV of New York readings across the fold, bound under each `ambiguous` rule.
const CALENDAR_CSV: &str = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,NOMTIME,BIRTH,ORIGIN\n\
s1,2024-11-02 20:00,1,100,,1,0,,0,2024-11-02 20:00,2024-11-01 08:00,2024-11-02 20:00\n\
s1,2024-11-03 00:30,0,,4.0,0,0,,1,2024-11-03 00:00,2024-11-01 08:00,2024-11-02 20:00\n\
s1,2024-11-03 01:30,0,,3.0,0,0,,1,,,2024-11-02 20:00\n\
s1,2024-11-03 20:00,0,,1.0,0,0,,1,2024-11-03 20:00,2024-11-01 08:00,2024-11-02 20:00\n";

fn calendar_binding_section(root: &Path) -> Result<Value> {
    let path = root.join("fixtures/one_compartment_oral.binding.json");
    let mut out = Vec::new();
    for ambiguous in ["earlier", "later", "reject"] {
        let mut profile: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        profile["columns"]["nominal_time"] = json!("NOMTIME");
        profile["anchor_columns"] = json!([{"column": "BIRTH", "series": "BIRTH"}]);
        profile["timeline"] = json!({"origin": {"name": "first_dose"}});
        profile["calendar"] = json!({"format": "%Y-%m-%d %H:%M", "time_zone": "America/New_York",
                                     "ambiguous": ambiguous, "origin_column": "ORIGIN"});
        let profile: mantra_data::DataBindingProfile = serde_json::from_value(profile).unwrap();
        let outcome = mantra_data::bind_csv(&profile, CALENDAR_CSV.as_bytes());
        let entry = match outcome.document {
            Some(document) => json!({
                "ambiguous": ambiguous,
                "records": document.records.iter().map(|record| json!({
                    "source_row": record.source_row,
                    "kind": serde_json::to_value(&record.event).unwrap()["kind"],
                    "time": record.time,
                    "nominal_time": record.nominal_time,
                })).collect::<Vec<_>>(),
            }),
            None => json!({
                "ambiguous": ambiguous,
                "refusal": outcome.report.diagnostics[0].message,
            }),
        };
        out.push(entry);
    }
    Ok(json!({"csv": CALENDAR_CSV, "bindings": out}))
}

fn tagged_dose(time: f64, formulation: &str) -> Value {
    json!({"time": time, "order": 0, "kind": "dose", "administration": "iv", "amount": 1.0,
           "tags": {"formulation": formulation}})
}

fn nominal_dv(time: f64, nominal: Option<f64>) -> Value {
    let mut record = dv(time, 1);
    if let Some(nominal) = nominal {
        record["nominal_time"] = json!(nominal);
    }
    record
}

/// Records off their schedule, around tablet doses at 0 and 8 and a solution dose at 4.
fn declared_record_events() -> Value {
    let mut document = events(vec![
        tagged_dose(0.0, "tablet"),
        nominal_dv(1.1, Some(1.0)),
        nominal_dv(2.2, None),
        tagged_dose(4.0, "solution"),
        nominal_dv(5.9, Some(6.0)),
        tagged_dose(8.0, "tablet"),
        nominal_dv(8.0, Some(8.0)),
        nominal_dv(13.5, Some(12.0)),
    ]);
    document["dose_tags"] = json!([{"id": "formulation", "levels": ["tablet", "solution"],
                                    "missingness": {"policy": "forbidden"}}]);
    document
}

const DECLARED_RECORD_TIMES: [f64; 5] = [1.1, 2.2, 5.9, 8.0, 13.5];

fn declared_record_section(root: &Path) -> Result<Value> {
    let dose = |filter: Option<&str>| {
        let mut anchor = json!({"kind": "dose", "basis": "record"});
        if let Some(level) = filter {
            anchor["tag"] = json!("formulation");
            anchor["level"] = json!(level);
        }
        anchor
    };
    let since = |anchor: Value| clock("time_since", anchor, json!("last"), "after");
    let until = clock("time_until", dose(None), json!("next"), "before");
    let phase = |clock: Value| json!({"op": "phase", "clock": clock, "period": 2.0, "origin": 0.5, "range": "unit"});
    // (name, clock, whether the clock is dimensionless and read times the record's time)
    let cases: Vec<(&str, Value, bool)> = vec![
        (
            "nominal_time",
            json!({"op": "nominal_time", "unit": h()}),
            false,
        ),
        ("actual_time", time(), false),
        ("since_tablet_dose", since(dose(Some("tablet"))), false),
        ("since_solution_dose", since(dose(Some("solution"))), false),
        ("since_any_dose", since(dose(None)), false),
        ("phase_since_dose", phase(since(dose(None))), true),
        ("phase_until_dose", phase(until), true),
    ];
    let document = declared_record_events();
    let subject = subject(&document)?;
    let mut out = Vec::new();
    for (name, clock, dimensionless) in cases {
        let read = if clock["op"] == "time" {
            clock.clone()
        } else {
            guarded(clock.clone(), -1.0)
        };
        let read = if dimensionless {
            json!({"op": "multiply", "args": [read, time()]})
        } else {
            read
        };
        let plan = compile(&record_model(root, read, true))?;
        let mut values = record_clocks(&plan, &subject)?;
        if dimensionless {
            for (value, t) in values.iter_mut().zip(DECLARED_RECORD_TIMES) {
                *value /= t;
            }
        }
        out.push(
            json!({"name": name, "clock": clock, "times": DECLARED_RECORD_TIMES,
                        "values": values}),
        );
    }
    Ok(Value::Array(out))
}

/// Occasions open at every second dose and periods at every dose of the period-recovery
/// fixture; the clocks are read from the resolver at each observation.
fn occasion_section(root: &Path) -> Result<Value> {
    let path = root.join(
        "validation/nested_random_effects/fixtures/one_compartment_period_recovery.model.json",
    );
    let mut document: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let since = |kind: &str| {
        guarded(
            clock("time_since", json!({"kind": kind}), json!("last"), "after"),
            -1.0,
        )
    };
    let parameters = document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap();
    for (id, kind) in [("OCC_T", "occasion_start"), ("PER_T", "period_start")] {
        parameters.push(json!({"id": id, "unit": h(), "expression": since(kind)}));
    }
    let plan = compile(&document)?;
    let mut records = Vec::new();
    for dose in [0.0, 10.0, 20.0, 30.0] {
        records.push(json!({"time": dose, "order": 0, "kind": "dose",
                            "administration": "extravascular", "amount": 100.0}));
        records.push(
            json!({"time": dose + 5.0, "order": 1, "kind": "observation",
                            "value": 1.0}),
        );
    }
    let subject = subject(&events(records))?;
    let clocks = SubjectClocks::resolve(&plan, &subject)?;
    let mut out = Vec::new();
    for kind in ["occasion_start", "period_start"] {
        let compiled = plan
            .clocks
            .iter()
            .find(|clock| clock.describe().contains(kind))
            .expect("the clock is compiled");
        let (a, b, scale) = compiled.leaf.formula();
        let observed: Vec<(usize, f64)> = subject
            .events
            .iter()
            .enumerate()
            .filter(|(_, record)| record.event.is_observation())
            .map(|(index, record)| (index, record.time))
            .collect();
        let values: Vec<f64> = observed
            .iter()
            .map(|&(index, t)| {
                let slots = clocks.at_record(&subject, index);
                if slots[&compiled.defined_id] == 0.0 {
                    -1.0
                } else {
                    scale * (a * t + b * slots[&compiled.offset_id])
                }
            })
            .collect();
        out.push(json!({"name": kind,
                        "times": observed.iter().map(|o| o.1).collect::<Vec<_>>(),
                        "values": values}));
    }
    Ok(Value::Array(out))
}

fn declared_refusals(root: &Path) -> Result<Vec<(&'static str, String)>> {
    let record = |nll: Value| compile(&record_model(root, nll, true));
    let in_dynamics = |input: Value| compile(&input_model(root, input));
    let nominal = json!({"op": "nominal_time", "unit": h()});
    let phase_of = |clock: Value, period: f64| {
        json!({"op": "multiply", "args": [time(),
            {"op": "phase", "clock": clock, "period": period, "origin": 0.0, "range": "unit"}]})
    };
    let unguarded_nominal = record(nominal.clone())?;
    let mut no_period = declared_events(
        0.0,
        vec![(
            1.0,
            0,
            json!({"kind": "series_event", "series": "MAINT", "value": -6.0}),
        )],
    );
    no_period["series"] = json!([{"id": "MAINT", "value": {"type": "numeric", "unit": "h"},
                                  "missingness": {"policy": "forbidden"}}]);
    let regimen = in_dynamics(
        json!({"op": "multiply", "args": [{"op": "fixed", "id": "C"},
        guarded(json!({"op": "regimen_cycle_time", "series": "MAINT", "unit": h()}), 0.0)]}),
    )?;
    let occasion = record(guarded(
        clock(
            "time_since",
            json!({"kind": "occasion_start"}),
            json!("last"),
            "after",
        ),
        -1.0,
    ))?;
    Ok(vec![
        (
            "a nominal time in the dynamics",
            message(in_dynamics(json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "C"}, guarded(nominal.clone(), 0.0)]}))),
        ),
        (
            "an unguarded nominal time at a record without one",
            message(simulate_subject(
                &unguarded_nominal,
                &subject(&declared_record_events())?,
                &[0.0],
                GenericOdeSolverPolicy::default(),
            )),
        ),
        (
            "a dose tag without a level",
            message(record(guarded(
                clock(
                    "time_since",
                    json!({"kind": "dose", "basis": "record", "tag": "formulation"}),
                    json!("last"),
                    "after",
                ),
                -1.0,
            ))),
        ),
        (
            "a phase of a phase",
            message(record(phase_of(
                json!({"op": "phase", "clock": time(), "period": 2.0, "origin": 0.0,
                       "range": "unit"}),
                2.0,
            ))),
        ),
        (
            "a phase of a value that is not a clock",
            message(record(phase_of(constant(3.0), 2.0))),
        ),
        (
            "a phase period that is not positive",
            message(record(phase_of(time(), 0.0))),
        ),
        (
            "a regimen occurrence without a period",
            message(simulate_subject(
                &regimen,
                &subject(&no_period)?,
                &[0.0],
                GenericOdeSolverPolicy::default(),
            )),
        ),
        (
            "a calendar clock of a subject without a calendar origin",
            message(simulate_subject(
                &record(json!({"op": "calendar", "projection": "time_of_day", "unit": h()}))?,
                &subject(&declared_record_events())?,
                &[0.0],
                GenericOdeSolverPolicy::default(),
            )),
        ),
        (
            "a calendar origin in a zone the bundled tz database does not have",
            message(subject(&{
                let mut document = declared_record_events();
                let mut origin = calendar_origin();
                origin["time_zone"] = json!("Mars/Olympus_Mons");
                origin["time"] = json!(0.0);
                origin["order"] = json!(-1);
                origin["subject"] = json!("1");
                origin["source_row"] = json!(99);
                document["records"]
                    .as_array_mut()
                    .unwrap()
                    .insert(0, origin);
                document
            })),
        ),
        (
            "an occasion start without an occasion-level block",
            message(simulate_subject(
                &occasion,
                &subject(&declared_record_events())?,
                &[0.0],
                GenericOdeSolverPolicy::default(),
            )),
        ),
    ])
}

fn message<T>(result: Result<T>) -> String {
    match result {
        Ok(_) => "accepted".into(),
        Err(error) => error.to_string(),
    }
}

fn refusals(root: &Path) -> Result<Value> {
    let dose = json!({"kind": "dose", "basis": "record"});
    let in_dynamics = |clock: Value| {
        let mut document = after_dose_model(root);
        set_derivative(
            &mut document,
            json!({"op": "subtract",
                "left": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "R"}, {"op": "fixed", "id": "C"}, guarded(clock, 0.0)]},
                "right": {"op": "multiply", "args": [
                    {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}}),
        );
        compile(&document)
    };
    let mut wrong_unit = clock("time_since", dose.clone(), json!("last"), "after");
    wrong_unit["unit"] = json!({"symbol": "mg"});
    let mut dose_value = fixture(root, "one_value.model.json");
    dose_value["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|p| p["id"] == "DOSE_i")
        .unwrap()["expression"]["args"][1] = guarded(
        clock("time_since", dose.clone(), json!("last"), "before"),
        0.0,
    );
    let unguarded = compile(&record_model(root, since_last_dose(), false))?;
    let mut until = after_dose_model(root);
    set_derivative(
        &mut until,
        json!({"op": "subtract",
            "left": {"op": "multiply", "args": [
                {"op": "fixed", "id": "R"}, {"op": "fixed", "id": "C"},
                clock("time_until", dose.clone(), json!("next"), "before")]},
            "right": {"op": "multiply", "args": [
                {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}}),
    );
    let until = compile(&until)?;
    let mut gut = after_dose_model(root);
    set_derivative(
        &mut gut,
        json!({"op": "subtract",
            "left": {"op": "multiply", "args": [
                {"op": "fixed", "id": "R"}, {"op": "fixed", "id": "C"},
                guarded(clock("time_since", json!({"kind": "reset", "compartments": ["GUT"]}),
                              json!("last"), "after"), 0.0)]},
            "right": {"op": "multiply", "args": [
                {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}}),
    );
    let gut = compile(&gut)?;
    let doses = grid_events(&[0.0, 12.0], 10.0, 0.0);
    let cases = vec![
        (
            "time since the next anchor",
            message(in_dynamics(clock(
                "time_since",
                dose.clone(),
                json!("next"),
                "after",
            ))),
        ),
        (
            "time until the last anchor",
            message(in_dynamics(clock(
                "time_until",
                dose.clone(),
                json!("last"),
                "after",
            ))),
        ),
        (
            "anchor index 0",
            message(in_dynamics(clock(
                "time_since",
                dose.clone(),
                json!({"index": 0}),
                "after",
            ))),
        ),
        (
            "a previous record in the dynamics",
            message(in_dynamics(clock(
                "time_since",
                json!({"kind": "previous_record"}),
                json!("last"),
                "after",
            ))),
        ),
        (
            "a clock unit that is not a time",
            message(in_dynamics(wrong_unit)),
        ),
        (
            "an anchored clock in a dose value",
            message(compile(&dose_value)),
        ),
        (
            "an unguarded read at a record before any anchor",
            message(simulate_subject(
                &unguarded,
                &subject(&selection_events())?,
                &[0.0],
                GenericOdeSolverPolicy::default(),
            )),
        ),
        (
            "an unguarded read in the dynamics after the last anchor",
            message(simulate_subject(
                &until,
                &subject(&doses)?,
                &[0.0],
                GenericOdeSolverPolicy::default(),
            )),
        ),
        (
            "a reset of an undeclared compartment",
            message(simulate_subject(
                &gut,
                &subject(&doses)?,
                &[0.0],
                GenericOdeSolverPolicy::default(),
            )),
        ),
    ];
    let mut cases = cases;
    cases.extend(declared_refusals(root)?);
    cases.extend(switch_refusals(root)?);
    Ok(Value::Array(
        cases
            .into_iter()
            .map(|(case, message)| json!({"case": case, "message": message}))
            .collect(),
    ))
}

/// Stage 5: the instants that move with the parameters. `T = TLAG exp(ETA_T)` and
/// `k = K exp(ETA_K)` at `SWITCH_ETA`; derivatives are taken along `ETA_T`.
const SWITCH_ETA: [f64; 2] = [0.1, 0.1];

fn switch_models(root: &Path) -> [(&'static str, Value, &'static str); 6] {
    let jump = fixture(root, "moving_switch.model.json");
    let mut kink = jump.clone();
    kink["scientific_model"]["components"][0]["derivatives"][0]["left"] = json!({
        "op": "divide",
        "numerator": {"op": "multiply", "args": [{"op": "fixed", "id": "R"},
            {"op": "relu", "arg": {"op": "subtract", "left": time(),
                "right": {"op": "individual", "id": "TLAG_i"}}}]},
        "denominator": {"op": "fixed", "id": "TLAG"}});
    let mut lagged = jump.clone();
    lagged["scientific_model"]["components"][0]["derivatives"][0] = json!({"op": "negate",
        "arg": {"op": "multiply", "args": [{"op": "individual", "id": "K_i"},
            {"op": "state", "id": "A"}]}});
    lagged["scientific_model"]["components"][0]["dosing"] = json!({"mode": "routes",
        "iv": {"compartment": "A",
               "dose_values": {"lag": {"source": "individual", "id": "TLAG_i"}}}});
    // The owner's smoothing (Stage 5): the jump blended over a 1 h window, and the lagged dose's
    // arrival spread over 1 h.
    let mut smoothed = jump.clone();
    smoothed["scientific_model"]["components"][0]["derivatives"][0]["left"]["smoothing"] =
        json!({"width": 1.0, "unit": {"symbol": "h"}});
    let mut spread = lagged.clone();
    spread["scientific_model"]["components"][0]["dosing"]["iv"]["dose_values"]["lag_spread"] =
        json!({"width": 1.0, "unit": {"symbol": "h"}});
    [
        ("jump", jump, "integrator"),
        ("kink", kink, "integrator"),
        ("lagged_dose", lagged.clone(), "integrator"),
        ("lagged_dose_exponential", lagged, "auto"),
        ("smoothed_jump", smoothed, "integrator"),
        ("spread_dose", spread, "integrator"),
    ]
}

/// [`curves`] for a plan with two random effects, along `ETA_T`, on the solver `backend`.
fn switch_curves(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    backend: &str,
) -> Result<Value> {
    let backend: mantra_model::GenericOdeBackendChoice =
        serde_json::from_value(json!(backend)).expect("a backend request");
    let solver = |method| GenericOdeSolverPolicy {
        backend,
        ..policy(method)
    };
    let mut steppers = serde_json::Map::new();
    let mut times = Vec::new();
    for (name, method) in STEPPERS {
        let rows = simulate_subject_with_sensitivities(plan, subject, &SWITCH_ETA, solver(method))?;
        times = rows.iter().map(|row| row.prediction.time).collect();
        steppers.insert(
            name.into(),
            json!({
                "value": rows.iter().map(|r| r.prediction.prediction).collect::<Vec<_>>(),
                "d1": rows.iter().map(|r| r.eta_derivatives[1]).collect::<Vec<_>>(),
            }),
        );
    }
    let second = simulate_subject_with_second_order_sensitivities(
        plan,
        subject,
        &SWITCH_ETA,
        solver(GenericOdeSolverMethod::Bdf),
    )?;
    let e = plan.fixed_parameter_ids.len() + 1;
    let higher = simulate_subject_with_joint_higher_order_sensitivities(
        plan,
        subject,
        &SWITCH_ETA,
        GradingPolicy::Dense,
        GenericOdeSolverPolicy {
            backend,
            ..GenericOdeSolverPolicy::default()
        },
    )?;
    Ok(json!({
        "eta": SWITCH_ETA,
        "time": times,
        "steppers": steppers,
        "d2": second.iter().map(|r| r.eta_hessian[1][1]).collect::<Vec<_>>(),
        "d3": higher.iter().map(|r| r.dual.d3[[e, e, e]]).collect::<Vec<_>>(),
        "d4": higher.iter().map(|r| r.dual.d4[[e, e, e, e]]).collect::<Vec<_>>(),
    }))
}

fn switch_section(root: &Path) -> Result<Value> {
    let subject = subject(&grid_events(&[0.0], 10.0, 0.0))?;
    let mut out = serde_json::Map::new();
    for (name, document, backend) in switch_models(root) {
        out.insert(
            name.into(),
            switch_curves(&compile(&document)?, &subject, backend)?,
        );
    }
    Ok(Value::Object(out))
}

fn switch_refusals(root: &Path) -> Result<Vec<(&'static str, String)>> {
    let jump = fixture(root, "moving_switch.model.json");
    let mut on_state = jump.clone();
    on_state["scientific_model"]["components"][0]["derivatives"][0]["left"]["rhs"] = json!({
        "op": "multiply", "args": [{"op": "individual", "id": "TLAG_i"},
            {"op": "divide", "numerator": {"op": "state", "id": "A"},
             "denominator": {"op": "state", "id": "A"}}]});
    let mut output = fixture(root, "one_value.model.json");
    let gap = output["scientific_model"]["interface"]["outputs"][0]["expression"].clone();
    output["scientific_model"]["interface"]["outputs"][0]["expression"] = json!({
        "op": "select", "cmp": "ge", "lhs": time(),
        "rhs": {"op": "divide", "numerator": constant(1.0),
                "denominator": {"op": "fixed", "id": "K"}},
        "then": gap, "otherwise": constant(0.0)});
    let mut duration = jump.clone();
    duration["scientific_model"]["components"][0]["dosing"] = json!({"mode": "routes",
        "iv": {"compartment": "A",
               "dose_values": {"duration": {"source": "individual", "id": "TLAG_i"}}}});
    // A second dose at 6 h, where `T = 6 exp(0)` falls: the derivative there is one-sided.
    let plan = compile(&jump)?;
    let coincident = events(vec![
        json!({"time": 0.0, "order": 0, "kind": "dose", "administration": "iv", "amount": 10.0}),
        json!({"time": 6.0, "order": 0, "kind": "dose", "administration": "iv", "amount": 10.0}),
        json!({"time": 12.0, "order": 1, "kind": "observation", "value": 1.0}),
    ]);
    Ok(vec![
        (
            "a switch whose instant reads the state",
            message(compile(&on_state)),
        ),
        (
            "a switch that moves with a parameter in an output",
            message(compile(&output)),
        ),
        (
            "a model-sourced infusion duration on a directly dosed generic_ode",
            message(compile(&duration)),
        ),
        (
            "a moving switch at a dose time",
            message(simulate_subject_with_sensitivities(
                &plan,
                &subject(&coincident)?,
                &[0.0, 0.0],
                GenericOdeSolverPolicy::default(),
            )),
        ),
    ])
}

fn main() -> Result<()> {
    let root = std::env::args()
        .nth(1)
        .map_or_else(|| PathBuf::from("."), PathBuf::from);
    let sine = compile(&fixture(&root, "sine_elimination.model.json"))?;
    let delayed = compile(&fixture(&root, "delayed_input.model.json"))?;
    let after_dose = compile(&after_dose_model(&root))?;
    let redosed = compile(&redosed_model(&root))?;
    let sine_events = grid_events(&[0.0, 12.0], 100.0, 0.0);
    let delayed_events = grid_events(&[0.0], 10.0, 0.0);
    let after_events = grid_events(&[0.0, 12.0], 10.0, 0.0);
    // The origin-shift control: the same records and a state start 8 h earlier on the clock.
    let shift = -8.0;
    let shift_rows = |plan: &ExecutableModelPlan, amount: f64| -> Result<Value> {
        let at_origin = values(plan, &subject(&grid_events(&[0.0, 12.0], amount, 0.0))?)?;
        let shifted = values(plan, &subject(&grid_events(&[0.0, 12.0], amount, shift))?)?;
        Ok(json!({"at_origin": at_origin, "shifted": shifted}))
    };
    let report = json!({
        "issue": 303,
        "description": "Engine output for validation/clocks; expected values are computed by \
    validation/scripts/clocks_evidence.py.",
        "literal_time": {
            "sine": curves(&sine, &subject(&sine_events)?, 0.3)?,
            "delayed": curves(&delayed, &subject(&delayed_events)?, 0.1)?,
        },
        "anchored": {
            "after_dose": curves(&after_dose, &subject(&after_events)?, 0.1)?,
            "redosed": curves(&redosed, &subject(&sine_events)?, 0.25)?,
        },
        "origin_shift": {
            "shift": shift,
            "eta": 0.25,
            "time": (1..=96).map(|i| f64::from(i) * 0.25).collect::<Vec<_>>(),
            "redosed": shift_rows(&redosed, 100.0)?,
            "sine": shift_rows(&sine, 100.0)?,
        },
        "records": record_section(&root)?,
        "declared": declared_section(&root)?,
        "declared_records": declared_record_section(&root)?,
        "occasion_records": occasion_section(&root)?,
        "calendar_records": calendar_record_section(&root)?,
        "calendar_binding": calendar_binding_section(&root)?,
        "switch": switch_section(&root)?,
        "refusals": refusals(&root)?,
    });
    let path = root.join("validation/clocks/reports/engine.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", path.display());
    Ok(())
}
