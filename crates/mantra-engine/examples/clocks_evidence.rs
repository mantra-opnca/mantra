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
    clocks::SubjectClocks,
    custom_likelihood::evaluate_custom_nll,
    derived_metrics::{compute_derived_metrics, DerivedMetricRequest},
    simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, GradingPolicy, ResidualError, RuntimePolicy,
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

// --- Stage 7: signed prehistory, the one time, execution invariance, units, trajectories --------

/// A copy of `document` with `extra` records added, in canonical order, rows renumbered.
fn with_records(document: &Value, extra: Vec<Value>) -> Value {
    let mut document = document.clone();
    let records = document["records"].as_array_mut().unwrap();
    for mut record in extra {
        record["subject"] = json!("1");
        records.push(record);
    }
    records.sort_by(|a, b| {
        let key = |r: &Value| {
            (
                r["time"].as_f64().unwrap(),
                r["order"].as_i64().unwrap_or(0),
            )
        };
        let (ta, oa) = key(a);
        let (tb, ob) = key(b);
        ta.total_cmp(&tb).then(oa.cmp(&ob))
    });
    for (row, record) in records.iter_mut().enumerate() {
        record["source_row"] = json!(row);
    }
    document
}

/// Observation records at `from + 0.37 + 0.61 k` up to `to`: off every grid of the page, so each
/// is one more solver stop and restart. `order` keeps a record that lands on another's time
/// distinct from it.
fn extra_observations(from: f64, to: f64, endpoint: Option<&str>, order: i32) -> Vec<Value> {
    let mut out = Vec::new();
    let mut t = from + 0.37;
    while t < to {
        let mut record = json!({"time": t, "order": order, "kind": "observation", "value": 1.0});
        if let Some(endpoint) = endpoint {
            record["endpoint"] = json!(endpoint);
        }
        out.push(record);
        t += 0.61;
    }
    out
}

/// The inert switch: the first derivative times a `select` on `time_since(INERT)` whose two
/// branches are both 1, a clock whose anchors are stops of the solve and change nothing else.
fn with_inert_clock(document: &Value, unit: &str) -> Value {
    let mut document = document.clone();
    let derivative = &mut document["scientific_model"]["components"][0]["derivatives"][0];
    let clock = json!({"op": "time_since", "anchor": {"kind": "marker", "series": "INERT"},
                       "select": "last", "side": "after", "unit": {"symbol": unit}});
    let inner = json!({"op": "select", "cmp": "ge", "lhs": clock, "rhs": constant(-1.0),
                       "then": constant(1.0), "otherwise": constant(1.0)});
    let factor = json!({"op": "select", "cmp": "ge",
                        "lhs": {"op": "has_time_anchor", "clock": clock},
                        "rhs": constant(0.5), "then": inner, "otherwise": constant(1.0)});
    *derivative = json!({"op": "multiply", "args": [derivative.clone(), factor]});
    document
}

fn with_inert_markers(document: &Value, times: &[f64]) -> Value {
    let mut document = with_records(
        document,
        times
            .iter()
            .map(|&t| json!({"time": t, "order": 0, "kind": "series_event", "series": "INERT"}))
            .collect(),
    );
    let series = document["series"].as_array().cloned().unwrap_or_default();
    let mut series: Vec<Value> = series;
    series.push(json!({"id": "INERT", "value": {"type": "marker"},
                       "missingness": {"policy": "forbidden"}}));
    document["series"] = Value::Array(series);
    document
}

/// A record's time, endpoint, prediction and first `eta` derivative.
type KeyedRow = (f64, usize, f64, f64);

/// Predictions and first `eta` derivatives keyed by (time, endpoint), with the number of distinct
/// instants after the state start where a clock stops the solve.
fn keyed_run(
    plan: &ExecutableModelPlan,
    document: &Value,
    eta: f64,
    solver: GenericOdeSolverPolicy,
) -> Result<(Vec<KeyedRow>, usize)> {
    let subject = subject(document)?;
    let mut stops: Vec<f64> = SubjectClocks::resolve(plan, &subject)?
        .dynamics_breakpoints()
        .iter()
        .map(|b| b.time)
        .filter(|&t| t > subject.state_start())
        .collect();
    stops.sort_by(f64::total_cmp);
    stops.dedup();
    let stops = stops.len();
    let rows = simulate_subject_with_sensitivities(plan, &subject, &[eta], solver)?;
    Ok((
        rows.iter()
            .map(|r| {
                (
                    r.prediction.time,
                    r.prediction.endpoint,
                    r.prediction.prediction,
                    r.eta_derivatives[0],
                )
            })
            .collect(),
        stops,
    ))
}

fn integrator() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    }
}

/// One system run as committed and under each change to its execution: the predictions and
/// first derivatives at the committed records, and the solver stops each run took.
fn invariance_case(
    name: &str,
    plan: &ExecutableModelPlan,
    document: &Value,
    eta: f64,
    variants: Vec<(&str, ExecutableModelPlan, Value, GenericOdeSolverPolicy)>,
    solver: GenericOdeSolverPolicy,
) -> Result<Value> {
    let (base, base_stops) = keyed_run(plan, document, eta, solver)?;
    let mut out = Vec::new();
    for (change, plan, document, solver) in variants {
        let (rows, stops) = keyed_run(&plan, &document, eta, solver)?;
        let at = |time: f64, endpoint: usize| {
            rows.iter()
                .find(|r| r.0 == time && r.1 == endpoint)
                .map(|r| (r.2, r.3))
                .unwrap()
        };
        let (value, d1): (Vec<f64>, Vec<f64>) = base.iter().map(|r| at(r.0, r.1)).unzip();
        out.push(
            json!({"change": change, "clock_stops": stops, "records": rows.len(),
                        "record_times": rows.iter().map(|r| r.0).collect::<Vec<_>>(),
                        "value": value, "d1": d1}),
        );
    }
    Ok(json!({
        "system": name,
        "eta": eta,
        "time": base.iter().map(|r| r.0).collect::<Vec<_>>(),
        "endpoint": base.iter().map(|r| r.1).collect::<Vec<_>>(),
        "value": base.iter().map(|r| r.2).collect::<Vec<_>>(),
        "d1": base.iter().map(|r| r.3).collect::<Vec<_>>(),
        "clock_stops": base_stops,
        "records": base.len(),
        "variants": out,
    }))
}

fn invariance_section(root: &Path) -> Result<Value> {
    let default = GenericOdeSolverPolicy::default;
    let sine_model = fixture(root, "sine_elimination.model.json");
    let sine = compile(&sine_model)?;
    let sine_events = grid_events(&[0.0, 12.0], 100.0, 0.0);
    let inert_hours = [1.1, 3.3, 5.6, 9.2, 13.7, 17.9, 21.4];
    let prehistory_model = fixture(root, "prehistory.model.json");
    let prehistory = compile(&prehistory_model)?;
    let prehistory_events = fixture(root, "prehistory.events.json");
    let inert_days = [-51.3, -30.9, -12.2, 3.3, 10.8, 21.7];
    let one_model = fixture(root, "one_value.model.json");
    let one = compile(&one_model)?;
    let one_events = fixture(root, "one_value.events.json");
    let gap_extra = |document: &Value| {
        let mut extra = extra_observations(0.0, 24.0, Some("DV"), 3);
        extra.extend(extra_observations(0.0, 24.0, Some("GAP"), 4));
        with_records(document, extra)
    };
    Ok(json!([
        invariance_case(
            "sine",
            &sine,
            &sine_events,
            0.3,
            vec![
                (
                    "40 more records",
                    sine.clone(),
                    with_records(&sine_events, extra_observations(0.0, 24.0, None, 2)),
                    default()
                ),
                (
                    "an inert clock with 7 anchors",
                    compile(&with_inert_clock(&sine_model, "h"))?,
                    with_inert_markers(&sine_events, &inert_hours),
                    default()
                ),
                (
                    "both",
                    compile(&with_inert_clock(&sine_model, "h"))?,
                    with_inert_markers(
                        &with_records(&sine_events, extra_observations(0.0, 24.0, None, 2)),
                        &inert_hours
                    ),
                    default()
                ),
            ],
            default()
        )?,
        invariance_case(
            "prehistory",
            &prehistory,
            &prehistory_events,
            0.2,
            vec![
                (
                    "144 more records",
                    prehistory.clone(),
                    with_records(
                        &prehistory_events,
                        extra_observations(-60.0, 28.0, Some("DV"), 2)
                    ),
                    default()
                ),
                (
                    "an inert clock with 6 anchors",
                    compile(&with_inert_clock(&prehistory_model, "d"))?,
                    with_inert_markers(&prehistory_events, &inert_days),
                    default()
                ),
            ],
            default()
        )?,
        invariance_case(
            "one_value",
            &one,
            &one_events,
            0.1,
            vec![
                (
                    "the integrator in place of the matrix exponential",
                    one.clone(),
                    one_events.clone(),
                    integrator()
                ),
                (
                    "78 more records (matrix exponential)",
                    one.clone(),
                    gap_extra(&one_events),
                    default()
                ),
                (
                    "78 more records (integrator)",
                    one.clone(),
                    gap_extra(&one_events),
                    integrator()
                ),
            ],
            default()
        )?,
    ]))
}

/// The one-value fixture at its records on both backends, from its own state start and from
/// one at -4 h: the output `time - T`, the amount, and the time the likelihood read (from its
/// `observed_nll`, `0.5 (t / 1.5)^2 + ln 1.5` at an observation `3 t`).
fn one_value_section(root: &Path) -> Result<Value> {
    let plan = compile(&fixture(root, "one_value.model.json"))?;
    let events = fixture(root, "one_value.events.json");
    let mut early = with_records(
        &events,
        vec![json!({"time": -4.0, "order": -1, "kind": "state_start"})],
    );
    early["timeline"] = json!({"origin": {"name": "first_dose"}});
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        panic!("DV is a custom likelihood");
    };
    let mut out = Vec::new();
    for (start, document) in [(0.0, &events), (-4.0, &early)] {
        for (backend, solver) in [
            ("matrix_exponential", GenericOdeSolverPolicy::default()),
            ("integrator", integrator()),
        ] {
            let rows = simulate_subject(&plan, &subject(document)?, &[0.1], solver)?;
            let dv: Vec<_> = rows.iter().filter(|p| p.endpoint == 0).collect();
            let gap: Vec<_> = rows.iter().filter(|p| p.endpoint == 1).collect();
            out.push(json!({
                "state_start": start,
                "backend": backend,
                "time": dv.iter().map(|p| p.time).collect::<Vec<_>>(),
                "amount": dv.iter().map(|p| p.prediction).collect::<Vec<_>>(),
                "observed_nll": dv.iter().map(|p| evaluate_custom_nll(p, custom))
                    .collect::<Result<Vec<_>>>()?,
                "gap": gap.iter().map(|p| p.prediction).collect::<Vec<_>>(),
            }));
        }
    }
    Ok(json!({"eta": 0.1, "runs": out}))
}

/// The sine subject as a CSV in minutes, bound with and without the conversion to hours, run
/// by the model in hours and by the same model re-declared in minutes.
fn units_section(root: &Path) -> Result<Value> {
    let mut csv = String::from("ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER\n");
    for &dose in &[0.0, 720.0] {
        csv.push_str(&format!("1,{dose},1,100,,1,0,,0\n"));
    }
    for i in 1..=96 {
        csv.push_str(&format!("1,{},0,,1.0,0,0,,1\n", i * 15));
    }
    let profile_path = root.join("fixtures/one_compartment_oral.binding.json");
    let bind = |canonical: &str, factor: f64| -> Value {
        let mut profile: Value =
            serde_json::from_slice(&std::fs::read(&profile_path).unwrap()).unwrap();
        profile["default_route"] = json!("bolus");
        profile["units"]["time"] =
            json!({"source_unit": "min", "canonical_unit": canonical, "factor": factor});
        profile["units"]["rate"] = json!({"source_unit": "mg/min", "canonical_unit": format!("mg/{canonical}"),
                   "factor": 1.0 / factor});
        let profile: mantra_data::DataBindingProfile = serde_json::from_value(profile).unwrap();
        let outcome = mantra_data::bind_csv(&profile, csv.as_bytes());
        serde_json::to_value(outcome.document.expect("the sine CSV binds")).unwrap()
    };
    let in_hours = bind("h", 1.0 / 60.0);
    let in_minutes = bind("min", 1.0);
    let hours_model = fixture(root, "sine_elimination.model.json");
    let mut minutes_model = hours_model.clone();
    for parameter in minutes_model["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["unit"]["symbol"] == "1/h" {
            parameter["value"] = json!(parameter["value"].as_f64().unwrap() / 60.0);
            parameter["unit"] = json!({"symbol": "1/min"});
        }
    }
    for individual in minutes_model["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
    {
        if individual["unit"]["symbol"] == "1/h" {
            individual["unit"] = json!({"symbol": "1/min"});
        }
    }
    let text = serde_json::to_string(&minutes_model).unwrap().replace(
        r#""op":"time","unit":{"symbol":"h"}"#,
        r#""op":"time","unit":{"symbol":"min"}"#,
    );
    let minutes_model: Value = serde_json::from_str(&text).unwrap();
    let run = |model: &Value, document: &Value| -> Result<Value> {
        let plan = compile(model)?;
        let document: CanonicalEventDocument = serde_json::from_value(document.clone()).unwrap();
        mantra_engine::unit_boundary::validate_clock_units(&plan, document.units.as_ref())?;
        mantra_engine::unit_boundary::validate_plan_against_units(
            &plan,
            document.units.as_ref().unwrap(),
        )?;
        let subject = compile_event_document(&document)?.subjects.remove(0);
        let rows = simulate_subject(&plan, &subject, &[0.3], GenericOdeSolverPolicy::default())?;
        Ok(json!({
            "time": rows.iter().map(|p| p.time).collect::<Vec<_>>(),
            "value": rows.iter().map(|p| p.prediction).collect::<Vec<_>>(),
        }))
    };
    let outcome = |result: Result<Value>| match result {
        Ok(value) => value,
        Err(error) => json!({"refusal": error.to_string()}),
    };
    Ok(json!({
        "eta": 0.3,
        "native_hours": run(&hours_model, &grid_events(&[0.0, 12.0], 100.0, 0.0))?,
        "converted_to_hours": outcome(run(&hours_model, &in_hours)),
        "kept_in_minutes": outcome(run(&hours_model, &in_minutes)),
        "model_in_minutes": outcome(run(&minutes_model, &in_minutes)),
    }))
}

/// A clock read only by an output, through a derived-metric trajectory (Stage 6): its integral
/// and its limits on either side of a dose, on both backends.
fn trajectory_section() -> Result<Value> {
    let clock = since_last_dose();
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "clock-trajectory",
            "parameters": [
                {"id": "K", "value": 0.2, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 10.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "B", "value": 0.05, "unit": {"symbol": "mg/L/h"}, "domain": "real", "role": "structural"},
                {"id": "SIG", "value": 0.3, "unit": {"symbol": "mg/L"}, "domain": "positive", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[0.09]]}],
            "individual_parameters": [{"id": "K_i", "unit": {"symbol": "1/h"}, "expression":
                {"op": "multiply", "args": [{"op": "fixed", "id": "K"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}}],
                "dosing": {"mode": "routes", "iv": {"compartment": "A"}},
                "state_units": {"A": {"symbol": "mg"}}}],
            "interface": {"outputs": [{"id": "CONC", "unit": {"symbol": "mg/L"}, "expression":
                {"op": "add", "args": [
                    {"op": "divide", "numerator": {"op": "state", "id": "A"},
                        "denominator": {"op": "fixed", "id": "V"}},
                    {"op": "multiply", "args": [{"op": "fixed", "id": "B"}, guarded(clock, 0.0)]}]}}]},
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"output": {"id": "CONC"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIG"}}]
        },
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode", "iiv.lognormal", "clock.event_time"],
        "extensions": {}
    });
    let plan = compile(&document)?;
    let events = events(vec![
        json!({"time": 0.0, "order": 0, "kind": "dose", "administration": "iv", "amount": 100.0}),
        json!({"time": 6.0, "order": 1, "kind": "observation", "endpoint": "DV", "value": 5.0}),
        json!({"time": 12.0, "order": 0, "kind": "dose", "administration": "iv", "amount": 100.0}),
    ]);
    let document: CanonicalEventDocument = serde_json::from_value(events).unwrap();
    let population = compile_event_document(&document)?;
    let request: DerivedMetricRequest = serde_json::from_value(json!({
        "schema_version": "mantra.derived-metric-request/v1alpha1",
        "target": {"endpoint": "DV"},
        "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0},
                       "event_side": "after"},
        "metrics": [
            {"id": "auc", "kind": "integral"},
            {"id": "left", "kind": "value_at_time", "time": 12.0, "event_side": "before"},
            {"id": "right", "kind": "value_at_time", "time": 12.0, "event_side": "after"}
        ],
        "population": {"kind": "typical"}
    }))
    .unwrap();
    let mut out = serde_json::Map::new();
    for (backend, choice) in [
        ("matrix_exponential", GenericOdeBackendChoice::Auto),
        ("integrator", GenericOdeBackendChoice::Integrator),
    ] {
        let mut policy = RuntimePolicy::default();
        policy.generic_ode_solver.backend = choice;
        let report = serde_json::to_value(compute_derived_metrics(
            &plan,
            &population,
            &request,
            &policy,
            "clocks",
        )?)
        .unwrap();
        let metrics: serde_json::Map<String, Value> = report["results"][0]["metrics"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| {
                (
                    m["id"].as_str().unwrap().to_owned(),
                    json!({"value": m["value"], "status": m["status"]}),
                )
            })
            .collect();
        out.insert(backend.into(), Value::Object(metrics));
    }
    Ok(Value::Object(out))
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
        "signed": {
            "prehistory": curves(
                &compile(&fixture(&root, "prehistory.model.json"))?,
                &subject(&fixture(&root, "prehistory.events.json"))?,
                0.2,
            )?,
        },
        "one_value": one_value_section(&root)?,
        "invariance": invariance_section(&root)?,
        "units": units_section(&root)?,
        "trajectory": trajectory_section()?,
        "refusals": refusals(&root)?,
    });
    let path = root.join("validation/clocks/reports/engine.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", path.display());
    Ok(())
}
