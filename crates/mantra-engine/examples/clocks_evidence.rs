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
    custom_likelihood::evaluate_custom_nll, simulate_subject,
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
    Ok(Value::Array(
        cases
            .into_iter()
            .map(|(case, message)| json!({"case": case, "message": message}))
            .collect(),
    ))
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
        "refusals": refusals(&root)?,
    });
    let path = root.join("validation/clocks/reports/engine.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", path.display());
    Ok(())
}
