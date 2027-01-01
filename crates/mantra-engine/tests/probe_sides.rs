//! Issue #512: a read just before an instant at which the model changes sees the model before it.
//!
//! The volume doubles with the weight at `t = 10` and nothing moves the amount there, so the
//! concentration just before the change is exactly twice the one just after it, on every kernel, and
//! is the limit of earlier reads. A kernel that applies the change before answering the read gives
//! the later value on both sides.

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_engine::output_trace::{compute_output_traces, OutputTraceInputs};
use mantra_model::{load_model_package, GenericOdeSolverPolicy};
use serde_json::{json, Value};

const BASE: &str = include_str!("../../../fixtures/one_compartment_iv_bolus_group_iov.model.json");
const CHANGE: f64 = 10.0;

fn effect(id: &str) -> Value {
    json!({"op": "random_effect", "id": id})
}

/// The intravenous model with the volume proportional to the weight, on a kernel and with a
/// clearance effect at the level `variability` names.
fn model(kernel: &str, variability: &str) -> Value {
    let mut model: Value = serde_json::from_str(BASE).unwrap();
    let science = &mut model["scientific_model"];
    let occasion = science["random_effects"][1].clone();
    let effects = science["random_effects"].as_array_mut().unwrap();
    effects.truncate(1);
    let mut terms = vec![effect("ETA_CL")];
    if variability == "occasion" {
        effects.push(occasion.clone());
        terms.push(effect("KAPPA_CL"));
    }
    if variability == "lumped" {
        // The effects of both occasions stand in the one subject block, tied and apart.
        effects.clear();
        terms.clear();
        effects.push(json!({"id": "IIV", "effects": ["K1", "K2"],
            "covariance": [[0.03, 0.0], [0.0, 0.03]],
            "structure": {"kind": "block_diagonal", "blocks": [["K1"], ["K2"]]},
            "same": [{"source": ["K1"], "replicas": [["K2"]]}]}));
        science["iov_lumped"] = json!([{"id": "CL_IOV", "parameter": "CL_i",
            "rule": occasion["level"]["occasion"].clone(), "max_groups": 2,
            "group_etas": ["K1", "K2"]}]);
        terms.extend([effect("K1"), effect("K2")]);
    }
    science["individual_parameters"][0]["expression"]["args"][1]["arg"] = if terms.len() == 1 {
        terms.remove(0)
    } else {
        json!({"op": "add", "args": terms})
    };
    science["individual_parameters"][1]["expression"] = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "V"},
        {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
         "denominator": {"op": "constant", "value": 70.0}}]});
    science["covariates"] = json!([{"id": "WT", "imputation": "step_forward"}]);
    match kernel {
        "one_compartment" => {}
        "mammillary" => {
            science["individual_parameters"]
                .as_array_mut()
                .unwrap()
                .push(json!({"id": "VP_i", "unit": {"symbol": "L"},
                    "expression": {"op": "fixed", "id": "V"}}));
            science["components"] = json!([{"kind": "mammillary_linear", "id": "PK",
                "dosing": {"mode": "routes", "iv": {}}, "central_clearance": "CL_i", "central_volume": "V_i",
                "peripherals": [{"clearance": "CL_i", "volume": "VP_i"}]}]);
        }
        "generic_ode" => {
            science["components"] = json!([{"kind": "generic_ode", "id": "PK",
                "compartments": ["central"],
                "derivatives": [{"op": "negate", "arg": {"op": "divide",
                    "numerator": {"op": "multiply", "args": [
                        {"op": "individual", "id": "CL_i"}, {"op": "state", "id": "central"}]},
                    "denominator": {"op": "individual", "id": "V_i"}}}],
                "dosing": {"mode": "direct", "dose_compartment": "central"}}]);
            science["endpoints"][0]["prediction"] = json!({"output": {"id": "CONC"}});
            science["interface"] = json!({"outputs": [{"id": "CONC", "expression": {"op": "divide",
                "numerator": {"op": "state", "id": "central"},
                "denominator": {"op": "individual", "id": "V_i"}}}]});
        }
        other => panic!("{other}"),
    }
    model
}

fn events() -> Value {
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0,
            "upper": 400.0}, "missingness": {"policy": "forbidden"}}],
        "records": [
            {"subject": "s", "time": 0.0, "order": 0, "source_row": 0, "kind": "series_event",
             "series": "WT", "value": 70.0},
            {"subject": "s", "time": 0.0, "order": 1, "source_row": 1, "kind": "dose",
             "administration": "iv", "amount": 100.0},
            {"subject": "s", "time": CHANGE, "order": 0, "source_row": 2, "kind": "series_event",
             "series": "WT", "value": 140.0},
            {"subject": "s", "time": 20.0, "order": 0, "source_row": 3, "kind": "observation",
             "value": 1.0}
        ]
    })
}

/// The concentration at each of `times`, on one side of it.
fn read(model: &Value, times: &[f64], side: &str) -> Vec<f64> {
    let prediction = json!({"kind": "endpoint_prediction", "endpoint": "DV"});
    read_source(model, times, side, &prediction)
}

/// Any quantity of a row at each of `times`, on one side of it.
fn read_source(model: &Value, times: &[f64], side: &str, source: &Value) -> Vec<f64> {
    let plan = load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = load_event_document(&serde_json::to_vec(&events()).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    let report = compute_output_traces(
        &plan,
        &population,
        &serde_json::from_value(json!({
            "schema_version": "mantra.output-trace-request/v1alpha1",
            "context": {"kind": "typical_for_subject"},
            "schedule": {"kind": "times", "values": times, "event_side": side},
            "row_quantities": [{"id": "C", "source": source}]
        }))
        .unwrap(),
        &OutputTraceInputs {
            model_hash: "m".into(),
            event_fingerprint: "e".into(),
            solver: GenericOdeSolverPolicy::default(),
            threads: 1,
            evaluation: None,
        },
    )
    .unwrap();
    report
        .rows
        .iter()
        .map(|row| row.values[0].value.unwrap_or_else(|| panic!("{row:?}")))
        .collect()
}

#[test]
fn a_read_before_a_covariate_changes_sees_the_value_before_it() {
    let mut failures = Vec::new();
    for (kernel, variability) in [
        ("one_compartment", "none"),
        ("one_compartment", "occasion"),
        ("one_compartment", "lumped"),
        ("mammillary", "none"),
        ("mammillary", "occasion"),
        ("generic_ode", "none"),
        ("generic_ode", "occasion"),
    ] {
        let model = model(kernel, variability);
        let before = read(&model, &[CHANGE - 1e-9, CHANGE], "before");
        let after = read(&model, &[CHANGE], "after");
        let limit = (before[1] - before[0]).abs() < 1e-6 * before[0];
        let doubled = (before[1] - 2.0 * after[0]).abs() < 1e-9 * before[1];
        if !(limit && doubled) {
            failures.push(format!("{kernel}/{variability}: {before:?} then {after:?}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The elimination doubles once a rule's event has happened (issue #512): the rate just before the
/// event is the undoubled one, at the same amount as just after it.
#[test]
fn a_rate_read_before_an_event_switches_the_dynamics_is_the_rate_before_it() {
    // Instants whose difference from the state start rounds either way are read alike.
    for event in [0.1, 7.0, 12.3] {
        let mut model = model("generic_ode", "subject");
        let science = &mut model["scientific_model"];
        science["model_events"] = json!([{"id": "r", "trigger": {"kind": "state_start"}, "events": [
        {"delay": {"source": "literal", "value": event}, "unit": {"symbol": "h"},
         "action": {"kind": "breakpoint"}}]}]);
        let rate = science["components"][0]["derivatives"][0].take();
        science["components"][0]["derivatives"][0] = json!({"op": "multiply", "args": [
        {"op": "add", "args": [{"op": "constant", "value": 1.0},
            {"op": "model_event_reached", "rule": "r", "ordinal": 0}]},
        rate]});
        let net = json!({"kind": "component_flow",
        "flow": {"flow": "net_internal_rate", "compartment": "central"}});
        let amount = json!({"kind": "state", "compartment": "central"});
        let at = |side: &str, source: &Value| read_source(&model, &[event], side, source)[0];
        assert!((at("before", &amount) - at("after", &amount)).abs() < 1e-9);
        let (before, after) = (at("before", &net), at("after", &net));
        assert!(
            (after / before - 2.0).abs() < 1e-9,
            "{before} before the event and {after} after it"
        );
    }
}
