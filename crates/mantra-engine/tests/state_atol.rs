//! Issue #34: a named state's own absolute tolerance reaches the solve. The PK amounts of the
//! flattened `pkpd_irm` composite are scaled down by `1e-9` (dose, clearance and volume together,
//! so the concentration and the response do not move), which puts them near the shared `atol`
//! while the PD state is not; a tolerance of their own for the PK states, and only for them,
//! brings the concentration back to the reference.

use mantra_engine::simulate_subject_predictions;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GenericOdeTolerances,
    StateAtol,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const SCALE: f64 = 1e-9;

fn plan() -> ExecutableModelPlan {
    let root = format!("{}/../..", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(format!(
        "{root}/validation/model_composition/flattened/pkpd_irm.model.json"
    ))
    .unwrap();
    let mut model: Value = serde_json::from_slice(&bytes).unwrap();
    for parameter in model["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "pk.CL" || parameter["id"] == "pk.V" {
            let value = parameter["value"].as_f64().unwrap();
            parameter["value"] = json!(value * SCALE);
        }
    }
    load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subject() -> mantra_data::SubjectEvents {
    let mut records = vec![
        json!({"subject": "s", "time": 0.0, "order": 0, "kind": "dose",
        "administration": "extravascular", "amount": 200.0 * SCALE}),
    ];
    for k in 1..=12 {
        for endpoint in ["pk.CONC", "pd.RESP"] {
            records.push(
                json!({"subject": "s", "time": 2.0 * k as f64 - 0.5, "order": null,
                "kind": "observation", "endpoint": endpoint, "value": 1.0}),
            );
        }
    }
    for (row, record) in records.iter_mut().enumerate() {
        record["source_row"] = json!(row);
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    mantra_data::compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn solve(
    plan: &ExecutableModelPlan,
    rtol: f64,
    atol: f64,
    states: &[(&str, f64)],
) -> mantra_types::Result<Vec<(usize, f64)>> {
    let state_atol: BTreeMap<String, f64> =
        states.iter().map(|(id, v)| (id.to_string(), *v)).collect();
    let solver = GenericOdeSolverPolicy {
        tolerances: GenericOdeTolerances {
            rtol,
            atol,
            state_atol: StateAtol::new(&state_atol),
            ..GenericOdeTolerances::default()
        },
        ..GenericOdeSolverPolicy::default()
    };
    let eta = vec![0.0; plan.eta_dimension()];
    Ok(
        simulate_subject_predictions(plan, &subject(), &eta, solver)?
            .into_iter()
            .map(|p| (p.endpoint, p.prediction))
            .collect(),
    )
}

/// The largest relative error of each endpoint against `reference`.
fn errors(predictions: &[(usize, f64)], reference: &[(usize, f64)]) -> [f64; 2] {
    let mut worst = [0.0f64; 2];
    for ((endpoint, value), (_, exact)) in predictions.iter().zip(reference) {
        worst[*endpoint] = worst[*endpoint].max((value - exact).abs() / exact.abs());
    }
    worst
}

#[test]
fn a_named_state_is_held_to_its_own_absolute_tolerance() {
    let plan = plan();
    let reference = solve(&plan, 1e-12, 1e-24, &[]).unwrap();
    let shared = solve(&plan, 1e-8, 1e-10, &[]).unwrap();
    let own = solve(
        &plan,
        1e-8,
        1e-10,
        &[("pk.central", 1e-20), ("pk.depot", 1e-20)],
    )
    .unwrap();
    let [shared_conc, _] = errors(&shared, &reference);
    let [own_conc, own_resp] = errors(&own, &reference);
    // Its own atol takes the concentration to what `rtol = 1e-8` allows over the dosing
    // interval (measured 2.5e-8); the shared one leaves it at 1e-6.
    assert!(
        own_conc < 1e-7 && shared_conc > 10.0 * own_conc,
        "concentration: {own_conc:e} with its own atol against {shared_conc:e} shared"
    );
    assert!(own_resp < 1e-6, "{own_resp:e}");
    // Naming every state at the shared value is the shared solve, bit for bit.
    let named = solve(
        &plan,
        1e-8,
        1e-10,
        &[("pk.central", 1e-10), ("pk.depot", 1e-10), ("pd.R", 1e-10)],
    )
    .unwrap();
    assert_eq!(named, shared);
    // A name that is not a state is refused, not left at the shared tolerance.
    let error = solve(&plan, 1e-8, 1e-10, &[("central", 1e-20)])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("names 'central', which is not a state"),
        "{error}"
    );
}

#[test]
fn a_state_atol_round_trips_and_an_empty_one_is_not_written() {
    let empty = serde_json::to_value(GenericOdeTolerances::default()).unwrap();
    assert!(empty.get("state_atol").is_none(), "{empty}");
    let text =
        r#"{"rtol":1e-8,"atol":1e-10,"deriv_atol_factor":100.0,"state_atol":{"pk.central":1e-20}}"#;
    let parsed: GenericOdeTolerances = serde_json::from_str(text).unwrap();
    assert_eq!(parsed.state_atol.get("pk.central"), Some(1e-20));
    assert_eq!(serde_json::to_string(&parsed).unwrap(), text);
    let bad: GenericOdeTolerances =
        serde_json::from_str(r#"{"state_atol":{"pk.central":-1.0}}"#).unwrap();
    assert!(bad.validate().is_err());
}
