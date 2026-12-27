//! A declared starting amount may read a subject's constant covariate (`A0_i = A0 * WT`).
//!
//! The value-only seeds of a closed-form kernel's initial state once held the parameters alone, so
//! such a model was refused for an unresolved covariate while its derivative paths ran. The oracle
//! is the one-compartment closed form written here: the starting amount decays, and the dose adds
//! its own decay.

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::covariates::bind_subject_covariates;
use mantra_engine::{simulate_subject, simulate_subject_with_second_order_sensitivities};
use mantra_model::{load_model_package, GenericOdeSolverPolicy};
use mantra_types::math;
use serde_json::{json, Value};

const WEIGHT: f64 = 1.7;

#[test]
fn a_starting_amount_reads_a_constant_covariate_on_every_path() {
    let mut package: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_iv_initial_state.model.json"
    ))
    .unwrap();
    for individual in package["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
    {
        if individual["id"] == "A0_i" {
            individual["expression"] = json!({"op": "multiply", "args": [
                individual["expression"], {"op": "covariate", "id": "WT"}]});
        }
    }
    let plan = load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let times = [0.0, 1.0, 5.0];
    let mut records = vec![
        json!({"subject": "s", "time": 0.0, "order": 0, "source_row": 0,
            "kind": "covariate_value", "covariate": "WT", "value": WEIGHT}),
        json!({"subject": "s", "time": 2.0, "order": 0, "source_row": 1, "kind": "dose",
            "administration": "iv", "amount": 100.0}),
    ];
    for (row, time) in times.iter().enumerate() {
        records.push(
            json!({"subject": "s", "time": time, "order": 1, "source_row": row + 2,
            "kind": "observation", "value": 1.0}),
        );
    }
    let document = load_event_document(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "covariates": [{"id": "WT", "value": {"type": "numeric", "unit": "1", "lower": 0.0,
                "upper": 5.0}, "missingness": {"policy": "forbidden"}}],
            "records": records,
        }))
        .unwrap(),
    )
    .unwrap()
    .document;
    let subject = &compile_event_document(&document).unwrap().subjects[0];
    let plan = bind_subject_covariates(&plan, subject)
        .unwrap()
        .expect("the plan reads a covariate");
    let eta = vec![0.0; plan.eta_ids.len()];
    let parameter = |id: &str| {
        plan.model
            .parameters
            .iter()
            .find(|parameter| parameter.id.0 == id)
            .unwrap()
            .value
    };
    let (rate, volume) = (parameter("CL") / parameter("V"), parameter("V"));
    let truth = times.map(|t| {
        let dose = if t >= 2.0 {
            100.0 * math::exp(-rate * (t - 2.0))
        } else {
            0.0
        };
        (parameter("A0") * WEIGHT * math::exp(-rate * t) + dose) / volume
    });
    let policy = GenericOdeSolverPolicy::default();
    let values: Vec<f64> = simulate_subject(&plan, subject, &eta, policy)
        .unwrap()
        .into_iter()
        .map(|p| p.prediction)
        .collect();
    let carried: Vec<f64> =
        simulate_subject_with_second_order_sensitivities(&plan, subject, &eta, policy)
            .unwrap()
            .into_iter()
            .map(|p| p.prediction.prediction)
            .collect();
    for path in [values, carried] {
        assert_eq!(path.len(), truth.len());
        for (value, truth) in path.iter().zip(truth) {
            assert!((value - truth).abs() < 1e-12 * truth, "{value} vs {truth}");
        }
    }
}
