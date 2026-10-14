//! Issue #34: the accepted-step collector of a diffsol-driven `generic_ode` solve records and never
//! steers: a solve under it is bit for bit the solve without it.

use mantra_engine::simulate_subject_predictions;
use mantra_engine::step_trace::traced_ode_steps;
use mantra_model::{load_model_package, GenericOdeSolverPolicy};

#[test]
fn collecting_steps_changes_no_prediction_and_sees_every_step_in_time_order() {
    let root = format!("{}/../..", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(format!(
        "{root}/validation/model_composition/flattened/pkpd_irm.model.json"
    ))
    .unwrap();
    let plan = load_model_package(&bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = std::fs::read(format!(
        "{root}/validation/model_composition/fixtures/pkpd_irm.events.json"
    ))
    .unwrap();
    let mut document: serde_json::Value = serde_json::from_slice(&events).unwrap();
    for record in document["records"].as_array_mut().unwrap() {
        if let Some(endpoint) = record.get("endpoint").and_then(|e| e.as_str()) {
            let qualified = if endpoint == "CONC" {
                "pk.CONC"
            } else {
                "pd.RESP"
            };
            record["endpoint"] = serde_json::json!(qualified);
        }
    }
    let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    let subject = &population.subjects[0];
    let eta = vec![0.05; plan.eta_dimension()];
    let solver = GenericOdeSolverPolicy::default();
    let plain = simulate_subject_predictions(&plan, subject, &eta, solver).unwrap();
    let (traced, steps) =
        traced_ode_steps(|| simulate_subject_predictions(&plan, subject, &eta, solver).unwrap());
    assert_eq!(plain, traced);
    assert!(steps.len() > 10);
    assert!(steps.windows(2).all(|w| w[0].time <= w[1].time));
    assert!(steps.iter().all(|s| s.step > 0.0));
    // Off outside the collector.
    let ((), outside) = traced_ode_steps(|| ());
    assert!(outside.is_empty());
}
