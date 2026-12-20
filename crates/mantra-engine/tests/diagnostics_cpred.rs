//! Issue #439: the conditional population prediction a diagnostics report carries, `CPRED =
//! IPRED - J eta_hat` with `J = dE[Y]/d eta` at the conditional mode, checked against a
//! central-difference Jacobian of the individual prediction in eta (no sensitivity code read),
//! and present on observed records only.

use mantra_data::{compile_events, load_event_document};
use mantra_engine::diagnostics::{compute_population_diagnostics, DiagnosticsConfig};
use mantra_engine::{
    evaluate_population, simulate_subject_with_sensitivities, PredictionRecordState,
};
use mantra_model::{load_model_package, GenericOdeSolverPolicy, RuntimePolicy};

const MODEL: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
const EVENTS: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.events.json");

#[test]
fn cpred_is_the_linearization_of_ipred_about_the_mode_read_at_zero() {
    let model = load_model_package(MODEL)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = load_event_document(EVENTS).unwrap().document;
    let population = compile_events(&events.records).unwrap();
    let policy = RuntimePolicy::default();
    let evaluation = evaluate_population(&model, &population, &policy).unwrap();
    let report = compute_population_diagnostics(
        &model,
        &population,
        "hash",
        &policy,
        &evaluation,
        &DiagnosticsConfig::default(),
    )
    .unwrap();
    // The fixture's error is combined normal, so E[Y] is the prediction channel itself.
    let predictions = |subject: &mantra_data::SubjectEvents, eta: &[f64]| -> Vec<(usize, f64)> {
        simulate_subject_with_sensitivities(&model, subject, eta, GenericOdeSolverPolicy::default())
            .unwrap()
            .into_iter()
            .map(|row| (row.prediction.source_row, row.prediction.prediction))
            .collect()
    };
    let mut checked = 0;
    for subject in &population.subjects {
        let eta_hat = &evaluation
            .subjects
            .iter()
            .find(|e| e.subject == subject.subject)
            .unwrap()
            .eta;
        let at_mode = predictions(subject, eta_hat);
        // J eta_hat by central differences, one random effect at a time.
        let mut j_eta = vec![0.0; at_mode.len()];
        for (k, value) in eta_hat.iter().enumerate() {
            let h = 1e-5;
            let (mut up, mut down) = (eta_hat.clone(), eta_hat.clone());
            up[k] += h;
            down[k] -= h;
            let (plus, minus) = (predictions(subject, &up), predictions(subject, &down));
            for (i, slot) in j_eta.iter_mut().enumerate() {
                *slot += (plus[i].1 - minus[i].1) / (2.0 * h) * value;
            }
        }
        for record in report
            .residuals
            .iter()
            .filter(|r| r.subject == subject.subject)
        {
            let i = at_mode
                .iter()
                .position(|(row, _)| *row == record.source_row)
                .unwrap();
            let observed = record.record_state == PredictionRecordState::Observed
                && record.observation.is_some();
            match record.cpred {
                Some(cpred) => {
                    assert!(observed, "a CPRED on a record that was not observed");
                    let expected = at_mode[i].1 - j_eta[i];
                    assert!(
                        (cpred - expected).abs() <= 1e-6 * (1.0 + expected.abs()),
                        "row {}: cpred {cpred}, expected {expected}",
                        record.source_row
                    );
                    // Read at the mode it is IPRED; it is not PRED unless the model is linear.
                    assert!((record.ipred.unwrap() - at_mode[i].1).abs() < 1e-9);
                    checked += 1;
                }
                None => assert!(!observed, "an observed record without a CPRED"),
            }
        }
    }
    assert!(checked >= 10, "{checked} records checked");
}
