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
    // Each step is the one taken, the gap from the time before (issue #424: unarmed, the solver's
    // `h` after the step before a dose is its proposal before the dose shortens it, up to forty
    // times longer). Fails under: the record reading `h` again.
    for w in steps.windows(2) {
        let gap = w[1].time - w[0].time;
        assert!(
            (w[1].step - gap).abs() <= 1e-9 * w[1].time.max(1.0),
            "a step of {} recorded at {} after {}",
            w[1].step,
            w[1].time,
            w[0].time
        );
    }
    // Off outside the collector.
    let ((), outside) = traced_ode_steps(|| ());
    assert!(outside.is_empty());
}

/// Issue #34: a `generic_ode` solve stops at every declared point of a `Smooth`-imputed series, as
/// it does at a dose, so no accepted step contains one. An integrator stepping across the point
/// where the interpolated slope changes leaves an error that moves with the parameters at the
/// scale of `rtol`, which a fit reads as noise in its objective (`validation/model_composition`
/// section 5). The series points here are placed between the observations, so a solve that
/// stopped only at records would pass none of them.
#[test]
fn a_solve_stops_at_every_point_of_a_smooth_series() {
    // The PD child of `pkpd_irm` with its input read from a linearly interpolated series: the
    // replay stage of `validation/model_composition` (issue #34).
    let root = format!("{}/../..", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(format!(
        "{root}/crates/mantra-fit/tests/fixtures/replay_stage/model.json"
    ))
    .unwrap();
    let plan = load_model_package(&bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let points = [0.7, 1.9, 3.3, 5.1, 7.6];
    let mut records = vec![];
    let values = [0.0, 4.0, 1.0, 3.0, 0.5, 2.0];
    let observations = [1.0, 2.5, 4.0, 6.0, 9.0];
    for (t, value) in [0.0].iter().chain(&points).zip(values) {
        records.push(
            serde_json::json!({"subject": "s", "time": t, "order": null, "kind": "series_event",
            "series": "CP", "value": value}),
        );
    }
    for t in observations {
        records.push(serde_json::json!({"subject": "s", "time": t, "order": null, "kind": "observation", "value": 1.0}));
    }
    records.sort_by(|a, b| a["time"].as_f64().partial_cmp(&b["time"].as_f64()).unwrap());
    for (row, record) in records.iter_mut().enumerate() {
        record["source_row"] = serde_json::json!(row);
    }
    let document = serde_json::json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "CP", "value": {"type": "numeric", "unit": "mg/L"}, "missingness": {"policy": "forbidden"}}],
        "records": records});
    let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap_or_else(|e| panic!("{e}"))
        .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    let (predictions, steps) = traced_ode_steps(|| {
        simulate_subject_predictions(
            &plan,
            &population.subjects[0],
            &[0.05],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
    });
    assert_eq!(predictions.len(), observations.len());
    assert!(steps.len() > points.len(), "{steps:?}");
    for point in points {
        assert!(
            steps.iter().any(|s| (s.time - point).abs() <= 1e-12),
            "no step ends at the series point {point}: {:?}",
            steps.iter().map(|s| s.time).collect::<Vec<_>>()
        );
    }
}
