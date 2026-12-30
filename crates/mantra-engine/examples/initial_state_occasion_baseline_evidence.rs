//! Per-occasion baseline evidence for issue #105.
//!
//! A subject with three dose-triggered occasions and two resets (one in occasion 1, one in
//! occasion 2) is simulated on a dense observation grid by the analytical one-compartment kernel
//! and by `generic_ode`. The baseline is `A0 * exp(ETA_CL + KAPPA_A)`, so it depends on the
//! occasion active at a reset. Predictions (as amounts) and the inputs are written to
//! `validation/initial_state/reports/iov_baseline_trajectory.json`;
//! `validation/scripts/verify_initial_state_occasion_baseline.py` recomputes the trajectory from a
//! hand-derived closed form (and from the plausible wrong "stale first-occasion baseline"
//! alternative) and compares.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord};
use mantra_engine::occasion_execution::simulate_subject_occasion_aware;
use mantra_engine::occasions::build_subject_schedule;
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};
use std::path::PathBuf;

const CL: f64 = 4.0;
const V: f64 = 20.0;
const A0: f64 = 60.0;
const DOSE: f64 = 100.0;
const DESCRIPTION: &str = "Per-occasion baselines: a reset restores the baseline evaluated with \
the active occasion's kappa; amounts A(t) from the analytical one-compartment kernel and generic_ode";
const LATENT: [f64; 7] = [0.15, 0.30, -0.25, -0.20, 0.40, 0.10, -0.35];
const DOSE_TIMES: [f64; 3] = [0.0, 24.0, 48.0];
const RESET_TIMES: [f64; 2] = [30.0, 50.0];

fn model(kernel: &str) -> ExecutableModelPlan {
    let (component, prediction) = if kernel == "analytical" {
        (
            json!({
                "kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                "clearance": "CL_i", "volume": "V_i",
                "initial_state": {"central": {"source": "individual", "id": "A0_i"}}
            }),
            json!("central_concentration"),
        )
    } else {
        (
            json!({
                "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                     "denominator": {"op": "individual", "id": "V_i"}},
                    {"op": "state", "id": "Central"}]}}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"},
                "initial_state": {"Central": {"source": "individual", "id": "A0_i"}}
            }),
            json!({"compartment": {"id": "Central"}}),
        )
    };
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "occasion-baseline-evidence",
            "parameters": [
                {"id": "CL", "value": CL, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "A0", "value": A0, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                {"id": "IOV", "effects": ["KAPPA_CL", "KAPPA_A"],
                 "covariance": [[0.04, 0.0], [0.0, 0.05]],
                 "level": {"occasion": {
                     "trigger": {"kind": "dose"},
                     "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"}}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_CL"}]}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
                {"id": "A0_i", "unit": {"symbol": "mg"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "A0"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_A"}]}}]}}
            ],
            "components": [component],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": prediction,
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    // Dense observation grid every half hour, skipping the dose and reset instants (those are
    // events, and a same-time observation would need an explicit order).
    let grid: Vec<f64> = (1..=120)
        .map(|i| f64::from(i) * 0.5)
        .filter(|t| !DOSE_TIMES.contains(t) && !RESET_TIMES.contains(t))
        .collect();
    let mut records = Vec::new();
    for time in DOSE_TIMES {
        records.push(record(
            0,
            time,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(DOSE),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        ));
    }
    for time in RESET_TIMES {
        records.push(record(
            0,
            time,
            EventKind::Reset {
                compartments: Vec::new(),
                assignment: None,
                steady_state: None,
            },
        ));
    }
    for &time in &grid {
        records.push(record(0, time, EventKind::Observation { value: 0.0 }));
    }
    records.sort_by(|a, b| a.time.total_cmp(&b.time));
    for (row, record) in records.iter_mut().enumerate() {
        record.source_row = row;
    }
    let subject = compile_events(&records).unwrap().subjects.remove(0);

    let mut kernels = serde_json::Map::new();
    for kernel in ["analytical", "ode"] {
        let plan = model(kernel);
        let schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("this example")
                .unwrap(),
            &subject,
        )
        .unwrap();
        let predictions = simulate_subject_occasion_aware(
            &plan,
            &subject,
            &schedule,
            &LATENT,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(predictions.len(), grid.len());
        // The analytical kernel predicts concentration `A / V_i`; report amounts for both.
        let amounts: Vec<f64> = predictions
            .iter()
            .map(|p| {
                if kernel == "analytical" {
                    p.prediction * V
                } else {
                    p.prediction
                }
            })
            .collect();
        kernels.insert(kernel.into(), json!(amounts));
    }

    let report: Value = json!({
        "issue": 105,
        "description": DESCRIPTION,
        "parameters": {"CL": CL, "V": V, "A0": A0, "dose": DOSE},
        "latent_layout": "[eta_cl; (kappa_cl, kappa_a) for occasion 0, 1, 2]",
        "latent": LATENT,
        "dose_times": DOSE_TIMES,
        "reset_times": RESET_TIMES,
        "times": grid,
        "amounts": kernels,
    });
    let path = root.join("validation/initial_state/reports/iov_baseline_trajectory.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", path.display());
}
