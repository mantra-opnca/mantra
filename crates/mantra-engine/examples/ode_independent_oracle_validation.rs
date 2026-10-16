//! Independent-oracle validation for the diffsol-backed `GenericOde` executor (issue #29): state
//! and first-order sensitivities (`[fixed_log; eta]`) on `fixtures/two_compartment_iv_bolus`,
//! checked against `mantra_reference::ode`'s closed-form matrix-exponential oracle — an
//! algorithmically independent evaluation (deterministic scaling-and-squaring, never diffsol's
//! adaptive BDF stepper, and never mantra-model's own `Expression`/`DualNumber` evaluator; see
//! `crates/mantra-reference/src/ode.rs`'s module doc and AGENTS.md).
//!
//! The oracle's system matrix `A(p)`/`dA/dp` below is hand-derived directly from this fixture's
//! own known two-compartment structure (`fixtures/two_compartment_iv_bolus.model.json`) — never
//! from the compiled model's `Expression` tree, which would defeat the independence this
//! validation is for.
//!
//! Run with `cargo run --release -p mantra-engine --example ode_independent_oracle_validation`
//! and commit the regenerated `validation/ode/reports/two_compartment_iv_bolus.json` whenever the
//! underlying algorithms change enough to move the numbers.

use std::fs;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::simulate_subject_with_sensitivities;
use mantra_model::load_model_package;
use mantra_reference::ode::{linear_ode_state_and_sensitivity, Mat};

/// `A(CL_i, V1_i, Q_i, V2_i)` for `fixtures/two_compartment_iv_bolus.model.json`'s declared
/// derivatives: `dCentral/dt = (Q/V2)*Peripheral - ((CL+Q)/V1)*Central`,
/// `dPeripheral/dt = (Q/V1)*Central - (Q/V2)*Peripheral`, state order `[Central, Peripheral]`.
fn matrix(cl: f64, v1: f64, q: f64, v2: f64) -> Mat {
    vec![vec![-(cl + q) / v1, q / v2], vec![q / v1, -q / v2]]
}

fn d_matrix_d_cl(v1: f64) -> Mat {
    vec![vec![-1.0 / v1, 0.0], vec![0.0, 0.0]]
}

fn d_matrix_d_v1(cl: f64, v1: f64, q: f64) -> Mat {
    vec![vec![(cl + q) / v1.powi(2), 0.0], vec![-q / v1.powi(2), 0.0]]
}

fn d_matrix_d_q(v1: f64, v2: f64) -> Mat {
    vec![vec![-1.0 / v1, 1.0 / v2], vec![1.0 / v1, -1.0 / v2]]
}

fn d_matrix_d_v2(q: f64, v2: f64) -> Mat {
    vec![vec![0.0, -q / v2.powi(2)], vec![0.0, q / v2.powi(2)]]
}

fn main() {
    let model_bytes = include_bytes!("../../../fixtures/two_compartment_iv_bolus.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");

    let events_bytes = include_bytes!("../../../fixtures/two_compartment_iv_bolus.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let cl = 4.0;
    let v1 = 20.0;
    let q = 8.0;
    let v2 = 40.0;
    let dose = 100.0;
    let eta = vec![0.0]; // CL_i = CL * exp(eta) = CL at eta = 0.

    let production = simulate_subject_with_sensitivities(&plan, subject, &eta, integrator())
        .expect("production diffsol-backed prediction + sensitivities");

    let a = matrix(cl, v1, q, v2);
    let da = vec![
        d_matrix_d_cl(v1),
        d_matrix_d_v1(cl, v1, q),
        d_matrix_d_q(v1, v2),
        d_matrix_d_v2(q, v2),
    ];
    let y0 = vec![dose, 0.0];

    let mut rows = Vec::new();
    let mut state_max_abs_error: f64 = 0.0;
    let mut sensitivity_max_abs_error: f64 = 0.0;
    for record in &production {
        let time = record.prediction.time;
        let (y, sensitivity) = linear_ode_state_and_sensitivity(&a, &da, &y0, time);
        // Central is compartment index 0; dy/d(log CL) = dy/dCL * CL, dy/d(log V1) = dy/dV1 * V1,
        // etc. (the log-positive chart's chain rule: d(parameter)/d(log parameter) = parameter —
        // the same identity `ode::seed_fixed_and_random` uses in production); dy/d(eta_CL) is the
        // same as dy/d(log CL) since CL_i = CL * exp(eta) has an identical partial derivative in
        // both directions at eta = 0.
        let oracle_central = y[0];
        let oracle_fixed_log = vec![
            sensitivity[0][0] * cl,
            sensitivity[1][0] * v1,
            sensitivity[2][0] * q,
            sensitivity[3][0] * v2,
        ];
        let oracle_eta = sensitivity[0][0] * cl;

        let state_error = (record.prediction.prediction - oracle_central).abs();
        state_max_abs_error = state_max_abs_error.max(state_error);

        let fixed_log_error = record
            .fixed_log_derivatives
            .iter()
            .zip(&oracle_fixed_log)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let eta_error = (record.eta_derivatives[0] - oracle_eta).abs();
        let sensitivity_error = fixed_log_error.max(eta_error);
        sensitivity_max_abs_error = sensitivity_max_abs_error.max(sensitivity_error);

        println!(
            "t={time} production={:e} oracle={:e} state_error={:e} sensitivity_error={:e}",
            record.prediction.prediction, oracle_central, state_error, sensitivity_error
        );
        rows.push(serde_json::json!({
            "time": time,
            "production_state": record.prediction.prediction,
            "oracle_state": oracle_central,
            "state_abs_error": state_error,
            "production_fixed_log_derivatives": record.fixed_log_derivatives,
            "oracle_fixed_log_derivatives": oracle_fixed_log,
            "production_eta_derivative": record.eta_derivatives[0],
            "oracle_eta_derivative": oracle_eta,
            "sensitivity_max_abs_error": sensitivity_error,
        }));
    }

    let report = serde_json::json!({
        "description": "diffsol-backed generic_ode state and first-order [fixed_log; eta] sensitivities (mantra_engine::simulate_subject_with_sensitivities) vs. mantra_reference::ode's independent closed-form matrix-exponential oracle, on fixtures/two_compartment_iv_bolus.",
        "fixture": "fixtures/two_compartment_iv_bolus.model.json + fixtures/two_compartment_iv_bolus.events.json",
        "parameters": {"CL": cl, "V1": v1, "Q": q, "V2": v2, "dose": dose},
        "state_max_abs_error": state_max_abs_error,
        "sensitivity_max_abs_error": sensitivity_max_abs_error,
        "rows": rows,
    });
    let path = "validation/ode/reports/two_compartment_iv_bolus.json";
    fs::create_dir_all("validation/ode/reports").expect("create report directory");
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
}

/// The integrator, also for a `generic_ode` compilation proves affine in its state: this study
/// measures or validates the integrator's own solves (issue #139).
fn integrator() -> mantra_model::GenericOdeSolverPolicy {
    mantra_model::GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..mantra_model::GenericOdeSolverPolicy::default()
    }
}
