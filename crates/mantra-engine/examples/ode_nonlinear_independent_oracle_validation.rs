//! Independent-oracle validation for the diffsol-backed `GenericOde` executor on a genuinely
//! **nonlinear** RHS (issue #31): state and first-order sensitivities (`[fixed_log; eta]`) on
//! `fixtures/one_compartment_iv_bolus_michaelis_menten` (`dCentral/dt = -Vmax*Central/(Km+Central)`
//! — a `State`-dependent denominator, unlike every other `GenericOde` fixture validated so far),
//! checked against `mantra_reference::nonlinear_ode`'s closed-form Lambert-W oracle — algorithmically
//! independent of diffsol's adaptive BDF stepper (a root-find on a scalar transcendental equation,
//! never an adaptive/error-controlled ODE step; see `crates/mantra-reference/src/nonlinear_ode.rs`'s
//! module doc and AGENTS.md).
//!
//! Run with `cargo run --release -p mantra-engine --example ode_nonlinear_independent_oracle_validation`
//! and commit the regenerated `validation/ode/reports/one_compartment_michaelis_menten.json`
//! whenever the underlying algorithms change enough to move the numbers.

use std::fs;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::simulate_subject_with_sensitivities;
use mantra_model::load_model_package;
use mantra_reference::nonlinear_ode::michaelis_menten_state_and_sensitivity;

fn main() {
    let model_bytes =
        include_bytes!("../../../fixtures/one_compartment_iv_bolus_michaelis_menten.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");

    let events_bytes =
        include_bytes!("../../../fixtures/one_compartment_iv_bolus_michaelis_menten.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let vmax = 40.0;
    let km = 80.0;
    let dose = 100.0;
    let eta = vec![0.0]; // Vmax_i = Vmax * exp(eta) = Vmax at eta = 0.

    let production = simulate_subject_with_sensitivities(&plan, subject, &eta, integrator())
        .expect("production diffsol-backed prediction + sensitivities");

    let mut rows = Vec::new();
    let mut state_max_abs_error: f64 = 0.0;
    let mut sensitivity_max_abs_error: f64 = 0.0;
    for record in &production {
        let time = record.prediction.time;
        let (oracle_state, [d_vmax, d_km]) =
            michaelis_menten_state_and_sensitivity(vmax, km, dose, time);
        // dA/d(log Vmax) = dA/dVmax * Vmax, dA/d(log Km) = dA/dKm * Km (the log-positive chart's
        // chain rule, the same identity `ode::seed_fixed_and_random` uses in production);
        // dA/d(eta_Vmax) equals dA/d(log Vmax) at eta = 0, since Vmax_i = Vmax*exp(eta) has an
        // identical partial derivative in both generating directions there.
        let oracle_fixed_log = vec![d_vmax * vmax, d_km * km];
        let oracle_eta = d_vmax * vmax;

        let state_error = (record.prediction.prediction - oracle_state).abs();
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
            record.prediction.prediction, oracle_state, state_error, sensitivity_error
        );
        rows.push(serde_json::json!({
            "time": time,
            "production_state": record.prediction.prediction,
            "oracle_state": oracle_state,
            "state_abs_error": state_error,
            "production_fixed_log_derivatives": record.fixed_log_derivatives,
            "oracle_fixed_log_derivatives": oracle_fixed_log,
            "production_eta_derivative": record.eta_derivatives[0],
            "oracle_eta_derivative": oracle_eta,
            "sensitivity_max_abs_error": sensitivity_error,
        }));
    }

    let report = serde_json::json!({
        "description": "diffsol-backed generic_ode state and first-order [fixed_log; eta] sensitivities (mantra_engine::simulate_subject_with_sensitivities) vs. mantra_reference::nonlinear_ode's independent closed-form Lambert-W oracle, on the genuinely nonlinear (Michaelis-Menten elimination) fixtures/one_compartment_iv_bolus_michaelis_menten (issue #31).",
        "fixture": "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json + fixtures/one_compartment_iv_bolus_michaelis_menten.events.json",
        "parameters": {"Vmax": vmax, "Km": km, "dose": dose},
        "state_max_abs_error": state_max_abs_error,
        "sensitivity_max_abs_error": sensitivity_max_abs_error,
        "rows": rows,
    });
    let path = "validation/ode/reports/one_compartment_michaelis_menten.json";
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
