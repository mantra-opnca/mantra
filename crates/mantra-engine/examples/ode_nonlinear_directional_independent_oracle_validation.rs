//! Independent-oracle validation for issue #128's directional (Jacobian-vector-product) forward
//! sensitivity primitive on a genuinely **nonlinear** RHS:
//! `fixtures/one_compartment_iv_bolus_michaelis_menten`
//! (`dCentral/dt = -Vmax*Central/(Km+Central)`). Checked against `mantra_reference::nonlinear_ode`'s
//! closed-form Lambert-W oracle projected onto the same directions — the nonlinear-RHS sibling of
//! `ode_directional_independent_oracle_validation.rs`, proving the block-diagonal state-Jacobian
//! Newton preconditioner in `ode::solve_ode_segment_directional`/`solve_ode_run_directional`
//! converges to the exact root even when the true augmented Jacobian has real off-diagonal
//! curvature (unlike the linear fixture, where `f_yy = 0` trivially).
//!
//! Run with `cargo run --release -p mantra-engine --example ode_nonlinear_directional_independent_oracle_validation`
//! and commit the regenerated
//! `validation/directional_sensitivity_spike/reports/one_compartment_michaelis_menten_directional.json`
//! whenever the underlying algorithms change enough to move the numbers.

use std::fs;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::simulate_subject_with_directional_sensitivities;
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
    let eta = vec![0.0];

    // dimension = 2 fixed effects (Vmax, Km) + 1 eta = 3.
    let directions: Vec<Vec<f64>> = vec![
        vec![1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.0, 1.0],
        vec![1.0, 1.0, 1.0],
        vec![0.4, -1.3, 0.8],
    ];

    let production = simulate_subject_with_directional_sensitivities(
        &plan,
        subject,
        &eta,
        &directions,
        integrator(),
    )
    .expect("production directional JVP");

    let mut rows = Vec::new();
    let mut directional_max_abs_error: f64 = 0.0;
    for sensitivity in &production {
        let time = sensitivity.prediction.time;
        let (_, [d_vmax, d_km]) = michaelis_menten_state_and_sensitivity(vmax, km, dose, time);
        // Same chart/eta identity as `ode_nonlinear_independent_oracle_validation.rs`.
        let oracle_dense = vec![d_vmax * vmax, d_km * km, d_vmax * vmax];

        let mut per_direction_errors = Vec::with_capacity(directions.len());
        for (direction, &production_dv) in
            directions.iter().zip(&sensitivity.directional_derivatives)
        {
            let oracle_dv: f64 = oracle_dense.iter().zip(direction).map(|(a, b)| a * b).sum();
            let error = (production_dv - oracle_dv).abs();
            directional_max_abs_error = directional_max_abs_error.max(error);
            per_direction_errors.push(error);
        }

        println!(
            "t={time} directional_max_abs_error={:e}",
            per_direction_errors.iter().cloned().fold(0.0_f64, f64::max)
        );
        rows.push(serde_json::json!({
            "time": time,
            "production_directional_derivatives": sensitivity.directional_derivatives,
            "oracle_dense_sensitivity": oracle_dense,
            "per_direction_abs_error": per_direction_errors,
        }));
    }

    let report = serde_json::json!({
        "description": "issue #128: mantra_engine::simulate_subject_with_directional_sensitivities' k=1-per-solve JVPs vs. mantra_reference::nonlinear_ode's independent closed-form Lambert-W oracle projected onto the same directions, on the genuinely nonlinear (Michaelis-Menten elimination) fixtures/one_compartment_iv_bolus_michaelis_menten (issue #31's fixture).",
        "fixture": "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json + fixtures/one_compartment_iv_bolus_michaelis_menten.events.json",
        "parameters": {"Vmax": vmax, "Km": km, "dose": dose},
        "directions": directions,
        "directional_max_abs_error": directional_max_abs_error,
        "rows": rows,
    });
    let path = "validation/directional_sensitivity_spike/reports/one_compartment_michaelis_menten_directional.json";
    fs::create_dir_all("validation/directional_sensitivity_spike/reports")
        .expect("create report directory");
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
    assert!(
        directional_max_abs_error < 1e-5,
        "directional JVP disagreed with the independent closed-form oracle by {:e}",
        directional_max_abs_error
    );
}

/// The integrator, also for a `generic_ode` compilation proves affine in its state: this study
/// measures or validates the integrator's own solves (issue #139).
fn integrator() -> mantra_model::GenericOdeSolverPolicy {
    mantra_model::GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..mantra_model::GenericOdeSolverPolicy::default()
    }
}
