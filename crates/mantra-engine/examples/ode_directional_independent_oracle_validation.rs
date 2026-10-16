//! Independent-oracle validation for issue #128's directional (Jacobian-vector-product) forward
//! sensitivity primitive on `fixtures/two_compartment_iv_bolus`: `mantra_engine::
//! simulate_subject_with_directional_sensitivities`'s `d(prediction)/dv` for a battery of `k = 1`
//! directions `v` in the `[fixed_log; eta]` joint coordinate, checked against
//! `mantra_reference::ode`'s closed-form matrix-exponential oracle projected onto that same `v` —
//! the same independent oracle `ode_independent_oracle_validation.rs` uses for the dense
//! sensitivity matrix, just contracted rather than read column-by-column.
//!
//! Directions cover both the standard basis (each column should reproduce
//! `simulate_subject_with_sensitivities`'s existing per-parameter derivative exactly) and two
//! genuinely mixed directions, so this validates the augmented-state JVP construction itself
//! (`ode::solve_ode_segment_directional`/`solve_ode_run_directional`), not just that diffsol can
//! recover a one-hot probe. The fixture's own bolus dose exercises
//! `ode::apply_ode_boundary_effect`'s zero-tangent-dose accumulation along every direction tested.
//!
//! Run with `cargo run --release -p mantra-engine --example ode_directional_independent_oracle_validation`
//! and commit the regenerated `validation/directional_sensitivity_spike/reports/two_compartment_iv_bolus_directional.json`
//! whenever the underlying algorithms change enough to move the numbers.

use std::fs;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::simulate_subject_with_directional_sensitivities;
use mantra_model::load_model_package;
use mantra_reference::ode::{linear_ode_state_and_sensitivity, Mat};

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
    let eta = vec![0.0];

    // dimension = 4 fixed effects + 1 eta = 5.
    let directions: Vec<Vec<f64>> = vec![
        vec![1.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, 1.0],
        vec![1.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.3, -0.7, 1.2, 0.5, -1.0],
    ];

    let production = simulate_subject_with_directional_sensitivities(
        &plan,
        subject,
        &eta,
        &directions,
        integrator(),
    )
    .expect("production directional JVP");

    let a = matrix(cl, v1, q, v2);
    let da = vec![
        d_matrix_d_cl(v1),
        d_matrix_d_v1(cl, v1, q),
        d_matrix_d_q(v1, v2),
        d_matrix_d_v2(q, v2),
    ];
    let y0 = vec![dose, 0.0];

    let mut rows = Vec::new();
    let mut directional_max_abs_error: f64 = 0.0;
    for sensitivity in &production {
        let time = sensitivity.prediction.time;
        let (_, oracle_sensitivity) = linear_ode_state_and_sensitivity(&a, &da, &y0, time);
        // Same chart/eta identity as `ode_independent_oracle_validation.rs`: dy/d(log p) =
        // dy/dp * p for each fixed effect's positive-domain chart, dy/d(eta_CL) = dy/d(log CL).
        let oracle_dense = vec![
            oracle_sensitivity[0][0] * cl,
            oracle_sensitivity[1][0] * v1,
            oracle_sensitivity[2][0] * q,
            oracle_sensitivity[3][0] * v2,
            oracle_sensitivity[0][0] * cl,
        ];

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
        "description": "issue #128: mantra_engine::simulate_subject_with_directional_sensitivities' k=1-per-solve JVPs vs. mantra_reference::ode's independent closed-form matrix-exponential oracle projected onto the same directions, on fixtures/two_compartment_iv_bolus.",
        "fixture": "fixtures/two_compartment_iv_bolus.model.json + fixtures/two_compartment_iv_bolus.events.json",
        "parameters": {"CL": cl, "V1": v1, "Q": q, "V2": v2, "dose": dose},
        "directions": directions,
        "directional_max_abs_error": directional_max_abs_error,
        "rows": rows,
    });
    let path =
        "validation/directional_sensitivity_spike/reports/two_compartment_iv_bolus_directional.json";
    fs::create_dir_all("validation/directional_sensitivity_spike/reports")
        .expect("create report directory");
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
    // `ode_independent_oracle_validation.rs`'s own dense-sensitivity error on this fixture reaches
    // ~6e-7 at diffsol's rtol=1e-8/atol=1e-10 tolerances; the mixed directions here (components up
    // to 1.2) combine several such per-parameter errors linearly, so the gate is loosened
    // accordingly rather than tightened to the point of flagging ordinary solver tolerance noise.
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
