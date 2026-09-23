//! Independent-oracle validation of `mammillary_linear`'s eta-only Hessian (issue #32), on the
//! three-compartment (2 peripherals, cubic root solver) fixture — the `mammillary_linear`
//! analogue of `ode_second_order_independent_oracle_validation.rs`.
//!
//! `simulate_subject_with_second_order_sensitivities` treats every fixed effect except the ones
//! with an eta as constants (see `second_order_mammillary_values`'s doc comment in `mantra-model`);
//! this fixture's only eta is on `CL`, so the oracle only needs `A`'s first and second partial
//! derivatives with respect to `CL` (`V`/`Q1`/`V2`/`Q2`/`V3` held fixed at their nominal values) —
//! `d^2A/dCL^2` is exactly the zero matrix, since `A` is linear in `CL`; the *solution*'s
//! nonlinearity in `CL` (and hence in `eta`, via `CL_i = CL * exp(eta)`) comes entirely from
//! `expm`'s nonlinear dependence on `A`, which `linear_ode_state_and_second_order_sensitivity`
//! captures without needing `mantra_engine::mammillary`'s own algorithm.
//!
//! Scope matches `mammillary_independent_oracle_validation.rs`: the first infusion segment only
//! (before `infusion_stop`), for the same zero-initial-sensitivity reason documented there.
//!
//! Run with `cargo run --release -p mantra-engine --example mammillary_second_order_independent_oracle_validation`.

use std::fs;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::simulate_subject_with_second_order_sensitivities;
use mantra_model::{load_model_package, GenericOdeSolverPolicy};
use mantra_reference::ode::{linear_ode_state_and_second_order_sensitivity, Mat};

fn matrix(central_cl: f64, central_v: f64, peripherals: &[(f64, f64)]) -> Mat {
    let n = peripherals.len() + 1;
    let mut a = vec![vec![0.0; n]; n];
    let mut central_outflow = central_cl / central_v;
    for &(q, _) in peripherals {
        central_outflow += q / central_v;
    }
    a[0][0] = -central_outflow;
    for (index, &(q, v)) in peripherals.iter().enumerate() {
        a[0][index + 1] = q / v;
        a[index + 1][0] = q / central_v;
        a[index + 1][index + 1] = -q / v;
    }
    a
}

fn d_matrix_d_central_clearance(central_v: f64, n: usize) -> Mat {
    let mut d = vec![vec![0.0; n]; n];
    d[0][0] = -1.0 / central_v;
    d
}

/// Appends a constant-source dimension feeding `rate` into `target` (see
/// `mammillary_independent_oracle_validation.rs`'s identical helper).
fn augment_with_constant_source(a: &Mat, target: usize, rate: f64) -> Mat {
    let n = a.len();
    let mut augmented = vec![vec![0.0; n + 1]; n + 1];
    for i in 0..n {
        for j in 0..n {
            augmented[i][j] = a[i][j];
        }
    }
    augmented[target][n] = rate;
    augmented
}

fn pad(d: &Mat) -> Mat {
    let n = d.len();
    let mut padded = vec![vec![0.0; n + 1]; n + 1];
    for i in 0..n {
        for j in 0..n {
            padded[i][j] = d[i][j];
        }
    }
    padded
}

fn main() {
    let model_bytes = include_bytes!("../../../fixtures/mammillary_three_compartment.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes = include_bytes!("../../../fixtures/mammillary_three_compartment.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let (central_cl, central_v) = (2.0, 15.0);
    let peripherals = [(3.0, 8.0), (1.5, 25.0)];
    let a = augment_with_constant_source(&matrix(central_cl, central_v, &peripherals), 0, 5.0);
    let da = vec![pad(&d_matrix_d_central_clearance(
        central_v,
        peripherals.len() + 1,
    ))];
    let d2a = vec![vec![vec![vec![0.0; a.len()]; a.len()]]];
    let n = a.len();
    let mut y0 = vec![0.0; n];
    y0[n - 1] = 1.0;

    let eta = vec![0.0];
    let production = simulate_subject_with_second_order_sensitivities(
        &plan,
        subject,
        &eta,
        GenericOdeSolverPolicy::default(),
    )
    .expect("production eta-only gradient/Hessian");

    let infusion_stop_time = 4.0;
    let mut rows = Vec::new();
    let mut gradient_max_abs_error: f64 = 0.0;
    let mut hessian_max_abs_error: f64 = 0.0;
    let mut checked = 0;
    for record in &production {
        let time = record.prediction.time;
        if time >= infusion_stop_time {
            continue;
        }
        let (y, first, second) =
            linear_ode_state_and_second_order_sensitivity(&a, &da, &d2a, &y0, time);
        let concentration = y[0] / central_v;
        // d(conc)/d(eta) = d(conc)/dCL * CL ; d^2(conc)/d(eta)^2 = d^2(conc)/dCL^2 * CL^2 + d(conc)/dCL * CL,
        // the log-positive-chart identity at eta=0 (CL_i = CL, exactly).
        let d_conc_d_cl = first[0][0] / central_v;
        let d2_conc_d_cl2 = second[0][0][0] / central_v;
        let oracle_gradient = d_conc_d_cl * central_cl;
        let oracle_hessian = d2_conc_d_cl2 * central_cl.powi(2) + d_conc_d_cl * central_cl;

        let gradient_error = (record.eta_gradient[0] - oracle_gradient).abs();
        let hessian_error = (record.eta_hessian[0][0] - oracle_hessian).abs();
        gradient_max_abs_error = gradient_max_abs_error.max(gradient_error);
        hessian_max_abs_error = hessian_max_abs_error.max(hessian_error);
        checked += 1;

        rows.push(serde_json::json!({
            "time": time,
            "production_state": record.prediction.prediction,
            "oracle_state": concentration,
            "production_eta_gradient": record.eta_gradient[0],
            "oracle_eta_gradient": oracle_gradient,
            "gradient_abs_error": gradient_error,
            "production_eta_hessian": record.eta_hessian[0][0],
            "oracle_eta_hessian": oracle_hessian,
            "hessian_abs_error": hessian_error,
        }));
    }
    assert!(
        checked > 0,
        "no observations fell within the first infusion segment"
    );

    let report = serde_json::json!({
        "description": "mammillary_linear (2 peripherals, infusion, cubic root solver) eta-only gradient/Hessian on the first infusion segment vs. mantra_reference::ode's independent expm oracle.",
        "fixture": "fixtures/mammillary_three_compartment.model.json + fixtures/mammillary_three_compartment.events.json",
        "parameters": {"CL": central_cl, "V": central_v, "Q1": peripherals[0].0, "V2": peripherals[0].1, "Q2": peripherals[1].0, "V3": peripherals[1].1},
        "gradient_max_abs_error": gradient_max_abs_error,
        "hessian_max_abs_error": hessian_max_abs_error,
        "rows": rows,
    });
    println!(
        "gradient_max_abs_error={gradient_max_abs_error:e} hessian_max_abs_error={hessian_max_abs_error:e}"
    );
    let path = "validation/mammillary/reports/mammillary_three_compartment_second_order.json";
    fs::create_dir_all("validation/mammillary/reports").expect("create report directory");
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
}
