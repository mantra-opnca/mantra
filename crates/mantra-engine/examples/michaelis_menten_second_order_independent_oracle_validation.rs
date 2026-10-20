//! Independent-oracle validation for the closed-form `one_compartment_michaelis_menten`
//! executor's joint `[fixed_log; eta]` **second-order** (Hessian) sensitivities (issue #32) — the
//! order `mantra-fit`'s `DampedNewton` actually needs (see
//! `crates/mantra-engine/src/michaelis_menten.rs`'s module doc comment's Capability boundary).
//! Checked against `mantra_reference::nonlinear_ode`'s closed-form Lambert-W oracle extended to
//! second order, on the same fixture and first dosing segment
//! `michaelis_menten_independent_oracle_validation.rs`'s first-order validation uses.
//!
//! The joint coordinate is `[log Vmax, log Km, log V, eta_Vmax]`. `[log Vmax, eta_Vmax]` form one
//! "cluster" mapping to the oracle's `Vmax_i` (the same exponential-fixed-point identity
//! `ode_nonlinear_second_order_independent_oracle_validation.rs` uses); `log Km` is its own
//! cluster mapping to `Km_i`; `log V` is *not* one of the oracle's clusters at all — `V` only
//! enters via the final `A/V` division, so (writing `G = A/V_i`, `g_j = dA/du_j` for
//! `j` in `{log Vmax, log Km, eta}`):
//!
//! - `dG/d(log V) = -G`, `d²G/d(log V)² = +G` (both independent of the MM kinetics).
//! - `d²G/d(log V) du_j = -g_j/V_i = -dG/du_j` for the other three directions (direct
//!   differentiation of `G = A/V_i` — `V_i` doesn't depend on `u_j`, so this cross term is just
//!   `-1` times the gradient entry already computed for `j`).
//! - The `{log Vmax, log Km, eta}` 3x3 block is exactly `ode_nonlinear_second_order_independent_
//!   oracle_validation.rs`'s own two-cluster joint Hessian, scaled by `1/V_i` (the division by a
//!   `u_j`-independent constant commutes with differentiation in those three directions).
//!
//! Run with `cargo run --release -p mantra-engine --example michaelis_menten_second_order_independent_oracle_validation`
//! and commit the regenerated
//! `validation/michaelis_menten/reports/one_compartment_michaelis_menten_multi_dose_second_order.json`
//! whenever the underlying algorithms change enough to move the numbers.
use mantra_types::math;

use std::fs;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::simulate_subject_with_joint_second_order_sensitivities;
use mantra_model::{load_model_package, GenericOdeSolverPolicy};
use mantra_reference::nonlinear_ode::michaelis_menten_state_and_second_order_sensitivity;

/// The `{log Vmax, log Km, eta}` 3x3 gradient/Hessian block from the oracle's raw
/// `[Vmax, Km]`-indexed `(gradient, hessian)`, per the module doc comment's two-cluster mapping —
/// identical derivation to `ode_nonlinear_second_order_independent_oracle_validation.rs`'s own
/// `joint_gradient_hessian`.
fn joint_gradient_hessian_vmax_km_eta(
    gradient: [f64; 2],
    hessian: [[f64; 2]; 2],
    values: [f64; 2],
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let cluster = [0usize, 1, 0];
    let joint_gradient: Vec<f64> = cluster.iter().map(|&c| values[c] * gradient[c]).collect();
    let mut joint_hessian = vec![vec![0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let (ca, cb) = (cluster[a], cluster[b]);
            joint_hessian[a][b] = if ca == cb {
                values[ca] * values[ca] * hessian[ca][ca] + values[ca] * gradient[ca]
            } else {
                values[ca] * values[cb] * hessian[ca][cb]
            };
        }
    }
    (joint_gradient, joint_hessian)
}

/// Inserts the `log V` direction (index 2) into the 3-dim `[log Vmax, log Km, eta]`
/// gradient/Hessian, producing the full 4-dim `[log Vmax, log Km, log V, eta]` result, per the
/// module doc comment's closed-form `log V` identities.
fn insert_log_v_direction(
    grad3: &[f64],
    hess3: &[Vec<f64>],
    conc: f64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut grad4 = vec![0.0; 4];
    grad4[0] = grad3[0];
    grad4[1] = grad3[1];
    grad4[2] = -conc;
    grad4[3] = grad3[2];

    let mut hess4 = vec![vec![0.0; 4]; 4];
    let index_map = [0usize, 1, 3]; // 3-dim index -> 4-dim index, skipping log V at 2.
    for a in 0..3 {
        for b in 0..3 {
            hess4[index_map[a]][index_map[b]] = hess3[a][b];
        }
    }
    hess4[2][2] = conc;
    for a in 0..3 {
        hess4[2][index_map[a]] = -grad3[a];
        hess4[index_map[a]][2] = -grad3[a];
    }
    (grad4, hess4)
}

fn max_abs_error(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn matrix_max_abs_error(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(row_a, row_b)| max_abs_error(row_a, row_b))
        .fold(0.0_f64, f64::max)
}

fn main() {
    let model_bytes =
        include_bytes!("../../../fixtures/one_compartment_michaelis_menten_multi_dose.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes =
        include_bytes!("../../../fixtures/one_compartment_michaelis_menten_multi_dose.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let (vmax, km, v, dose) = (40.0, 80.0, 50.0, 100.0);
    let eta = vec![0.15]; // Nontrivial, so eta-direction Hessian entries are exercised.
    let second_dose_time = 8.0; // fixtures/one_compartment_michaelis_menten_multi_dose.events.json's second bolus_dose.

    let production = simulate_subject_with_joint_second_order_sensitivities(
        &plan,
        subject,
        &eta,
        GenericOdeSolverPolicy::default(),
    )
    .expect("production prediction + Hessian");

    let vmax_i = vmax * math::exp(eta[0]);

    let mut rows = Vec::new();
    let mut gradient_max_abs_error: f64 = 0.0;
    let mut hessian_max_abs_error: f64 = 0.0;
    for record in &production {
        let time = record.prediction.time;
        if time >= second_dose_time {
            continue; // Scope limit — see module doc comment.
        }
        let (a, gradient, hessian) =
            michaelis_menten_state_and_second_order_sensitivity(vmax_i, km, dose, time);
        let conc = a / v;
        assert!((record.prediction.prediction - conc).abs() < 1e-9);

        let (grad3, hess3) = joint_gradient_hessian_vmax_km_eta(gradient, hessian, [vmax_i, km]);
        let grad3_scaled: Vec<f64> = grad3.iter().map(|g| g / v).collect();
        let hess3_scaled: Vec<Vec<f64>> = hess3
            .iter()
            .map(|row| row.iter().map(|h| h / v).collect())
            .collect();
        let (oracle_gradient, oracle_hessian) =
            insert_log_v_direction(&grad3_scaled, &hess3_scaled, conc);

        let gradient_error = max_abs_error(&record.gradient, &oracle_gradient);
        let hessian_error = matrix_max_abs_error(&record.hessian, &oracle_hessian);
        gradient_max_abs_error = gradient_max_abs_error.max(gradient_error);
        hessian_max_abs_error = hessian_max_abs_error.max(hessian_error);

        rows.push(serde_json::json!({
            "time": time,
            "gradient_max_abs_error": gradient_error,
            "hessian_max_abs_error": hessian_error,
        }));
    }

    let report = serde_json::json!({
        "description": "one_compartment_michaelis_menten production joint [log Vmax, log Km, log V, eta_Vmax] gradient/Hessian on the first dosing segment, vs. mantra_reference::nonlinear_ode's independent Lambert-W oracle extended to second order.",
        "fixture": "fixtures/one_compartment_michaelis_menten_multi_dose.model.json + fixtures/one_compartment_michaelis_menten_multi_dose.events.json",
        "parameters": {"VMAX": vmax, "KM": km, "V": v, "eta_Vmax": eta[0]},
        "gradient_max_abs_error": gradient_max_abs_error,
        "hessian_max_abs_error": hessian_max_abs_error,
        "rows": rows,
    });

    println!(
        "one_compartment_michaelis_menten_multi_dose_second_order: gradient_max_abs_error={:e} hessian_max_abs_error={:e}",
        gradient_max_abs_error, hessian_max_abs_error
    );
    fs::create_dir_all("validation/michaelis_menten/reports").expect("create report directory");
    let path = "validation/michaelis_menten/reports/one_compartment_michaelis_menten_multi_dose_second_order.json";
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
}
