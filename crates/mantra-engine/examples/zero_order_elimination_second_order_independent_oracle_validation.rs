//! Independent-oracle validation for the closed-form `one_compartment_zero_order_elimination`
//! executor's joint `[fixed_log; eta]` **second-order** (Hessian) sensitivities (issue #63),
//! checked against `mantra_reference::zero_order_elimination`'s hand-derived oracle extended to
//! second order, on the same fixture and first dosing segment
//! `zero_order_elimination_independent_oracle_validation.rs`'s first-order validation uses.
//!
//! The joint coordinate is `[log K0, log V, eta_K0]`. Unlike
//! `michaelis_menten_second_order_independent_oracle_validation.rs` (two raw structural
//! parameters, `Vmax` and `Km`, each its own "cluster"), there is only *one* raw structural
//! parameter driving this kinetics (`K0`), so `[log K0, eta_K0]` form a single cluster mapping to
//! the oracle's `K0_i`: writing `g = dA/dK0_i`, `h = d^2A/dK0_i^2` (always `0` here — `A` is
//! affine in `K0_i` on each branch, see `mantra_reference::zero_order_elimination`'s module doc
//! comment), the identity `x = exp(u)` gives `dA/du = g*x` for *either* direction (`u` = `log K0`
//! or `eta_K0`, since both enter `K0_i = K0*exp(eta_K0)` with unit coefficient) and
//! `d^2A/du du' = h*x^2 + g*x` for *every* pair `(u, u')` in `{log K0, eta_K0}` — diagonal or
//! cross, all four entries of that 2x2 block are the same value. `log V` is not part of that
//! cluster at all — `V` only enters via the final `A/V` division, so (writing `G = A/V_i`):
//!
//! - `dG/d(log V) = -G`, `d^2G/d(log V)^2 = +G` (both independent of the elimination kinetics).
//! - `d^2G/d(log V) du = -g*K0_i/V_i = -dG/du` for `u` in `{log K0, eta_K0}` (direct
//!   differentiation of `G = A/V_i` — `V_i` doesn't depend on `u`, so this cross term is just `-1`
//!   times the gradient entry already computed for `u`).
//!
//! Run with `cargo run --release -p mantra-engine --example zero_order_elimination_second_order_independent_oracle_validation`
//! and commit the regenerated
//! `validation/zero_order_elimination/reports/one_compartment_zero_order_elimination_multi_dose_second_order.json`
//! whenever the underlying algorithms change enough to move the numbers.
use mantra_types::math;

use std::fs;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::simulate_subject_with_joint_second_order_sensitivities;
use mantra_model::{load_model_package, GenericOdeSolverPolicy};
use mantra_reference::zero_order_elimination::zero_order_elimination_state_and_second_order_sensitivity;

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
    let model_bytes = include_bytes!(
        "../../../fixtures/one_compartment_zero_order_elimination_multi_dose.model.json"
    );
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes = include_bytes!(
        "../../../fixtures/one_compartment_zero_order_elimination_multi_dose.events.json"
    );
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let (k0, v, dose) = (20.0, 50.0, 100.0);
    let eta = vec![0.15]; // Nontrivial, so eta-direction Hessian entries are exercised.
    let second_dose_time = 10.0; // fixtures/one_compartment_zero_order_elimination_multi_dose.events.json's second bolus_dose.

    let production = simulate_subject_with_joint_second_order_sensitivities(
        &plan,
        subject,
        &eta,
        GenericOdeSolverPolicy::default(),
    )
    .expect("production prediction + Hessian");

    let k0_i = k0 * math::exp(eta[0]);

    let mut rows = Vec::new();
    let mut gradient_max_abs_error: f64 = 0.0;
    let mut hessian_max_abs_error: f64 = 0.0;
    for record in &production {
        let time = record.prediction.time;
        if time >= second_dose_time {
            continue; // Scope limit — see module doc comment.
        }
        let (a, g, h) = zero_order_elimination_state_and_second_order_sensitivity(k0_i, dose, time);
        let conc = a / v;
        assert!((record.prediction.prediction - conc).abs() < 1e-9);

        // The single {log K0, eta_K0} cluster: every entry of that 2x2 block is the same value.
        let cluster_first = g * k0_i;
        let cluster_second = h * k0_i * k0_i + g * k0_i;

        // Joint order [log K0, log V, eta_K0].
        let oracle_gradient = vec![cluster_first / v, -conc, cluster_first / v];
        let mut oracle_hessian = vec![vec![0.0; 3]; 3];
        for &i in &[0usize, 2] {
            for &j in &[0usize, 2] {
                oracle_hessian[i][j] = cluster_second / v;
            }
        }
        oracle_hessian[1][1] = conc;
        for &i in &[0usize, 2] {
            oracle_hessian[1][i] = -cluster_first / v;
            oracle_hessian[i][1] = -cluster_first / v;
        }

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
        "description": "one_compartment_zero_order_elimination production joint [log K0, log V, eta_K0] gradient/Hessian on the first dosing segment, vs. mantra_reference::zero_order_elimination's independent, hand-derived clamp oracle extended to second order.",
        "fixture": "fixtures/one_compartment_zero_order_elimination_multi_dose.model.json + fixtures/one_compartment_zero_order_elimination_multi_dose.events.json",
        "parameters": {"K0": k0, "V": v, "eta_K0": eta[0]},
        "gradient_max_abs_error": gradient_max_abs_error,
        "hessian_max_abs_error": hessian_max_abs_error,
        "rows": rows,
    });

    println!(
        "one_compartment_zero_order_elimination_multi_dose_second_order: gradient_max_abs_error={:e} hessian_max_abs_error={:e}",
        gradient_max_abs_error, hessian_max_abs_error
    );
    fs::create_dir_all("validation/zero_order_elimination/reports")
        .expect("create report directory");
    let path = "validation/zero_order_elimination/reports/one_compartment_zero_order_elimination_multi_dose_second_order.json";
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
}
