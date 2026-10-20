//! Independent-oracle validation for the diffsol-backed `GenericOde` executor's joint `[fixed_log;
//! eta]` **second-order** (Hessian) sensitivities on a genuinely nonlinear RHS (issue #31, closing
//! the "second/third/fourth order not validated for a nonlinear fixture" gap issue #30 left open):
//! checked against `mantra_reference::nonlinear_ode`'s closed-form Lambert-W oracle extended to
//! second order, on the same `fixtures/one_compartment_iv_bolus_michaelis_menten` fixture
//! `ode_nonlinear_independent_oracle_validation.rs`'s first-order validation already uses.
//!
//! `A`'s joint-coordinate directions are `[log Vmax, log Km, eta_Vmax]`, but only *two* individual
//! parameters (`Vmax_i, Km_i`) actually enter the closed form. `Vmax_i = Vmax * exp(eta_Vmax)` is an
//! exponential fixed point under differentiation in *either* generating direction
//! (`d(Vmax_i)/d(log Vmax) = d(Vmax_i)/d(eta) = Vmax_i`, exactly, at any point — the identity the
//! first-order example already uses), so `log Vmax` and `eta` form one "cluster" that both map to
//! `Vmax_i`; `log Km` is its own singleton cluster mapping to `Km_i`. The joint second derivative of
//! the state `A` then follows the same log-positive-chart composition rule
//! `ode_second_order_independent_oracle_validation.rs` uses for the linear fixture: same cluster
//! (`c`) in both directions gives `value_c^2 * d²A/dc² + value_c * dA/dc`; different clusters give
//! `value_c * value_c' * d²A/dc dc'`.
//!
//! No third-/fourth-order counterpart exists — see `mantra_reference::nonlinear_ode`'s module doc
//! and `validation/ode/README.md`'s Michaelis-Menten section for the explicit scope limit (`log z`
//! is not linear in `[log Vmax, log Km]`, so the linear fixture's monomial/pure-exponential
//! higher-order trick does not transfer).
//!
//! Run with `cargo run --release -p mantra-engine --example ode_nonlinear_second_order_independent_oracle_validation`
//! and commit the regenerated `validation/ode/reports/one_compartment_michaelis_menten_second_order.json`
//! whenever the underlying algorithms change enough to move the numbers.
use mantra_types::math;

use std::fs;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::simulate_subject_with_joint_second_order_sensitivities;
use mantra_model::load_model_package;
use mantra_reference::nonlinear_ode::michaelis_menten_state_and_second_order_sensitivity;

/// Combines the oracle's raw `[Vmax, Km]`-indexed `(gradient, hessian)` into the joint
/// `[log Vmax, log Km, eta_Vmax]` gradient/Hessian, per this file's module-doc cluster-mapping
/// derivation. `cluster[a]` gives the individual-parameter index (0 = Vmax, 1 = Km) for each of the
/// 3 joint directions (`cluster[0] = cluster[2] = 0` since both `log Vmax` and `eta` map to `Vmax_i`).
fn joint_gradient_hessian(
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
    let eta: Vec<f64> = vec![0.15]; // Nontrivial, so eta-direction Hessian entries are exercised.
    let vmax_i = vmax * math::exp(eta[0]);
    let values = [vmax_i, km];

    let production =
        simulate_subject_with_joint_second_order_sensitivities(&plan, subject, &eta, integrator())
            .expect("production joint second-order sensitivities");

    let mut rows = Vec::new();
    let mut gradient_max_abs_error: f64 = 0.0;
    let mut hessian_max_abs_error: f64 = 0.0;
    for record in &production {
        let time = record.prediction.time;
        let (_, gradient, hessian) =
            michaelis_menten_state_and_second_order_sensitivity(vmax_i, km, dose, time);
        let (oracle_gradient, oracle_hessian) = joint_gradient_hessian(gradient, hessian, values);

        let gradient_error = record
            .gradient
            .iter()
            .zip(&oracle_gradient)
            .map(|(p, o)| (p - o).abs())
            .fold(0.0_f64, f64::max);
        gradient_max_abs_error = gradient_max_abs_error.max(gradient_error);

        let hessian_error = record
            .hessian
            .iter()
            .zip(&oracle_hessian)
            .flat_map(|(p_row, o_row)| p_row.iter().zip(o_row).map(|(p, o)| (p - o).abs()))
            .fold(0.0_f64, f64::max);
        hessian_max_abs_error = hessian_max_abs_error.max(hessian_error);

        println!("t={time} gradient_error={gradient_error:e} hessian_error={hessian_error:e}");
        rows.push(serde_json::json!({
            "time": time,
            "production_gradient": record.gradient,
            "oracle_gradient": oracle_gradient,
            "gradient_max_abs_error": gradient_error,
            "production_hessian": record.hessian,
            "oracle_hessian": oracle_hessian,
            "hessian_max_abs_error": hessian_error,
        }));
    }

    let report = serde_json::json!({
        "description": "diffsol-backed generic_ode joint [fixed_log; eta] second-order (Hessian) sensitivities (mantra_engine::simulate_subject_with_joint_second_order_sensitivities) vs. mantra_reference::nonlinear_ode's independent closed-form Lambert-W oracle extended to second order, on the genuinely nonlinear fixtures/one_compartment_iv_bolus_michaelis_menten (issue #31).",
        "fixture": "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json + fixtures/one_compartment_iv_bolus_michaelis_menten.events.json",
        "parameters": {"Vmax": vmax, "Km": km, "dose": dose, "eta": eta[0]},
        "gradient_max_abs_error": gradient_max_abs_error,
        "hessian_max_abs_error": hessian_max_abs_error,
        "rows": rows,
    });
    let path = "validation/ode/reports/one_compartment_michaelis_menten_second_order.json";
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
