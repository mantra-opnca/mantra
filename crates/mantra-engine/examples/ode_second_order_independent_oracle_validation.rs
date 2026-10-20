//! Independent-oracle validation for the diffsol-backed `GenericOde` executor's joint `[fixed_log;
//! eta]` **second-order** (Hessian) sensitivities (issue #30, milestone 2): checked against
//! `mantra_reference::ode`'s closed-form matrix-exponential oracle, extended to second order —
//! algorithmically independent of both diffsol's adaptive BDF stepper and `mantra-model`'s own
//! forward-mode `SecondOrderDual` evaluator (see `crates/mantra-reference/src/ode.rs`'s module doc
//! and AGENTS.md), on the same `fixtures/two_compartment_iv_bolus` fixture issue #29's first-order
//! validation (`ode_independent_oracle_validation.rs`) already uses.
//!
//! The oracle's second partials of the system matrix `A(cl, v1, q, v2)` are hand-derived directly
//! from the fixture's own known structure below — never from the compiled model's `Expression`
//! tree, which would defeat the independence this validation is for.
//!
//! `A`'s parameters are joint-coordinate directions `[log CL, log V1, log Q, log V2, eta_CL]`, but
//! only *four* individual parameters (`CL_i, V1_i, Q_i, V2_i`) actually enter `A`. `CL_i = CL *
//! exp(eta_CL)` is an exponential fixed point under differentiation in *either* generating
//! direction (`d(CL_i)/d(log CL) = d(CL_i)/d(eta) = CL_i`, exactly, at any point — the same
//! identity the first-order example already uses), so `log CL` and `eta` form one "cluster" that
//! both map to `CL_i`; `log V1`, `log Q`, `log V2` are each their own singleton cluster mapping to
//! `V1_i`, `Q_i`, `V2_i` respectively. The joint second derivative of any quantity `f` built from
//! `A` (here, the ODE state `y`) then follows the standard log-positive-chart composition rule:
//! same cluster (`c`) in both directions gives `value_c^2 * d²f/dc² + value_c * df/dc`; different
//! clusters `c != c'` give `value_c * value_c' * d²f/dc dc'` (no extra term, since the two
//! individual parameters don't depend on each other's generating direction). This is exactly the
//! `x^2 f'' + x f'` / `x y f_xy` identity `joint_second_order_individual_values` already applies to
//! the *individual parameter itself*; here it is applied one level up, to the *state* `y` (or
//! equivalently to `A`), via the oracle's own `linear_ode_state_and_second_order_sensitivity`.
//!
//! Run with `cargo run --release -p mantra-engine --example ode_second_order_independent_oracle_validation`
//! and commit the regenerated `validation/ode/reports/two_compartment_iv_bolus_second_order.json`
//! whenever the underlying algorithms change enough to move the numbers.
use mantra_types::math;

use std::fs;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::simulate_subject_with_joint_second_order_sensitivities;
use mantra_model::load_model_package;
use mantra_reference::ode::{linear_ode_state_and_second_order_sensitivity, Mat};

// First-order system matrix and its individual-parameter derivatives — identical to
// `ode_independent_oracle_validation.rs`, duplicated here (not shared via a library function)
// because each validation example is a self-contained, from-scratch derivation, per this
// directory's own independence discipline.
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

// Second partials of `A(cl, v1, q, v2) = [[-(cl+q)/v1, q/v2], [q/v1, -q/v2]]`, hand-derived by
// differentiating the four first-order functions above one more time. Individual-parameter order
// throughout this file is `[cl, v1, q, v2]` (indices 0..3), matching `matrix`'s own argument order.
fn zero2() -> Mat {
    vec![vec![0.0, 0.0], vec![0.0, 0.0]]
}

// d²A/dcl² = 0 (A is linear in cl).
fn d2_matrix_d_cl_cl() -> Mat {
    zero2()
}

// d²A/dcl dv1 = d/dv1[-1/v1, 0; 0, 0].
fn d2_matrix_d_cl_v1(v1: f64) -> Mat {
    vec![vec![1.0 / v1.powi(2), 0.0], vec![0.0, 0.0]]
}

// d²A/dcl dq = 0 (dA/dcl doesn't depend on q).
fn d2_matrix_d_cl_q() -> Mat {
    zero2()
}

// d²A/dcl dv2 = 0 (dA/dcl doesn't depend on v2).
fn d2_matrix_d_cl_v2() -> Mat {
    zero2()
}

// d²A/dv1² = d/dv1[(cl+q)/v1², 0; -q/v1², 0].
fn d2_matrix_d_v1_v1(cl: f64, v1: f64, q: f64) -> Mat {
    vec![
        vec![-2.0 * (cl + q) / v1.powi(3), 0.0],
        vec![2.0 * q / v1.powi(3), 0.0],
    ]
}

// d²A/dv1 dq = d/dq[(cl+q)/v1², 0; -q/v1², 0].
fn d2_matrix_d_v1_q(v1: f64) -> Mat {
    vec![vec![1.0 / v1.powi(2), 0.0], vec![-1.0 / v1.powi(2), 0.0]]
}

// d²A/dv1 dv2 = 0 (dA/dv1 doesn't depend on v2).
fn d2_matrix_d_v1_v2() -> Mat {
    zero2()
}

// d²A/dq² = 0 (dA/dq doesn't depend on q).
fn d2_matrix_d_q_q() -> Mat {
    zero2()
}

// d²A/dq dv2 = d/dv2[-1/v1, 1/v2; 1/v1, -1/v2].
fn d2_matrix_d_q_v2(v2: f64) -> Mat {
    vec![vec![0.0, -1.0 / v2.powi(2)], vec![0.0, 1.0 / v2.powi(2)]]
}

// d²A/dv2² = d/dv2[0, -q/v2²; 0, q/v2²].
fn d2_matrix_d_v2_v2(q: f64, v2: f64) -> Mat {
    vec![
        vec![0.0, 2.0 * q / v2.powi(3)],
        vec![0.0, -2.0 * q / v2.powi(3)],
    ]
}

/// Combines the oracle's raw individual-parameter `(y, first, second)` sensitivities into the
/// joint `[log CL, log V1, log Q, log V2, eta]` gradient/Hessian at compartment `component`, per
/// this file's module-doc cluster-mapping derivation. `values` and `first`/`second` are indexed by
/// individual parameter `[cl, v1, q, v2]` (0..3); `cluster[a]` gives that individual-parameter
/// index for each of the 5 joint directions (`cluster[0] = cluster[4] = 0` since both `log CL` and
/// `eta` map to `cl`).
fn joint_gradient_hessian(
    first: &[Vec<f64>],
    second: &[Vec<Vec<f64>>],
    values: [f64; 4],
    component: usize,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let cluster = [0usize, 1, 2, 3, 0];
    let gradient: Vec<f64> = cluster
        .iter()
        .map(|&c| values[c] * first[c][component])
        .collect();
    let mut hessian = vec![vec![0.0; 5]; 5];
    for a in 0..5 {
        for b in 0..5 {
            let (ca, cb) = (cluster[a], cluster[b]);
            hessian[a][b] = if ca == cb {
                values[ca] * values[ca] * second[ca][ca][component]
                    + values[ca] * first[ca][component]
            } else {
                values[ca] * values[cb] * second[ca][cb][component]
            };
        }
    }
    (gradient, hessian)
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
    let eta: Vec<f64> = vec![0.15]; // Nontrivial, so eta-direction Hessian entries are exercised.
    let cl_i = cl * math::exp(eta[0]);

    let production =
        simulate_subject_with_joint_second_order_sensitivities(&plan, subject, &eta, integrator())
            .expect("production joint second-order sensitivities");

    let a = matrix(cl_i, v1, q, v2);
    let da = vec![
        d_matrix_d_cl(v1),
        d_matrix_d_v1(cl_i, v1, q),
        d_matrix_d_q(v1, v2),
        d_matrix_d_v2(q, v2),
    ];
    let d2a = vec![
        vec![
            d2_matrix_d_cl_cl(),
            d2_matrix_d_cl_v1(v1),
            d2_matrix_d_cl_q(),
            d2_matrix_d_cl_v2(),
        ],
        vec![
            d2_matrix_d_cl_v1(v1), // symmetric; only [i][j] with i<=j is ever read.
            d2_matrix_d_v1_v1(cl_i, v1, q),
            d2_matrix_d_v1_q(v1),
            d2_matrix_d_v1_v2(),
        ],
        vec![
            d2_matrix_d_cl_q(),
            d2_matrix_d_v1_q(v1),
            d2_matrix_d_q_q(),
            d2_matrix_d_q_v2(v2),
        ],
        vec![
            d2_matrix_d_cl_v2(),
            d2_matrix_d_v1_v2(),
            d2_matrix_d_q_v2(v2),
            d2_matrix_d_v2_v2(q, v2),
        ],
    ];
    let y0 = vec![dose, 0.0];
    let values = [cl_i, v1, q, v2];

    let mut rows = Vec::new();
    let mut gradient_max_abs_error: f64 = 0.0;
    let mut hessian_max_abs_error: f64 = 0.0;
    for record in &production {
        let time = record.prediction.time;
        let (_, first, second) =
            linear_ode_state_and_second_order_sensitivity(&a, &da, &d2a, &y0, time);
        let (oracle_gradient, oracle_hessian) = joint_gradient_hessian(&first, &second, values, 0);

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
        "description": "diffsol-backed generic_ode joint [fixed_log; eta] second-order (Hessian) sensitivities (mantra_engine::simulate_subject_with_joint_second_order_sensitivities, issue #30) vs. mantra_reference::ode's independent closed-form matrix-exponential oracle extended to second order, on fixtures/two_compartment_iv_bolus.",
        "fixture": "fixtures/two_compartment_iv_bolus.model.json + fixtures/two_compartment_iv_bolus.events.json",
        "parameters": {"CL": cl, "V1": v1, "Q": q, "V2": v2, "dose": dose, "eta": eta[0]},
        "gradient_max_abs_error": gradient_max_abs_error,
        "hessian_max_abs_error": hessian_max_abs_error,
        "rows": rows,
    });
    let path = "validation/ode/reports/two_compartment_iv_bolus_second_order.json";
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
