//! Independent-oracle validation for the diffsol-backed `GenericOde` executor's joint `[fixed_log;
//! eta]` **third- and fourth-order** sensitivities (issue #30, milestone 3): checked against
//! `mantra_reference::ode::linear_ode_state_and_higher_order_sensitivity` — algorithmically
//! independent of both diffsol's adaptive BDF stepper and `mantra-model`'s own forward-mode
//! `HigherOrderDual` evaluator (see `crates/mantra-reference/src/ode.rs`'s module doc and
//! AGENTS.md) — on the same `fixtures/two_compartment_iv_bolus` fixture issues #29/#30's earlier
//! validation examples already use.
//!
//! # Deriving the oracle's joint-coordinate `A` derivatives directly (no separate chart-composition step)
//!
//! `A(cl_i, v1, q, v2)`'s four entries are each a sum of *monomial* terms `coef * cl_i^e_cl *
//! v1^e_v1 * q^e_q * v2^e_v2` (e.g. `A11 = -cl_i/v1 - q/v1` is two such terms). The joint
//! coordinate is `[log CL, log V1, log Q, log V2, eta_CL]` (5 directions, indices 0..4), and only
//! `log CL` (index 0) and `eta_CL` (index 4) share a generating relationship: `CL_i = CL *
//! exp(eta_CL) = exp(log(CL) + eta_CL)`, i.e. `CL_i = exp(u)` where `u := theta_0 + theta_4` is a
//! *linear combination with unit coefficients* of the two joint directions. Re-expressing each
//! monomial term in terms of `u := [theta_0 + theta_4, theta_1, theta_2, theta_3]` (a genuine
//! 4-dimensional log-coordinate, `u_c = log(x_c)` for each of the 4 individual parameters) gives
//! `coef * exp(e_cl * u_cl + e_v1 * u_v1 + e_q * u_q + e_v2 * u_v2)` — a pure exponential of a
//! *linear* functional of `u`. Differentiating a pure exponential `exp(rate . theta)` any number
//! of times in any of its linear directions just multiplies by `rate` per derivative (no falling
//! factorial, no cutoff, no Stirling numbers needed — unlike differentiating a monomial `x^e` in
//! its own *natural* coordinate, which is why this file works directly in the joint log/eta
//! coordinate rather than composing a separate natural-parameter oracle with a chart-conversion
//! step, the way `ode_second_order_independent_oracle_validation.rs` does at second order). Since
//! `theta_0` and `theta_4` both enter `u_cl` with rate exactly 1, the 5-dimensional "rate vector"
//! for a term with natural exponents `[e_cl, e_v1, e_q, e_v2]` is simply `[e_cl, e_v1, e_q, e_v2,
//! e_cl]` (index 4 mirrors index 0) — so `d^n(\text{term})/d\theta_{a_1}..d\theta_{a_n} = coef *
//! (\prod_i \text{rate}[a_i]) * cl_i^{e_cl} * v1^{e_v1} * q^{e_q} * v2^{e_v2}` for *any* combination
//! of joint directions `a_1..a_n` (the value factor never changes under differentiation, only the
//! rate-product multiplier accumulates) — implemented directly as `joint_monomial_derivative` below.
//!
//! Run with `cargo run --release -p mantra-engine --example ode_higher_order_independent_oracle_validation`
//! and commit the regenerated `validation/ode/reports/two_compartment_iv_bolus_higher_order.json`
//! whenever the underlying algorithms change enough to move the numbers.
use mantra_types::math;

use std::fs;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::simulate_subject_with_joint_higher_order_sensitivities;
use mantra_model::load_model_package;
use mantra_model::GradingPolicy;
use mantra_reference::ode::{linear_ode_state_and_higher_order_sensitivity, Mat};

/// One monomial term of an `A` entry: `coefficient * cl_i^exponents[0] * v1^exponents[1] *
/// q^exponents[2] * v2^exponents[3]`.
type Term = (f64, [i32; 4]);

const A11_TERMS: &[Term] = &[(-1.0, [1, -1, 0, 0]), (-1.0, [0, -1, 1, 0])];
const A12_TERMS: &[Term] = &[(1.0, [0, 0, 1, -1])];
const A21_TERMS: &[Term] = &[(1.0, [0, -1, 1, 0])];
const A22_TERMS: &[Term] = &[(-1.0, [0, 0, 1, -1])];

/// `d^{sum(orders)} (\text{term}) / d\theta_{a_1}..` for one monomial term, summed over the
/// `orders` request (a 5-vector of per-joint-direction differentiation counts) — see this file's
/// module doc for the derivation. `orders[0]` and `orders[4]` (the `log CL`/`eta_CL` pair) enter
/// with the *same* rate `exponents[0]`, since both generate `cl_i` identically.
fn term_derivative(term: &Term, orders: &[u32], values: [f64; 4]) -> f64 {
    let (coef, exponents) = *term;
    let rate = [
        exponents[0] as f64,
        exponents[1] as f64,
        exponents[2] as f64,
        exponents[3] as f64,
        exponents[0] as f64,
    ];
    let mut factor = coef;
    for a in 0..5 {
        factor *= rate[a].powi(orders[a] as i32);
    }
    for c in 0..4 {
        factor *= values[c].powi(exponents[c]);
    }
    factor
}

fn entry_derivative(terms: &[Term], orders: &[u32], values: [f64; 4]) -> f64 {
    terms
        .iter()
        .map(|term| term_derivative(term, orders, values))
        .sum()
}

fn a_joint_derivative(values: [f64; 4], orders: &[u32]) -> Mat {
    vec![
        vec![
            entry_derivative(A11_TERMS, orders, values),
            entry_derivative(A12_TERMS, orders, values),
        ],
        vec![
            entry_derivative(A21_TERMS, orders, values),
            entry_derivative(A22_TERMS, orders, values),
        ],
    ]
}

/// Reads one tensor entry of `mantra_engine::HigherOrderDual` at the given (possibly unsorted)
/// joint-direction index tuple.
fn production_entry(dual: &mantra_model::HigherOrderDual, idx: &[usize]) -> f64 {
    match idx.len() {
        0 => dual.value,
        1 => dual.d1[idx[0]],
        2 => dual.d2[idx[0]][idx[1]],
        3 => dual.d3[[idx[0], idx[1], idx[2]]],
        4 => dual.d4[[idx[0], idx[1], idx[2], idx[3]]],
        _ => unreachable!(),
    }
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
    let eta: Vec<f64> = vec![0.15];
    let cl_i = cl * math::exp(eta[0]);
    let values = [cl_i, v1, q, v2];

    let production = simulate_subject_with_joint_higher_order_sensitivities(
        &plan,
        subject,
        &eta,
        GradingPolicy::Dense,
        integrator(),
    )
    .expect("production joint higher-order sensitivities");

    let a0 = a_joint_derivative(values, &[0, 0, 0, 0, 0]);
    let y0 = vec![dose, 0.0];

    // Sanity check against the already-validated first-order derivation
    // (`ode_independent_oracle_validation.rs`'s `d_matrix_d_cl`) before trusting orders 3/4: `d
    // A11/d(log CL) = cl_i * dA11/dcl_i = cl_i * (-1/v1)`.
    let d_a11_d_logcl = entry_derivative(A11_TERMS, &[1, 0, 0, 0, 0], values);
    let expected = cl_i * (-1.0 / v1);
    assert!(
        (d_a11_d_logcl - expected).abs() / expected.abs() < 1e-10,
        "sanity check failed: got={d_a11_d_logcl} expected={expected}"
    );

    let mut rows = Vec::new();
    let mut d3_max_abs_error: f64 = 0.0;
    let mut d4_max_abs_error: f64 = 0.0;
    for record in &production {
        let time = record.prediction.time;
        let blocks = linear_ode_state_and_higher_order_sensitivity(
            &a0,
            5,
            4,
            &|orders| a_joint_derivative(values, orders),
            &y0,
            time,
        );

        let mut d3_error: f64 = 0.0;
        for i in 0..5 {
            for j in 0..5 {
                for k in 0..5 {
                    let mut idx = [i, j, k];
                    idx.sort_unstable();
                    let oracle = blocks[&idx.to_vec()][0];
                    let prod = production_entry(&record.dual, &[i, j, k]);
                    d3_error = d3_error.max((prod - oracle).abs());
                }
            }
        }
        d3_max_abs_error = d3_max_abs_error.max(d3_error);

        let mut d4_error: f64 = 0.0;
        for i in 0..5 {
            for j in 0..5 {
                for k in 0..5 {
                    for l in 0..5 {
                        let mut idx = [i, j, k, l];
                        idx.sort_unstable();
                        let oracle = blocks[&idx.to_vec()][0];
                        let prod = production_entry(&record.dual, &[i, j, k, l]);
                        d4_error = d4_error.max((prod - oracle).abs());
                    }
                }
            }
        }
        d4_max_abs_error = d4_max_abs_error.max(d4_error);

        println!("t={time} d3_error={d3_error:e} d4_error={d4_error:e}");
        rows.push(serde_json::json!({
            "time": time,
            "d3_max_abs_error": d3_error,
            "d4_max_abs_error": d4_error,
        }));
    }

    let report = serde_json::json!({
        "description": "diffsol-backed generic_ode joint [fixed_log; eta] third- and fourth-order sensitivities (mantra_engine::simulate_subject_with_joint_higher_order_sensitivities, issue #30 milestone 3) vs. mantra_reference::ode's independent closed-form matrix-exponential oracle generalized to arbitrary order, on fixtures/two_compartment_iv_bolus.",
        "fixture": "fixtures/two_compartment_iv_bolus.model.json + fixtures/two_compartment_iv_bolus.events.json",
        "parameters": {"CL": cl, "V1": v1, "Q": q, "V2": v2, "dose": dose, "eta": eta[0]},
        "d3_max_abs_error": d3_max_abs_error,
        "d4_max_abs_error": d4_max_abs_error,
        "rows": rows,
    });
    let path = "validation/ode/reports/two_compartment_iv_bolus_higher_order.json";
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
