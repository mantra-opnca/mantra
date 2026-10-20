//! Independent-oracle validation of `mammillary_linear`'s joint `[fixed_log; eta]` third- and
//! fourth-order sensitivities (issue #32), on the four-compartment (3 peripherals, first-order
//! extravascular absorption, Ferrari-quartic root solver + Ka-factored gut root) fixture — the
//! `mammillary_linear` analogue of `ode_higher_order_independent_oracle_validation.rs`, reusing
//! that file's core technique.
//!
//! # Why this needs no Bell-polynomial/Stirling-number chart-conversion step
//!
//! Every entry of the gut-augmented mammillary matrix is a sum of *monomial* terms `coef *
//! CL^e_cl * V^e_v * Q1^e_q1 * V2^e_v2 * Q2^e_q2 * V3^e_v3 * Q3^e_q3 * V4^e_v4 * Ka^e_ka` (each
//! exponent in `{-1, 0, 1}`). The joint coordinate is `[log CL, log V, log Q1, log V2, log Q2, log
//! V3, log Q3, log V4, log Ka, eta_CL]` (10 directions), and only `log CL` (index 0) and `eta_CL`
//! (index 9) share a generating relationship (`CL_i = CL * exp(eta_CL) = exp(log(CL) + eta_CL)`).
//! Re-expressed in this log coordinate, every term becomes a pure exponential of a *linear*
//! functional of theta, so differentiating it any number of times in any combination of joint
//! directions just multiplies by the term's own natural exponent per derivative — no falling
//! factorial, no Stirling numbers — exactly `ode_higher_order_independent_oracle_validation.rs`'s
//! own derivation, generalized from 4 natural parameters + 1 eta to 9 natural parameters + 1 eta.
//!
//! Run with `cargo run --release -p mantra-engine --example mammillary_higher_order_independent_oracle_validation`.
use mantra_types::math;

use std::fs;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::simulate_subject_with_joint_higher_order_sensitivities;
use mantra_model::GradingPolicy;
use mantra_model::{load_model_package, GenericOdeSolverPolicy, HigherOrderDual};
use mantra_reference::ode::{linear_ode_state_and_higher_order_sensitivity, Mat};

/// One monomial term of an augmented-matrix entry: `coefficient *
/// CL^exponents[0]*V^exponents[1]*Q1^exponents[2]*V2^exponents[3]*Q2^exponents[4]*V3^exponents[5]*
/// Q3^exponents[6]*V4^exponents[7]*Ka^exponents[8]`.
type Term = (f64, [i32; 9]);

const GUT_GUT_TERMS: &[Term] = &[(-1.0, [0, 0, 0, 0, 0, 0, 0, 0, 1])]; // -Ka
const CENTRAL_GUT_TERMS: &[Term] = &[(1.0, [0, 0, 0, 0, 0, 0, 0, 0, 1])]; // +Ka
const CENTRAL_CENTRAL_TERMS: &[Term] = &[
    (-1.0, [1, -1, 0, 0, 0, 0, 0, 0, 0]), // -CL/V
    (-1.0, [0, -1, 1, 0, 0, 0, 0, 0, 0]), // -Q1/V
    (-1.0, [0, -1, 0, 0, 1, 0, 0, 0, 0]), // -Q2/V
    (-1.0, [0, -1, 0, 0, 0, 0, 1, 0, 0]), // -Q3/V
];
const CENTRAL_P1_TERMS: &[Term] = &[(1.0, [0, 0, 1, -1, 0, 0, 0, 0, 0])]; // Q1/V2
const P1_CENTRAL_TERMS: &[Term] = &[(1.0, [0, -1, 1, 0, 0, 0, 0, 0, 0])]; // Q1/V
const P1_P1_TERMS: &[Term] = &[(-1.0, [0, 0, 1, -1, 0, 0, 0, 0, 0])]; // -Q1/V2
const CENTRAL_P2_TERMS: &[Term] = &[(1.0, [0, 0, 0, 0, 1, -1, 0, 0, 0])]; // Q2/V3
const P2_CENTRAL_TERMS: &[Term] = &[(1.0, [0, -1, 0, 0, 1, 0, 0, 0, 0])]; // Q2/V
const P2_P2_TERMS: &[Term] = &[(-1.0, [0, 0, 0, 0, 1, -1, 0, 0, 0])]; // -Q2/V3
const CENTRAL_P3_TERMS: &[Term] = &[(1.0, [0, 0, 0, 0, 0, 0, 1, -1, 0])]; // Q3/V4
const P3_CENTRAL_TERMS: &[Term] = &[(1.0, [0, -1, 0, 0, 0, 0, 1, 0, 0])]; // Q3/V
const P3_P3_TERMS: &[Term] = &[(-1.0, [0, 0, 0, 0, 0, 0, 1, -1, 0])]; // -Q3/V4

/// State order: `[gut, central, peripheral_1, peripheral_2, peripheral_3]`.
const ENTRIES: &[(usize, usize, &[Term])] = &[
    (0, 0, GUT_GUT_TERMS),
    (1, 0, CENTRAL_GUT_TERMS),
    (1, 1, CENTRAL_CENTRAL_TERMS),
    (1, 2, CENTRAL_P1_TERMS),
    (2, 1, P1_CENTRAL_TERMS),
    (2, 2, P1_P1_TERMS),
    (1, 3, CENTRAL_P2_TERMS),
    (3, 1, P2_CENTRAL_TERMS),
    (3, 3, P2_P2_TERMS),
    (1, 4, CENTRAL_P3_TERMS),
    (4, 1, P3_CENTRAL_TERMS),
    (4, 4, P3_P3_TERMS),
];

/// `d^{sum(orders)} term / d(theta_{a_1})..` — see module doc: only direction 9 (`eta_CL`) mirrors
/// direction 0 (`log CL`)'s rate; every other direction's rate is the term's own natural exponent.
fn term_derivative(term: &Term, orders: &[u32], values: [f64; 9]) -> f64 {
    let (coef, exponents) = *term;
    let mut rate = [0.0; 10];
    for (c, r) in rate.iter_mut().take(9).enumerate() {
        *r = exponents[c] as f64;
    }
    rate[9] = exponents[0] as f64; // eta_CL mirrors log(CL).
    let mut factor = coef;
    for a in 0..10 {
        factor *= rate[a].powi(orders[a] as i32);
    }
    for c in 0..9 {
        factor *= values[c].powi(exponents[c]);
    }
    factor
}

fn entry_derivative(terms: &[Term], orders: &[u32], values: [f64; 9]) -> f64 {
    terms
        .iter()
        .map(|term| term_derivative(term, orders, values))
        .sum()
}

fn a_joint_derivative(values: [f64; 9], orders: &[u32]) -> Mat {
    let mut a = vec![vec![0.0; 5]; 5];
    for &(row, col, terms) in ENTRIES {
        a[row][col] = entry_derivative(terms, orders, values);
    }
    a
}

fn production_entry(dual: &HigherOrderDual, idx: &[usize]) -> f64 {
    match idx.len() {
        0 => dual.value,
        1 => dual.d1[idx[0]],
        2 => dual.d2[idx[0]][idx[1]],
        3 => dual.d3[[idx[0], idx[1], idx[2]]],
        4 => dual.d4[[idx[0], idx[1], idx[2], idx[3]]],
        _ => unreachable!(),
    }
}

/// The oracle's raw central-*amount* mixed partial (state index 1) at multi-index `idx` (any
/// order/permutation; canonicalized internally).
fn central_amount_entry(
    blocks: &std::collections::BTreeMap<Vec<usize>, Vec<f64>>,
    idx: &[usize],
) -> f64 {
    let mut sorted = idx.to_vec();
    sorted.sort_unstable();
    blocks[&sorted][1]
}

/// The oracle's *concentration* (`central_amount / V`) mixed partial at multi-index `idx`, via the
/// general Leibniz product rule for `central_amount * f` where `f = 1/V = exp(-log V)` — direction
/// `1` is `log V`. `f`'s own mixed partial is zero unless every direction assigned to it is `1`
/// (since `f` depends on nothing else), in which case it is `f * (-1)^{order}` (a pure exponential
/// of `log V` with rate `-1`). See this file's module doc: `production_entry` reads
/// `record.dual`, whose `divide(&central_volume)` step already performs this same product rule
/// internally via `HigherOrderDual`'s own chain rule — this must match it exactly, not just divide
/// the raw amount by `V`.
fn concentration_entry(
    blocks: &std::collections::BTreeMap<Vec<usize>, Vec<f64>>,
    idx: &[usize],
    v: f64,
) -> f64 {
    let m = idx.len();
    let f = 1.0 / v;
    let mut total = 0.0;
    for mask in 0..(1usize << m) {
        let mut f_part = Vec::new();
        let mut g_part = Vec::new();
        for (bit, &direction) in idx.iter().enumerate() {
            if mask & (1 << bit) != 0 {
                f_part.push(direction);
            } else {
                g_part.push(direction);
            }
        }
        if f_part.iter().all(|&direction| direction == 1) {
            let f_derivative = f * (-1.0_f64).powi(f_part.len() as i32);
            total += central_amount_entry(blocks, &g_part) * f_derivative;
        }
    }
    total
}

fn main() {
    let model_bytes =
        include_bytes!("../../../fixtures/mammillary_four_compartment_extravascular.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes =
        include_bytes!("../../../fixtures/mammillary_four_compartment_extravascular.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let (cl, v, q1, v2, q2, v3, q3, v4, ka) = (1.5, 12.0, 4.0, 6.0, 2.0, 20.0, 0.8, 30.0, 0.9);
    let eta: Vec<f64> = vec![0.1];
    let cl_i = cl * math::exp(eta[0]);
    let values = [cl_i, v, q1, v2, q2, v3, q3, v4, ka];

    let production = simulate_subject_with_joint_higher_order_sensitivities(
        &plan,
        subject,
        &eta,
        GradingPolicy::Dense,
        GenericOdeSolverPolicy::default(),
    )
    .expect("production joint higher-order sensitivities");

    let a0 = a_joint_derivative(values, &[0; 10]);
    let dose = 100.0;
    let y0 = vec![dose, 0.0, 0.0, 0.0, 0.0]; // dose lands in gut (index 0).

    // Sanity check against the already-validated first-order derivation before trusting orders
    // 3/4: `d(central self-outflow)/d(log CL) = CL_i * (-1/V)`.
    let mut orders = [0u32; 10];
    orders[0] = 1;
    let d_a11_d_logcl = entry_derivative(CENTRAL_CENTRAL_TERMS, &orders, values);
    let expected = cl_i * (-1.0 / v);
    assert!(
        (d_a11_d_logcl - expected).abs() / expected.abs() < 1e-10,
        "sanity check failed: got={d_a11_d_logcl} expected={expected}"
    );

    // Issue #168: this oracle runs the full O(10^3)+O(10^4) exhaustive joint-tensor-index check
    // (every entry of the third- and fourth-order tensors, an intentionally complete correctness
    // sweep — thinning the index space would lose coverage of specific entries) at every
    // pre-second-dose observation every commit (57s measured, dominating this file's cost since
    // the sibling `ode_higher_order_independent_oracle_validation.rs` has half as many joint
    // directions and runs in ~1s). `--mode smoke` keeps full index coverage but checks only the
    // last (most cumulative) pre-second-dose timepoint instead of all of them; `--mode full`
    // (default) checks every pre-second-dose timepoint, matching every invocation before this
    // flag existed.
    let mut mode = "full".to_string();
    let mut output: Option<String> = None;
    let args: Vec<String> = std::env::args().collect();
    let mut arg_index = 1;
    while arg_index < args.len() {
        match args[arg_index].as_str() {
            "--mode" => {
                mode = args[arg_index + 1].clone();
                arg_index += 2;
            }
            "--output" => {
                output = Some(args[arg_index + 1].clone());
                arg_index += 2;
            }
            _ => arg_index += 1,
        }
    }
    assert!(
        mode == "smoke" || mode == "full",
        "--mode expects smoke|full, got '{mode}'"
    );
    // Without `--output`, a smoke run writes the smoke-marked report, never the full one (issue
    // #273).
    let output = output.unwrap_or_else(|| {
        let suffix = if mode == "smoke" { "_smoke" } else { "" };
        format!(
            "validation/mammillary/reports/mammillary_four_compartment_extravascular_higher_order{suffix}.json"
        )
    });

    let second_dose_time = 8.0; // fixtures/mammillary_four_compartment_extravascular.events.json's second dose.
    let mut candidate_records: Vec<_> = production
        .iter()
        .filter(|record| record.prediction.time < second_dose_time)
        .collect();
    if mode == "smoke" {
        if let Some(last) = candidate_records.pop() {
            candidate_records = vec![last];
        }
    }

    let mut rows = Vec::new();
    let mut d3_max_abs_error: f64 = 0.0;
    let mut d4_max_abs_error: f64 = 0.0;
    let mut checked = 0;
    for record in candidate_records {
        let time = record.prediction.time;
        let blocks = linear_ode_state_and_higher_order_sensitivity(
            &a0,
            10,
            4,
            &|orders| a_joint_derivative(values, orders),
            &y0,
            time,
        );

        let mut d3_error: f64 = 0.0;
        for i in 0..10 {
            for j in 0..10 {
                for k in 0..10 {
                    let oracle = concentration_entry(&blocks, &[i, j, k], v);
                    let prod = production_entry(&record.dual, &[i, j, k]);
                    d3_error = d3_error.max((prod - oracle).abs());
                }
            }
        }
        d3_max_abs_error = d3_max_abs_error.max(d3_error);

        let mut d4_error: f64 = 0.0;
        for i in 0..10 {
            for j in 0..10 {
                for k in 0..10 {
                    for l in 0..10 {
                        let oracle = concentration_entry(&blocks, &[i, j, k, l], v);
                        let prod = production_entry(&record.dual, &[i, j, k, l]);
                        d4_error = d4_error.max((prod - oracle).abs());
                    }
                }
            }
        }
        d4_max_abs_error = d4_max_abs_error.max(d4_error);
        checked += 1;

        println!("t={time} d3_error={d3_error:e} d4_error={d4_error:e}");
        rows.push(serde_json::json!({
            "time": time,
            "d3_max_abs_error": d3_error,
            "d4_max_abs_error": d4_error,
        }));
    }
    assert!(
        checked > 0,
        "no observations fell within the first dosing segment"
    );

    let report = serde_json::json!({
        "description": "mammillary_linear (3 peripherals, first-order extravascular absorption, Ferrari quartic root solver) joint [fixed_log; eta] third- and fourth-order sensitivities (mantra_engine::simulate_subject_with_joint_higher_order_sensitivities) vs. mantra_reference::ode's independent closed-form matrix-exponential oracle generalized to arbitrary order, on the first dosing segment.",
        "fixture": "fixtures/mammillary_four_compartment_extravascular.model.json + fixtures/mammillary_four_compartment_extravascular.events.json",
        "parameters": {"CL": cl, "V": v, "Q1": q1, "V2": v2, "Q2": q2, "V3": v3, "Q3": q3, "V4": v4, "Ka": ka, "dose": dose, "eta": eta[0]},
        "d3_max_abs_error": d3_max_abs_error,
        "d4_max_abs_error": d4_max_abs_error,
        "rows": rows,
    });
    if let Some(report_dir) = std::path::Path::new(&output).parent() {
        fs::create_dir_all(report_dir).expect("create report directory");
    }
    fs::write(
        &output,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {output}");
}
