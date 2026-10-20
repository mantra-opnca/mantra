//! Independent-oracle validation for issue #128 round 2's synthetic `generic_ode` fixture family
//! (`support::synthetic_generic_ode`), the prerequisite for round 2's state-count x
//! parameter-count sweep. Checks two things a finite/no-panic assertion cannot:
//!
//! - The generator's chain topology reproduces the intended linear dynamics exactly: for the
//!   `stiff=false` case, `dS_i/dt = KT_i*S_{i-1} - KT_i*S_i` (or `-KE_i*S_i` at the terminal
//!   compartment) is an exact chain/mammillary linear ODE, solvable in closed form by
//!   `mantra_reference::ode::linear_ode_state_and_sensitivity`'s matrix exponential — the same
//!   independent oracle round 1's own `ode_directional_independent_oracle_validation.rs` uses.
//! - **Every decoy parameter/eta has a real, nonzero derivative**, checked at a point where
//!   `n_fixed > n_states` (`n_states=2, n_fixed=5`) — the case that would catch an implementation
//!   that silently drops decoy-parameter derivatives instead of chaining them through the carrier
//!   individual parameter: such an implementation would still integrate fine and only this check
//!   catches it.
//!
//! **The oracle-construction shortcut this file relies on**: every carrier-linked coordinate
//! (`KT`, every `SCALE_i`, every eta) enters `KT_i` as `KT_i = exp(sum of that coordinate's own
//! log/eta value)` — a sum of logs — so `d(KT_i)/d(coordinate) = KT_i` exactly, for *every*
//! carrier-linked coordinate, not approximately. This lets one structural matrix sensitivity
//! (`dA/dKT`, holding `KE` fixed) serve every carrier-linked direction component, and `dA/dKE`
//! serve the terminal-only coordinate — the same `dy/d(log p) = dy/dp * p` chart identity round 1's
//! own oracle already uses, applied once per structural matrix instead of once per parameter.
//!
//! Also includes a central-FD cross-check (perturb-and-resolve, no closed form) at one `stiff`
//! point, since Michaelis-Menten terminal elimination isn't matrix-exponential-solvable.
//!
//! Run with `cargo run --release -p mantra-fit --example synthetic_chain_independent_oracle_validation`
//! and commit the regenerated
//! `validation/directional_sensitivity_spike/reports/synthetic_chain_independent_oracle_validation.json`
//! whenever the underlying algorithms change enough to move the numbers.
use mantra_types::math;

use std::fs;

use mantra_engine::{simulate_subject, simulate_subject_with_directional_sensitivities};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_reference::ode::{linear_ode_state_and_sensitivity, Mat};

#[path = "support/synthetic_generic_ode.rs"]
mod synthetic_generic_ode;
use synthetic_generic_ode::{synthetic_chain_model, synthetic_chain_subject, SyntheticChainSpec};

fn chain_matrix(n: usize, kt: f64, ke: f64) -> Mat {
    let mut a = vec![vec![0.0; n]; n];
    for i in 0..n {
        a[i][i] = if i + 1 == n { -ke } else { -kt };
        if i > 0 {
            a[i][i - 1] = kt;
        }
    }
    a
}

fn chain_matrix_d_kt(n: usize) -> Mat {
    let mut da = vec![vec![0.0; n]; n];
    for i in 0..n {
        if i + 1 != n {
            da[i][i] = -1.0;
        }
        if i > 0 {
            da[i][i - 1] = 1.0;
        }
    }
    da
}

fn chain_matrix_d_ke(n: usize) -> Mat {
    let mut da = vec![vec![0.0; n]; n];
    da[n - 1][n - 1] = -1.0;
    da
}

/// Runs the matrix-exponential oracle check for one linear (`stiff=false`, `n_states > 1`) spec.
/// `directions` are in `simulate_subject_with_directional_sensitivities`'s own `[fixed_log; eta]`
/// coordinate. `kt`/`ke` must match `synthetic_chain_model`'s own hardcoded parameter values
/// (1.0/1.0), since they parameterize the oracle's matrix, not an independent choice.
fn check_linear_spec(
    label: &str,
    spec: SyntheticChainSpec,
    kt: f64,
    ke: f64,
    dose: f64,
    directions: &[Vec<f64>],
) -> (f64, serde_json::Value) {
    assert!(!spec.stiff && spec.n_states > 1);
    let plan = synthetic_chain_model(spec);
    let subject = synthetic_chain_subject(dose, &[0.5, 1.0, 2.0, 4.0, 8.0]);
    let eta = vec![0.0; spec.n_eta];
    // The chain is affine in its state, so by default it runs on the matrix exponential (issue #139),
    // which the directional primitive refuses by name: it is the integrator's primitive.
    let policy = GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    };

    let production =
        simulate_subject_with_directional_sensitivities(&plan, &subject, &eta, directions, policy)
            .expect("production directional JVP");

    let n = spec.n_states;
    let a = chain_matrix(n, kt, ke);
    let p = plan.fixed_parameter_ids.len();
    // `synthetic_chain_model`'s push order for `has_transfer` specs is always `[KT, KE,
    // SCALE_1, .., SCALE_{p-2}]` -- KE sits at fixed index 1 unconditionally (not `p - 1`); every
    // other fixed index (KT, every SCALE_i) and every eta index (>= p) is carrier-linked.
    let is_carrier_linked = |i: usize| i != 1;

    let mut max_rel_error: f64 = 0.0;
    let mut rows = Vec::new();
    for sensitivity in &production {
        let time = sensitivity.prediction.time;
        let (_, oracle_sensitivity_t) = linear_ode_state_and_sensitivity(
            &a,
            &[chain_matrix_d_kt(n), chain_matrix_d_ke(n)],
            &{
                let mut y0 = vec![0.0; n];
                y0[0] = dose;
                y0
            },
            time,
        );
        let s_kt = oracle_sensitivity_t[0][n - 1];
        let s_ke = oracle_sensitivity_t[1][n - 1];
        let oracle_dense: Vec<f64> = (0..p + spec.n_eta)
            .map(|i| {
                if is_carrier_linked(i) {
                    kt * s_kt
                } else {
                    ke * s_ke
                }
            })
            .collect();

        for (direction, &production_dv) in
            directions.iter().zip(&sensitivity.directional_derivatives)
        {
            let oracle_dv: f64 = oracle_dense.iter().zip(direction).map(|(a, b)| a * b).sum();
            let abs_error = (production_dv - oracle_dv).abs();
            let rel_error = abs_error / oracle_dv.abs().max(1.0);
            max_rel_error = max_rel_error.max(rel_error);
            rows.push(serde_json::json!({
                "time": time,
                "direction": direction,
                "production": production_dv,
                "oracle": oracle_dv,
                "rel_error": rel_error,
            }));
        }
    }
    println!(
        "{label} n_states={n} n_fixed={p} n_eta={} max_rel_error={:e}",
        spec.n_eta, max_rel_error
    );
    (
        max_rel_error,
        serde_json::json!({
            "label": label,
            "n_states": n,
            "n_fixed": p,
            "n_eta": spec.n_eta,
            "kt": kt,
            "ke": ke,
            "rows": rows,
            "max_rel_error": max_rel_error,
        }),
    )
}

/// Central-FD cross-check for the `stiff=true` branch (Michaelis-Menten terminal elimination has
/// no matrix-exponential closed form) — perturbs the model's own fixed-effect values and
/// re-solves the plain value-only path, the same algorithmically independent pattern
/// `ode_directional_finite_difference_cross_check.rs` uses.
fn check_stiff_spec(spec: SyntheticChainSpec, dose: f64) -> (f64, serde_json::Value) {
    assert!(spec.stiff);
    let plan = synthetic_chain_model(spec);
    let subject = synthetic_chain_subject(dose, &[0.5, 1.0, 2.0, 4.0]);
    let eta = vec![0.0; spec.n_eta];
    // The chain is affine in its state, so by default it runs on the matrix exponential (issue #139),
    // which the directional primitive refuses by name: it is the integrator's primitive.
    let policy = GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    };
    let p = plan.fixed_parameter_ids.len();
    let dimension = p + spec.n_eta;
    let h = 1e-4;

    let direction: Vec<f64> = (0..dimension).map(|i| 0.4 + 0.3 * (i as f64)).collect();
    let production = simulate_subject_with_directional_sensitivities(
        &plan,
        &subject,
        &eta,
        std::slice::from_ref(&direction),
        policy,
    )
    .expect("production directional JVP");

    let perturb = |sign: f64| -> (ExecutableModelPlan, Vec<f64>) {
        let mut perturbed = plan.clone();
        for parameter in &mut perturbed.model.parameters {
            if let Some(idx) = plan
                .fixed_parameter_ids
                .iter()
                .position(|id| *id == parameter.id)
            {
                parameter.value *= math::exp(sign * h * direction[idx]);
            }
        }
        let eta_perturbed: Vec<f64> = eta
            .iter()
            .enumerate()
            .map(|(i, e)| e + sign * h * direction[p + i])
            .collect();
        (perturbed, eta_perturbed)
    };
    let (plan_plus, eta_plus) = perturb(1.0);
    let (plan_minus, eta_minus) = perturb(-1.0);
    let predictions_plus =
        simulate_subject(&plan_plus, &subject, &eta_plus, policy).expect("solve at theta + h*v");
    let predictions_minus =
        simulate_subject(&plan_minus, &subject, &eta_minus, policy).expect("solve at theta - h*v");

    let mut max_rel_error: f64 = 0.0;
    let mut rows = Vec::new();
    for i in 0..predictions_plus.len() {
        let fd = (predictions_plus[i].prediction - predictions_minus[i].prediction) / (2.0 * h);
        let time = predictions_plus[i].time;
        let production_dv = production[i].directional_derivatives[0];
        let rel_error = (production_dv - fd).abs() / fd.abs().max(1.0);
        max_rel_error = max_rel_error.max(rel_error);
        rows.push(serde_json::json!({"time": time, "production": production_dv, "fd": fd, "rel_error": rel_error}));
    }

    println!(
        "stiff n_states={} n_fixed={p} n_eta={} max_rel_error={:e}",
        spec.n_states, spec.n_eta, max_rel_error
    );
    (
        max_rel_error,
        serde_json::json!({
            "label": "stiff",
            "n_states": spec.n_states,
            "n_fixed": p,
            "n_eta": spec.n_eta,
            "direction": direction,
            "rows": rows,
            "max_rel_error": max_rel_error,
        }),
    )
}

fn main() {
    let mut overall_max_rel_error: f64 = 0.0;
    let mut reports = Vec::new();

    // Test A: n_fixed at its structural floor (KT, KE), n_eta=1 -- the baseline, no decoys.
    let spec_a = SyntheticChainSpec {
        n_states: 3,
        n_fixed: 2,
        n_eta: 1,
        stiff: false,
    };
    let directions_a: Vec<Vec<f64>> = vec![
        vec![1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.0, 1.0],
        vec![1.0, -0.6, 0.8],
    ];
    // `synthetic_chain_model` hardcodes KT=1.0, KE=1.0 (its own module doc) -- the oracle's `kt`/
    // `ke` arguments must match those exactly, not stand-in values, since they parameterize the
    // model actually compiled.
    let (err_a, report_a) = check_linear_spec("A (floor)", spec_a, 1.0, 1.0, 100.0, &directions_a);
    overall_max_rel_error = overall_max_rel_error.max(err_a);
    reports.push(report_a);

    // Test B: n_fixed=5 > n_states=2, three decoy SCALE_i and two decoy etas -- the check that
    // would catch a silently-dropped decoy derivative.
    let spec_b = SyntheticChainSpec {
        n_states: 2,
        n_fixed: 5,
        n_eta: 3,
        stiff: false,
    };
    let n_b = spec_b.n_fixed + spec_b.n_eta;
    let directions_b: Vec<Vec<f64>> = (0..n_b)
        .map(|i| {
            let mut v = vec![0.0; n_b];
            v[i] = 1.0;
            v
        })
        .chain(std::iter::once(
            (0..n_b)
                .map(|i| 0.5 + 0.3 * math::cos((i as f64) * 0.9))
                .collect(),
        ))
        .collect();
    let (err_b, report_b) = check_linear_spec(
        "B (n_fixed>n_states)",
        spec_b,
        1.0,
        1.0,
        100.0,
        &directions_b,
    );
    overall_max_rel_error = overall_max_rel_error.max(err_b);
    reports.push(report_b);

    // Test C: stiff (Michaelis-Menten terminal), FD cross-check only.
    let spec_c = SyntheticChainSpec {
        n_states: 1,
        n_fixed: 2,
        n_eta: 1,
        stiff: true,
    };
    let (err_c, report_c) = check_stiff_spec(spec_c, 100.0);
    overall_max_rel_error = overall_max_rel_error.max(err_c);
    reports.push(report_c);

    let report = serde_json::json!({
        "description": "issue #128 round 2: support::synthetic_generic_ode's chain-family generator vs. an independent closed-form matrix-exponential oracle (linear cases A/B, including n_fixed > n_states to catch a silently-dropped decoy derivative) and a central-FD cross-check (stiff case C).",
        "cases": reports,
        "overall_max_rel_error": overall_max_rel_error,
    });
    let path = "validation/directional_sensitivity_spike/reports/synthetic_chain_independent_oracle_validation.json";
    fs::create_dir_all("validation/directional_sensitivity_spike/reports")
        .expect("create report directory");
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");

    // Measured at ~1.3e-7 (A), ~5.7e-7 (B), ~3.9e-7 (stiff FD) -- diffsol solve-tolerance-level
    // agreement, matching round 1's own oracle precision; this gate leaves headroom above all
    // three without masking a genuine defect.
    assert!(
        overall_max_rel_error < 1e-5,
        "synthetic chain generator disagreed with its independent oracle/FD cross-check by {:e} relative",
        overall_max_rel_error
    );
}
