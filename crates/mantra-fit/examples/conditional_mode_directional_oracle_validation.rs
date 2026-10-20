//! Independent-oracle validation for issue #129 research question 2: matrix-free
//! `Hηη · Dη̂[v] = -Qηθ_fixed · v` via `mantra_engine::conditional_mode_eta_theta_directional_sensitivity`,
//! generalizing issue #128's "seed k directions instead of the full parameter basis" trick to a
//! second-order mixed partial (see `crates/mantra-engine/src/ode.rs`'s
//! `seed_eta_second_order_theta_directional` doc comment for the math).
//!
//! Three independent checks, following the same convention issues #128/#129's own rounds use:
//! 1. Algebraic identity against `conditional_nll_joint_gradient_hessian`'s dense joint Hessian
//!    (exact-vs-exact, tightest gate).
//! 2. Cross-check against `mantra-information`'s production
//!    `subject_implicit_function_theorem_closure_with_precomputed_cached` at standard-basis
//!    directions, using the *same* `eta_hat` for both (this round's primitive is NOT wired into
//!    that production consumer — see both functions' own doc comments).
//! 3. An independent finite-difference oracle: perturb the fixed-effect coordinates, re-run the
//!    full production conditional-mode Newton search, and central-difference the resulting `eta_hat`.
//!
//! Plus a benchmark sweeping fixed-effect dimension `p` to demonstrate the crossover point the
//! issue's own decision gate asks for.
//!
//! Run with `cargo run --release -p mantra-fit --example conditional_mode_directional_oracle_validation`
//! and commit the regenerated `validation/conditional_mode_directional_spike/reports/*.json`.
use mantra_types::math;

use std::fs;
use std::time::Instant;

use mantra_data::SubjectEvents;
use mantra_engine::{
    conditional_mode_eta_theta_directional_sensitivity,
    conditional_mode_eta_theta_directional_sensitivity_with_precomputed_cholesky,
    conditional_nll_eta_theta_fixed_cross_directional, conditional_nll_gradient_hessian,
    conditional_nll_joint_gradient_hessian, evaluate_subject_seeded,
};
use mantra_information::{
    subject_implicit_function_theorem_closure_with_precomputed_cached, OmegaPrecomputedDerivatives,
};
use mantra_model::{cholesky, ExecutableModelPlan, RuntimePolicy};

#[path = "support/synthetic_generic_ode.rs"]
mod synthetic_generic_ode;
use synthetic_generic_ode::{synthetic_chain_model, synthetic_chain_subject, SyntheticChainSpec};

const REL_ERROR_GATE_EXACT: f64 = 1e-6;
const REL_ERROR_GATE_FD: f64 = 1e-4;

fn rel_error(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(1.0)
}

/// A handful of directions in the `p`-dimensional fixed-effect coordinate: every standard basis
/// vector plus two mixed directions, the same pattern
/// `checkpointed_adjoint_multisegment_oracle_validation.rs` uses for its own composability check.
fn directions(p: usize) -> Vec<Vec<f64>> {
    let mut directions: Vec<Vec<f64>> = (0..p)
        .map(|i| {
            let mut v = vec![0.0; p];
            v[i] = 1.0;
            v
        })
        .collect();
    directions.push(vec![1.0; p]);
    directions.push(
        (0..p)
            .map(|i| 0.3 + 0.4 * math::sin((i as f64) * 1.7))
            .collect(),
    );
    directions
}

/// Check 1: `conditional_nll_eta_theta_fixed_cross_directional` against the dense joint Hessian's
/// own fixed/eta cross block, dotted with the same direction. Both are exact AD paths through the
/// same joint second-order machinery family (no FD involved).
fn check_algebraic_identity(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta_hat: &[f64],
    policy: mantra_model::GenericOdeSolverPolicy,
) -> (f64, serde_json::Value) {
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let q = eta_hat.len();
    let (_, _, joint_hessian) =
        conditional_nll_joint_gradient_hessian(plan, subject, eta_hat, policy)
            .expect("dense joint gradient/Hessian");

    let mut max_rel_error: f64 = 0.0;
    let mut rows = Vec::new();
    for v in directions(p) {
        let dense: Vec<f64> = (0..q)
            .map(|k| {
                (0..p)
                    .map(|j| joint_hessian[j][p + r + k] * v[j])
                    .sum::<f64>()
            })
            .collect();
        let matrix_free =
            conditional_nll_eta_theta_fixed_cross_directional(plan, subject, eta_hat, &v, policy)
                .expect("matrix-free Qηθ_fixed . v");
        for k in 0..q {
            let e = rel_error(dense[k], matrix_free[k]);
            max_rel_error = max_rel_error.max(e);
        }
        rows.push(serde_json::json!({
            "direction": v,
            "dense_slice_dot_v": dense,
            "matrix_free": matrix_free,
        }));
    }
    println!(
        "check 1 (algebraic identity vs dense joint Hessian): max_rel_error={max_rel_error:e}"
    );
    (
        max_rel_error,
        serde_json::json!({ "rows": rows, "max_rel_error": max_rel_error }),
    )
}

/// Check 2: `conditional_mode_eta_theta_directional_sensitivity` at standard-basis directions
/// against the production IFT closure's own `eta_theta_sensitivity` columns, at the *same*
/// `eta_hat` (the closure's own `evaluate_subject_seeded` call, seeded so it lands on exactly the
/// `eta_hat` this example already has, rather than re-solving and risking Newton-path-dependence).
fn check_against_production_closure(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta_hat: &[f64],
    runtime_policy: &RuntimePolicy,
) -> (f64, serde_json::Value) {
    let p = plan.fixed_parameter_ids.len();
    let q = eta_hat.len();
    let precomputed =
        OmegaPrecomputedDerivatives::new(&plan.omega).expect("omega precomputed derivatives");
    let closure = subject_implicit_function_theorem_closure_with_precomputed_cached(
        plan,
        subject,
        runtime_policy,
        &precomputed,
        None,
    )
    .expect("production IFT closure");
    assert_eq!(
        closure.eta_hat, eta_hat,
        "check 2 requires the same eta_hat this example already solved for"
    );

    let mut max_rel_error: f64 = 0.0;
    let mut rows = Vec::new();
    for c in 0..p {
        let mut v = vec![0.0; p];
        v[c] = 1.0;
        let matrix_free = conditional_mode_eta_theta_directional_sensitivity(
            plan,
            subject,
            eta_hat,
            &v,
            runtime_policy.generic_ode_solver,
        )
        .expect("matrix-free Dη̂[e_c]");
        let production: Vec<f64> = (0..q)
            .map(|k| closure.eta_theta_sensitivity[k][c])
            .collect();
        for k in 0..q {
            let e = rel_error(production[k], matrix_free[k]);
            max_rel_error = max_rel_error.max(e);
        }
        rows.push(serde_json::json!({
            "fixed_coordinate": c,
            "production": production,
            "matrix_free": matrix_free,
        }));
    }
    println!("check 2 (vs production IFT closure): max_rel_error={max_rel_error:e}");
    (
        max_rel_error,
        serde_json::json!({ "rows": rows, "max_rel_error": max_rel_error }),
    )
}

/// Check 3: an independent finite-difference oracle. Perturbs the fixed-effect coordinates,
/// re-runs the full production conditional-mode Newton search (`evaluate_subject_seeded`, seeded
/// from `eta_hat` at every perturbed point so the search starts from the same point each time),
/// and central-differences the resulting `eta_hat`. Never calls the new primitive internally to
/// produce its own answer -- only once, for the final comparison.
fn check_finite_difference_oracle(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta_hat: &[f64],
    runtime_policy: &RuntimePolicy,
) -> (f64, serde_json::Value) {
    let p = plan.fixed_parameter_ids.len();
    let base_coordinates = plan.fixed_coordinates();
    let v = directions(p).into_iter().next().unwrap(); // e_0, the direction swept over h.

    let mut best_rel_error = f64::INFINITY;
    let mut sweep_rows = Vec::new();
    for &h in &[1e-3, 1e-4, 1e-5] {
        let plus: Vec<f64> = base_coordinates
            .iter()
            .zip(&v)
            .map(|(c, vi)| c + h * vi)
            .collect();
        let minus: Vec<f64> = base_coordinates
            .iter()
            .zip(&v)
            .map(|(c, vi)| c - h * vi)
            .collect();
        let plan_plus = plan
            .with_fixed_coordinates(&plus)
            .expect("perturbed plan (+h)");
        let plan_minus = plan
            .with_fixed_coordinates(&minus)
            .expect("perturbed plan (-h)");
        let eta_plus = evaluate_subject_seeded(&plan_plus, subject, runtime_policy, Some(eta_hat))
            .expect("conditional-mode search at theta + h*v")
            .eta;
        let eta_minus =
            evaluate_subject_seeded(&plan_minus, subject, runtime_policy, Some(eta_hat))
                .expect("conditional-mode search at theta - h*v")
                .eta;
        let fd: Vec<f64> = eta_plus
            .iter()
            .zip(&eta_minus)
            .map(|(a, b)| (a - b) / (2.0 * h))
            .collect();

        let exact = conditional_mode_eta_theta_directional_sensitivity(
            plan,
            subject,
            eta_hat,
            &v,
            runtime_policy.generic_ode_solver,
        )
        .expect("matrix-free Dη̂[v]");

        let mut max_rel_error: f64 = 0.0;
        for (a, b) in fd.iter().zip(&exact) {
            max_rel_error = max_rel_error.max(rel_error(*a, *b));
        }
        sweep_rows.push(serde_json::json!({
            "h": h,
            "fd": fd,
            "exact": exact,
            "max_rel_error": max_rel_error,
        }));
        best_rel_error = best_rel_error.min(max_rel_error);
    }
    println!("check 3 (finite-difference oracle): best_max_rel_error={best_rel_error:e}");
    (
        best_rel_error,
        serde_json::json!({ "direction": v, "sweep": sweep_rows, "best_max_rel_error": best_rel_error }),
    )
}

/// Benchmark: sweep fixed-effect dimension `p` at fixed small `q`, comparing the new matrix-free
/// primitive's per-direction cost against the existing dense joint Hessian's cost (the dominant
/// cost inside `subject_implicit_function_theorem_closure_with_precomputed_cached`) -- the
/// "measured prototype ... runtime crossover point" the issue's decision gate asks for.
fn benchmark_dimension_sweep() -> serde_json::Value {
    const REPEATS: usize = 30;
    // The dense joint Hessian's cost grows steeply with p (issue #129 round 1/2 measured up to
    // ~600x between n_fixed=2 and n_fixed=24) -- a fixed REPEATS at the largest swept p would take
    // tens of minutes. Time-budget the dense measurement instead: one warm-up call estimates the
    // per-call cost, then repeat only enough times to stay near DENSE_TIME_BUDGET_SECS total.
    const DENSE_TIME_BUDGET_SECS: f64 = 0.5;
    let mut points = Vec::new();
    for &n_fixed in &[4usize, 8, 16, 24] {
        let spec = SyntheticChainSpec {
            n_states: 2,
            n_fixed,
            n_eta: 1,
            stiff: false,
        };
        let plan = synthetic_chain_model(spec);
        let subject = synthetic_chain_subject(100.0, &[0.5, 1.0, 2.0, 4.0]);
        let eta = vec![0.0; spec.n_eta];
        let policy = integrator();
        let p = plan.fixed_parameter_ids.len();

        let (_, _, hessian) = conditional_nll_gradient_hessian(&plan, &subject, &eta, policy)
            .expect("cheap eta-only Hessian");
        let lower = cholesky(&hessian).expect("cholesky of Hηη");
        let mut v = vec![0.0; p];
        v[0] = 1.0;

        // Warm-up, outside the timed loop. The dense warm-up call also estimates the per-call cost
        // used to time-budget the dense measurement's repeat count below.
        conditional_mode_eta_theta_directional_sensitivity_with_precomputed_cholesky(
            &plan, &subject, &eta, &v, &lower, policy,
        )
        .expect("warm-up directional solve");
        let dense_warmup_start = Instant::now();
        conditional_nll_joint_gradient_hessian(&plan, &subject, &eta, policy)
            .expect("warm-up dense joint Hessian");
        let dense_warmup_secs = dense_warmup_start.elapsed().as_secs_f64().max(1e-6);

        let directional_start = Instant::now();
        for _ in 0..REPEATS {
            conditional_mode_eta_theta_directional_sensitivity_with_precomputed_cholesky(
                &plan, &subject, &eta, &v, &lower, policy,
            )
            .expect("directional solve");
        }
        let directional_us = directional_start.elapsed().as_secs_f64() * 1e6 / REPEATS as f64;

        let dense_repeats =
            ((DENSE_TIME_BUDGET_SECS / dense_warmup_secs).ceil() as usize).clamp(1, REPEATS);
        let dense_start = Instant::now();
        for _ in 0..dense_repeats {
            conditional_nll_joint_gradient_hessian(&plan, &subject, &eta, policy)
                .expect("dense joint Hessian");
        }
        let dense_us = dense_start.elapsed().as_secs_f64() * 1e6 / dense_repeats as f64;

        // Crossover: the dense joint Hessian amortizes its cost over up to `p` directions (one
        // column of eta_theta_sensitivity per fixed-effect coordinate); the new primitive pays
        // `directional_us` per direction requested. `p*` (directions needed before dense wins) is
        // `dense_us / directional_us`.
        let crossover_directions = dense_us / directional_us;
        println!(
            "p={p} directional={directional_us:.1}us dense_joint_hessian={dense_us:.1}us crossover_directions={crossover_directions:.2}"
        );
        points.push(serde_json::json!({
            "p": p,
            "n_states": spec.n_states,
            "n_eta": spec.n_eta,
            "directional_repeats": REPEATS,
            "directional_us_per_direction": directional_us,
            "dense_repeats": dense_repeats,
            "dense_joint_hessian_us": dense_us,
            "crossover_directions": crossover_directions,
        }));
    }
    serde_json::json!({
        "description": "issue #129 research question 2: cost of one conditional_mode_eta_theta_directional_sensitivity_with_precomputed_cholesky call (flat in p, one augmented (q+1)-wide solve) vs. one conditional_nll_joint_gradient_hessian call (grows with p, the dominant cost inside the production IFT closure) at fixed small q. crossover_directions is how many directions would need to be requested before the dense joint Hessian's amortized cost beats calling the directional primitive that many times. The dense measurement is time-budgeted (see per-point dense_repeats) rather than a fixed repeat count, since its cost grows steeply enough with p that a fixed count would make the largest swept p take tens of minutes.",
        "directional_repeats": REPEATS,
        "points": points,
    })
}

fn main() {
    let spec = SyntheticChainSpec {
        n_states: 2,
        n_fixed: 4,
        n_eta: 1,
        stiff: false,
    };
    let plan = synthetic_chain_model(spec);
    let subject = synthetic_chain_subject(100.0, &[0.5, 1.0, 2.0, 4.0, 8.0]);
    let runtime_policy = integrated_policy();
    let generic_ode_solver = runtime_policy.generic_ode_solver;

    // Solve the conditional mode once, cold, and reuse this exact eta_hat for every check below --
    // checks 1-3 compare *at* a mode, not the mode-finding search itself.
    let evaluation = evaluate_subject_seeded(&plan, &subject, &runtime_policy, None)
        .expect("cold conditional-mode search");
    let eta_hat = evaluation.eta.clone();
    println!(
        "eta_hat={eta_hat:?} (p={} q={})",
        plan.fixed_parameter_ids.len(),
        eta_hat.len()
    );

    let (check1_max_rel_error, check1_report) =
        check_algebraic_identity(&plan, &subject, &eta_hat, generic_ode_solver);
    assert!(
        check1_max_rel_error < REL_ERROR_GATE_EXACT,
        "check 1 (algebraic identity) failed: max_rel_error={check1_max_rel_error:e}"
    );

    // Check 2 needs the *same* eta_hat the production closure itself solves for, which requires
    // starting its own cold search from the same seed policy this example used (`None`) -- both
    // use the same deterministic damped-Newton/Fisher-scoring search from the same starting point,
    // so they land on the same eta_hat.
    let (check2_max_rel_error, check2_report) =
        check_against_production_closure(&plan, &subject, &eta_hat, &runtime_policy);
    assert!(
        check2_max_rel_error < REL_ERROR_GATE_EXACT,
        "check 2 (vs production IFT closure) failed: max_rel_error={check2_max_rel_error:e}"
    );

    let (check3_max_rel_error, check3_report) =
        check_finite_difference_oracle(&plan, &subject, &eta_hat, &runtime_policy);
    assert!(
        check3_max_rel_error < REL_ERROR_GATE_FD,
        "check 3 (finite-difference oracle) failed: max_rel_error={check3_max_rel_error:e}"
    );

    let benchmark_report = benchmark_dimension_sweep();

    let report = serde_json::json!({
        "description": "issue #129 research question 2: matrix-free Hηη . Dη̂[v] = -Qηθ_fixed . v, validated against a dense-joint-Hessian algebraic identity, the production IFT closure, and an independent finite-difference oracle, plus a dimension-sweep benchmark.",
        "fixture": { "n_states": spec.n_states, "n_fixed": spec.n_fixed, "n_eta": spec.n_eta, "stiff": spec.stiff },
        "eta_hat": eta_hat,
        "check_1_algebraic_identity_vs_dense_joint_hessian": check1_report,
        "check_2_vs_production_ift_closure": check2_report,
        "check_3_finite_difference_oracle": check3_report,
        "dimension_sweep_benchmark": benchmark_report,
    });
    let path = "validation/conditional_mode_directional_spike/reports/conditional_mode_directional_oracle_validation.json";
    fs::create_dir_all("validation/conditional_mode_directional_spike/reports")
        .expect("create report directory");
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

/// The default runtime policy on the integrator (issue #139); see [`integrator`].
fn integrated_policy() -> mantra_model::RuntimePolicy {
    mantra_model::RuntimePolicy {
        generic_ode_solver: integrator(),
        ..mantra_model::RuntimePolicy::default()
    }
}
