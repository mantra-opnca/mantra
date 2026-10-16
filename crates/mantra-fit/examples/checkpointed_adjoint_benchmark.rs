//! Issue #129 round 1: does one checkpointed-adjoint backward solve (`mantra_engine::
//! conditional_nll_adjoint_gradient`) recovering the **full** gradient beat issue #128's forward
//! directional JVP run at its own full-gradient width (`k = p + r + q` standard-basis directions,
//! batched into one augmented solve) and the existing dense joint gradient/Hessian path
//! (`conditional_nll_joint_gradient_hessian`) — and does that advantage grow or shrink as
//! parameter count grows independently of state count? This is the "crossover point" evidence
//! issue #129's decision gate and issue #128's own "Benchmark design" section both ask for.
//!
//! Uses `support::synthetic_generic_ode`'s chain family (issue #128 round 2), restricted to its
//! plain single-bolus-at-t0 `synthetic_chain_subject` — the only shape
//! `conditional_nll_adjoint_gradient`'s round-1 scope accepts (see
//! `ode::simulate_subject_ode_forward_adjoint`'s doc comment).
//!
//! Reports wall time (mean over repeated calls) for all three methods at each swept point. Wired
//! as its own `just checkpointed-adjoint-spike` recipe — exploratory, deliberately not part of
//! `just validation`.
//!
//! Run with `cargo run --release -p mantra-fit --example checkpointed_adjoint_benchmark` and
//! commit the regenerated
//! `validation/checkpointed_adjoint_spike/reports/checkpointed_adjoint_benchmark.json`.

use std::fs;
use std::time::Instant;

use mantra_engine::{
    conditional_nll_adjoint_gradient, conditional_nll_directional_derivative,
    conditional_nll_joint_gradient_hessian,
};
use serde::Serialize;

#[path = "support/synthetic_generic_ode.rs"]
mod synthetic_generic_ode;
use synthetic_generic_ode::{synthetic_chain_model, synthetic_chain_subject, SyntheticChainSpec};

// The dense joint gradient/Hessian comparator's own cost grows steeply with dimension (that
// growth is exactly what this benchmark measures), so REPEATS is deliberately small — enough to
// average out OS/allocator noise on the cheap points without making the expensive high-dimension
// points prohibitively slow to run.
const REPEATS: usize = 5;

#[derive(Serialize)]
struct SweepPoint {
    n_states: usize,
    n_fixed: usize,
    n: usize,
    adjoint_wall_time_us: f64,
    directional_full_gradient_wall_time_us: f64,
    dense_joint_wall_time_us: f64,
    adjoint_vs_directional_ratio: f64,
    adjoint_vs_dense_ratio: f64,
}

fn time_repeated<F: Fn()>(f: F, repeats: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..repeats {
        f();
    }
    start.elapsed().as_secs_f64() * 1e6 / repeats as f64
}

fn measure_point(spec: SyntheticChainSpec) -> SweepPoint {
    let plan = synthetic_chain_model(spec);
    let subject = synthetic_chain_subject(100.0, &[0.5, 1.0, 2.0, 4.0, 8.0]);
    let eta = vec![0.0; spec.n_eta];
    let policy = integrator();
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let q = spec.n_eta;
    let n = p + r + q;

    let adjoint_wall_time_us = time_repeated(
        || {
            conditional_nll_adjoint_gradient(&plan, &subject, &eta, policy)
                .expect("checkpointed adjoint gradient");
        },
        REPEATS,
    );

    // Full gradient via issue #128's forward JVP: the standard basis of the joint coordinate,
    // batched into one augmented solve (round 2 confirmed batching never costs more than the
    // equivalent separate k=1 solves).
    let directions: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut v = vec![0.0; n];
            v[i] = 1.0;
            v
        })
        .collect();
    let directional_full_gradient_wall_time_us = time_repeated(
        || {
            conditional_nll_directional_derivative(&plan, &subject, &eta, &directions, policy)
                .expect("directional full-gradient batched solve");
        },
        REPEATS,
    );

    let dense_joint_wall_time_us = time_repeated(
        || {
            conditional_nll_joint_gradient_hessian(&plan, &subject, &eta, policy)
                .expect("dense joint gradient/Hessian");
        },
        REPEATS,
    );

    let adjoint_vs_directional_ratio =
        adjoint_wall_time_us / directional_full_gradient_wall_time_us;
    let adjoint_vs_dense_ratio = adjoint_wall_time_us / dense_joint_wall_time_us;
    println!(
        "n_states={} n_fixed={} n={n} adjoint={adjoint_wall_time_us:.1}us directional_full={directional_full_gradient_wall_time_us:.1}us dense_joint={dense_joint_wall_time_us:.1}us adjoint/directional={adjoint_vs_directional_ratio:.4} adjoint/dense={adjoint_vs_dense_ratio:.4}",
        spec.n_states, spec.n_fixed
    );

    SweepPoint {
        n_states: spec.n_states,
        n_fixed: spec.n_fixed,
        n,
        adjoint_wall_time_us,
        directional_full_gradient_wall_time_us,
        dense_joint_wall_time_us,
        adjoint_vs_directional_ratio,
        adjoint_vs_dense_ratio,
    }
}

fn main() {
    // Axis 1: n_states from 1 to 8, dimension held fixed (n_fixed=4, n_eta=1) -- isolates
    // state-count cost (all three methods scale with n_states via the ODE solve itself).
    let mut states_axis = Vec::new();
    for n_states in 1..=8 {
        let spec = SyntheticChainSpec {
            n_states,
            n_fixed: 4,
            n_eta: 1,
            stiff: false,
        };
        states_axis.push(measure_point(spec));
    }

    // Axis 2: n_fixed from 2 to 24 at n_states=3 fixed -- the actual crossover-point measurement:
    // does the adjoint's one-backward-solve cost stay flat as parameter count grows, the way
    // issue #128 round 2 showed for the forward JVP's *per-direction* cost?
    let mut dimension_axis = Vec::new();
    for n_fixed in [2, 4, 6, 9, 12, 16, 20, 24] {
        let spec = SyntheticChainSpec {
            n_states: 3,
            n_fixed,
            n_eta: 1,
            stiff: false,
        };
        dimension_axis.push(measure_point(spec));
    }

    let report = serde_json::json!({
        "description": "issue #129 round 1: wall time for one checkpointed-adjoint backward solve (full gradient) vs. issue #128's forward directional JVP at full-gradient width (k = p+r+q, batched) vs. the existing dense joint gradient/Hessian path, using support::synthetic_generic_ode's chain family restricted to single-bolus-at-t0 subjects (round 1's scope).",
        "repeats_per_measurement": REPEATS,
        "states_axis_fixed_dimension": states_axis,
        "dimension_axis_fixed_n_states": dimension_axis,
    });
    let path = "validation/checkpointed_adjoint_spike/reports/checkpointed_adjoint_benchmark.json";
    fs::create_dir_all("validation/checkpointed_adjoint_spike/reports")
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
