//! Issue #128 round 2: does batching `k` directions into one augmented directional solve actually
//! beat `k` separate `k=1` solves, and how does batched cost scale with `k`? Round 1's own
//! `seed_fixed_and_random_directional`/`solve_ode_segment_directional` already take an
//! arbitrary-length `directions: &[Vec<f64>]` with no `k=1` special-casing -- round 1's benchmark
//! measured only `k=1` as a benchmark-design choice, not a code limitation (see
//! `directional_sensitivity_benchmark.rs`'s module doc) -- so this is purely a measurement, not new
//! production code.
//!
//! At one fixed `(n_states=3, n_fixed=12, n_eta=1)` point (dimension=13, matching this repo's
//! existing `optimizer_scaling` tier4 dimension for continuity), sweeps `k` from 1 to `dimension`
//! using standard-basis directions, comparing:
//! - `k` separate one-hot `simulate_subject_with_directional_sensitivities` calls (summed wall
//!   time) -- the "call it once per Jacobian column" baseline;
//! - one batched call with all `k` directions at once;
//! - the existing dense path (`simulate_subject_with_sensitivities`) as the `k = dimension` upper
//!   anchor, where batched-k and dense should carry approximately the same augmented width
//!   (`n*(1+dimension)` either way, since a full-basis batch coincides with the dense path's own
//!   column set).
//!
//! Run with `cargo run --release -p mantra-fit --example directional_sensitivity_batched_k_benchmark`
//! and commit the regenerated
//! `validation/directional_sensitivity_spike/reports/directional_sensitivity_batched_k_benchmark.json`.
//!
//! Issue #128 round 3: round 2 flagged, but did not measure, *why* the batched directional solve
//! at `k=dimension` beats the dense path by ~15x even at matched augmented width. This round
//! widens the `k` sweep to every point from 1 to `dimension` (round 2 only sampled 6 points, with
//! a gap from 8 to `dimension=13` covering exactly where the finding lives) and, at each point,
//! reads `telemetry::OrderTelemetry`'s existing `mean_newton_iterations_per_step`/
//! `mean_steps_per_solve` fields plus the new (round 3) per-direction closure-call counters
//! (`telemetry::TelemetrySnapshot::{native_sens_closure_calls,directional_jac_closure_calls}`) to
//! decompose the wall-time speedup into an iteration-count ratio and a residual overhead ratio.

use std::fs;
use std::time::Instant;

use mantra_engine::{
    simulate_subject_with_directional_sensitivities, simulate_subject_with_sensitivities, telemetry,
};
use serde::Serialize;

#[path = "support/synthetic_generic_ode.rs"]
mod synthetic_generic_ode;
use synthetic_generic_ode::{synthetic_chain_model, synthetic_chain_subject, SyntheticChainSpec};

// Issue #128 round 3: bumped from 50 (round 2) since widening the sweep to every k in
// 1..=dimension (round 2 only sampled 6 points) exposed measurement noise between adjacent k
// values large enough to flip `verify_directional_sensitivity_batched_k_scaling.py`'s
// non-decreasing-speedup check at a few points.
const REPEATS: usize = 300;

#[derive(Serialize)]
struct KPoint {
    k: usize,
    batched_wall_time_us: f64,
    k_separate_solves_wall_time_us: f64,
    speedup: f64,
    mean_augmented_state_width: f64,
    mean_newton_iterations_per_step: f64,
    mean_steps_per_solve: f64,
    mean_directional_jac_closure_calls_per_solve: f64,
}

fn time_repeated<F: Fn()>(f: F, repeats: usize) -> f64 {
    f(); // warm-up: excluded from the timed loop, avoids first-call cache/allocator noise.
    let start = Instant::now();
    for _ in 0..repeats {
        f();
    }
    start.elapsed().as_secs_f64() * 1e6 / repeats as f64
}

fn main() {
    let spec = SyntheticChainSpec {
        n_states: 3,
        n_fixed: 12,
        n_eta: 1,
        stiff: false,
    };
    let plan = synthetic_chain_model(spec);
    let subject = synthetic_chain_subject(100.0, &[0.5, 1.0, 2.0, 4.0, 8.0]);
    let eta = vec![0.0; spec.n_eta];
    let policy = integrator();
    let dimension = plan.fixed_parameter_ids.len() + plan.eta_ids.len();

    let basis: Vec<Vec<f64>> = (0..dimension)
        .map(|i| {
            let mut v = vec![0.0; dimension];
            v[i] = 1.0;
            v
        })
        .collect();

    // Global warm-up, outside any timed/telemetry-recorded region: the very first solve in the
    // whole process pays one-time cold-cache/allocator costs that would otherwise bias k=1's
    // measurement low relative to every later point (k=1 is always measured first each sweep).
    for _ in 0..5 {
        simulate_subject_with_directional_sensitivities(
            &plan,
            &subject,
            &eta,
            std::slice::from_ref(&basis[0]),
            policy,
        )
        .expect("warm-up solve");
    }

    let mut points = Vec::new();
    for k in 1..=dimension {
        let directions = &basis[..k];

        // Telemetry's own recording overhead must not leak into the wall-time comparison below --
        // measure augmented width/iteration telemetry in a separate, unmeasured pass first, then
        // time both series with telemetry off throughout, so `batched` and `k_separate_solves`
        // face identical conditions.
        let recorder = telemetry::Recorder::new();
        recorder.run(|| {
            simulate_subject_with_directional_sensitivities(
                &plan, &subject, &eta, directions, policy,
            )
            .expect("telemetry-only directional solve");
        });
        let directional_telemetry = recorder.snapshot();
        let directional_order = directional_telemetry
            .by_order
            .iter()
            .find(|o| o.order == "directional")
            .expect("telemetry always reports the directional bucket");
        let mean_augmented_state_width = directional_order.mean_augmented_state_width;
        let mean_newton_iterations_per_step = directional_order.mean_newton_iterations_per_step;
        let mean_steps_per_solve = directional_order.mean_steps_per_solve;
        let mean_directional_jac_closure_calls_per_solve =
            directional_telemetry.mean_directional_jac_closure_calls_per_solve;

        let batched_wall_time_us = time_repeated(
            || {
                simulate_subject_with_directional_sensitivities(
                    &plan, &subject, &eta, directions, policy,
                )
                .expect("batched directional solve");
            },
            REPEATS,
        );

        let k_separate_solves_wall_time_us: f64 = directions
            .iter()
            .map(|direction| {
                time_repeated(
                    || {
                        simulate_subject_with_directional_sensitivities(
                            &plan,
                            &subject,
                            &eta,
                            std::slice::from_ref(direction),
                            policy,
                        )
                        .expect("single-direction solve");
                    },
                    REPEATS,
                )
            })
            .sum();

        let speedup = k_separate_solves_wall_time_us / batched_wall_time_us;
        println!(
            "k={k} batched={batched_wall_time_us:.1}us k_separate_solves={k_separate_solves_wall_time_us:.1}us speedup={speedup:.3}"
        );
        points.push(KPoint {
            k,
            batched_wall_time_us,
            k_separate_solves_wall_time_us,
            speedup,
            mean_augmented_state_width,
            mean_newton_iterations_per_step,
            mean_steps_per_solve,
            mean_directional_jac_closure_calls_per_solve,
        });
    }

    let recorder = telemetry::Recorder::new();
    recorder.run(|| {
        simulate_subject_with_sensitivities(&plan, &subject, &eta, policy)
            .expect("telemetry-only dense solve");
    });
    let dense_telemetry = recorder.snapshot();
    let dense_order = dense_telemetry
        .by_order
        .iter()
        .find(|o| o.order == "first")
        .expect("telemetry always reports the first-order bucket");
    let dense_augmented_state_width = dense_order.mean_augmented_state_width;
    let dense_mean_newton_iterations_per_step = dense_order.mean_newton_iterations_per_step;
    let dense_mean_steps_per_solve = dense_order.mean_steps_per_solve;
    let dense_mean_native_sens_closure_calls_per_solve =
        dense_telemetry.mean_native_sens_closure_calls_per_solve;
    let dense_wall_time_us = time_repeated(
        || {
            simulate_subject_with_sensitivities(&plan, &subject, &eta, policy)
                .expect("dense sensitivity solve");
        },
        REPEATS,
    );
    println!(
        "dense (k=dimension anchor) wall_time={dense_wall_time_us:.1}us augmented_width={dense_augmented_state_width}"
    );

    // Issue #128 round 3's actual deliverable: decompose round 2's batched-vs-*dense* speedup at
    // k=dimension (NOT the `k_separate_solves`-vs-batched `speedup` field above, which is an
    // unrelated internal comparison round 2 already reported) into how much is explained by
    // Newton iteration count alone vs. a residual attributable to per-direction closure-call
    // overhead (diffsol's native `sens` closure vs. the directional path's `jac`).
    let k_dimension_point = points
        .iter()
        .find(|p| p.k == dimension)
        .expect("k=dimension is always included in a 1..=dimension sweep");
    let batched_vs_dense_speedup = dense_wall_time_us / k_dimension_point.batched_wall_time_us;
    let iteration_ratio =
        dense_mean_newton_iterations_per_step / k_dimension_point.mean_newton_iterations_per_step;
    let closure_call_ratio = dense_mean_native_sens_closure_calls_per_solve
        / k_dimension_point.mean_directional_jac_closure_calls_per_solve;
    let overhead_ratio = batched_vs_dense_speedup / iteration_ratio;
    println!(
        "decomposition at k=dimension: batched_vs_dense_speedup={:.2} = iteration_ratio={:.2} x overhead_ratio={:.2} (closure_call_ratio={:.2})",
        batched_vs_dense_speedup, iteration_ratio, overhead_ratio, closure_call_ratio
    );

    let report = serde_json::json!({
        "description": "issue #128 round 2/3: batched k-direction directional solves vs. k separate k=1 solves, at one fixed (n_states=3, n_fixed=12, n_eta=1) dimension=13 point, with the existing dense path as the k=dimension anchor. Round 3 adds Newton-iteration and closure-call telemetry at every k to decompose the k=dimension speedup.",
        "n_states": spec.n_states,
        "n_fixed": spec.n_fixed,
        "n_eta": spec.n_eta,
        "dimension": dimension,
        "repeats_per_measurement": REPEATS,
        "points": points,
        "dense_anchor": {
            "wall_time_us": dense_wall_time_us,
            "mean_augmented_state_width": dense_augmented_state_width,
            "mean_newton_iterations_per_step": dense_mean_newton_iterations_per_step,
            "mean_steps_per_solve": dense_mean_steps_per_solve,
            "mean_native_sens_closure_calls_per_solve": dense_mean_native_sens_closure_calls_per_solve,
        },
        "decomposition": {
            "description": "at k=dimension: batched_vs_dense_speedup (batched directional wall time vs. the dense sensitivity path, round 2's original ~15x finding) = iteration_ratio (Newton iterations/step, dense/directional) x overhead_ratio (whatever the iteration count doesn't explain); closure_call_ratio is the analogous ratio for per-direction closure calls per solve (dense's native `sens` closure vs. directional's block-diagonal `jac` closure). Not to be confused with each KPoint's own `speedup` field, which compares batched-at-k vs. k separate k=1 solves (round 2's original question).",
            "batched_vs_dense_speedup": batched_vs_dense_speedup,
            "iteration_ratio": iteration_ratio,
            "overhead_ratio": overhead_ratio,
            "closure_call_ratio": closure_call_ratio,
        },
    });
    let path = "validation/directional_sensitivity_spike/reports/directional_sensitivity_batched_k_benchmark.json";
    fs::create_dir_all("validation/directional_sensitivity_spike/reports")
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
