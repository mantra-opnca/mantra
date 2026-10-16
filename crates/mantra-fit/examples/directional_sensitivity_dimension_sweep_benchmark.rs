//! Issue #128 round 2: the independent state-count x parameter-count sweep round 1's own
//! "Benchmark design" section asked for and round 1 explicitly could not build (its three
//! fixtures' `(n_states, dimension)` pairs are fixed by real PK structure, not independently
//! choosable). Uses `support::synthetic_generic_ode`'s chain family (validated against a
//! closed-form oracle in `synthetic_chain_independent_oracle_validation.rs`) to sweep:
//!
//! - `n_states` from 1 to 10 at a fixed dimension (5, matching round 1's own
//!   `two_compartment_iv_bolus`/`tier6_mm_oral_sparse` dimension for continuity) -- isolates
//!   state-count cost.
//! - `n_fixed` from 2 to 24 at a fixed `n_states` (3) -- isolates the crossover-point question:
//!   does a single-direction (`k=1`) directional solve stay cheap as dimension grows, or does its
//!   own cost start scaling with dimension the way the dense path's `n*(1+dimension)` augmented
//!   width does?
//!
//! Reports wall time (mean over repeated calls) and telemetry's augmented-width/step counters for
//! both paths at each swept point, in the same shape
//! `validation/scripts/verify_parallel_scaling.py`'s `"scaling_sweep"` array uses, not round 1's
//! three-fixed-point shape. Wired into `just directional-sensitivity-spike-round2` -- exploratory,
//! deliberately not part of `just validation`.
//!
//! Run with `cargo run --release -p mantra-fit --example directional_sensitivity_dimension_sweep_benchmark`
//! and commit the regenerated
//! `validation/directional_sensitivity_spike/reports/directional_sensitivity_dimension_sweep.json`.

use std::fs;
use std::time::Instant;

use mantra_engine::{
    simulate_subject_with_directional_sensitivities, simulate_subject_with_sensitivities, telemetry,
};
use serde::Serialize;

#[path = "support/synthetic_generic_ode.rs"]
mod synthetic_generic_ode;
use synthetic_generic_ode::{synthetic_chain_model, synthetic_chain_subject, SyntheticChainSpec};

const REPEATS: usize = 30;

#[derive(Serialize)]
struct SweepPoint {
    n_states: usize,
    n_fixed: usize,
    dimension: usize,
    dense_wall_time_us: f64,
    directional_k1_wall_time_us: f64,
    wall_time_ratio: f64,
    dense_mean_augmented_state_width: f64,
    directional_mean_augmented_state_width: f64,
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
    let dimension = plan.fixed_parameter_ids.len() + plan.eta_ids.len();

    let recorder = telemetry::Recorder::new();
    let dense_wall_time_us = recorder.run(|| {
        time_repeated(
            || {
                simulate_subject_with_sensitivities(&plan, &subject, &eta, policy)
                    .expect("dense sensitivity solve");
            },
            REPEATS,
        )
    });
    let dense_order = recorder
        .snapshot()
        .by_order
        .iter()
        .find(|o| o.order == "first")
        .expect("telemetry always reports the first-order bucket")
        .mean_augmented_state_width;

    let direction = vec![1.0; dimension];
    let recorder = telemetry::Recorder::new();
    let directional_k1_wall_time_us = recorder.run(|| {
        time_repeated(
            || {
                simulate_subject_with_directional_sensitivities(
                    &plan,
                    &subject,
                    &eta,
                    std::slice::from_ref(&direction),
                    policy,
                )
                .expect("directional k=1 solve");
            },
            REPEATS,
        )
    });
    let directional_order = recorder
        .snapshot()
        .by_order
        .iter()
        .find(|o| o.order == "directional")
        .expect("telemetry always reports the directional bucket")
        .mean_augmented_state_width;

    let wall_time_ratio = directional_k1_wall_time_us / dense_wall_time_us;
    println!(
        "n_states={} n_fixed={} dimension={dimension} dense={dense_wall_time_us:.1}us directional_k1={directional_k1_wall_time_us:.1}us ratio={wall_time_ratio:.4}",
        spec.n_states, spec.n_fixed
    );

    SweepPoint {
        n_states: spec.n_states,
        n_fixed: spec.n_fixed,
        dimension,
        dense_wall_time_us,
        directional_k1_wall_time_us,
        wall_time_ratio,
        dense_mean_augmented_state_width: dense_order,
        directional_mean_augmented_state_width: directional_order,
    }
}

fn main() {
    // Axis 1: n_states from 1 to 10, dimension held at 5 (n_fixed=4 + n_eta=1, matching round 1's
    // own two_compartment_iv_bolus/tier6_mm_oral_sparse dimension) -- n_fixed=4 is above every
    // spec's structural floor (1 or 2) regardless of n_states, so the fixed decoy count absorbed
    // shrinks as n_states grows from 1 (3 decoys) to >1 (2 decoys, since KT then also exists).
    let mut states_axis = Vec::new();
    for n_states in 1..=10 {
        let spec = SyntheticChainSpec {
            n_states,
            n_fixed: 4,
            n_eta: 1,
            stiff: false,
        };
        states_axis.push(measure_point(spec));
    }

    // Axis 2: n_fixed from 2 to 24 at n_states=3 fixed -- the actual crossover-point measurement.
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
        "description": "issue #128 round 2: independent state-count x parameter-count sweep using support::synthetic_generic_ode's chain family, dense (bdf_sens) vs. directional k=1, isolating each axis the other holds fixed.",
        "repeats_per_measurement": REPEATS,
        "states_axis_fixed_dimension": states_axis,
        "dimension_axis_fixed_n_states": dimension_axis,
    });
    let path = "validation/directional_sensitivity_spike/reports/directional_sensitivity_dimension_sweep.json";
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
