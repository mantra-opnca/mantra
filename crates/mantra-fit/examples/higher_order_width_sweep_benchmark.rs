//! Issue #253 H2: cost of one joint higher-order `generic_ode` solve against jet width.
//!
//! Sweeps the parameter count (so the jet width) of `support::synthetic_generic_ode`'s chain at a fixed state
//! count, under each `GradingPolicy` the higher-order path can use, and records wall time per solve with
//! telemetry's mean augmented state width and BDF steps. The question is how steeply cost grows with width, and
//! how much a narrower grading buys. Exploratory and on-demand (`just generic-ode-width-sweep`), not part of
//! `just validation`.
//!
//! Run with `cargo run --release -p mantra-fit --example higher_order_width_sweep_benchmark`; writes
//! `validation/generic_ode_speed/reports/higher_order_width_sweep.json`.

use std::fs;
use std::time::Instant;

use mantra_engine::{simulate_subject_with_joint_higher_order_sensitivities, telemetry};
use mantra_model::{GenericOdeSolverPolicy, GradingPolicy};
use serde::Serialize;

#[path = "support/synthetic_generic_ode.rs"]
mod synthetic_generic_ode;
use synthetic_generic_ode::{synthetic_chain_model, synthetic_chain_subject, SyntheticChainSpec};

const REPEATS: usize = 5;

#[derive(Serialize)]
struct Point {
    policy: &'static str,
    n_states: usize,
    dimension: usize,
    wall_time_ms: f64,
    mean_augmented_state_width: f64,
    mean_steps_per_solve: f64,
    us_per_step: f64,
}

fn measure(policy_name: &'static str, policy: GradingPolicy, spec: SyntheticChainSpec) -> Point {
    let plan = synthetic_chain_model(spec);
    let subject = synthetic_chain_subject(100.0, &[0.5, 1.0, 2.0, 4.0, 8.0]);
    let eta = vec![0.0; spec.n_eta];
    let dimension = plan.fixed_parameter_ids.len() + plan.eta_ids.len();
    let run = || {
        simulate_subject_with_joint_higher_order_sensitivities(
            &plan,
            &subject,
            &eta,
            policy,
            GenericOdeSolverPolicy::default(),
        )
        .expect("higher-order solve");
    };
    run(); // warm up
    let recorder = telemetry::Recorder::new();
    let wall_time_ms = recorder.run(|| {
        let start = Instant::now();
        for _ in 0..REPEATS {
            run();
        }
        start.elapsed().as_secs_f64() * 1e3 / REPEATS as f64
    });
    let snapshot = recorder.snapshot();
    let higher = snapshot
        .by_order
        .iter()
        .find(|o| o.order == "higher")
        .expect("higher-order bucket");
    let steps = higher.steps as f64 / REPEATS as f64;
    println!(
        "{policy_name:>13} dim={dimension:>2} width={:>7.0} steps={steps:>6.0} {wall_time_ms:>9.1}ms {:>8.1}us/step",
        higher.mean_augmented_state_width,
        wall_time_ms * 1e3 / steps
    );
    Point {
        policy: policy_name,
        n_states: spec.n_states,
        dimension,
        wall_time_ms,
        mean_augmented_state_width: higher.mean_augmented_state_width,
        mean_steps_per_solve: higher.mean_steps_per_solve,
        us_per_step: wall_time_ms * 1e3 / steps,
    }
}

fn main() {
    let mut points = Vec::new();
    for (name, policy) in [
        ("dense", GradingPolicy::Dense),
        ("hessian", GradingPolicy::Hessian),
        ("hessian_vector", GradingPolicy::HessianVector),
    ] {
        for n_fixed in [2, 3, 4, 6, 8] {
            let spec = SyntheticChainSpec {
                n_states: 2,
                n_fixed,
                n_eta: 1,
                stiff: false,
            };
            points.push(measure(name, policy, spec));
        }
    }
    let report = serde_json::json!({
        "description": "issue #253 H2: one joint higher-order generic_ode solve (2-state linear chain, n_eta = 1, bdf) against parameter count and GradingPolicy.",
        "repeats_per_measurement": REPEATS,
        "points": points,
    });
    let path = "validation/generic_ode_speed/reports/higher_order_width_sweep.json";
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
}
