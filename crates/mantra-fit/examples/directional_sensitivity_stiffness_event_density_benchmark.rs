//! Issue #128 round 2: the stiffness/event-density axis round 1's own follow-ups named.
//!
//! Stiffness: `support::synthetic_generic_ode`'s `stiff=true` at `n_states=1` reproduces
//! `mm_stiff`'s exact shape (`VMAX=50, KM=0.5`, a ~100/h local timescale separation, already
//! validated in `validation/generic_ode_solver_comparison/README.md` and
//! `validation/logdet_chart_curvature_spike/README.md`) -- crossed here against the non-stiff
//! (`KE`) terminal at the same `n_states=1` for a clean stiff/non-stiff pair.
//!
//! Event density: no reusable parameterized dosing-schedule knob exists anywhere in this repo
//! (`validation/scripts/generate_sparse_multidose_study.py` hardcodes a fixed 24h/181-dose
//! schedule) -- `support::synthetic_generic_ode::synthetic_chain_multidose_subject` is the new,
//! parameterized alternative, crossed here as {sparse: 1 dose, 5 observations} vs. {dense: 20
//! doses, 3 observations per interval}.
//!
//! Reports dense-vs-directional wall-time ratio plus telemetry's existing per-order `steps`,
//! `error_test_failures`, and `newton_iterations` counters (already tracked generically for every
//! `SolveOrder`, no telemetry.rs change needed) at each of the 2x2 grid points -- stiffness/event
//! density is expected to show up as step-count and Newton-iteration pressure on both paths, not
//! just wall time.
//!
//! Run with `cargo run --release -p mantra-fit --example directional_sensitivity_stiffness_event_density_benchmark`
//! and commit the regenerated
//! `validation/directional_sensitivity_spike/reports/directional_sensitivity_stiffness_event_density.json`.

use std::fs;
use std::time::Instant;

use mantra_data::SubjectEvents;
use mantra_engine::{
    simulate_subject_with_directional_sensitivities, simulate_subject_with_sensitivities, telemetry,
};
use serde::Serialize;

#[path = "support/synthetic_generic_ode.rs"]
mod synthetic_generic_ode;
use synthetic_generic_ode::{
    synthetic_chain_model, synthetic_chain_multidose_subject, synthetic_chain_subject,
    SyntheticChainSpec,
};

const REPEATS: usize = 30;

#[derive(Serialize)]
struct GridPoint {
    stiff: bool,
    dosing: &'static str,
    dense_wall_time_us: f64,
    directional_k1_wall_time_us: f64,
    wall_time_ratio: f64,
    dense_steps: u64,
    directional_steps: u64,
    dense_newton_iterations: u64,
    directional_newton_iterations: u64,
    dense_error_test_failures: u64,
    directional_error_test_failures: u64,
}

fn time_repeated<F: Fn()>(f: F, repeats: usize) -> f64 {
    f();
    let start = Instant::now();
    for _ in 0..repeats {
        f();
    }
    start.elapsed().as_secs_f64() * 1e6 / repeats as f64
}

fn measure(stiff: bool, dosing: &'static str, subject: &SubjectEvents) -> GridPoint {
    let spec = SyntheticChainSpec {
        n_states: 1,
        n_fixed: if stiff { 2 } else { 1 },
        n_eta: 1,
        stiff,
    };
    let plan = synthetic_chain_model(spec);
    let eta = vec![0.0];
    let policy = integrator();
    let dimension = plan.fixed_parameter_ids.len() + plan.eta_ids.len();

    let recorder = telemetry::Recorder::new();
    recorder.run(|| {
        simulate_subject_with_sensitivities(&plan, subject, &eta, policy)
            .expect("telemetry-only dense solve");
    });
    let dense_stats = recorder.snapshot();
    let dense_order = dense_stats
        .by_order
        .iter()
        .find(|o| o.order == "first")
        .expect("telemetry always reports the first-order bucket");
    let (dense_steps, dense_newton_iterations, dense_error_test_failures) = (
        dense_order.steps,
        dense_order.newton_iterations,
        dense_order.error_test_failures,
    );
    let dense_wall_time_us = time_repeated(
        || {
            simulate_subject_with_sensitivities(&plan, subject, &eta, policy)
                .expect("dense sensitivity solve");
        },
        REPEATS,
    );

    let direction = vec![1.0; dimension];
    let recorder = telemetry::Recorder::new();
    recorder.run(|| {
        simulate_subject_with_directional_sensitivities(
            &plan,
            subject,
            &eta,
            std::slice::from_ref(&direction),
            policy,
        )
        .expect("telemetry-only directional solve");
    });
    let directional_stats = recorder.snapshot();
    let directional_order = directional_stats
        .by_order
        .iter()
        .find(|o| o.order == "directional")
        .expect("telemetry always reports the directional bucket");
    let (directional_steps, directional_newton_iterations, directional_error_test_failures) = (
        directional_order.steps,
        directional_order.newton_iterations,
        directional_order.error_test_failures,
    );
    let directional_k1_wall_time_us = time_repeated(
        || {
            simulate_subject_with_directional_sensitivities(
                &plan,
                subject,
                &eta,
                std::slice::from_ref(&direction),
                policy,
            )
            .expect("directional k=1 solve");
        },
        REPEATS,
    );

    let wall_time_ratio = directional_k1_wall_time_us / dense_wall_time_us;
    println!(
        "stiff={stiff} dosing={dosing} dense={dense_wall_time_us:.1}us directional_k1={directional_k1_wall_time_us:.1}us ratio={wall_time_ratio:.4} dense_steps={dense_steps} directional_steps={directional_steps}"
    );

    GridPoint {
        stiff,
        dosing,
        dense_wall_time_us,
        directional_k1_wall_time_us,
        wall_time_ratio,
        dense_steps,
        directional_steps,
        dense_newton_iterations,
        directional_newton_iterations,
        dense_error_test_failures,
        directional_error_test_failures,
    }
}

fn main() {
    let sparse_subject = synthetic_chain_subject(100.0, &[0.1, 0.25, 0.5, 1.0, 2.0]);
    let dense_subject = synthetic_chain_multidose_subject(100.0, 20, 0.5, 3);

    let mut points = Vec::new();
    for stiff in [false, true] {
        points.push(measure(stiff, "sparse", &sparse_subject));
        points.push(measure(stiff, "dense", &dense_subject));
    }

    let report = serde_json::json!({
        "description": "issue #128 round 2: dense vs. directional (k=1) wall time and telemetry step/Newton counters across a stiff x event-density 2x2 grid, using support::synthetic_generic_ode's chain family (stiff=true at n_states=1 reproduces mm_stiff's shape).",
        "repeats_per_measurement": REPEATS,
        "points": points,
    });
    let path = "validation/directional_sensitivity_spike/reports/directional_sensitivity_stiffness_event_density.json";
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
