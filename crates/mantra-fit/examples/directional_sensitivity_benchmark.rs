//! Issue #128 round 1: does a single-direction (`k = 1`) directional forward JVP
//! (`mantra_engine::simulate_subject_with_directional_sensitivities`, via the plain-diffsol
//! augmented-state pattern in `ode::solve_ode_segment_directional`) beat the existing dense
//! sensitivity path (`simulate_subject_with_sensitivities`, diffsol's native `bdf_sens`) at the
//! joint dimensions this repo's existing `generic_ode` fixtures already cover?
//!
//! **Scope, disclosed up front**: this measures three already-validated fixtures at their own
//! fixed (state count, parameter count) — it does **not** independently sweep state count and
//! parameter count the way issue #128's own "Benchmark design" section asks for, since that needs
//! a dedicated synthetic `generic_ode` fixture family this round does not build. That sweep, plus a
//! stiffness/event-density axis and a batched/block-direction (`k > 1`) measurement, are the
//! concrete Round 2 follow-ups (see `validation/directional_sensitivity_spike/README.md`).
//!
//! Reports wall time (mean over repeated calls, to average out OS/allocator noise on these
//! millisecond-scale solves) and `mantra_engine::telemetry`'s per-solve step/augmented-width
//! counters for both paths, at matched joint dimension. Wired as its own `just
//! directional-sensitivity-spike` recipe — exploratory, deliberately not part of `just validation`.
//!
//! Run with `cargo run --release -p mantra-fit --example directional_sensitivity_benchmark` and
//! commit the regenerated
//! `validation/directional_sensitivity_spike/reports/directional_sensitivity_benchmark.json`.

use std::fs;
use std::time::Instant;

use mantra_data::{compile_events, load_event_document, SubjectEvents};
use mantra_engine::{
    simulate_subject_with_directional_sensitivities, simulate_subject_with_sensitivities, telemetry,
};
use mantra_model::{load_model_package, ExecutableModelPlan};
use serde::Serialize;

const REPEATS: usize = 50;

#[derive(Serialize)]
struct MethodResult {
    method: String,
    mean_wall_time_us: f64,
    mean_augmented_state_width: f64,
    mean_steps_per_solve: f64,
    total_solves: u64,
}

#[derive(Serialize)]
struct FixtureResult {
    fixture: String,
    n_states: usize,
    dimension: usize,
    dense: MethodResult,
    directional_k1: MethodResult,
    /// `directional_k1.mean_wall_time_us / dense.mean_wall_time_us` — the "key result" issue #128
    /// asks for: < 1.0 means a single direction already beats materializing the full dense
    /// sensitivity matrix at this joint dimension.
    wall_time_ratio: f64,
}

fn time_repeated<F: Fn()>(f: F, repeats: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..repeats {
        f();
    }
    start.elapsed().as_secs_f64() * 1e6 / repeats as f64
}

fn benchmark_fixture(
    fixture: &str,
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> FixtureResult {
    let dimension = plan.fixed_parameter_ids.len() + plan.eta_ids.len();
    let n_states = match &plan.kernel {
        mantra_model::CompiledComponent::GenericOde(ode) => ode.compartments.len(),
        _ => panic!("directional sensitivities are generic_ode-only"),
    };
    let policy = integrator();

    let recorder = telemetry::Recorder::new();
    let mean_wall_time_us = recorder.run(|| {
        time_repeated(
            || {
                simulate_subject_with_sensitivities(plan, subject, eta, policy)
                    .expect("dense sensitivity solve");
            },
            REPEATS,
        )
    });
    let snapshot = recorder.snapshot();
    let order = snapshot
        .by_order
        .iter()
        .find(|o| o.order == "first")
        .expect("telemetry always reports the first-order bucket");
    let dense = MethodResult {
        method: "dense (bdf_sens)".into(),
        mean_wall_time_us,
        mean_augmented_state_width: order.mean_augmented_state_width,
        mean_steps_per_solve: order.mean_steps_per_solve,
        total_solves: order.solves,
    };

    // A single, fixed all-ones direction in the [fixed_log; eta] joint coordinate — k=1, this
    // round's scope (see module doc). Not a special/degenerate direction: every component is
    // nonzero, so every parameter's own JVP contribution is actually exercised.
    let direction = vec![1.0; dimension];
    let recorder = telemetry::Recorder::new();
    let mean_wall_time_us_directional = recorder.run(|| {
        time_repeated(
            || {
                simulate_subject_with_directional_sensitivities(
                    plan,
                    subject,
                    eta,
                    std::slice::from_ref(&direction),
                    policy,
                )
                .expect("directional k=1 solve");
            },
            REPEATS,
        )
    });
    let snapshot = recorder.snapshot();
    let order = snapshot
        .by_order
        .iter()
        .find(|o| o.order == "directional")
        .expect("telemetry always reports the directional bucket");
    let directional_k1 = MethodResult {
        method: "directional (k=1)".into(),
        mean_wall_time_us: mean_wall_time_us_directional,
        mean_augmented_state_width: order.mean_augmented_state_width,
        mean_steps_per_solve: order.mean_steps_per_solve,
        total_solves: order.solves,
    };

    let wall_time_ratio = directional_k1.mean_wall_time_us / dense.mean_wall_time_us;
    println!(
        "{fixture:<40} n_states={n_states} dimension={dimension} dense={:.1}us directional_k1={:.1}us ratio={:.3}",
        dense.mean_wall_time_us, directional_k1.mean_wall_time_us, wall_time_ratio
    );

    FixtureResult {
        fixture: fixture.to_string(),
        n_states,
        dimension,
        dense,
        directional_k1,
        wall_time_ratio,
    }
}

fn main() {
    let mut results = Vec::new();

    {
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
        results.push(benchmark_fixture(
            "two_compartment_iv_bolus",
            &plan,
            &population.subjects[0],
            &[0.0],
        ));
    }

    {
        let model_bytes = include_bytes!(
            "../../../fixtures/one_compartment_iv_bolus_michaelis_menten.model.json"
        );
        let plan = load_model_package(model_bytes)
            .expect("load model package")
            .package
            .compile()
            .expect("compile model package");
        let events_bytes = include_bytes!(
            "../../../fixtures/one_compartment_iv_bolus_michaelis_menten.events.json"
        );
        let document = load_event_document(events_bytes)
            .expect("load event document")
            .document;
        let population = compile_events(&document.records).expect("compile events");
        results.push(benchmark_fixture(
            "one_compartment_iv_bolus_michaelis_menten",
            &plan,
            &population.subjects[0],
            &[0.0],
        ));
    }

    {
        let model_bytes = include_bytes!(
            "../../../validation/calibration_ladder/fixtures/tier6_mm_oral_sparse_truth.model.json"
        );
        let plan = load_model_package(model_bytes)
            .expect("load model package")
            .package
            .compile()
            .expect("compile model package");
        let events_bytes = include_bytes!(
            "../../../validation/calibration_ladder/fixtures/tier6_mm_oral_sparse.events.json"
        );
        let document = load_event_document(events_bytes)
            .expect("load event document")
            .document;
        let population = compile_events(&document.records).expect("compile events");
        results.push(benchmark_fixture(
            "tier6_mm_oral_sparse (calibration ladder)",
            &plan,
            &population.subjects[0],
            &[0.0],
        ));
    }

    let report = serde_json::json!({
        "description": "issue #128 round 1: wall time and telemetry for a single-direction (k=1) directional JVP (mantra_engine::simulate_subject_with_directional_sensitivities) vs. the existing dense sensitivity path (simulate_subject_with_sensitivities), at three existing generic_ode fixtures' own fixed joint dimensions. Does NOT independently sweep state/parameter count (see module doc) -- that is Round 2's job.",
        "repeats_per_measurement": REPEATS,
        "results": results,
    });

    let path =
        "validation/directional_sensitivity_spike/reports/directional_sensitivity_benchmark.json";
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
