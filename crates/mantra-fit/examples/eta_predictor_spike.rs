//! Issue #138 decision-gate evidence: compares the IFT predictor-corrector's two opt-in modes
//! against the plain `eta_predictor = Off` baseline (issue #118's accepted-mode warm start) on
//! one simulated replicate of the Tier 6 calibration-ladder fixture (`generic_ode`
//! Michaelis-Menten, the fixture #112/#118 were originally measured against), using
//! `mantra_engine::telemetry` for conditional-mode iteration/solve counts and wall time for the
//! whole fit.
//!
//! Mirrors `calibration_ladder.rs`'s tier-6 harness (truth model -> one seeded
//! `simulate_population_stochastic` replicate -> fit the perturbed initial model against it) but
//! for a single fixed seed/replicate rather than a statistical study — sufficient for a
//! same-dataset before/after cost comparison; recovery/coverage claims stay out of scope here
//! (that's `calibration_ladder.rs`'s job, see `validation/calibration_ladder/`).
//!
//! Run with `cargo run --release -p mantra-fit --example eta_predictor_spike`. Paste the printed
//! table into `validation/ift_predictor_spike/README.md` when the predictor implementation
//! changes enough to move the numbers.

use std::collections::BTreeMap;
use std::fs;
use std::time::Instant;

use mantra_data::{compile_events, load_event_document, EventKind, SegmentedPopulation};
use mantra_engine::{simulate_population_stochastic, telemetry, SimulationConfig};
use mantra_fit::{fit_natural_gradient, FitConfig};
use mantra_model::{load_model_package, EtaPredictorMode, RuntimePolicy};

/// Simplified single-replicate version of `calibration_ladder.rs`'s
/// `population_from_simulated_replicate`: substitutes replicate 0's simulated observation values
/// into a clone of `population`, keeping only subjects the simulation actually produced.
fn population_for_replicate_zero(
    population: &SegmentedPopulation,
    report: &mantra_engine::SimulationReport,
) -> SegmentedPopulation {
    let mut values: BTreeMap<(String, usize), f64> = BTreeMap::new();
    let mut simulated_subjects: std::collections::BTreeSet<String> =
        std::collections::BTreeSet::new();
    for record in &report.records {
        if record.replicate != 0 {
            continue;
        }
        simulated_subjects.insert(record.subject.0.clone());
        if let Some(value) = record.simulated_observation {
            values.insert((record.subject.0.clone(), record.source_row), value);
        }
    }

    let mut replicate_population = population.clone();
    replicate_population
        .subjects
        .retain(|subject| simulated_subjects.contains(&subject.subject.0));
    replicate_population.total_records = replicate_population
        .subjects
        .iter()
        .map(|subject| subject.events.len())
        .sum();
    for subject in &mut replicate_population.subjects {
        for event in &mut subject.events {
            if let EventKind::Observation { value } = &mut event.event {
                if let Some(&simulated) = values.get(&(subject.subject.0.clone(), event.source_row))
                {
                    *value = simulated;
                }
            }
        }
    }
    replicate_population
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixtures_dir = std::path::Path::new("validation/calibration_ladder/fixtures");
    let truth_bytes = fs::read(fixtures_dir.join("tier6_mm_oral_sparse_truth.model.json"))?;
    let initial_bytes = fs::read(fixtures_dir.join("tier6_mm_oral_sparse_initial.model.json"))?;
    let events_bytes = fs::read(fixtures_dir.join("tier6_mm_oral_sparse.events.json"))?;

    let truth_plan = load_model_package(&truth_bytes)?.package.compile()?;
    let initial_plan = load_model_package(&initial_bytes)?.package.compile()?;
    let event_doc = load_event_document(&events_bytes)?;
    let population = compile_events(&event_doc.document.records)?;

    let base_policy = RuntimePolicy {
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };
    let sim_config = SimulationConfig {
        seed: 20260910,
        replicates: 1,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: Some("eta-predictor-spike-tier6".into()),
        capture_failures: true,
        generic_ode_solver: base_policy.generic_ode_solver,
    };
    let simulation_report = simulate_population_stochastic(
        &truth_plan,
        &population,
        &sim_config,
        &base_policy,
        "eta-predictor-spike-tier6",
    )?;
    let replicate_population = population_for_replicate_zero(&population, &simulation_report);
    println!(
        "# Fitting {} subjects (of {} in the fixture) for one simulated Tier 6 replicate\n",
        replicate_population.subjects.len(),
        population.subjects.len()
    );

    let config = FitConfig {
        max_iterations: 250,
        // Tier 6's identifiability ridge needs a reduced initial step to avoid the
        // premature-divergence failure mode `validation/calibration_ladder/README.md` documents.
        initial_step: 0.1,
        objective_tolerance: 1e-9,
        ..FitConfig::default()
    };

    println!(
        "{:<28} {:>10} {:>10} {:>10} {:>12} {:>10} {:>12} {:>10}",
        "eta_predictor",
        "objective",
        "converged",
        "outer_it",
        "mean_eta_it",
        "bdf_steps",
        "pred_used",
        "wall_ms"
    );

    for mode in [
        EtaPredictorMode::Off,
        EtaPredictorMode::AcceptedStep,
        EtaPredictorMode::AcceptedStepAndLineSearch,
    ] {
        let policy = RuntimePolicy {
            eta_predictor: mode,
            ..base_policy.clone()
        };

        let recorder = telemetry::Recorder::new();
        let (result, wall) = recorder.run(|| {
            let start = Instant::now();
            let result =
                fit_natural_gradient(&initial_plan, &replicate_population, &policy, &config);
            (result, start.elapsed())
        });
        let snapshot = recorder.snapshot();

        match result {
            Ok(result) => {
                println!(
                    "{:<28} {:>10.4} {:>10} {:>10} {:>12.2} {:>10} {:>12} {:>10}",
                    format!("{mode:?}"),
                    result.objective,
                    result.converged,
                    result.iterations.len(),
                    snapshot.mean_conditional_mode_iterations,
                    snapshot.total_bdf_steps,
                    snapshot.predictor_seed_used,
                    wall.as_millis(),
                );
            }
            Err(error) => {
                println!("{:<28} FAILED: {error}", format!("{mode:?}"));
            }
        }
    }

    Ok(())
}
