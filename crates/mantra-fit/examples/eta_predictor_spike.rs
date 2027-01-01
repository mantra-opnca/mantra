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
//! Each of the two iteration budgets the README states (30, the regime issues #117/#118 measured
//! in, with the fit's default objective tolerance; 250 with `1e-9`, `calibration_ladder.rs`'s real
//! study budget) is fitted under each policy on the same replicate.
//!
//! Run with `cargo run --release -p mantra-fit --example eta_predictor_spike` (`just
//! ift-predictor-spike`). It prints the tables and writes
//! `validation/ift_predictor_spike/reports/eta_predictor_spike.json`, stamped with the revision it
//! ran at; the README's single-replicate figures are rendered from that report by
//! `validation/scripts/render_ift_predictor_spike.py`.

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use mantra_data::{compile_events, load_event_document, EventKind, SegmentedPopulation};
use mantra_engine::{simulate_population_stochastic, telemetry, SimulationConfig};
use mantra_fit::{fit_natural_gradient, FitConfig};
use mantra_model::{load_model_package, EtaPredictorMode, RuntimePolicy};
use serde_json::json;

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
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = root.join("validation/ift_predictor_spike/reports/eta_predictor_spike.json");
    let fixtures_dir = root.join("validation/calibration_ladder/fixtures");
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
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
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

    // The 30-iteration regime keeps the fit's default objective tolerance; the 250-iteration one is
    // `calibration_ladder.rs`'s own study budget.
    let budgets: [(usize, f64); 2] = [(30, FitConfig::default().objective_tolerance), (250, 1e-9)];
    let mut rows = Vec::new();
    for (max_iterations, objective_tolerance) in budgets {
        let config = FitConfig {
            max_iterations,
            // Tier 6's identifiability ridge needs a reduced initial step to avoid the
            // premature-divergence failure mode `validation/calibration_ladder/README.md`
            // documents.
            initial_step: 0.1,
            objective_tolerance,
            ..FitConfig::default()
        };

        println!(
            "\n# max_iterations = {max_iterations}, objective_tolerance = {objective_tolerance:e}"
        );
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
                    rows.push(json!({
                        "max_iterations": max_iterations,
                        "objective_tolerance": objective_tolerance,
                        "eta_predictor": format!("{mode:?}"),
                        "objective": result.objective,
                        "converged": result.converged,
                        "outer_iterations": result.iterations.len(),
                        "mean_conditional_mode_iterations": snapshot.mean_conditional_mode_iterations,
                        "total_bdf_steps": snapshot.total_bdf_steps,
                        "predictor_seed_used": snapshot.predictor_seed_used,
                        "wall_seconds": wall.as_secs_f64(),
                        "error": null,
                    }));
                }
                Err(error) => {
                    println!("{:<28} FAILED: {error}", format!("{mode:?}"));
                    rows.push(json!({
                        "max_iterations": max_iterations,
                        "objective_tolerance": objective_tolerance,
                        "eta_predictor": format!("{mode:?}"),
                        "error": error.to_string(),
                    }));
                }
            }
        }
    }

    let mut report = json!({
        "issue": 138,
        "optimizer": "NaturalGradient",
        "fixture": "validation/calibration_ladder/fixtures/tier6_mm_oral_sparse",
        "seed": sim_config.seed,
        "subjects": replicate_population.subjects.len(),
        "initial_step": 0.1,
        "rows": rows,
    });
    evidence_provenance::stamp(&mut report, &root);
    fs::create_dir_all(output.parent().unwrap())?;
    fs::write(&output, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("\n{}", output.display());
    Ok(())
}
