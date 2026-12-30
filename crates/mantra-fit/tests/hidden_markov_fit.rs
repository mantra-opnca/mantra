//! Issue #82, stage 7e: the default `Rtr` (and every optimizer with a Fisher-type metric) fits a
//! hidden-Markov chain. The chain has no per-record Fisher weight, so the metric is the Monte
//! Carlo score outer product; these tests check that route runs, is reported, and improves the fit
//! on data simulated from a truth chain.

#![allow(clippy::needless_range_loop)]

#[path = "../../mantra-engine/tests/support/hidden_markov_scenarios.rs"]
mod support;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::simulate::{simulate_population_stochastic, SimulationConfig};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::construct_replicate_population;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use serde_json::Value;

fn template(subjects: usize) -> SegmentedPopulation {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/observed_lag_likelihoods/fixtures/seizure_clustering.events.json"
    ))
    .unwrap();
    let mut keep: Vec<String> = document["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["subject"].as_str().unwrap().to_string())
        .collect();
    keep.sort();
    keep.dedup();
    keep.truncate(subjects);
    let records: Vec<Value> = document["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| keep.contains(&r["subject"].as_str().unwrap().to_string()))
        // Twelve weeks per subject keeps the fit cheap without changing what is being tested.
        .filter(|r| r["time"].as_f64().unwrap() <= 12.0)
        .cloned()
        .collect();
    document["records"] = Value::Array(records);
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    compile_event_document(&loaded).unwrap()
}

/// One data set simulated from `truth` (random effects and the latent chain drawn).
fn simulated(truth: &ExecutableModelPlan, subjects: usize, seed: u64) -> SegmentedPopulation {
    let template = template(subjects);
    let config = SimulationConfig {
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed,
        replicates: 1,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: Default::default(),
    };
    let policy = RuntimePolicy::default();
    let report =
        simulate_population_stochastic(truth, &template, &config, &policy, "hmm-fit").unwrap();
    construct_replicate_population(truth, &template, &report.records).unwrap()
}

/// The truth chain with its fixed effects and residual coordinates moved off the truth.
fn perturbed(truth: &ExecutableModelPlan) -> ExecutableModelPlan {
    let fixed: Vec<f64> = truth
        .fixed_log_coordinates()
        .iter()
        .enumerate()
        .map(|(i, c)| c + 0.25 * (i as f64 - 1.0))
        .collect();
    let residual: Vec<f64> = truth
        .residual_log_coordinates()
        .iter()
        .enumerate()
        .map(|(i, c)| c + if i % 2 == 0 { 0.5 } else { -0.4 })
        .collect();
    truth
        .with_fixed_log_coordinates(&fixed)
        .unwrap()
        .with_residual_log_coordinates(&residual)
        .unwrap()
}

fn config(iterations: usize) -> FitConfig {
    FitConfig {
        max_iterations: iterations,
        ..FitConfig::default()
    }
}

#[test]
fn the_default_optimizer_fits_a_chain_with_the_monte_carlo_metric() {
    let truth = support::seizure_chain().plan;
    let population = simulated(&truth, 6, 11);
    let initial = perturbed(&truth);
    let policy = RuntimePolicy::default();
    let start = mantra_engine::evaluate_population(&initial, &population, &policy)
        .unwrap()
        .objective_value()
        .unwrap();
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &initial,
        &population,
        &policy,
        &config(8),
    )
    .unwrap();
    assert!(
        fit.objective < start - 0.5,
        "the fit improves the objective: {start} -> {}",
        fit.objective
    );
    assert!(
        fit.metric.contains("Monte Carlo score outer product"),
        "the metric source is reported: {}",
        fit.metric
    );
    // How the fit's own metric was built is provenance, not a boundary finding (issue #390).
    assert!(
        fit.fit_metric_provenance
            .iter()
            .any(|line| line.contains("Monte Carlo score outer product")),
        "{:?}",
        fit.fit_metric_provenance
    );
    assert!(
        !fit.boundary_diagnostics
            .iter()
            .any(|line| line.contains("Monte Carlo score outer product")),
        "{:?}",
        fit.boundary_diagnostics
    );
    // Issue #87: the diagnostics report is refused for a hidden-Markov endpoint, and the fit
    // names why rather than carrying no report and no reason.
    assert!(fit.diagnostics.is_none());
    let reason = fit.diagnostics_unavailable.as_deref().unwrap_or_default();
    assert!(reason.contains("hidden_markov_likelihood"), "{reason}");
}

#[test]
fn every_fisher_metric_optimizer_runs_on_a_chain() {
    let truth = support::seizure_chain().plan;
    let population = simulated(&truth, 4, 5);
    let initial = perturbed(&truth);
    let policy = RuntimePolicy::default();
    for optimizer in [
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
        OptimizerKind::Rbfgs,
        OptimizerKind::Rtr,
    ] {
        let fit = fit_with_optimizer(optimizer, &initial, &population, &policy, &config(3))
            .unwrap_or_else(|e| panic!("{optimizer:?} failed: {e}"));
        assert!(fit.objective.is_finite(), "{optimizer:?}");
    }
}

#[test]
fn a_non_default_fixed_effect_metric_is_rejected_not_ignored() {
    let truth = support::seizure_chain().plan;
    let population = simulated(&truth, 2, 3);
    let bad = FitConfig {
        fixed_effect_metric: mantra_fit::FixedEffectMetric::EtaZeroExpected,
        ..config(2)
    };
    let error = fit_with_optimizer(
        OptimizerKind::Rtr,
        &perturbed(&truth),
        &population,
        &RuntimePolicy::default(),
        &bad,
    )
    .expect_err("an eta-zero fixed metric has no per-record weights to use");
    assert!(
        error
            .to_string()
            .contains("Monte Carlo score outer product"),
        "{error}"
    );
}
