//! Issue #82, stage 7g: a hidden-Markov chain with a state-independent occasion-level random effect
//! (IOV on clearance) fits through the occasion-aware fitter. The chain runs across the occasion
//! switch, has no per-record Fisher weight, and the fitter's metric is the Monte Carlo score outer
//! product of the occasion-aware closure (Omega, Pi and residual blocks).

#![allow(clippy::needless_range_loop)]

#[path = "../../mantra-engine/tests/support/hidden_markov_scenarios.rs"]
mod support;

use mantra_data::{compile_events, SegmentedPopulation};
use mantra_engine::occasions::build_subject_schedule;
use mantra_engine::simulate::{simulate_subject_occasion_aware_stochastic, SimulationConfig};
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::FitConfig;
use mantra_information::{construct_replicate_population, LogdetGradientCandidate};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::SubjectId;
use support::occasion;

const SUBJECTS: usize = 10;

fn plan() -> ExecutableModelPlan {
    occasion::compile_plan(&occasion::document(false))
}

fn template() -> SegmentedPopulation {
    let mut records = Vec::new();
    for i in 0..SUBJECTS {
        for mut record in occasion::subject().events {
            record.subject = SubjectId(format!("S{i:02}"));
            records.push(record);
        }
    }
    compile_events(&records).unwrap()
}

fn simulated(truth: &ExecutableModelPlan, seed: u64) -> SegmentedPopulation {
    let template = template();
    let config = SimulationConfig {
        frem_experiment: None,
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
    let rule = &truth
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("test")
        .unwrap();
    let mut records = Vec::new();
    for subject in &template.subjects {
        let schedule = build_subject_schedule(rule, subject).unwrap();
        records.extend(
            simulate_subject_occasion_aware_stochastic(truth, subject, &schedule, 0, &config)
                .unwrap()
                .records,
        );
    }
    construct_replicate_population(truth, &template, &records).unwrap()
}

#[test]
fn a_chain_with_iov_fits_through_the_occasion_fitter_with_the_monte_carlo_metric() {
    let truth = plan();
    let population = simulated(&truth, 4);
    let fixed: Vec<f64> = truth
        .fixed_log_coordinates()
        .iter()
        .map(|c| c + 0.2)
        .collect();
    let residual: Vec<f64> = truth
        .residual_log_coordinates()
        .iter()
        .enumerate()
        .map(|(i, c)| c + if i % 2 == 0 { 0.4 } else { -0.3 })
        .collect();
    let initial = truth
        .with_fixed_log_coordinates(&fixed)
        .unwrap()
        .with_residual_log_coordinates(&residual)
        .unwrap();
    let policy = RuntimePolicy::default();
    let config = OccasionFitConfig {
        fit: FitConfig {
            max_iterations: 5,
            ..FitConfig::default()
        },
        inner: OccasionInnerTreatment::WarmStart,
        logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
            step: 1e-4,
        },
        metric_density: Default::default(),
    };
    let fit = fit_trust_region_occasion(&initial, &population, &policy, &config)
        .expect("the occasion fitter runs on a chain");
    assert!(fit.objective.is_finite());
    let first = fit.iterations.first().expect("an iteration").objective;
    assert!(
        fit.objective <= first,
        "the objective does not increase: {first} -> {}",
        fit.objective
    );
    assert!(
        fit.metric.contains("Monte Carlo score outer product"),
        "{}",
        fit.metric
    );
    // How the fit's own metric was built is provenance, not a boundary finding (issue #390).
    assert!(fit
        .fit_metric_provenance
        .iter()
        .any(|line| line.contains("Monte Carlo score outer product")));
    assert!(!fit
        .boundary_diagnostics
        .iter()
        .any(|line| line.contains("Monte Carlo score outer product")));

    // Parameter uncertainty on the fit (the CLI's default follow-up step).
    let package =
        mantra_model::load_model_package(&serde_json::to_vec(&occasion::document(false)).unwrap())
            .unwrap()
            .package;
    let report = mantra_fit::estimate_occasion_parameter_uncertainty(
        &package,
        &fit,
        &population,
        &policy,
        &Default::default(),
    );
    eprintln!(
        "occasion uncertainty: {:?}",
        report.as_ref().map(|r| r.status).map_err(|e| e.to_string())
    );
    report.expect("occasion parameter uncertainty on a chain");
}
