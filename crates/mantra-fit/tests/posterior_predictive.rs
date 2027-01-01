//! Posterior predictive simulation (issue #304, `docs/posterior-sampling.md`): each replicate
//! simulates one retained draw that a declared thinning rule selects, of new subjects or of the
//! sampled subjects at their drawn effects; the draws are read only under their recorded digest,
//! and the records are the same bits at every thread count.
//!
//! The linear-Gaussian fixture predicts `A_i + B_i t` exactly, so every simulated prediction is
//! checked against the draw behind its replicate.

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
#[path = "support/linear_gaussian_posterior.rs"]
mod linear_gaussian_posterior;
use linear_gaussian::{lmm_data, plan, LMM_MODEL};

use mantra_engine::SimulationConfig;
use mantra_fit::posterior_sampling::{
    posterior_predictive, PosteriorPredictiveReport, PosteriorPredictiveRequest,
    PosteriorSampleResult, PosteriorSamplingPolicy, PredictiveSubjects,
    POSTERIOR_PREDICTIVE_REPORT_SCHEMA,
};
use mantra_fit::stage::fit_stage;
use mantra_fit::{FitConfig, OptimizerKind, PopulationObjective};
use mantra_model::{GenericOdeSolverPolicy, RuntimePolicy};

fn sample(kernel: OptimizerKind, retain_latent: bool) -> PosteriorSampleResult {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(10);
    let config = FitConfig {
        population_objective: PopulationObjective::BayesianJointContinuous,
        population_prior: Some(Box::new(linear_gaussian_posterior::prior())),
        posterior_sampling: Some(PosteriorSamplingPolicy {
            seed: 304,
            chains: 2,
            warmup: 30,
            draws: 20,
            retain_latent,
            ..PosteriorSamplingPolicy::default()
        }),
        ..FitConfig::default()
    };
    let stage = fit_stage(
        "posterior",
        kernel,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    stage.posterior_sample().unwrap().clone()
}

fn simulation(random_effects: bool, residual_noise: bool) -> SimulationConfig {
    SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed: 20261304,
        replicates: 1,
        with_random_effects: random_effects,
        with_residual_noise: residual_noise,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: GenericOdeSolverPolicy::default(),
    }
}

fn predict(
    sample: &PosteriorSampleResult,
    config: &SimulationConfig,
    request: &PosteriorPredictiveRequest,
    threads: usize,
) -> mantra_types::Result<PosteriorPredictiveReport> {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(10);
    let draws = sample.verified_draws(None)?;
    posterior_predictive(
        sample,
        &draws,
        &plan,
        &population,
        &RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        },
        config,
        request,
        "hash",
    )
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-8 * (1.0 + a.abs().max(b.abs()))
}

/// Fails under: a replicate simulated at a draw other than the one it names, a thinning rule
/// read across chains instead of within each, or new subjects simulated at the package's values.
#[test]
fn each_replicate_simulates_the_draw_it_names() {
    let sample = sample(OptimizerKind::MetropolisGibbs, false);
    let request = PosteriorPredictiveRequest {
        subjects: PredictiveSubjects::New,
        thin: 5,
    };
    let report = predict(&sample, &simulation(false, false), &request, 1).unwrap();
    assert_eq!(report.schema_version, POSTERIOR_PREDICTIVE_REPORT_SCHEMA);
    // Draws 0, 5, 10 and 15 of each of the two chains, in chain order.
    let picked: Vec<(usize, usize)> = report
        .replicate_draws
        .iter()
        .map(|r| (r.chain, r.draw))
        .collect();
    assert_eq!(
        picked,
        [
            (0, 0),
            (0, 5),
            (0, 10),
            (0, 15),
            (1, 0),
            (1, 5),
            (1, 10),
            (1, 15)
        ]
    );
    assert_eq!(report.simulation.provenance.replicates, 8);
    assert_eq!(report.natural_parameters[..2], ["A", "B"]);
    assert_eq!(report.source.draws_sha256, sample.draws_artifact.sha256);
    assert_eq!(report.source.qualified, sample.qualified());
    let mut distinct = std::collections::BTreeSet::new();
    for record in &report.simulation.records {
        let natural = &report.replicate_draws[record.replicate].natural;
        let expected = natural[0] + natural[1] * record.time;
        assert!(close(record.prediction, expected), "{record:?}");
        distinct.insert(record.prediction.to_bits());
    }
    // Without random effects every subject of a replicate shares its five predictions; the draws
    // differ, so the replicates do.
    assert!(distinct.len() > 5 * 4, "{}", distinct.len());
}

/// Fails under: a sampled subject simulated at another subject's effects, at another draw's, or at
/// fresh ones.
#[test]
fn sampled_subjects_are_simulated_at_their_drawn_effects() {
    for kernel in [OptimizerKind::Nuts, OptimizerKind::MetropolisGibbs] {
        let sample = sample(kernel, true);
        let draws = sample.verified_draws(None).unwrap();
        let subjects = &sample.draws_artifact.header.subjects;
        let request = PosteriorPredictiveRequest {
            subjects: PredictiveSubjects::Sampled,
            thin: 4,
        };
        let report = predict(&sample, &simulation(true, false), &request, 1).unwrap();
        assert_eq!(report.simulation.provenance.replicates, 10);
        for record in &report.simulation.records {
            let picked = &report.replicate_draws[record.replicate];
            let draw = draws
                .iter()
                .find(|d| d.chain == picked.chain && d.draw == picked.draw)
                .unwrap();
            let index = subjects.iter().position(|s| *s == record.subject).unwrap();
            let eta = &draw.eta.as_ref().unwrap()[index];
            assert_eq!(&record.eta, eta, "{kernel:?}");
            let expected =
                (picked.natural[0] + eta[0]) + (picked.natural[1] + eta[1]) * record.time;
            assert!(close(record.prediction, expected), "{kernel:?} {record:?}");
        }
    }
}

/// Fails under: a simulation whose records move with the thread count.
#[test]
fn a_posterior_predictive_simulation_is_the_same_at_every_thread_count() {
    let sample = sample(OptimizerKind::Nuts, true);
    for subjects in [PredictiveSubjects::New, PredictiveSubjects::Sampled] {
        let request = PosteriorPredictiveRequest { subjects, thin: 3 };
        let one = predict(&sample, &simulation(true, true), &request, 1).unwrap();
        for threads in [2, 8] {
            let many = predict(&sample, &simulation(true, true), &request, threads).unwrap();
            assert_eq!(
                one.simulation.records, many.simulation.records,
                "{subjects:?}"
            );
            assert_eq!(one.replicate_draws, many.replicate_draws);
        }
    }
}

/// Fails under: draws read from bytes the sample does not record, or a sample whose draws were
/// moved out read as if it had none.
#[test]
fn draws_are_read_only_under_their_recorded_digest() {
    let mut sample = sample(OptimizerKind::MetropolisGibbs, false);
    let draws = sample.verified_draws(None).unwrap();
    let text = sample.take_draws_ndjson().unwrap().unwrap();
    assert_eq!(sample.verified_draws(Some(&text)).unwrap(), draws);
    let moved = sample.verified_draws(None).unwrap_err().to_string();
    assert!(moved.contains("moved to their artifact"), "{moved}");
    let tampered = text.replacen("\"draw\":3", "\"draw\":4", 1);
    let refused = sample
        .verified_draws(Some(&tampered))
        .unwrap_err()
        .to_string();
    assert!(refused.contains("not its draws"), "{refused}");
}

#[test]
fn what_a_posterior_predictive_simulation_cannot_read_is_refused_by_name() {
    let unretained = sample(OptimizerKind::MetropolisGibbs, false);
    let sampled = PosteriorPredictiveRequest {
        subjects: PredictiveSubjects::Sampled,
        thin: 1,
    };
    let error = predict(&unretained, &simulation(true, true), &sampled, 1)
        .unwrap_err()
        .to_string();
    assert!(error.contains("retain_latent"), "{error}");
    let zero = PosteriorPredictiveRequest {
        subjects: PredictiveSubjects::New,
        thin: 0,
    };
    let error = predict(&unretained, &simulation(true, true), &zero, 1)
        .unwrap_err()
        .to_string();
    assert!(error.contains("at least 1"), "{error}");
    let retained = sample(OptimizerKind::MetropolisGibbs, true);
    let error = predict(&retained, &simulation(false, true), &sampled, 1)
        .unwrap_err()
        .to_string();
    assert!(error.contains("drawn effects"), "{error}");
    // Other events than the sampled ones.
    let (_, other) = lmm_data(8);
    let draws = retained.verified_draws(None).unwrap();
    let error = posterior_predictive(
        &retained,
        &draws,
        &plan(LMM_MODEL),
        &other,
        &RuntimePolicy::default(),
        &simulation(true, true),
        &sampled,
        "hash",
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("events that were sampled"), "{error}");
}
