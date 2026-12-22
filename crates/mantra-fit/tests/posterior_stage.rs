//! The posterior-sampling stage (issue #304, `docs/posterior-sampling.md`): `nuts` and
//! `metropolis-gibbs` run as stages of the `BayesianJointContinuous` posterior, report summaries on
//! the chart and the natural scale with every diagnostic, record their draws under a digest, name
//! what unqualifies them, and refuse what they are not built for by name.

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
#[path = "support/linear_gaussian_posterior.rs"]
mod linear_gaussian_posterior;
use linear_gaussian::{lmm_data, plan, LMM_MODEL};

use mantra_fit::posterior_sampling::{
    ChainReport, OutputModel, PosteriorSampleResult, PosteriorSamplingPolicy, StartPolicy,
    POSTERIOR_DRAWS_SCHEMA,
};
use mantra_fit::stage::{fit_stage, StageResult};
use mantra_fit::{FitConfig, OptimizerKind, PopulationObjective};
use mantra_model::RuntimePolicy;
use mantra_types::math;
use serde_json::Value;

const SAMPLERS: [OptimizerKind; 2] = [OptimizerKind::Nuts, OptimizerKind::MetropolisGibbs];

fn rules() -> PosteriorSamplingPolicy {
    PosteriorSamplingPolicy {
        seed: 304,
        chains: 2,
        warmup: 30,
        draws: 20,
        ..PosteriorSamplingPolicy::default()
    }
}

fn config(rules: PosteriorSamplingPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::BayesianJointContinuous,
        population_prior: Some(Box::new(linear_gaussian_posterior::prior())),
        posterior_sampling: Some(rules),
        ..FitConfig::default()
    }
}

fn stage(kernel: OptimizerKind, rules: PosteriorSamplingPolicy) -> StageResult {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(10);
    fit_stage(
        "posterior",
        kernel,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config(rules),
    )
    .unwrap()
}

fn refusal(kernel: OptimizerKind, config: &FitConfig) -> String {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(10);
    fit_stage(
        "posterior",
        kernel,
        &plan,
        &population,
        &RuntimePolicy::default(),
        config,
    )
    .unwrap_err()
    .to_string()
}

/// Fails under: a sample reported as converged, summaries of the warm-up, a digest of anything but
/// the artifact's bytes, or a natural summary that is the chart's mapped.
#[test]
fn both_samplers_run_as_stages_and_record_their_draws_under_a_digest() {
    for kernel in SAMPLERS {
        let mut result = stage(kernel, rules());
        assert!(!result.header.converged, "{kernel:?}");
        assert!(result
            .header
            .terminal_reason
            .starts_with("schedule_completed"));
        assert_eq!(result.header.objective_name, "BayesianJointContinuous");
        let standing = result.header.standing.objective;
        let sample: &mut PosteriorSampleResult = result.posterior_sample_mut().unwrap();
        assert_eq!(sample.optimizer, kernel.name());
        assert_eq!(sample.parameters.len(), 6);
        assert_eq!(sample.coordinates.len(), 6);
        // A, B, SIGMA_ADD and the three Omega cells.
        assert_eq!(sample.natural.len(), 6);
        for summary in &sample.coordinates {
            assert_eq!(summary.draws, 40, "{}", summary.name);
            assert!(summary.q05 <= summary.q50 && summary.q50 <= summary.q95);
        }
        // SIGMA_ADD's natural draws are the chart's exponentiated, one by one: its natural mean is
        // the mean of exp, which exceeds exp of the chart mean (Jensen).
        let sigma_chart = &sample.coordinates[2];
        let sigma = &sample.natural[2].summary;
        assert_eq!(sigma.name, "SIGMA_ADD");
        assert!(sigma.mean > math::exp(sigma_chart.mean));
        // Quantiles of a monotone map agree with the mapped quantiles up to the interpolation
        // between the two middle draws (40 draws: an even count).
        assert!((sigma.q50 / math::exp(sigma_chart.q50) - 1.0).abs() < 0.05);
        let names: Vec<&str> = sample.potential.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            names,
            ["likelihood", "latent", "prior", "jacobian", "total"]
        );
        assert_eq!(standing, Some(sample.posterior_mean_observation_term));
        let record = sample.draws_artifact.clone();
        assert_eq!(record.rows, 40);
        let text = sample.take_draws_ndjson().unwrap().unwrap();
        assert!(sample.draws.is_none());
        let lines: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines.len(), 41);
        assert_eq!(
            lines[0]["stream_header"]["schema_version"],
            POSTERIOR_DRAWS_SCHEMA
        );
        assert_eq!(lines[1]["chain"], 0);
        assert_eq!(lines[21]["chain"], 1);
        assert_eq!(lines[1]["population"].as_array().unwrap().len(), 6);
        assert!(lines[1].get("eta").is_none());
        // Taken once: the record still names the digest, and there is nothing left to take.
        assert!(sample.take_draws_ndjson().unwrap().is_none());
        assert_eq!(record.sha256.len(), 64);
    }
}

/// Warm-up only chooses a step size, a metric and walk scales, and either kernel keeps the target
/// at any choice, so a failure there cannot reach a retained draw (owner decision at gate GB).
/// From an intercept of 0.4, where a step or proposal below zero has no prediction, both samplers
/// fail in warm-up and move away from zero before sampling.
///
/// Fails under: a warm-up failure (or the step-size heuristic's) that unqualifies the sample, a
/// warm-up failure left unreported, or one counted as a sampling failure.
#[test]
fn failures_in_warm_up_are_reported_and_do_not_unqualify() {
    let base = plan(LMM_MODEL);
    let mut coordinates = base.free_fixed_coordinates();
    coordinates[0] = 0.4;
    let near_zero = base.with_free_fixed_coordinates(&coordinates).unwrap();
    let (_, population) = lmm_data(10);
    for kernel in SAMPLERS {
        let result = fit_stage(
            "posterior",
            kernel,
            &near_zero,
            &population,
            &RuntimePolicy::default(),
            &config(PosteriorSamplingPolicy {
                warmup: 50,
                ..rules()
            }),
        )
        .unwrap();
        let sample = result.posterior_sample().unwrap();
        let counts = &sample.counts;
        let in_warmup = counts.warmup_failed_transitions + counts.warmup_failed_proposals;
        let heuristic = sample.chains.iter().any(|c| {
            matches!(c, ChainReport::Nuts { heuristic_failures, .. } if !heuristic_failures.is_empty())
        });
        assert!(
            in_warmup > 0 || heuristic,
            "{kernel:?}: nothing failed in warm-up"
        );
        assert_eq!(
            counts.failed_transitions + counts.failed_proposals,
            0,
            "{kernel:?}"
        );
        assert!(
            sample
                .qualification
                .reasons
                .iter()
                .all(|why| !why.contains("failed")
                    && !why.contains("heuristic")
                    && !why.contains("could not be evaluated")),
            "{kernel:?}: {:?}",
            sample.qualification.reasons
        );
        assert!(
            sample
                .boundary_diagnostics
                .iter()
                .any(|line| line.contains("warm-up only")),
            "{kernel:?}: {:?}",
            sample.boundary_diagnostics
        );
    }
}

/// Fails under: qualifying a run whose chains have too few effective draws, or reporting the
/// reasons without naming the coordinate.
#[test]
fn a_short_run_is_unqualified_and_says_why() {
    for kernel in SAMPLERS {
        let result = stage(kernel, rules());
        let sample = result.posterior_sample().unwrap();
        assert!(!sample.qualified(), "{kernel:?}");
        assert!(sample
            .qualification
            .reasons
            .iter()
            .any(|why| why.contains("ESS of") && why.contains("below 200")));
        assert_eq!(
            result.header.terminal_reason,
            "schedule_completed_unqualified"
        );
    }
}

#[test]
fn each_chain_reports_its_sampler_s_own_statistics() {
    let nuts = stage(OptimizerKind::Nuts, rules());
    let sample = nuts.posterior_sample().unwrap();
    assert_eq!(sample.counts.cost_kind, "gradient");
    assert!(sample.counts.sampling_subject_passes > 0);
    for report in &sample.chains {
        match report {
            ChainReport::Nuts {
                warmup, sampling, ..
            } => {
                assert_eq!(warmup.transitions, 30);
                assert_eq!(sampling.transitions, 20);
            }
            other => panic!("{other:?}"),
        }
    }
    let gibbs = stage(OptimizerKind::MetropolisGibbs, rules());
    let sample = gibbs.posterior_sample().unwrap();
    assert_eq!(sample.counts.cost_kind, "value");
    for report in &sample.chains {
        match report {
            ChainReport::MetropolisGibbs { sampling, .. } => {
                assert!(sampling.subjects.iter().any(|k| k.proposed > 0));
            }
            other => panic!("{other:?}"),
        }
    }
}

/// Fails under: an output model that is a summary without a declaration, or a declared one that
/// is not the summary it names.
#[test]
fn a_posterior_summary_is_the_output_model_only_where_declared() {
    let plan = plan(LMM_MODEL);
    let a = |model: &mantra_model::ScientificModel| {
        model
            .parameters
            .iter()
            .find(|parameter| parameter.id.0 == "A")
            .unwrap()
            .value
    };
    let start = stage(OptimizerKind::MetropolisGibbs, rules());
    assert_eq!(a(&start.header.model), a(&plan.model));
    for (declared, read) in [
        (OutputModel::PosteriorMedian, 0usize),
        (OutputModel::PosteriorMean, 1),
    ] {
        let result = stage(
            OptimizerKind::MetropolisGibbs,
            PosteriorSamplingPolicy {
                output_model: declared,
                ..rules()
            },
        );
        let sample = result.posterior_sample().unwrap();
        let summary = &sample.coordinates[0];
        let expected = if read == 0 { summary.q50 } else { summary.mean };
        assert_eq!(a(&result.header.model), expected);
        assert!(sample
            .boundary_diagnostics
            .iter()
            .any(|line| line.contains("declared as a summary")));
    }
}

/// Fails under: retained effects in the wrong basis (NUTS keeps `w`; the artifact lists
/// `eta = B(c) w`), or a subject missing from a draw.
#[test]
fn retained_effects_are_every_subject_s_eta_in_the_artifact() {
    for kernel in SAMPLERS {
        let mut result = stage(
            kernel,
            PosteriorSamplingPolicy {
                retain_latent: true,
                ..rules()
            },
        );
        let sample = result.posterior_sample_mut().unwrap();
        assert_eq!(sample.draws_artifact.header.effects, ["ETA_A", "ETA_B"]);
        assert_eq!(sample.draws_artifact.header.subjects.len(), 10);
        let draws = sample.draws.as_ref().unwrap();
        for draw in draws {
            let eta = draw.eta.as_ref().unwrap();
            assert_eq!(eta.len(), 10);
            assert!(eta.iter().all(|e| e.len() == 2));
        }
        // The data put each subject's intercept near 10 + its own shift: the effects average
        // near zero only in eta, never in w scaled by an Omega of order one.
        let mean_shift: f64 = draws
            .iter()
            .flat_map(|draw| draw.eta.as_ref().unwrap().iter().map(|e| e[0]))
            .map(f64::abs)
            .sum::<f64>()
            / (draws.len() * 10) as f64;
        assert!(
            mean_shift > 0.05 && mean_shift < 5.0,
            "{kernel:?}: {mean_shift}"
        );
    }
}

#[test]
fn prior_starts_draw_each_chain_from_the_prior() {
    for kernel in SAMPLERS {
        let result = stage(
            kernel,
            PosteriorSamplingPolicy {
                start: StartPolicy::Prior,
                ..rules()
            },
        );
        let sample = result.posterior_sample().unwrap();
        assert_eq!(sample.start.policy, StartPolicy::Prior);
        assert!(sample.start.subjects_at_prior_mean.is_empty());
    }
}

#[test]
fn what_a_sampler_is_not_built_for_is_refused_by_name() {
    let no_prior = FitConfig {
        population_prior: None,
        ..config(rules())
    };
    assert!(refusal(OptimizerKind::Nuts, &no_prior).contains("--population-prior"));
    let wrong_settings = config(PosteriorSamplingPolicy {
        metropolis_gibbs: Some(Default::default()),
        ..rules()
    });
    assert!(refusal(OptimizerKind::Nuts, &wrong_settings)
        .contains("read only by the metropolis-gibbs sampler"));
    let undeclared = FitConfig {
        population_objective: PopulationObjective::MarginalIntegral,
        ..config(rules())
    };
    assert!(
        refusal(OptimizerKind::MetropolisGibbs, &undeclared).contains("bayesian-joint-continuous")
    );
    let elsewhere = FitConfig {
        posterior_sampling: Some(rules()),
        ..FitConfig::default()
    };
    assert!(refusal(OptimizerKind::Rtr, &elsewhere).contains("posterior_sampling rules"));
    let one_draw = config(PosteriorSamplingPolicy {
        draws: 2,
        ..rules()
    });
    assert!(refusal(OptimizerKind::Nuts, &one_draw).contains("at least 4"));
}
