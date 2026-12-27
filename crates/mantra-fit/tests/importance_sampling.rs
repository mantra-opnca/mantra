//! Issue #54: the importance-sampling evaluation of the marginal likelihood.

#![allow(clippy::needless_range_loop)]

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
use linear_gaussian::{lmm_data, plan, point_of, root, LMM_MODEL};

use mantra_engine::importance_sampling::ImportanceProposal;
use mantra_fit::pipeline::{
    run_pipeline, ContinuationPolicy, PipelineRequest, StageFailurePolicy, StageRequest,
    FIT_PIPELINE_REQUEST_SCHEMA,
};
use mantra_fit::{
    evaluate_importance_sampling, FitConfig, ImportanceSamplingPolicy, OptimizerKind,
    PopulationObjective, SaemPolicy,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_reference::em::reference_linear_gaussian_marginal_score;

fn config(rules: ImportanceSamplingPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(rules),
        ..FitConfig::default()
    }
}

fn threads(count: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(count),
        ..RuntimePolicy::default()
    }
}

#[test]
fn with_the_exact_posterior_as_the_proposal_every_weight_is_the_marginal_likelihood() {
    // On a linear-Gaussian model the conditional distribution is the Gaussian at the mode with
    // the inverse conditional Hessian as its covariance, so a normal proposal there is the
    // posterior itself: every weight is `f / q = L_i`, the estimate is the exact marginal
    // likelihood to rounding, and the effective sample size is the number of draws. A weight
    // with a wrong normalization (the prior's, the proposal's Jacobian) fails here by a constant.
    let plan = plan(LMM_MODEL);
    let (reference, population) = lmm_data(20);
    let rules = ImportanceSamplingPolicy {
        draws: 50,
        proposal: ImportanceProposal::Normal,
        minimum_effective_sample_size: 49.0,
        ..ImportanceSamplingPolicy::default()
    };
    let result = evaluate_importance_sampling(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config(rules),
    )
    .unwrap();
    let point = point_of(&serde_json::to_value(&plan.model).unwrap());
    let (loglik, ..) = reference_linear_gaussian_marginal_score(&reference, &point);
    assert!(
        (result.objective + loglik).abs() < 1e-7 * loglik.abs(),
        "{} against {}",
        result.objective,
        -loglik
    );
    assert_eq!(result.objective_name, "ImportanceSamplingContinuous");
    assert_eq!(result.proposal_evaluator, "LaplaceContinuous");
    assert!(result.qualified, "{:?}", result.unqualified);
    assert!(result.standard_error < 1e-6, "{}", result.standard_error);
    for subject in &result.subjects {
        assert!((subject.estimate.effective_sample_size - 50.0).abs() < 1e-6);
        // Laplace is exact here too: the two terms are the same number.
        assert!(
            (subject.negative_log_likelihood - subject.laplace_negative_log_likelihood.unwrap())
                .abs()
                < 1e-7
        );
    }
    assert!(!result.converged && result.stop == "evaluation_only");
    // The model is the one given: no parameter moved.
    assert_eq!(result.model, plan.model);
}

#[test]
fn a_student_t_proposal_estimates_the_exact_value_within_its_reported_error() {
    let plan = plan(LMM_MODEL);
    let (reference, population) = lmm_data(20);
    let point = point_of(&serde_json::to_value(&plan.model).unwrap());
    let (loglik, ..) = reference_linear_gaussian_marginal_score(&reference, &point);
    let mut worst: f64 = 0.0;
    for seed in 1..=5u64 {
        let rules = ImportanceSamplingPolicy {
            seed,
            draws: 2000,
            ..ImportanceSamplingPolicy::default()
        };
        let result = evaluate_importance_sampling(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &config(rules),
        )
        .unwrap();
        assert!(result.qualified, "{:?}", result.unqualified);
        assert!(result.standard_error > 0.0 && result.standard_error < 0.05);
        assert!(result.expected_bias < result.standard_error);
        let z = (result.objective + loglik) / result.standard_error;
        worst = worst.max(z.abs());
        // The weights are bounded (the proposal's tails are heavier than the integrand's), so
        // the effective sample size is a large share of the draws.
        assert!(result.smallest_effective_sample_size > 1000.0);
    }
    assert!(worst < 4.0, "{worst} standard errors from the exact value");
}

#[test]
fn the_evaluation_is_bitwise_the_same_at_every_thread_count_and_a_function_of_its_seed() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(12);
    let run = |count: usize, seed: u64| {
        let rules = ImportanceSamplingPolicy {
            seed,
            draws: 100,
            minimum_effective_sample_size: 1.0,
            ..ImportanceSamplingPolicy::default()
        };
        let result =
            evaluate_importance_sampling(&plan, &population, &threads(count), &config(rules))
                .unwrap();
        let mut value = serde_json::to_value(&result).unwrap();
        value.as_object_mut().unwrap().remove("execution");
        serde_json::to_string(&value).unwrap()
    };
    let one = run(1, 5);
    assert_eq!(one, run(2, 5));
    assert_eq!(one, run(8, 5));
    assert_ne!(one, run(1, 6));
}

#[test]
fn a_thin_or_failed_estimate_is_reported_and_never_qualified() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(8);
    let policy = RuntimePolicy::default();
    // A proposal a twentieth of the posterior's width covers almost none of it: the weights are
    // dominated by a few draws, and the rule says so by name.
    let narrow = ImportanceSamplingPolicy {
        draws: 400,
        proposal: ImportanceProposal::Normal,
        proposal_scale: 0.05,
        ..ImportanceSamplingPolicy::default()
    };
    let result =
        evaluate_importance_sampling(&plan, &population, &policy, &config(narrow)).unwrap();
    assert!(!result.qualified);
    assert!(result.smallest_effective_sample_size < 100.0);
    assert!(result
        .unqualified
        .iter()
        .any(|why| why.contains("effective sample size below 100")));
    assert!(result
        .boundary_diagnostics
        .iter()
        .any(|line| line.contains("is not qualified")));
    // A proposal thirty times too wide reaches individual parameters the model has no
    // prediction at (a negative initial amount): those draws fail numerically, are counted, stay
    // in the denominator, and unqualify the estimate.
    let wide = ImportanceSamplingPolicy {
        draws: 400,
        proposal_scale: 30.0,
        minimum_effective_sample_size: 1.0,
        ..ImportanceSamplingPolicy::default()
    };
    let result = evaluate_importance_sampling(&plan, &population, &policy, &config(wide)).unwrap();
    assert!(result.failed_draws > 0);
    assert!(result.finite_accepted_point && result.objective.is_finite());
    assert!(!result.qualified);
    assert!(result
        .unqualified
        .iter()
        .any(|why| why.contains("draws failed numerically")));
    let failed = result
        .subjects
        .iter()
        .find(|s| s.estimate.failed_draws > 0)
        .unwrap();
    assert_eq!(failed.estimate.draws, 400);
    assert!(failed
        .estimate
        .first_failure
        .as_ref()
        .unwrap()
        .contains("initial amount"));
}

/// An evaluation estimates nothing, so a sample smaller than Omega's coordinates (one held-out
/// subject against three) is scored: its value is its subjects' own terms in the whole sample.
#[test]
fn a_sample_smaller_than_omega_is_scored() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(6);
    let mut one = population.clone();
    one.subjects.truncate(1);
    let score = |population| {
        let rules = config(ImportanceSamplingPolicy::default());
        evaluate_importance_sampling(&plan, population, &RuntimePolicy::default(), &rules).unwrap()
    };
    let (alone, whole) = (score(&one), score(&population));
    assert_eq!(alone.subjects.len(), 1);
    assert_eq!(alone.subjects[0], whole.subjects[0]);
    assert!(alone.failures.is_empty() && alone.objective.is_finite());
}

#[test]
fn the_rules_are_validated_and_the_stage_moves_no_parameter() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(6);
    let policy = RuntimePolicy::default();
    let refused = |rules: ImportanceSamplingPolicy| {
        evaluate_importance_sampling(&plan, &population, &policy, &config(rules))
            .unwrap_err()
            .to_string()
    };
    let message = refused(ImportanceSamplingPolicy {
        population_updates: 3,
        ..ImportanceSamplingPolicy::default()
    });
    assert!(message.contains("issue #304"), "{message}");
    assert!(refused(ImportanceSamplingPolicy {
        draws: 1,
        ..ImportanceSamplingPolicy::default()
    })
    .contains("at least two draws"));
    assert!(refused(ImportanceSamplingPolicy {
        proposal: ImportanceProposal::StudentT {
            degrees_of_freedom: 1.5
        },
        ..ImportanceSamplingPolicy::default()
    })
    .contains("more than two degrees of freedom"));
    assert!(refused(ImportanceSamplingPolicy {
        minimum_effective_sample_size: 5000.0,
        ..ImportanceSamplingPolicy::default()
    })
    .contains("minimum_effective_sample_size"));
    // The objective must be declared; a marginal fit does not read the rules; and the stage is
    // not a marginal fit.
    let undeclared = FitConfig {
        importance_sampling: Some(ImportanceSamplingPolicy::default()),
        ..FitConfig::default()
    };
    let message = evaluate_importance_sampling(&plan, &population, &policy, &undeclared)
        .unwrap_err()
        .to_string();
    assert!(message.contains("declare it"), "{message}");
    let message = mantra_fit::fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &policy,
        &undeclared,
    )
    .unwrap_err()
    .to_string();
    assert!(
        message.contains("importance_sampling rules are read only"),
        "{message}"
    );
    let message = mantra_fit::fit_with_optimizer(
        OptimizerKind::ImportanceSampling,
        &plan,
        &population,
        &policy,
        &config(ImportanceSamplingPolicy::default()),
    )
    .unwrap_err()
    .to_string();
    assert!(message.contains("stage result"), "{message}");
}

#[test]
fn a_pipeline_evaluates_the_marginal_likelihood_at_the_saem_stage_estimates() {
    // The standard pair: SAEM estimates and computes no marginal likelihood; the
    // importance-sampling stage evaluates one at SAEM's estimates and moves nothing.
    let package: ModelPackage = load_model_package(&std::fs::read(root().join(LMM_MODEL)).unwrap())
        .unwrap()
        .package;
    let (reference, population) = lmm_data(20);
    let stage =
        |id: &str, optimizer: OptimizerKind, config: FitConfig, from: Option<&str>| StageRequest {
            id: id.into(),
            optimizer,
            config,
            from: from.map(str::to_string),
            on_failure: StageFailurePolicy::Stop,
            continuation: ContinuationPolicy::AllowFiniteSeed,
            transfer: Default::default(),
            latent_seed: Default::default(),
            latent_structure: Default::default(),
        };
    let saem = FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        saem: Some(SaemPolicy {
            adaptation_iterations: 10,
            burn_in_iterations: 20,
            accumulation_iterations: 20,
            ..SaemPolicy::default()
        }),
        ..FitConfig::default()
    };
    let importance = config(ImportanceSamplingPolicy {
        draws: 500,
        ..ImportanceSamplingPolicy::default()
    });
    let result = run_pipeline(
        &package,
        &population,
        &RuntimePolicy::default(),
        &PipelineRequest {
            schema_version: FIT_PIPELINE_REQUEST_SCHEMA.into(),
            stages: vec![
                stage("saem", OptimizerKind::Saem, saem, None),
                stage(
                    "importance",
                    OptimizerKind::ImportanceSampling,
                    importance,
                    Some("saem"),
                ),
            ],
        },
        &|p: &ModelPackage| p.compile(),
    )
    .unwrap();
    assert_eq!(result.ran, 2);
    // Neither stage is a converged marginal fit, so the pipeline names no authoritative fit.
    assert_eq!(result.authoritative_stage, None);
    let saem = result.stage("saem").unwrap().saem().unwrap().clone();
    let evaluation = result
        .stage("importance")
        .unwrap()
        .importance_evaluation()
        .unwrap()
        .clone();
    // Evaluated at SAEM's estimates, where the exact value is closed form here.
    let point = point_of(&serde_json::to_value(&saem.model).unwrap());
    let evaluated = point_of(&serde_json::to_value(&evaluation.model).unwrap());
    for a in 0..2 {
        assert!((point.theta[a] - evaluated.theta[a]).abs() < 1e-12);
        for b in 0..2 {
            assert!((point.omega[a][b] - evaluated.omega[a][b]).abs() < 1e-12);
        }
    }
    assert!((point.sigma2 - evaluated.sigma2).abs() < 1e-12);
    let (loglik, ..) = reference_linear_gaussian_marginal_score(&reference, &point);
    assert!(
        (evaluation.objective + loglik).abs() < 4.0 * evaluation.standard_error + 1e-6,
        "{} against {} (standard error {})",
        evaluation.objective,
        -loglik,
        evaluation.standard_error
    );
    assert!(evaluation.qualified);
    // And the same number as the SAEM stage's own one Laplace evaluation, exact on this model.
    let at_the_iterate = saem.objective.unwrap();
    assert!((evaluation.laplace_objective - at_the_iterate).abs() < 1e-9 * at_the_iterate.abs());
}

/// Issue #304: the diagnostics an effective sample size cannot give are off unless asked for,
/// and on a linear-Gaussian model, where a t proposal at the mode covers the posterior, the
/// Pareto `k` sits below its threshold and both probes agree with the estimate within their
/// errors.
#[test]
fn the_diagnostics_are_opt_in_and_agree_where_the_proposal_covers_the_integrand() {
    use mantra_fit::{ImportanceDiagnosticsRequest, ProbeOutcome, TailProbe};
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(12);
    let plain = ImportanceSamplingPolicy {
        draws: 400,
        ..ImportanceSamplingPolicy::default()
    };
    let without = evaluate_importance_sampling(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config(plain.clone()),
    )
    .unwrap();
    let bytes = serde_json::to_string(&without).unwrap();
    assert!(without.diagnostics.is_none() && !bytes.contains("\"diagnostics\""));
    assert!(!bytes.contains("pareto_k") && !bytes.contains("population_prior"));

    let asked = ImportanceSamplingPolicy {
        diagnostics: ImportanceDiagnosticsRequest {
            pareto_k: true,
            tail_probe: Some(TailProbe {
                degrees_of_freedom: 3.0,
            }),
            mode_probe: true,
        },
        ..plain
    };
    let with = evaluate_importance_sampling(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config(asked),
    )
    .unwrap();
    // The estimate itself is the same draws, so the same bits.
    assert_eq!(with.objective.to_bits(), without.objective.to_bits());
    let summary = with.diagnostics.as_ref().unwrap();
    let threshold = summary.pareto_k_threshold.unwrap();
    assert!((threshold - (1.0 - 1.0 / mantra_types::math::log10(400.0))).abs() < 1e-15);
    assert!(summary.largest_pareto_k.unwrap() < threshold, "{summary:?}");
    assert!(summary.subjects_above_pareto_threshold.is_empty());
    for probe in [&summary.tail_probe, &summary.mode_probe] {
        let probe = probe.as_ref().unwrap();
        assert!(probe.failed_subjects.is_empty());
        assert!(
            probe.subjects_beyond_four_standard_errors.is_empty(),
            "{probe:?}"
        );
        assert!(probe.objective_difference.abs() < 4.0 * probe.standard_error);
        assert!(probe.standard_error > 0.0);
    }
    for subject in &with.subjects {
        let found = subject.diagnostics.as_ref().unwrap();
        assert!(found.pareto_k.is_some());
        for probe in [&found.tail_probe, &found.mode_probe] {
            assert!(matches!(probe, Some(ProbeOutcome::Estimated { .. })));
        }
    }
    // A probe that is not heavier than the proposal is refused before anything runs.
    let lighter = ImportanceSamplingPolicy {
        diagnostics: ImportanceDiagnosticsRequest {
            tail_probe: Some(TailProbe {
                degrees_of_freedom: 6.0,
            }),
            ..ImportanceDiagnosticsRequest::default()
        },
        ..ImportanceSamplingPolicy::default()
    };
    let refused = evaluate_importance_sampling(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config(lighter),
    )
    .unwrap_err()
    .to_string();
    assert!(refused.contains("tail_probe"), "{refused}");
}

/// A normal proposal far narrower than the posterior has weights with a heavy right tail: the
/// Pareto `k` says so, and names the subjects, where the estimate alone would not.
#[test]
fn a_proposal_narrower_than_the_integrand_is_named_by_its_pareto_k() {
    use mantra_fit::ImportanceDiagnosticsRequest;
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(6);
    let narrow = ImportanceSamplingPolicy {
        draws: 1000,
        proposal: ImportanceProposal::Normal,
        proposal_scale: 0.3,
        diagnostics: ImportanceDiagnosticsRequest {
            pareto_k: true,
            ..ImportanceDiagnosticsRequest::default()
        },
        ..ImportanceSamplingPolicy::default()
    };
    let result = evaluate_importance_sampling(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config(narrow),
    )
    .unwrap();
    // Most subjects are named (the covering proposal of the test above names none), and the
    // worst tail is past the point where the weights have no variance (`k > 0.5`) and past the
    // threshold.
    let summary = result.diagnostics.unwrap();
    assert!(
        2 * summary.subjects_above_pareto_threshold.len() > population.subjects.len(),
        "{summary:?}"
    );
    assert!(summary.largest_pareto_k.unwrap() > 0.7);
}

/// A population prior is read as an added term at the point evaluated: the objective is the
/// estimate plus the prior's negative log density, named `map(ImportanceSamplingContinuous)`, and
/// the estimate itself is unchanged.
#[test]
fn a_population_prior_adds_its_value_at_the_point_evaluated() {
    use mantra_fit::population_prior::{population_prior_value, PopulationPriorDocument};
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(8);
    let rules = ImportanceSamplingPolicy {
        draws: 200,
        ..ImportanceSamplingPolicy::default()
    };
    let document: PopulationPriorDocument = serde_json::from_value(serde_json::json!({
        "schema_version": "mantra.population-prior/v1alpha1",
        "factors": [{"kind": "multivariate_normal", "parameters": ["A", "B"],
                     "measure": "natural", "mean": [9.0, 0.6],
                     "covariance": [[4.0, 0.0], [0.0, 0.25]]}]
    }))
    .unwrap();
    let plain = evaluate_importance_sampling(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config(rules.clone()),
    )
    .unwrap();
    let informed = evaluate_importance_sampling(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &FitConfig {
            population_prior: Some(Box::new(document.clone())),
            ..config(rules)
        },
    )
    .unwrap();
    let expected = population_prior_value(&document, &plan).unwrap();
    let record = informed.population_prior.as_ref().unwrap();
    assert_eq!(record.objective, "map(ImportanceSamplingContinuous)");
    assert_eq!(
        record.components.likelihood.to_bits(),
        plain.objective.to_bits()
    );
    assert!((record.components.population_prior - expected).abs() < 1e-12);
    assert_eq!(
        informed.objective.to_bits(),
        record.components.total.to_bits()
    );
    assert_eq!(informed.objective_name, "ImportanceSamplingContinuous");
    assert_eq!(
        informed.laplace_objective.to_bits(),
        plain.laplace_objective.to_bits()
    );
}
