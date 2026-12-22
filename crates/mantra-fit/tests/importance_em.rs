//! Issue #304: the importance-sampling EM stage.
//!
//! On a linear-Gaussian model the exact maximum-likelihood estimate is known (the reference EM
//! run to its fixed point, `mantra-reference`'s `em.rs`), so the stage's estimate has a target
//! that owes nothing to its algorithm; the ascent rule, the proposal policies, the refusals,
//! the stage's place in a pipeline and a run resumed from its checkpoint are held here too.

#![allow(clippy::needless_range_loop)]

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
use linear_gaussian::{lmm_data, plan, point_of, population, root, LMM_MODEL};

use mantra_engine::importance_sampling::ImportanceProposal;
use mantra_fit::checkpointing::Checkpointing;
use mantra_fit::pipeline::{
    run_pipeline, ContinuationPolicy, PipelineRequest, StageFailurePolicy, StageRequest,
    FIT_PIPELINE_REQUEST_SCHEMA,
};
use mantra_fit::{
    fit_importance_em, AscentRule, ConditionalMaximizationMethod, FailedSubjectPolicy, FitConfig,
    ImportanceEmFitResult, ImportanceEmPolicy, ImportanceEmStop, ImportanceSamplingPolicy,
    OptimizerKind, PopulationObjective, ProposalPolicy, SaemPolicy,
};
use mantra_jobs::Checkpoint;
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_reference::em::{reference_linear_gaussian_em_step, LinearGaussianPoint};

fn config(rules: ImportanceEmPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingEm,
        importance_em: Some(rules),
        ..FitConfig::default()
    }
}

fn final_evaluation(draws: usize) -> ImportanceSamplingPolicy {
    ImportanceSamplingPolicy {
        draws,
        minimum_effective_sample_size: 10.0,
        ..ImportanceSamplingPolicy::default()
    }
}

/// The exact maximum-likelihood estimate: the reference EM run to its fixed point.
fn exact_mle(
    reference: &[mantra_reference::em::LinearGaussianSubject],
    start: &LinearGaussianPoint,
) -> LinearGaussianPoint {
    let mut point = start.clone();
    for _ in 0..5000 {
        point = reference_linear_gaussian_em_step(reference, &point);
    }
    point
}

/// The largest difference, in each parameter's own scale (an effect's standard deviation for a
/// mean, the variances' geometric mean for an Omega cell, relative for sigma squared).
fn worst_difference(a: &LinearGaussianPoint, b: &LinearGaussianPoint) -> f64 {
    let mut worst: f64 = 0.0;
    for (k, (x, y)) in a.theta.iter().zip(&b.theta).enumerate() {
        worst = worst.max((x - y).abs() / b.omega[k][k].sqrt());
    }
    for i in 0..2 {
        for j in 0..2 {
            let scale = (b.omega[i][i] * b.omega[j][j]).sqrt();
            worst = worst.max((a.omega[i][j] - b.omega[i][j]).abs() / scale);
        }
    }
    worst.max((a.sigma2 - b.sigma2).abs() / b.sigma2)
}

fn fitted(result: &ImportanceEmFitResult) -> LinearGaussianPoint {
    point_of(&serde_json::to_value(&result.model).unwrap())
}

fn run(rules: ImportanceEmPolicy, subjects: usize) -> (ImportanceEmFitResult, LinearGaussianPoint) {
    let plan = plan(LMM_MODEL);
    let (reference, population) = lmm_data(subjects);
    let start = point_of(&serde_json::to_value(&plan.model).unwrap());
    let mle = exact_mle(&reference, &start);
    let result = fit_importance_em(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config(rules),
    )
    .unwrap();
    (result, mle)
}

/// The first-order conditional maximization descends the trust region's own surrogate (issue
/// #177): on the same draws both start one M-step at the same value and take the same decrease, to
/// the few percent a network's flat directions leave either short of its minimum.
#[test]
fn a_first_order_conditional_maximization_takes_the_trust_region_s_decrease() {
    let plan = plan("fixtures/neural_covariate.model.json");
    let population = population("fixtures/neural_covariate.events.json");
    let step = |method, steps| {
        let rules = ImportanceEmPolicy {
            draws: 40,
            ascent: AscentRule {
                maximum_draws: 40,
                ..AscentRule::default()
            },
            iterations: 1,
            conditional_maximization: method,
            conditional_maximization_steps: steps,
            final_evaluation: final_evaluation(50),
            ..ImportanceEmPolicy::default()
        };
        fit_importance_em(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &config(rules),
        )
        .unwrap()
    };
    let newton = step(ConditionalMaximizationMethod::TrustRegion, 40);
    let first = step(ConditionalMaximizationMethod::FirstOrder, 600);
    let (a, b) = (&newton.iterations[0], &first.iterations[0]);
    eprintln!(
        "{:?} {:?} {:?}",
        a.surrogate_before, a.surrogate_after, b.surrogate_after
    );
    let (start, end) = (a.surrogate_before.unwrap(), a.surrogate_after.unwrap());
    assert!((b.surrogate_before.unwrap() - start).abs() < 1e-9 * start.abs());
    assert!(
        start - end > 1e-2,
        "the step must move something: {start} to {end}"
    );
    assert!(
        b.surrogate_after.unwrap() - end < 0.03 * (start - end),
        "{:?} against {end}",
        b.surrogate_after
    );
}

#[test]
fn on_a_linear_gaussian_model_the_stage_reaches_the_exact_maximum_likelihood_estimate() {
    let rules = ImportanceEmPolicy {
        draws: 300,
        iterations: 60,
        conditional_maximization_steps: 10,
        final_evaluation: final_evaluation(300),
        ..ImportanceEmPolicy::default()
    };
    let (result, mle) = run(rules, 30);
    let worst = worst_difference(&fitted(&result), &mle);
    eprintln!(
        "worst {worst:e}; stop {:?}; iterations {}; draws {}",
        result.stop,
        result.iterations.len(),
        result.draws_evaluated
    );
    // Monte Carlo error only: the exact estimate's own standard errors are an order of magnitude
    // larger (a mean's is its effect's standard deviation over sqrt(30), 0.18 in these units).
    assert!(
        worst < 0.03,
        "{:?} against {mle:?}: {worst}",
        fitted(&result)
    );
    assert_eq!(result.objective_name, "ImportanceSamplingEm");
    assert_eq!(result.evaluator, "ImportanceSamplingContinuous");
    assert_eq!(result.optimizer, "importance-em");
    // The objective is the final evaluation's, on its own streams, and nothing else.
    assert_eq!(
        result.objective.to_bits(),
        result.final_evaluation.objective.to_bits()
    );
    assert!(result.finite_accepted_point);
    // Every accepted iterate was accepted by its last ascent, whose lower bound was positive;
    // every refused ascent's was not.
    for iteration in result.iterations.iter().filter(|i| i.accepted) {
        let last = iteration.ascents.last().unwrap();
        assert!(last.accepted && last.lower_bound > 0.0);
        for refused in &iteration.ascents[..iteration.ascents.len() - 1] {
            assert!(!refused.accepted && refused.lower_bound <= 0.0);
        }
    }
    assert!(matches!(
        result.stop,
        ImportanceEmStop::Stationary | ImportanceEmStop::Budget | ImportanceEmStop::DrawBudget
    ));
    assert_eq!(
        result.converged,
        result.stop == ImportanceEmStop::Stationary
    );
}

#[test]
fn an_unresolved_step_grows_the_sample_by_appending_and_the_next_start_is_sized_for_it() {
    // A strict acceptance level and a loose type-2 level keep the starting sample small, so the
    // steps near the estimate are lost in Monte Carlo error and the rule must append draws before
    // it accepts one. (At the defaults the next start is sized ahead of need and no step appends.)
    let ascent = AscentRule {
        alpha: 0.05,
        beta: 0.45,
        maximum_draws: 2000,
        ..AscentRule::default()
    };
    let rules = ImportanceEmPolicy {
        draws: 12,
        iterations: 25,
        ascent,
        final_evaluation: final_evaluation(100),
        ..ImportanceEmPolicy::default()
    };
    let (result, _) = run(rules, 12);
    let grown: Vec<_> = result
        .iterations
        .iter()
        .filter(|i| i.ascents.len() > 1)
        .collect();
    assert!(!grown.is_empty(), "no step needed a larger sample");
    for iteration in &grown {
        for pair in iteration.ascents.windows(2) {
            let m = pair[0].draws_per_subject;
            assert_eq!(pair[1].draws_per_subject, m + m.div_ceil(3));
        }
    }
    // Their equation 15, exactly: the next start covers the accepted step at type-2 error beta,
    // never below this iterate's start nor above the declared largest sample.
    let quantile = mantra_engine::diagnostics::standard_normal_quantile;
    let z = quantile(1.0 - ascent.alpha) + quantile(1.0 - ascent.beta);
    let mut start = 12;
    for iteration in result.iterations.iter().filter(|i| i.accepted) {
        assert_eq!(iteration.ascents[0].draws_per_subject, start);
        let last = iteration.ascents.last().unwrap();
        let sigma2 = last.draws_per_subject as f64 * last.standard_error * last.standard_error;
        let needed = (sigma2 * z * z / (last.delta_q * last.delta_q)).ceil() as usize;
        let next = iteration.next_draws.unwrap();
        assert_eq!(next, needed.max(start).min(ascent.maximum_draws));
        start = next;
    }
}

#[test]
fn the_three_proposal_policies_reach_the_same_estimate() {
    let base = ImportanceEmPolicy {
        draws: 300,
        iterations: 60,
        conditional_maximization_steps: 10,
        final_evaluation: final_evaluation(200),
        ..ImportanceEmPolicy::default()
    };
    for policy in [
        ProposalPolicy::MomentAdaptation {
            refresh_below_effective_sample_size: 30.0,
        },
        ProposalPolicy::Hybrid {
            mode_refresh_every: 5,
            refresh_below_effective_sample_size: 30.0,
        },
    ] {
        let (result, mle) = run(
            ImportanceEmPolicy {
                proposal_policy: policy,
                ..base.clone()
            },
            30,
        );
        let worst = worst_difference(&fitted(&result), &mle);
        assert!(worst < 0.03, "{}: {worst}", policy.name());
        // After the first iterate, a moment-adapted proposal is placed by no Laplace evaluation
        // unless it refreshes; the hybrid places every subject by its mode every fifth iterate.
        let first = &result.iterations[0];
        assert_eq!(first.mode_placed_subjects, 30);
        for iteration in &result.iterations[1..] {
            let every =
                matches!(policy, ProposalPolicy::Hybrid { .. }) && iteration.iteration % 5 == 0;
            if every {
                assert_eq!(iteration.mode_placed_subjects, 30);
            } else {
                assert_eq!(
                    iteration.mode_placed_subjects,
                    iteration.refreshed_subjects.len()
                );
            }
        }
    }
}

#[test]
fn an_unresolved_step_too_small_to_matter_stops_the_stage_at_the_last_accepted_iterate() {
    // Caffo, Jank and Jones's stop reads their expression (13) whether or not the step's ascent
    // was shown: near the maximum, a strict ascent level refuses every step, and appending draws
    // would only spend the budget once the change in Q is bounded below the tolerance.
    let rules = ImportanceEmPolicy {
        iterations: 40,
        ascent: AscentRule {
            alpha: 1e-4,
            tolerance: 1e-2,
            ..AscentRule::default()
        },
        final_evaluation: final_evaluation(200),
        ..ImportanceEmPolicy::default()
    };
    let (result, _) = run(rules, 8);
    assert_eq!(result.stop, ImportanceEmStop::Stationary);
    assert!(result.converged);
    let last = result.iterations.last().unwrap();
    assert!(!last.accepted, "the stop was on an accepted step");
    let ascent = last.ascents.last().unwrap();
    assert!(!ascent.accepted && ascent.upper_bound < 1e-2);
    assert!(last
        .refusal
        .as_ref()
        .unwrap()
        .contains("stationary at the last accepted iterate"));
    // The reported point is the last accepted iterate's, not the unresolved candidate's.
    let mut package: ModelPackage =
        load_model_package(&std::fs::read(root().join(LMM_MODEL)).unwrap())
            .unwrap()
            .package;
    package.scientific_model = result.model.clone();
    let reported = package.compile().unwrap();
    let mut coordinates = reported.free_fixed_coordinates();
    coordinates.extend(reported.free_residual_log_coordinates());
    coordinates.extend(
        mantra_manifolds::CovarianceChart::free_omega_chart_point(&reported)
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    for (a, b) in coordinates.iter().zip(&last.coordinates) {
        assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{a} against {b}");
    }
}

#[test]
fn a_step_never_resolved_within_the_budget_stops_the_stage_by_name() {
    let rules = ImportanceEmPolicy {
        draws: 4,
        iterations: 40,
        ascent: AscentRule {
            maximum_draws: 6,
            ..AscentRule::default()
        },
        final_evaluation: final_evaluation(50),
        ..ImportanceEmPolicy::default()
    };
    let (result, _) = run(rules, 8);
    assert_eq!(result.stop, ImportanceEmStop::DrawBudget);
    assert!(!result.converged);
    let last = result.iterations.last().unwrap();
    assert!(!last.accepted);
    assert!(last
        .refusal
        .as_ref()
        .unwrap()
        .contains("not shown positive within 6 draws"));
}

#[test]
fn the_rules_are_validated_and_the_evaluation_refers_updates_to_the_stage() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(4);
    let refused = |rules: ImportanceEmPolicy| {
        fit_importance_em(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &config(rules),
        )
        .unwrap_err()
        .to_string()
    };
    assert!(refused(ImportanceEmPolicy {
        iterations: 0,
        ..ImportanceEmPolicy::default()
    })
    .contains("iterations"));
    assert!(refused(ImportanceEmPolicy {
        ascent: AscentRule {
            alpha: 0.7,
            ..AscentRule::default()
        },
        ..ImportanceEmPolicy::default()
    })
    .contains("alpha"));
    assert!(refused(ImportanceEmPolicy {
        draws: 500,
        ascent: AscentRule {
            maximum_draws: 100,
            ..AscentRule::default()
        },
        ..ImportanceEmPolicy::default()
    })
    .contains("maximum_draws"));
    assert!(refused(ImportanceEmPolicy {
        proposal: ImportanceProposal::StudentT {
            degrees_of_freedom: 1.5
        },
        ..ImportanceEmPolicy::default()
    })
    .contains("degrees of freedom"));
    // The objective and the optimizer go together, in both directions.
    let wrong = FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        importance_em: Some(ImportanceEmPolicy::default()),
        ..FitConfig::default()
    };
    assert!(fit_importance_em(&plan, &population, &RuntimePolicy::default(), &wrong).is_err());
    assert_eq!(
        "importance-em".parse::<OptimizerKind>().unwrap(),
        OptimizerKind::ImportanceEm
    );
}

#[test]
fn a_pipeline_runs_saem_then_importance_em_then_the_evaluation() {
    let package: ModelPackage = load_model_package(&std::fs::read(root().join(LMM_MODEL)).unwrap())
        .unwrap()
        .package;
    let (_, population) = lmm_data(10);
    let saem = FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        saem: Some(SaemPolicy {
            adaptation_iterations: 6,
            burn_in_iterations: 8,
            accumulation_iterations: 4,
            ..SaemPolicy::default()
        }),
        ..FitConfig::default()
    };
    let em = config(ImportanceEmPolicy {
        draws: 100,
        iterations: 5,
        final_evaluation: final_evaluation(100),
        ..ImportanceEmPolicy::default()
    });
    let evaluation = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(final_evaluation(200)),
        ..FitConfig::default()
    };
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
    let request = PipelineRequest {
        schema_version: FIT_PIPELINE_REQUEST_SCHEMA.into(),
        stages: vec![
            stage("saem", OptimizerKind::Saem, saem, None),
            stage(
                "importance-em",
                OptimizerKind::ImportanceEm,
                em,
                Some("saem"),
            ),
            stage(
                "evaluate",
                OptimizerKind::ImportanceSampling,
                evaluation,
                Some("importance-em"),
            ),
        ],
    };
    let result = run_pipeline(
        &package,
        &population,
        &RuntimePolicy::default(),
        &request,
        &|p: &ModelPackage| p.compile(),
    )
    .unwrap();
    assert_eq!(result.ran, 3);
    let em = result
        .stage("importance-em")
        .unwrap()
        .importance_em()
        .unwrap()
        .clone();
    assert_eq!(em.objective_name, "ImportanceSamplingEm");
    // The evaluation starts where the EM stage ended, and no stage is authoritative.
    let evaluated = result
        .stage("evaluate")
        .unwrap()
        .importance_evaluation()
        .unwrap()
        .clone();
    assert_eq!(
        point_of(&serde_json::to_value(&evaluated.model).unwrap()),
        point_of(&serde_json::to_value(&em.model).unwrap())
    );
    assert_eq!(result.authoritative_stage, None);
}

#[test]
fn an_interrupted_run_resumes_from_its_checkpoint_to_the_same_bytes() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(12);
    let root = std::env::temp_dir().join(format!(
        "mantra-importance-em-resume-{}",
        std::process::id()
    ));
    // A tolerance no step meets, so the run goes on until a budget stops it.
    let rules = |iterations: usize, failed_subject: FailedSubjectPolicy| ImportanceEmPolicy {
        draws: 60,
        iterations,
        proposal_policy: ProposalPolicy::Hybrid {
            mode_refresh_every: 3,
            refresh_below_effective_sample_size: 20.0,
        },
        ascent: AscentRule {
            tolerance: 1e-12,
            maximum_draws: 400,
            ..AscentRule::default()
        },
        failed_subject,
        final_evaluation: final_evaluation(100),
        ..ImportanceEmPolicy::default()
    };
    let fit = |rules: ImportanceEmPolicy, checkpointed: bool| {
        let work = || {
            fit_importance_em(
                &plan,
                &population,
                &RuntimePolicy::default(),
                &config(rules),
            )
            .unwrap()
        };
        let result = if checkpointed {
            let store = Checkpoint::new(&root, "request").unwrap();
            Checkpointing::new(store, 1).unwrap().install(work)
        } else {
            work()
        };
        serde_json::to_string(&result).unwrap()
    };
    for failed_subject in [
        FailedSubjectPolicy::RefuseIteration,
        FailedSubjectPolicy::CarryPrevious,
    ] {
        let full = 9;
        let plain = fit(rules(full, failed_subject), false);
        let iterates = serde_json::from_str::<ImportanceEmFitResult>(&plain)
            .unwrap()
            .iterations
            .len();
        assert!(iterates >= 5, "{iterates} iterates");
        // Interrupted after the first iterate, and after one placed by moments.
        for cut in [1, 5] {
            let _ = std::fs::remove_dir_all(&root);
            // A run with a shorter budget leaves the state the longer run had after `cut`
            // iterates: the budget is read only by the loop's bound.
            fit(rules(cut, failed_subject), true);
            let resumed = fit(rules(full, failed_subject), true);
            assert!(
                resumed == plain,
                "resumed after {cut} iterates ({failed_subject:?})"
            );
            // A finished run's checkpoint holds its stop: the next run goes straight to the end.
            assert!(fit(rules(full, failed_subject), true) == plain);
        }
        let state = std::fs::read_to_string(root.join("request/importance-em/state.json")).unwrap();
        assert_eq!(
            state.contains("\"carried\":null"),
            failed_subject == FailedSubjectPolicy::RefuseIteration
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// The checked-in mode-refreshed preset (issue #438, `docs/requests/`): a normal proposal at
/// unit scale, re-centred on every subject's conditional mode and inverse conditional Hessian at
/// every iterate, the configuration NONMEM's documentation calls `IMPMAP` (cross-reference only).
fn mode_refreshed_preset() -> ImportanceEmPolicy {
    serde_json::from_slice(
        &std::fs::read(root().join("docs/requests/importance-em-mode-refreshed-normal.json"))
            .unwrap(),
    )
    .unwrap()
}

#[test]
fn the_mode_refreshed_normal_preset_draws_from_the_exact_conditional_law_of_a_linear_gaussian_model(
) {
    let preset = mode_refreshed_preset();
    assert_eq!(preset.proposal, ImportanceProposal::Normal);
    assert_eq!(preset.proposal_policy, ProposalPolicy::ModeCurvature);
    assert_eq!(preset.proposal_scale, 1.0);
    assert_eq!(preset.failed_subject, FailedSubjectPolicy::RefuseIteration);
    let rules = ImportanceEmPolicy {
        draws: 200,
        iterations: 40,
        conditional_maximization_steps: 10,
        final_evaluation: final_evaluation(200),
        ..preset
    };
    let (result, mle) = run(rules, 30);
    // The conditional law is Gaussian here and the Laplace evaluation's mode and inverse
    // conditional Hessian are exact, so the proposal is the conditional law itself: every raw
    // weight is the subject's marginal likelihood, and the effective sample size is the sample.
    assert!(!result.iterations.is_empty());
    for iteration in &result.iterations {
        assert_eq!(iteration.mode_placed_subjects, 30, "placed every iterate");
        assert_eq!(iteration.zero_weight_draws, 0);
        assert_eq!(iteration.failed_draws, 0);
        let draws = iteration.ascents.last().unwrap().draws_per_subject as f64;
        assert!(
            (iteration.smallest_effective_sample_size - draws).abs() <= 1e-9 * draws,
            "iterate {}: smallest effective sample size {} of {draws}",
            iteration.iteration,
            iteration.smallest_effective_sample_size
        );
    }
    let worst = worst_difference(&fitted(&result), &mle);
    assert!(
        worst < 0.03,
        "{:?} against {mle:?}: {worst}",
        fitted(&result)
    );
    assert_eq!(result.objective_name, "ImportanceSamplingEm");
    assert_eq!(result.evaluator, "ImportanceSamplingContinuous");
}

#[test]
fn the_checked_in_recovery_pipeline_runs_its_then_mode_refreshed_importance_em_then_laplace() {
    let mut request: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root().join(
            "docs/requests/its-then-mode-refreshed-importance-em-then-laplace.pipeline.json",
        ))
        .unwrap(),
    )
    .unwrap();
    // The request's own rules, with a test-sized importance budget.
    let em = &mut request["stages"][1]["config"]["importance_em"];
    assert_eq!(
        serde_json::from_value::<ImportanceEmPolicy>(em.clone()).unwrap(),
        mode_refreshed_preset()
    );
    em["draws"] = 100.into();
    em["iterations"] = 5.into();
    em["final_evaluation"]["draws"] = 100.into();
    em["final_evaluation"]["minimum_effective_sample_size"] = 10.0.into();
    let request: PipelineRequest = serde_json::from_value(request).unwrap();
    let package: ModelPackage = load_model_package(&std::fs::read(root().join(LMM_MODEL)).unwrap())
        .unwrap()
        .package;
    let (_, population) = lmm_data(10);
    let result = run_pipeline(
        &package,
        &population,
        &RuntimePolicy::default(),
        &request,
        &|p: &ModelPackage| p.compile(),
    )
    .unwrap();
    assert_eq!(result.ran, 3);
    let em = result
        .stage("mode-refreshed-importance-em")
        .unwrap()
        .importance_em()
        .unwrap()
        .clone();
    assert_eq!(em.rules.proposal, ImportanceProposal::Normal);
    assert!(em
        .iterations
        .iter()
        .all(|iteration| iteration.mode_placed_subjects == 10));
    // Only the final marginal-integral stage can be authoritative, by its own convergence.
    let laplace = result.stage("laplace").unwrap().marginal_fit().unwrap();
    assert_eq!(
        result.authoritative_stage.as_deref(),
        laplace.converged.then_some("laplace")
    );
}
