//! Issue #55: the variational stage.
//!
//! On a linear-Gaussian model every subject's conditional distribution is Gaussian, so the
//! structured bound is tight: its minimum is the exact maximum-likelihood estimate, its value there
//! is the exact marginal negative log-likelihood, and its posteriors are the exact conditional
//! distributions. The oracles are `mantra-reference`'s, which share no code with the stage. The
//! mean-field bound's gap is held to its closed form.

#![allow(clippy::needless_range_loop)]

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
use linear_gaussian::{lmm_data, plan, point_of, population, LMM_MODEL};

use mantra_data::SegmentedPopulation;
use mantra_fit::variational::{
    AdamSettings, DrawRule, JointOptimizer, PopulationOptimizer, PosteriorOptimizer,
    PosteriorStart, StepCheck,
};
use mantra_fit::{
    fit_variational, FitConfig, PopulationObjective, PosteriorFamily, VariationalFitResult,
    VariationalIteration, VariationalPolicy, VariationalSchedule, VariationalStop,
};
use mantra_model::RuntimePolicy;
use mantra_reference::em::{
    reference_linear_gaussian_em_step, reference_linear_gaussian_posterior, LinearGaussianPoint,
    LinearGaussianSubject,
};
use mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik;
use mantra_types::math;

fn config(rules: VariationalPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::GaussianVariationalBound,
        variational: Some(rules),
        ..FitConfig::default()
    }
}

fn fit(rules: VariationalPolicy, population: &SegmentedPopulation) -> VariationalFitResult {
    fit_variational(
        &plan(LMM_MODEL),
        population,
        &RuntimePolicy::default(),
        &config(rules),
    )
    .unwrap()
}

fn tight() -> VariationalPolicy {
    VariationalPolicy {
        draws: 8,
        iterations: 400,
        gradient_tolerance: 1e-6,
        posterior_tolerance: 1e-9,
        evaluation_draws: 200,
        ..VariationalPolicy::default()
    }
}

fn exact_mle(reference: &[LinearGaussianSubject]) -> LinearGaussianPoint {
    let mut point = point_of(&serde_json::to_value(&plan(LMM_MODEL).model).unwrap());
    for _ in 0..5000 {
        point = reference_linear_gaussian_em_step(reference, &point);
    }
    point
}

fn fitted(result: &VariationalFitResult) -> LinearGaussianPoint {
    point_of(&serde_json::to_value(&result.model).unwrap())
}

/// The largest difference in each parameter's own scale.
fn worst(a: &LinearGaussianPoint, b: &LinearGaussianPoint) -> f64 {
    let mut worst = (a.sigma2 - b.sigma2).abs() / b.sigma2;
    for i in 0..2 {
        worst = worst.max((a.theta[i] - b.theta[i]).abs() / b.omega[i][i].sqrt());
        for j in 0..2 {
            worst = worst.max(
                (a.omega[i][j] - b.omega[i][j]).abs() / (b.omega[i][i] * b.omega[j][j]).sqrt(),
            );
        }
    }
    worst
}

/// The lower Cholesky factor of a 2 x 2 matrix, written out.
fn lower_factor(a: &[Vec<f64>]) -> [[f64; 2]; 2] {
    let l00 = a[0][0].sqrt();
    let l10 = a[1][0] / l00;
    [[l00, 0.0], [l10, (a[1][1] - l10 * l10).sqrt()]]
}

fn exact_nll(reference: &[LinearGaussianSubject], point: &LinearGaussianPoint) -> f64 {
    -reference
        .iter()
        .map(|s| {
            let mean: Vec<f64> = s
                .design
                .iter()
                .map(|x| x[0] * point.theta[0] + x[1] * point.theta[1])
                .collect();
            reference_gaussian_marginal_loglik(
                &s.y,
                &mean,
                &vec![point.sigma2; s.y.len()],
                &s.design,
                &point.omega,
            )
        })
        .sum::<f64>()
}

#[test]
fn the_structured_bound_is_tight_on_a_linear_gaussian_model() {
    let (reference, population) = lmm_data(20);
    let mle = exact_mle(&reference);
    let result = fit(tight(), &population);
    let point = fitted(&result);
    eprintln!(
        "{:?} in {}: {:e}",
        result.stop,
        result.iterations.len(),
        worst(&point, &mle)
    );
    assert_eq!(result.stop, VariationalStop::Stationary);
    assert!(worst(&point, &mle) < 1e-5, "{point:?} against {mle:?}");
    // The bound equals the exact marginal value: constants included, no Monte Carlo error on
    // draws whose first two moments are the noise's own.
    let exact = exact_nll(&reference, &point);
    assert!(
        (result.training_objective.unwrap() - exact).abs() < 1e-7 * exact.abs(),
        "{} against {exact}",
        result.training_objective.unwrap()
    );
    assert!(
        (result.objective.unwrap() - exact).abs()
            < 4.0 * result.objective_standard_error.unwrap() + 1e-9
    );
    // Each posterior is the exact conditional distribution, in `w = L^-1 eta`.
    let l = lower_factor(&point.omega);
    for (subject, posterior) in reference.iter().zip(&result.posteriors) {
        let (mean, covariance) = reference_linear_gaussian_posterior(subject, &point);
        for i in 0..2 {
            // The oracle's is the posterior of `theta + eta`.
            let eta: f64 =
                point.theta[i] + (0..2).map(|j| l[i][j] * posterior.mean[j]).sum::<f64>();
            assert!((eta - mean[i]).abs() < 1e-6, "{eta} against {}", mean[i]);
            for j in 0..2 {
                let mut value = 0.0;
                for a in 0..2 {
                    for b in 0..2 {
                        value += l[i][a] * posterior.covariance[a][b] * l[j][b];
                    }
                }
                assert!((value - covariance[i][j]).abs() < 1e-6);
            }
        }
    }
}

/// The structured bound is the exact marginal here, so under a population prior the stage must land
/// on the maximum a posteriori fit of the marginal objective, exact on this model.
#[test]
fn under_a_population_prior_the_tight_bound_gives_the_marginal_map_estimate() {
    let (_, population) = lmm_data(20);
    let start = plan(LMM_MODEL);
    let ids = start.free_fixed_parameter_ids();
    let chart = start
        .model
        .parameters
        .iter()
        .find(|p| p.id == ids[0])
        .unwrap()
        .domain
        .chart_name();
    // Two prior standard deviations of 0.05 away from the start: strong enough to move the fit.
    let mean = start.free_fixed_coordinates()[0] + 0.1;
    let prior: mantra_fit::population_prior::PopulationPriorDocument =
        serde_json::from_value(serde_json::json!({
            "schema_version": "mantra.population-prior/v1alpha1",
            "factors": [{"kind": "scalar", "parameter": ids[0], "measure": "chart",
                         "chart": chart,
                         "family": {"kind": "normal", "mean": mean, "dispersion": {"sd": 0.05}}}]
        }))
        .unwrap();
    let marginal = mantra_fit::fit_with_optimizer(
        mantra_fit::OptimizerKind::Lbfgs,
        &start,
        &population,
        &RuntimePolicy::default(),
        &FitConfig {
            max_iterations: 500,
            gradient_tolerance: 1e-7,
            objective_tolerance: 1e-15,
            population_prior: Some(Box::new(prior.clone())),
            ..FitConfig::default()
        },
    )
    .unwrap();
    let result = fit_variational(
        &start,
        &population,
        &RuntimePolicy::default(),
        &FitConfig {
            population_prior: Some(Box::new(prior)),
            ..config(tight())
        },
    )
    .unwrap();
    assert_eq!(result.stop, VariationalStop::Stationary);
    let expected = point_of(&serde_json::to_value(&marginal.model).unwrap());
    let difference = worst(&fitted(&result), &expected);
    assert!(difference < 1e-5, "{difference:e}");
    // The prior moved the estimate, so an ignored prior would fail above.
    assert!(worst(&fitted(&fit(tight(), &population)), &expected) > 1e-2);
    assert!((result.training_objective.unwrap() - marginal.objective).abs() < 1e-6);
    let record = result.population_prior.unwrap();
    assert_eq!(record.objective, "map(GaussianVariationalBound)");
    assert_eq!(
        record.components.total.to_bits(),
        result.objective.unwrap().to_bits()
    );
}

/// Every schedule and optimizer descends one objective, so each ends at the same point.
#[test]
fn every_schedule_reaches_the_same_point() {
    let (reference, population) = lmm_data(12);
    let mle = exact_mle(&reference);
    let alternating = |population_optimizer, closed_form| VariationalSchedule::Alternating {
        posterior_steps: 5,
        population_steps: 3,
        population_optimizer,
        closed_form,
    };
    for (name, schedule, posterior_optimizer) in [
        (
            "joint L-BFGS",
            VariationalSchedule::Joint {
                optimizer: JointOptimizer::Lbfgs,
            },
            PosteriorOptimizer::NaturalGradient,
        ),
        (
            "alternating with the closed form",
            alternating(PopulationOptimizer::Lbfgs, true),
            PosteriorOptimizer::NaturalGradient,
        ),
        (
            "alternating by gradient",
            alternating(PopulationOptimizer::Lbfgs, false),
            PosteriorOptimizer::NaturalGradient,
        ),
        (
            "profiled with L-BFGS posteriors",
            VariationalSchedule::Profiled {
                posterior_steps: 60,
            },
            PosteriorOptimizer::Lbfgs,
        ),
    ] {
        let result = fit(
            VariationalPolicy {
                schedule,
                posterior_optimizer,
                iterations: 1500,
                gradient_tolerance: 1e-4,
                ..tight()
            },
            &population,
        );
        let distance = worst(&fitted(&result), &mle);
        eprintln!(
            "{name}: {:?} in {}: {distance:e}",
            result.stop,
            result.iterations.len()
        );
        assert_eq!(result.stop, VariationalStop::Stationary, "{name}");
        assert!(distance < 1e-3, "{name}: {distance:e}");
    }
    for optimizer in [JointOptimizer::Adam, JointOptimizer::NaturalGradientAdam] {
        let result = fit(
            VariationalPolicy {
                schedule: VariationalSchedule::Joint { optimizer },
                draw_rule: DrawRule::Fresh,
                // A rate that decays fast strands a natural-gradient run: the posteriors follow the
                // shared means at once, so what is left of those means' gradient is small, as EM's
                // step is under rich data.
                adam: AdamSettings {
                    learning_rate: 0.02,
                    final_learning_rate: 5e-3,
                },
                draws: 64,
                iterations: 1500,
                ..tight()
            },
            &population,
        );
        let distance = worst(&fitted(&result), &mle);
        eprintln!("{optimizer:?}: {distance:e}");
        // Fresh draws never pass a gradient test.
        assert_eq!(result.stop, VariationalStop::Budget);
        assert!(!result.converged);
        assert!(distance < 0.05, "{optimizer:?}: {distance:e}");
    }
}

/// At held shared parameters a mean field's optimal variances are the reciprocal diagonal of the
/// exact precision, and its gap is `(sum ln P_ii - ln det P) / 2`: a family error, which no more
/// draws or steps remove. One alternating step at a negligible rate leaves the shared parameters.
#[test]
fn the_mean_field_gap_is_its_closed_form() {
    let (reference, population) = lmm_data(6);
    let start = plan(LMM_MODEL);
    let point = point_of(&serde_json::to_value(&start.model).unwrap());
    let result = fit(
        VariationalPolicy {
            family: PosteriorFamily::MeanField,
            schedule: VariationalSchedule::Alternating {
                posterior_steps: 400,
                population_steps: 1,
                population_optimizer: PopulationOptimizer::Adam,
                closed_form: false,
            },
            adam: AdamSettings {
                learning_rate: 1e-14,
                final_learning_rate: 1e-14,
            },
            posterior_start: PosteriorStart::Prior,
            iterations: 1,
            ..tight()
        },
        &population,
    );
    let l = lower_factor(&point.omega);
    let mut gap = 0.0;
    for (subject, posterior) in reference.iter().zip(&result.posteriors) {
        // The exact precision in `w`: I + L' X' X L / sigma^2.
        let mut p = [[1.0, 0.0], [0.0, 1.0]];
        for x in &subject.design {
            let row = [x[0] * l[0][0] + x[1] * l[1][0], x[1] * l[1][1]];
            for i in 0..2 {
                for j in 0..2 {
                    p[i][j] += row[i] * row[j] / point.sigma2;
                }
            }
        }
        for i in 0..2 {
            assert!((posterior.covariance[i][i] * p[i][i] - 1.0).abs() < 1e-6);
        }
        let determinant: f64 = p[0][0] * p[1][1] - p[0][1] * p[1][0];
        gap += 0.5 * (math::ln(p[0][0] * p[1][1]) - math::ln(determinant));
    }
    let exact = exact_nll(&reference, &point);
    let found = result.training_objective.unwrap() - exact;
    assert!(gap > 0.1, "the correlation must matter: {gap}");
    assert!(
        (found - gap).abs() < 1e-6 * exact.abs(),
        "{found} against {gap}"
    );
}

/// On a nonlinear model with a network the bound lies above the exact marginal value (a converged
/// quadrature grid), the richer family is closer to it, and the Monte Carlo error of the closing
/// estimate is apart from that family error. One iteration at a negligible rate leaves the point.
#[test]
fn on_a_nonlinear_model_each_family_s_gap_is_ordered_and_above_the_marginal() {
    let start = plan("fixtures/neural_covariate.model.json");
    let population = population("fixtures/neural_covariate.events.json");
    let marginal = |nodes: usize| {
        mantra_engine::evaluate_population_with_approximation(
            &start,
            &population,
            &RuntimePolicy::default(),
            mantra_model::MarginalApproximation::AdaptiveGaussHermiteContinuous {
                nodes_per_dimension: nodes.try_into().unwrap(),
                grid_factor: Default::default(),
                anchor: Default::default(),
            },
            None,
            None,
        )
        .unwrap()
        .objective_value()
        .unwrap()
    };
    let (coarse, exact) = (marginal(23), marginal(31));
    eprintln!("exact {exact} {coarse} {}", marginal(11));
    assert!((exact - coarse).abs() < 1e-3, "the grid has not converged");
    let bound = |family, posterior_optimizer| {
        let result = fit_variational(
            &start,
            &population,
            &RuntimePolicy::default(),
            &config(VariationalPolicy {
                family,
                posterior_optimizer,
                draws: 256,
                schedule: VariationalSchedule::Alternating {
                    posterior_steps: 200,
                    population_steps: 1,
                    population_optimizer: PopulationOptimizer::Adam,
                    closed_form: false,
                },
                adam: AdamSettings {
                    learning_rate: 1e-14,
                    final_learning_rate: 1e-14,
                },
                iterations: 1,
                evaluation_draws: 4000,
                ..VariationalPolicy::default()
            }),
        )
        .unwrap();
        (
            result.objective.unwrap() - exact,
            result.objective_standard_error.unwrap(),
        )
    };
    let structured = bound(
        PosteriorFamily::Structured,
        PosteriorOptimizer::NaturalGradient,
    );
    let low_rank = bound(
        PosteriorFamily::LowRank { rank: 1 },
        PosteriorOptimizer::Lbfgs,
    );
    let mean_field = bound(
        PosteriorFamily::MeanField,
        PosteriorOptimizer::NaturalGradient,
    );
    eprintln!("gaps {structured:?} {low_rank:?} {mean_field:?}");
    let error = 4.0 * structured.1.max(mean_field.1).max(low_rank.1);
    assert!(
        structured.0 > -error,
        "a bound cannot lie below: {structured:?}"
    );
    assert!(structured.0 < low_rank.0 + error && low_rank.0 < mean_field.0 + error);
    assert!(
        mean_field.0 > structured.0 + error,
        "the families must differ here"
    );
}

/// The same bits at one, two and eight threads, for fixed and fresh draws.
#[test]
fn a_run_is_bitwise_the_same_at_any_thread_count() {
    let plan = plan("fixtures/neural_covariate.model.json");
    let population = population("fixtures/neural_covariate.events.json");
    for (draw_rule, schedule) in [
        (
            DrawRule::Fixed,
            VariationalSchedule::Profiled { posterior_steps: 4 },
        ),
        (
            DrawRule::Fresh,
            VariationalSchedule::Joint {
                optimizer: JointOptimizer::NaturalGradientAdam,
            },
        ),
    ] {
        let rules = VariationalPolicy {
            draw_rule,
            schedule,
            iterations: 4,
            evaluation_draws: 20,
            ..VariationalPolicy::default()
        };
        let run = |threads| {
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            };
            serde_json::to_string(
                &fit_variational(&plan, &population, &policy, &config(rules.clone())).unwrap(),
            )
            .unwrap()
        };
        let one = run(1);
        assert_eq!(one, run(2));
        assert_eq!(one, run(8));
    }
}

/// Issue #448: a set of fresh draws the solver cannot finish is counted and replaced whole, at the
/// start and at a later iteration, and the run is still a function of its seed at any thread count.
/// Where no set can be evaluated the start is refused by name.
#[test]
fn a_set_of_fresh_draws_that_cannot_be_evaluated_is_counted_and_replaced() {
    let plan = plan("fixtures/neural_hybrid_ode.model.json");
    let population = population("fixtures/neural_hybrid_ode.events.json");
    let run = |seed, step_budget, threads| {
        let mut policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        policy.generic_ode_solver.tolerances.step_budget = step_budget;
        let rules = VariationalPolicy {
            seed,
            draw_rule: DrawRule::Fresh,
            schedule: VariationalSchedule::Joint {
                optimizer: JointOptimizer::Adam,
            },
            posterior_start: PosteriorStart::Prior,
            draws: 2,
            iterations: 6,
            evaluation_draws: 2,
            ..VariationalPolicy::default()
        };
        fit_variational(&plan, &population, &policy, &config(rules))
    };
    let result = run(4, 420, 1).unwrap();
    let sets: Vec<usize> = result
        .iterations
        .iter()
        .map(|i| i.failed_draw_sets)
        .collect();
    assert!(sets[0] > 0, "{sets:?}");
    assert!(sets[1..].iter().any(|n| *n > 0), "{sets:?}");
    assert_eq!(result.stop, VariationalStop::Budget);
    assert_eq!(result.iterations.len(), 7);
    let total: usize = sets.iter().sum();
    assert!(result
        .boundary_diagnostics
        .iter()
        .any(|line| line.starts_with(&format!("{total} sets of fresh draws"))));
    let bits = |r: &VariationalFitResult| serde_json::to_string(r).unwrap();
    for threads in [2, 8] {
        assert_eq!(bits(&result), bits(&run(4, 420, threads).unwrap()));
    }
    // With every draw evaluated nothing is counted, and the record says nothing of it.
    let clean = run(4, 5000, 1).unwrap();
    assert!(!bits(&clean).contains("failed_draw_sets"));
    let error = run(4, 200, 1).unwrap_err().to_string();
    assert!(error.contains("StepBudgetExceeded"), "{error}");
}

/// Issue #448: a closing draw that cannot be evaluated costs the bound's estimate, never the fit.
/// The variances here are so wide that a rare draw overflows. The point is the one the same steps
/// reach with other closing draws, the subject is named, and no mean is taken over the draws left.
#[test]
fn a_closing_draw_that_cannot_be_evaluated_keeps_the_fit_without_its_bound() {
    let mut start = plan("fixtures/neural_covariate.model.json").model.clone();
    for (i, row) in start.random_effects[0].covariance.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = if i == j { 180.0 * 180.0 } else { 0.0 };
        }
    }
    let plan = start.compile().unwrap();
    let population = population("fixtures/neural_covariate.events.json");
    let run = |evaluation_draws| {
        let rules = VariationalPolicy {
            seed: 4,
            draw_rule: DrawRule::Fresh,
            schedule: VariationalSchedule::Joint {
                optimizer: JointOptimizer::Adam,
            },
            posterior_start: PosteriorStart::Prior,
            draws: 2,
            iterations: 1,
            evaluation_draws,
            ..VariationalPolicy::default()
        };
        fit_variational(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &config(rules),
        )
        .unwrap()
    };
    let (whole, kept) = (run(2), run(64));
    assert!(whole.objective.is_some() && whole.closing_failures.is_empty());
    assert_eq!(kept.coordinates, whole.coordinates);
    let closing = (
        kept.objective,
        kept.objective_standard_error,
        kept.expected_observation,
    );
    assert_eq!(closing, (None, None, None));
    assert_eq!(kept.divergence.to_bits(), whole.divergence.to_bits());
    assert!(!kept.closing_failures.is_empty());
    assert!(kept.closing_failures.len() < kept.total_subjects);
    for posterior in &kept.posteriors {
        let failure = kept
            .closing_failures
            .iter()
            .find(|f| f.subject == posterior.subject);
        assert_eq!(posterior.objective.is_none(), failure.is_some());
        if let Some(failure) = failure {
            let message = &failure.message;
            assert!(message.contains("of 64 closing draws"), "{message}");
            assert!(!message.contains("residual variance is zero"), "{message}");
        }
    }
    assert!(kept
        .boundary_diagnostics
        .iter()
        .any(|line| line.contains("no estimate")));
}

/// Issue #484: a step checked on the next iteration's draws alone takes the steps of the default,
/// which checks it on its own draws first, for one evaluation an iteration in place of two. Where a
/// draw set fails, or a step is refused and halved, the checks it left out are made then, and the
/// path is still the default's. Its trace is another reading of that path and says so.
#[test]
fn a_step_checked_on_the_next_draws_takes_the_same_path() {
    let covariate = (
        plan("fixtures/neural_covariate.model.json"),
        population("fixtures/neural_covariate.events.json"),
    );
    let hybrid = (
        plan("fixtures/neural_hybrid_ode.model.json"),
        population("fixtures/neural_hybrid_ode.events.json"),
    );
    // Every step good; draws and steps the solver cannot finish; steps too long to evaluate.
    for ((plan, population), step_budget, rate) in [
        (&covariate, None, 0.02),
        (&hybrid, Some(420), 0.02),
        (&covariate, None, 400.0),
    ] {
        let run = |step_check, threads| {
            let mut policy = RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            };
            if let Some(budget) = step_budget {
                policy.generic_ode_solver.tolerances.step_budget = budget;
            }
            let config = config(VariationalPolicy {
                seed: 4,
                draw_rule: DrawRule::Fresh,
                schedule: VariationalSchedule::Joint {
                    optimizer: JointOptimizer::Adam,
                },
                adam: AdamSettings {
                    learning_rate: rate,
                    final_learning_rate: rate,
                },
                posterior_start: PosteriorStart::Prior,
                draws: 2,
                iterations: 6,
                evaluation_draws: 20,
                step_check,
                ..VariationalPolicy::default()
            });
            fit_variational(plan, population, &policy, &config).unwrap()
        };
        let (same, next) = (run(StepCheck::SameDraws, 1), run(StepCheck::NextDraws, 1));
        let sum = |r: &VariationalFitResult, of: fn(&VariationalIteration) -> usize| {
            r.iterations.iter().map(of).sum::<usize>()
        };
        let trials = |r: &VariationalFitResult| sum(r, |i| i.failed_trials);
        let sets = |r: &VariationalFitResult| sum(r, |i| i.failed_draw_sets);
        eprintln!(
            "{:?} {:?}: trials {} {}, sets {} {}, evaluations {} {}",
            same.stop,
            next.stop,
            trials(&same),
            trials(&next),
            sets(&same),
            sets(&next),
            same.subject_evaluations,
            next.subject_evaluations
        );
        assert_eq!(same.coordinates, next.coordinates);
        assert_eq!(same.posteriors, next.posteriors);
        assert_eq!(same.objective, next.objective);
        assert_eq!((same.stop, trials(&same)), (next.stop, trials(&next)));
        let fails = step_budget.is_some() || rate > 1.0;
        assert_eq!((trials(&same) > 0, sets(&same) > 0), (fails, fails));
        // Where no halved step can be evaluated both stop at the last good point.
        let stop = match rate > 1.0 {
            true => VariationalStop::FailedEvaluation,
            false => VariationalStop::Budget,
        };
        assert_eq!(next.stop, stop);
        if trials(&same) == 0 {
            let subjects = same.total_subjects;
            assert_eq!(same.subject_evaluations, 12 * subjects);
            assert_eq!(next.subject_evaluations, 7 * subjects);
        }

        // The default's record is what it was before the choice existed.
        let text = serde_json::to_string(&same).unwrap();
        assert!(!text.contains("step_check") && !text.contains("next_draws"));
        let marked: Vec<bool> = next.iterations.iter().map(|i| i.on_next_draws).collect();
        assert_eq!(marked.len(), same.iterations.len());
        assert!(!marked[0]);
        assert!(stop != VariationalStop::Budget || marked[1..].iter().all(|on| *on));
        assert_eq!(next.rules.step_check, StepCheck::NextDraws);
        assert!(next
            .boundary_diagnostics
            .iter()
            .any(|line| line.contains("`step_check: next_draws`")));
        for threads in [2, 8] {
            assert_eq!(next, run(StepCheck::NextDraws, threads));
        }
    }
}

#[test]
fn a_request_that_cannot_run_is_refused_by_name() {
    let (_, population) = lmm_data(4);
    let refused = |rules: VariationalPolicy| {
        fit_variational(
            &plan(LMM_MODEL),
            &population,
            &RuntimePolicy::default(),
            &config(rules),
        )
        .unwrap_err()
        .to_string()
    };
    let base = VariationalPolicy::default;
    assert!(refused(VariationalPolicy { draws: 7, ..base() }).contains("even"));
    assert!(refused(VariationalPolicy { draws: 2, ..base() }).contains("second moment"));
    assert!(refused(VariationalPolicy {
        draw_rule: DrawRule::Fresh,
        ..base()
    })
    .contains("line search"));
    let next = |draw_rule, optimizer| {
        refused(VariationalPolicy {
            draw_rule,
            schedule: VariationalSchedule::Joint { optimizer },
            step_check: StepCheck::NextDraws,
            ..base()
        })
    };
    assert!(next(DrawRule::Fixed, JointOptimizer::Adam).contains("the draws are `fixed`"));
    for refusal in [
        next(DrawRule::Fresh, JointOptimizer::NaturalGradientAdam),
        refused(VariationalPolicy {
            step_check: StepCheck::NextDraws,
            ..base()
        }),
    ] {
        assert!(refusal.contains("not `joint` with `adam`"), "{refusal}");
    }
    assert!(refused(VariationalPolicy {
        family: PosteriorFamily::LowRank { rank: 1 },
        ..base()
    })
    .contains("low_rank"));
    assert!(refused(VariationalPolicy {
        family: PosteriorFamily::MeanField,
        schedule: VariationalSchedule::Alternating {
            posterior_steps: 1,
            population_steps: 1,
            population_optimizer: PopulationOptimizer::Lbfgs,
            closed_form: true,
        },
        ..base()
    })
    .contains("closed-form Omega update"));
}

/// Each variance of a diagonal Omega is estimated from every subject, so fewer subjects than
/// effects can be fitted (issue #448's 62 variances over eight subjects); a free covariance over as
/// few is still refused.
#[test]
fn a_diagonal_omega_is_fitted_from_fewer_subjects_than_it_has_effects() {
    let correlated = plan(LMM_MODEL);
    let mut one = lmm_data(4).1;
    one.subjects.truncate(1);
    let rules = VariationalPolicy {
        iterations: 3,
        ..VariationalPolicy::default()
    };
    let run = |plan: &mantra_model::ExecutableModelPlan| {
        fit_variational(
            plan,
            &one,
            &RuntimePolicy::default(),
            &config(rules.clone()),
        )
    };
    let error = run(&correlated).unwrap_err().to_string();
    assert!(error.contains("only 1 subjects"), "{error}");

    let mut model = correlated.model.clone();
    let block = &mut model.random_effects[0];
    (block.covariance[0][1], block.covariance[1][0]) = (0.0, 0.0);
    block.structure = Some(mantra_model::CovarianceStructure::BlockDiagonal {
        blocks: block.effects.iter().map(|e| vec![e.clone()]).collect(),
    });
    let result = run(&model.compile().unwrap()).unwrap();
    assert_eq!(result.posteriors.len(), 1);
    assert!(result.objective.is_some_and(f64::is_finite));
}
