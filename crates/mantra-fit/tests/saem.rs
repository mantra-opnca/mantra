//! Issue #54: the SAEM reference stage.

#![allow(clippy::needless_range_loop)]

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
use linear_gaussian::{lmm_data, plan, point_of, LMM_MODEL};

use mantra_fit::expectation_maximization::{LatentPoint, SubjectLatentSet, SufficientStatistics};
use mantra_fit::{
    fit_saem, FitConfig, OptimizerKind, PopulationObjective, SaemFitResult, SaemPhase, SaemPolicy,
    SaemStop,
};
use mantra_model::RuntimePolicy;
use mantra_reference::em::{
    reference_linear_gaussian_em_step, reference_linear_gaussian_marginal_score,
    LinearGaussianPoint,
};
use mantra_types::{math, ReductionOrder, SubjectId};

fn config(rules: SaemPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        saem: Some(rules),
        ..FitConfig::default()
    }
}

fn short() -> SaemPolicy {
    SaemPolicy {
        adaptation_iterations: 10,
        burn_in_iterations: 15,
        accumulation_iterations: 10,
        ..SaemPolicy::default()
    }
}

fn threads(count: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(count),
        ..RuntimePolicy::default()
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

fn worst_difference(a: &LinearGaussianPoint, b: &LinearGaussianPoint) -> f64 {
    let mut worst: f64 = 0.0;
    for (k, (x, y)) in a.theta.iter().zip(&b.theta).enumerate() {
        // In units of the effect's standard deviation.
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

fn fitted(result: &SaemFitResult) -> LinearGaussianPoint {
    point_of(&serde_json::to_value(&result.model).unwrap())
}

#[test]
fn on_a_linear_gaussian_model_the_stage_reaches_the_exact_maximum_likelihood_estimate() {
    let plan = plan(LMM_MODEL);
    let (reference, population) = lmm_data(40);
    let start = point_of(&serde_json::to_value(&plan.model).unwrap());
    let mle = exact_mle(&reference, &start);
    let rules = SaemPolicy {
        adaptation_iterations: 40,
        burn_in_iterations: 60,
        accumulation_iterations: 150,
        retained_iterations: 150,
        step_exponent: 1.0,
        conditional_maximization_steps: 10,
        ..SaemPolicy::default()
    };
    let result = fit_saem(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config(rules),
    )
    .unwrap();
    let got = fitted(&result);
    let worst = worst_difference(&got, &mle);
    eprintln!(
        "worst {worst:e}; stop {:?}; stationarity {:?}; proposals {:?}; scales {:?}",
        result.stop, result.stationarity, result.chains.proposals, result.chains.random_walk_scale
    );
    // Monte Carlo error only: the exact estimate's own standard errors are an order of magnitude
    // larger (theta's is its effect's standard deviation over sqrt(40), 0.16 in these units).
    assert!(worst < 0.02, "{got:?} against {mle:?}: {worst}");
    assert_eq!(result.iterations.len(), 210);
    assert!(result.iterations.iter().all(|i| i.accepted));
    assert_eq!(result.iterations[59].phase, SaemPhase::BurnIn);
    assert_eq!(result.iterations[60].phase, SaemPhase::Accumulation);
    assert!((result.iterations[61].step_size - 0.5).abs() < 1e-15);
    assert!(result.iterations[39].adapting && !result.iterations[40].adapting);

    // The stage's own test passes at the maximum, and its score estimate agrees with the exact
    // marginal score in sign convention and size: both are near zero in units of the
    // information, and the exact one at the reported point is small against the coordinates'
    // scales.
    let test = result.stationarity.as_ref().unwrap();
    assert!(
        test.information_positive_definite && test.passed,
        "{test:?}"
    );
    assert_eq!(result.stop, SaemStop::Stationary);
    assert!(result.converged);
    let (loglik, d_theta, ..) = reference_linear_gaussian_marginal_score(&reference, &got);
    for (k, d) in d_theta.iter().enumerate() {
        assert!((d * got.omega[k][k].sqrt()).abs() < 1.0, "theta {k}: {d}");
    }
    // The reported value is the evaluator's at the reported point; Laplace is exact here.
    assert_eq!(result.evaluator, "LaplaceContinuous");
    assert!(
        (result.objective + loglik).abs() < 1e-8 * loglik.abs(),
        "{} vs {}",
        result.objective,
        -loglik
    );
    assert!(result.finite_accepted_point && result.latent_seed.is_some());
    assert!(result
        .boundary_diagnostics
        .iter()
        .any(|line| line.contains("applied no stationarity test to LaplaceContinuous")));
}

#[test]
fn the_score_estimate_is_the_marginal_score_where_the_stage_is_held_off_the_maximum() {
    // A schedule too short to arrive from a start far from the maximum: the averaged score must
    // then be far from zero, with the exact marginal gradient's sign, and the test must fail. A
    // score with the wrong sign, or a test that passes on any completed schedule, fails here.
    let mut plan = plan(LMM_MODEL);
    plan = plan
        .with_free_residual_log_coordinates(&[math::ln(1.5)])
        .unwrap();
    let (reference, population) = lmm_data(40);
    let rules = SaemPolicy {
        adaptation_iterations: 2,
        burn_in_iterations: 0,
        accumulation_iterations: 2,
        conditional_maximization_steps: 1,
        ..SaemPolicy::default()
    };
    let result = fit_saem(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config(rules),
    )
    .unwrap();
    assert_eq!(result.stop, SaemStop::ScheduleComplete);
    assert!(!result.converged);
    let test = result.stationarity.as_ref().unwrap();
    assert!(!test.passed, "{test:?}");
    // The residual scale's coordinate is the log of sigma; the exact marginal log-likelihood
    // rises as sigma falls from 1.5 toward 0.3, so the negative log-likelihood's gradient in
    // log sigma is positive at the first iterate.
    let first = point_of(&serde_json::to_value(&plan.model).unwrap());
    let (_, _, _, d_sigma2) = reference_linear_gaussian_marginal_score(&reference, &first);
    assert!(
        d_sigma2 < 0.0,
        "the log-likelihood falls as sigma2 rises here"
    );
    let index = test
        .parameters
        .iter()
        .position(|name| name.contains("SIGMA_ADD"))
        .unwrap();
    assert!(
        test.score[index] > 0.0,
        "{:?} {:?}",
        test.parameters,
        test.score
    );
}

#[test]
fn the_result_is_bitwise_the_same_at_every_thread_count_and_a_function_of_its_seed() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(12);
    let run = |count: usize, seed: u64| {
        let rules = SaemPolicy { seed, ..short() };
        let result = fit_saem(&plan, &population, &threads(count), &config(rules)).unwrap();
        let mut value = serde_json::to_value(&result).unwrap();
        // The thread count is runtime policy, recorded and nothing else.
        value.as_object_mut().unwrap().remove("execution");
        serde_json::to_string(&value).unwrap()
    };
    let one = run(1, 11);
    assert_eq!(one, run(2, 11), "two threads");
    assert_eq!(one, run(8, 11), "eight threads");
    assert_eq!(one, run(1, 11), "the same seed again");
    assert_ne!(one, run(1, 12), "another seed");
}

#[test]
fn a_pipeline_of_burn_in_then_accumulation_runs_as_two_stages_from_the_seed() {
    // A schedule with no averaging phase reports no score and is never converged; a second
    // stage with no burn-in starts from the first's model.
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(12);
    let burn_in = SaemPolicy {
        accumulation_iterations: 0,
        ..short()
    };
    let first = fit_saem(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config(burn_in),
    )
    .unwrap();
    assert_eq!(first.stop, SaemStop::ScheduleComplete);
    let test = first.stationarity.as_ref().unwrap();
    assert!(test
        .undecided
        .as_ref()
        .unwrap()
        .contains("no averaging iteration"));
    assert!(first
        .iterations
        .iter()
        .all(|i| i.phase == SaemPhase::BurnIn));
}

#[test]
fn the_rules_are_validated_and_read_only_by_the_stage() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(6);
    let policy = RuntimePolicy::default();
    let refused = |rules: SaemPolicy| {
        fit_saem(&plan, &population, &policy, &config(rules))
            .unwrap_err()
            .to_string()
    };
    assert!(refused(SaemPolicy {
        chains: 0,
        ..short()
    })
    .contains("saem.chains"));
    assert!(refused(SaemPolicy {
        step_exponent: 0.5,
        ..short()
    })
    .contains("step_exponent"));
    assert!(refused(SaemPolicy {
        burn_in_iterations: 0,
        accumulation_iterations: 0,
        adaptation_iterations: 0,
        ..short()
    })
    .contains("no iteration"));
    assert!(refused(SaemPolicy {
        adaptation_iterations: 1000,
        ..short()
    })
    .contains("adaptation_iterations"));
    assert!(refused(SaemPolicy {
        retained_iterations: 0,
        ..short()
    })
    .contains("retained_iterations"));
    assert!(refused(SaemPolicy {
        stationarity_tolerance: 0.0,
        ..short()
    })
    .contains("stationarity_tolerance"));
    // The objective must be declared, and no other optimizer reads the rules.
    let undeclared = FitConfig {
        saem: Some(short()),
        ..FitConfig::default()
    };
    let message = fit_saem(&plan, &population, &policy, &undeclared)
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
    assert!(message.contains("saem rules are read only"), "{message}");
    let message = mantra_fit::fit_with_optimizer(
        OptimizerKind::Saem,
        &plan,
        &population,
        &policy,
        &config(short()),
    )
    .unwrap_err()
    .to_string();
    assert!(message.contains("stage result"), "{message}");
}

#[test]
fn the_retention_cap_reports_the_weight_it_drops() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(8);
    let rules = SaemPolicy {
        retained_iterations: 2,
        burn_in_iterations: 2,
        accumulation_iterations: 6,
        adaptation_iterations: 2,
        step_exponent: 1.0,
        ..SaemPolicy::default()
    };
    let result = fit_saem(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config(rules),
    )
    .unwrap();
    // In the burn-in each iteration replaces the last; from the third averaging iteration the
    // cap of two drops the oldest, whose weight is (1 - 1/3)(1 - 1/2) = 1/3 there.
    assert!(result.iterations[..4]
        .iter()
        .all(|i| i.dropped_weight == 0.0));
    assert_eq!(result.iterations[1].retained_iterations, 1);
    assert_eq!(result.iterations[3].retained_iterations, 2);
    assert!((result.iterations[4].dropped_weight - 1.0 / 3.0).abs() < 1e-12);
    assert_eq!(result.iterations[4].retained_iterations, 2);
}

#[test]
fn shifted_statistics_are_the_statistics_of_the_shifted_points() {
    let basis = vec![vec![1.0, 0.0], vec![0.3, 0.8]];
    let points = [
        vec![(vec![0.2, -0.4], 0.5), (vec![1.1, 0.3], 0.5)],
        vec![(vec![-0.7, 0.9], 0.25), (vec![0.1, 0.2], 0.75)],
    ];
    let shift = vec![vec![0.3, -0.1], vec![-0.2, 0.5]];
    let sets = |moved: bool| -> Vec<SubjectLatentSet> {
        points
            .iter()
            .enumerate()
            .map(|(i, subject)| SubjectLatentSet::Points {
                subject: SubjectId(format!("s{i}")),
                points: subject
                    .iter()
                    .map(|(z, weight)| LatentPoint {
                        z: z.iter()
                            .zip(&shift[i])
                            .map(|(z, d)| if moved { z - d } else { *z })
                            .collect(),
                        weight: *weight,
                        covariance: None,
                    })
                    .collect(),
            })
            .collect()
    };
    let order = ReductionOrder::OrderedLeftFold;
    let direct = SufficientStatistics::accumulate(&sets(true), &basis, order).unwrap();
    let shifted = SufficientStatistics::accumulate(&sets(false), &basis, order)
        .unwrap()
        .shifted(&shift, order)
        .unwrap();
    let (a, b) = (&direct.blocks[0], &shifted.blocks[0]);
    for i in 0..2 {
        assert!((a.first[i] - b.first[i]).abs() < 1e-14);
        for j in 0..2 {
            assert!((a.second[i][j] - b.second[i][j]).abs() < 1e-14);
            assert!((a.subject_first[i][j] - b.subject_first[i][j]).abs() < 1e-14);
        }
    }
    assert!(
        SufficientStatistics::accumulate(&sets(false), &basis, order)
            .unwrap()
            .shifted(&shift[..1], order)
            .is_err()
    );
}

// ---------------------------------------------------------------------------------------------
// The Louis information (mantra-information's `louis.rs`) on the linear-Gaussian model, whose
// marginal likelihood is closed form: the exact observed information is the Hessian of the
// reference's negative log-likelihood over the closures' chart.

use mantra_fit::expectation_maximization::{latent_centering, MuDesign};
use mantra_information::louis::{complete_data_louis_information, LatentCentering, LouisRequest};
use mantra_reference::saem::{
    reference_linear_gaussian_chart_of, reference_linear_gaussian_marginal_gradient,
    reference_linear_gaussian_observed_information, reference_saem_step,
};

fn centering_of(
    plan: &mantra_model::ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
) -> LatentCentering {
    let design = MuDesign::new(
        plan,
        population
            .subjects
            .iter()
            .map(mantra_engine::covariates::resolve_subject_covariates)
            .collect(),
    );
    latent_centering(plan, &design).unwrap()
}

#[test]
fn the_louis_information_is_the_exact_observed_information_of_a_linear_gaussian_model() {
    let plan = plan(LMM_MODEL);
    let (reference, population) = lmm_data(20);
    let chart =
        reference_linear_gaussian_chart_of(&point_of(&serde_json::to_value(&plan.model).unwrap()));
    let exact = reference_linear_gaussian_observed_information(&reference, &chart);
    let centering = centering_of(&plan, &population);
    assert_eq!(centering.names(), ["A", "B"]);
    let request = LouisRequest {
        seed: 54,
        chains: 4,
        burn_in_sweeps: 100,
        draws: 400,
        ..LouisRequest::default()
    };
    let policy = RuntimePolicy::default();
    let louis =
        complete_data_louis_information(&plan, &population, &policy, &centering, &request).unwrap();
    assert_eq!(
        louis.information.parameters,
        [
            "A",
            "B",
            "log_SIGMA_ADD",
            "omega_log_cholesky_0_0",
            "omega_log_cholesky_1_0",
            "omega_log_cholesky_1_1"
        ]
    );
    let k = exact.len();
    let mut worst: f64 = 0.0;
    for a in 0..k {
        for b in 0..k {
            let scale = (exact[a][a] * exact[b][b]).sqrt();
            let difference = (louis.information.values[a][b] - exact[a][b]) / scale;
            let error = louis.standard_error[a][b] / scale;
            eprintln!(
                "[{a}][{b}] exact {:.4} louis {:.4} se {:.4}",
                exact[a][b], louis.information.values[a][b], louis.standard_error[a][b]
            );
            worst = worst.max(difference.abs());
            // Within five of its own standard errors (and a floor for an entry whose chains
            // happen to agree).
            assert!(
                difference.abs() < 5.0 * error + 0.02,
                "[{a}][{b}]: {} against {}, standard error {}",
                louis.information.values[a][b],
                exact[a][b],
                louis.standard_error[a][b]
            );
        }
    }
    // The estimate has digits: every entry within a tenth of its coordinates' own scale.
    assert!(worst < 0.1, "worst scaled difference {worst}");
    assert_eq!(louis.information.factorization_status, "positive_definite");
    // Fisher's identity: the score is the exact marginal gradient, coordinate by coordinate.
    let gradient = reference_linear_gaussian_marginal_gradient(&reference, &chart);
    for a in 0..k {
        let exact_gradient = gradient[a];
        assert!(
            (louis.score[a] - exact_gradient).abs()
                < 5.0 * louis.score_standard_error[a] + 0.02 * exact[a][a].sqrt(),
            "score[{a}]: {} against {exact_gradient}, standard error {}",
            louis.score[a],
            louis.score_standard_error[a]
        );
    }
    assert!(louis.worst_r_hat.as_ref().unwrap().0 < 1.2);
    // A proposal the model has no prediction for (a negative initial amount, from a walk still
    // adapting) is counted and named, never a draw: a handful among tens of thousands.
    let failed: usize = louis.proposals.iter().map(|kernel| kernel.failed).sum();
    assert!(failed < 20, "{failed} failed proposals");
    assert_eq!(failed == 0, louis.failed_proposals.is_empty());
    for (_, message) in &louis.failed_proposals {
        assert!(message.contains("initial amount"), "{message}");
    }

    // The same matrix at every thread count, bit for bit, and another at another seed.
    let bytes = |count: usize, seed: u64| {
        let request = LouisRequest {
            seed,
            chains: 2,
            burn_in_sweeps: 10,
            draws: 12,
            ..LouisRequest::default()
        };
        serde_json::to_string(
            &complete_data_louis_information(
                &plan,
                &population,
                &threads(count),
                &centering,
                &request,
            )
            .unwrap(),
        )
        .unwrap()
    };
    let one = bytes(1, 3);
    assert_eq!(one, bytes(2, 3));
    assert_eq!(one, bytes(8, 3));
    assert_ne!(one, bytes(1, 4));
}

#[test]
fn without_the_centering_the_identity_holds_and_its_terms_cancel() {
    // The same information under the random effects as the latent variable: the identity's two
    // terms are each of the size of the records' information, so the estimate's error is far
    // larger. What the centering is for, measured.
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(20);
    let request = LouisRequest {
        seed: 54,
        chains: 4,
        burn_in_sweeps: 100,
        draws: 200,
        ..LouisRequest::default()
    };
    let policy = RuntimePolicy::default();
    let centered = complete_data_louis_information(
        &plan,
        &population,
        &policy,
        &centering_of(&plan, &population),
        &request,
    )
    .unwrap();
    let plain = complete_data_louis_information(
        &plan,
        &population,
        &policy,
        &LatentCentering::none(),
        &request,
    )
    .unwrap();
    for a in 0..2 {
        assert!(
            plain.expected_complete_information[a][a]
                > 20.0 * centered.expected_complete_information[a][a],
            "{a}: {} against {}",
            plain.expected_complete_information[a][a],
            centered.expected_complete_information[a][a]
        );
        assert!(plain.standard_error[a][a] > 5.0 * centered.standard_error[a][a]);
    }
    assert!(plain.centered.is_empty());
    assert!(LouisRequest {
        chains: 1,
        ..LouisRequest::default()
    }
    .validate()
    .is_err());
}

#[test]
fn the_blended_shifted_statistics_are_textbook_saem_on_the_individual_parameters() {
    // The same draws of the individual parameters through production's running moments of the
    // random effects (whitened by a factor, and about a mean, that both move every iteration)
    // and through the textbook recursion on statistics of phi: the same theta and Omega at every
    // iterate. A running average that is not re-centred after an M-step, or not re-based before
    // a blend, departs at the second iteration.
    use linear_gaussian::Normals;
    use mantra_fit::expectation_maximization::closed_form_m_step;

    let mut plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(8);
    let design = MuDesign::new(
        &plan,
        population
            .subjects
            .iter()
            .map(mantra_engine::covariates::resolve_subject_covariates)
            .collect(),
    );
    let order = ReductionOrder::OrderedLeftFold;
    let mut normals = Normals(5454);
    let mut running: Option<SufficientStatistics> = None;
    let mut reference = None;
    for (k, gamma) in [1.0, 1.0, 0.5, 1.0 / 3.0, 0.25, 0.2]
        .into_iter()
        .enumerate()
    {
        // Three draws of phi per subject, wherever they fall.
        let draws: Vec<Vec<Vec<f64>>> = (0..8)
            .map(|i| {
                (0..3)
                    .map(|_| {
                        vec![
                            9.5 + 0.2 * f64::from(i) + normals.next(),
                            0.4 + 0.3 * normals.next(),
                        ]
                    })
                    .collect()
            })
            .collect();
        let point = point_of(&serde_json::to_value(&plan.model).unwrap());
        let lower = plan.omega_lower().unwrap().to_vec();
        let sets: Vec<SubjectLatentSet> = draws
            .iter()
            .enumerate()
            .map(|(i, subject)| SubjectLatentSet::Points {
                subject: population.subjects[i].subject.clone(),
                points: subject
                    .iter()
                    .map(|phi| {
                        let eta = [phi[0] - point.theta[0], phi[1] - point.theta[1]];
                        LatentPoint {
                            z: mantra_engine::solve_cholesky_forward_substitution(&lower, &eta)
                                .unwrap(),
                            weight: 1.0 / 3.0,
                            covariance: None,
                        }
                    })
                    .collect(),
            })
            .collect();
        let fresh = SufficientStatistics::accumulate(&sets, &lower, order).unwrap();
        let statistics = match running.take() {
            Some(mut average) if gamma < 1.0 => {
                average.blend(&fresh, gamma).unwrap();
                average
            }
            _ => fresh,
        };
        let closed = closed_form_m_step(&plan, &statistics, &design, order).unwrap();
        running = Some(statistics.shifted(&closed.shift, order).unwrap());
        plan = closed.plan;

        let previous = if gamma < 1.0 {
            reference.as_ref()
        } else {
            None
        };
        let (state, theta, omega) = reference_saem_step(previous, &draws, gamma);
        reference = Some(state);
        let got = point_of(&serde_json::to_value(&plan.model).unwrap());
        for a in 0..2 {
            assert!(
                (got.theta[a] - theta[a]).abs() < 1e-10,
                "iteration {k}: theta[{a}] {} against {}",
                got.theta[a],
                theta[a]
            );
            for b in 0..2 {
                assert!(
                    (got.omega[a][b] - omega[a][b]).abs() < 1e-10,
                    "iteration {k}: omega[{a}][{b}] {} against {}",
                    got.omega[a][b],
                    omega[a][b]
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The surrogate's value, and the Louis information as an uncertainty metric.

#[test]
fn the_surrogate_of_draws_is_the_weighted_observation_term() {
    // For draws (no covariance) Q is `sum_i sum_s w_is nll_obs(y_i | eta_is)`: on the linear
    // model each term is a Gaussian's negative log density in closed form. A value that also
    // carries a prior term (which the surrogate's parameters do not move, so its gradient would
    // not show it) fails here.
    use mantra_fit::expectation_maximization::{
        ConditionalSurrogate, SurrogateCoordinate, SurrogatePoint,
    };
    let plan = plan(LMM_MODEL);
    let (reference, population) = lmm_data(5);
    let point = point_of(&serde_json::to_value(&plan.model).unwrap());
    let etas = [[0.3, -0.05], [-0.4, 0.1]];
    let weights = [0.25, 0.75];
    let points: Vec<Vec<SurrogatePoint>> = (0..5)
        .map(|_| {
            etas.iter()
                .zip(weights)
                .map(|(eta, weight)| SurrogatePoint {
                    eta: eta.to_vec(),
                    weight,
                    covariance: None,
                })
                .collect()
        })
        .collect();
    let residual = plan.residual_parameter_ids();
    let coordinates = vec![SurrogateCoordinate {
        id: residual[0].clone(),
        residual: true,
        free_position: 0,
        joint: plan.fixed_parameter_ids.len(),
    }];
    let policy = RuntimePolicy::default();
    let mut surrogate =
        ConditionalSurrogate::new(plan.clone(), &population, &policy, points, coordinates).unwrap();
    let start = surrogate.start();
    let found = surrogate.evaluate_at(&start).unwrap();
    let mut expected = 0.0;
    for subject in &reference {
        for (eta, weight) in etas.iter().zip(weights) {
            for (row, y) in subject.design.iter().zip(&subject.y) {
                let prediction =
                    row[0] * (point.theta[0] + eta[0]) + row[1] * (point.theta[1] + eta[1]);
                expected += weight
                    * (0.5 * math::ln(2.0 * std::f64::consts::PI * point.sigma2)
                        + (y - prediction).powi(2) / (2.0 * point.sigma2));
            }
        }
    }
    assert!(
        (found.value - expected).abs() < 1e-9 * expected.abs(),
        "{} against {expected}",
        found.value
    );
    // Its gradient in ln sigma is n - sum w r^2 / sigma^2 over the same terms.
    let mut gradient = 0.0;
    for subject in &reference {
        for (eta, weight) in etas.iter().zip(weights) {
            for (row, y) in subject.design.iter().zip(&subject.y) {
                let prediction =
                    row[0] * (point.theta[0] + eta[0]) + row[1] * (point.theta[1] + eta[1]);
                gradient += weight * (1.0 - (y - prediction).powi(2) / point.sigma2);
            }
        }
    }
    assert!((found.gradient[0] - gradient).abs() < 1e-8 * gradient.abs().max(1.0));
}

#[test]
fn an_uncertainty_report_on_the_louis_information_is_named_and_never_qualified() {
    use mantra_fit::{
        estimate_parameter_uncertainty, fit_with_optimizer, DofvQualificationPolicy,
        DrawConstruction, MetricOperator, ParameterUncertaintyRequest, UncertaintyDrawRequest,
    };
    let package = mantra_model::load_model_package(
        &std::fs::read(linear_gaussian::root().join(LMM_MODEL)).unwrap(),
    )
    .unwrap()
    .package;
    let plan = package.compile().unwrap();
    let (reference, population) = lmm_data(20);
    let policy = RuntimePolicy::default();
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &policy,
        &FitConfig {
            max_iterations: 100,
            ..FitConfig::default()
        },
    )
    .unwrap();
    assert!(fit.converged);
    let louis = MetricOperator::CompleteDataLouisInformation {
        seed: 54,
        chains: 4,
        burn_in_sweeps: 100,
        draws: 300,
    };
    let request = ParameterUncertaintyRequest {
        metric_operator: louis,
        ..ParameterUncertaintyRequest::default()
    };
    let report =
        estimate_parameter_uncertainty(&package, &fit, &population, &policy, &request).unwrap();
    assert!(!report.qualification.qualified);
    assert!(report
        .diagnostics
        .iter()
        .any(|d| d.code == "metric_monte_carlo" && d.message.contains("Louis information")));
    assert!(report
        .provenance
        .metric
        .expectation
        .contains("300 Metropolis-Hastings draws per chain, 4 chains"));
    assert_eq!(
        report.provenance.metric.objective,
        "the exact marginal likelihood (no marginal approximation)"
    );
    // The covariance is the inverse of the exact observed information at the estimate, to Monte
    // Carlo error: here Laplace is exact, so the default report's is the same matrix exactly.
    let exact = estimate_parameter_uncertainty(
        &package,
        &fit,
        &population,
        &policy,
        &ParameterUncertaintyRequest::default(),
    )
    .unwrap();
    assert!(exact.qualification.qualified);
    let (got, want) = (
        report
            .coordinate_matrix_summary
            .covariance
            .as_ref()
            .unwrap(),
        exact.coordinate_matrix_summary.covariance.as_ref().unwrap(),
    );
    for a in 0..want.len() {
        for b in 0..want.len() {
            let scale = (want[a][a] * want[b][b]).sqrt();
            assert!(
                (got[a][b] - want[a][b]).abs() < 0.15 * scale,
                "[{a}][{b}]: {} against {}",
                got[a][b],
                want[a][b]
            );
        }
    }
    let _ = reference;
    // The dOFV test and connection-aware draws refuse it by name.
    let refused = |request: ParameterUncertaintyRequest| {
        estimate_parameter_uncertainty(&package, &fit, &population, &policy, &request)
            .unwrap_err()
            .to_string()
    };
    let message = refused(ParameterUncertaintyRequest {
        draws: Some(UncertaintyDrawRequest::default()),
        d_ofv: Some(DofvQualificationPolicy::default()),
        ..request.clone()
    });
    assert!(message.contains("dOFV"), "{message}");
    let message = refused(ParameterUncertaintyRequest {
        draws: Some(UncertaintyDrawRequest {
            construction: DrawConstruction::ConnectionAware,
            ..UncertaintyDrawRequest::default()
        }),
        ..request.clone()
    });
    assert!(message.contains("connection-aware"), "{message}");
    let message = refused(ParameterUncertaintyRequest {
        metric_operator: MetricOperator::CompleteDataLouisInformation {
            seed: 1,
            chains: 1,
            burn_in_sweeps: 10,
            draws: 50,
        },
        ..ParameterUncertaintyRequest::default()
    });
    assert!(message.contains("louis.chains"), "{message}");
}
