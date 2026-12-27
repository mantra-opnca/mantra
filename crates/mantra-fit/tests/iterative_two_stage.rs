//! Issue #307: the iterative two-stage recovery stage.

#![allow(clippy::needless_range_loop)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
use linear_gaussian::{lmm_data, plan, point_of, population, root, Normals, LMM_MODEL, TIMES};
use mantra_fit::{fit_iterative_two_stage, FitConfig, IterativeTwoStageStop, PopulationObjective};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

fn config(max_iterations: usize) -> FitConfig {
    FitConfig {
        max_iterations,
        population_objective: PopulationObjective::IterativeTwoStageGaussian,
        ..FitConfig::default()
    }
}

#[test]
fn the_stage_runs_on_a_mu_referenced_one_compartment_model() {
    let plan = plan("validation/basic/fixtures/simple_initial.model.json");
    let population = population("validation/basic/fixtures/simple_population.events.json");
    let result =
        fit_iterative_two_stage(&plan, &population, &RuntimePolicy::default(), &config(50))
            .unwrap();
    eprintln!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "stop": result.stop, "objective": result.objective,
            "iterations": result.iterations.iter().map(|i| (i.laplace_objective, i.chart_change, i.surrogate_before, i.surrogate_after)).collect::<Vec<_>>(),
            "mu": result.mu_reference,
        }))
        .unwrap()
    );
    assert!(result.objective.is_finite());
    assert_ne!(result.stop, IterativeTwoStageStop::MStepFailed);
}

// ---------------------------------------------------------------------------------------------
// The linear-Gaussian oracle: on `y = A_i + B_i t + e` with `(A_i, B_i) = (A, B) + eta` the
// E-step is exact, the surrogate is the exact EM objective, and the stage (its conditional
// maximization run to convergence) is exact EM, iterate by iterate.

use mantra_fit::IterativeTwoStagePolicy;
use mantra_reference::em::{
    reference_linear_gaussian_ecm_step_with_covariate, reference_linear_gaussian_em_step,
    reference_linear_gaussian_marginal_score,
    reference_linear_gaussian_marginal_score_with_covariate, LinearGaussianCovariatePoint,
    LinearGaussianPoint, LinearGaussianSubject,
};

fn exact_config(max_iterations: usize) -> FitConfig {
    FitConfig {
        max_iterations,
        gradient_tolerance: 1e-13,
        population_objective: PopulationObjective::IterativeTwoStageGaussian,
        iterative_two_stage: Some(IterativeTwoStagePolicy {
            conditional_maximization_steps: 60,
            fixed_point_tolerance: 1e-12,
            ..IterativeTwoStagePolicy::default()
        }),
        ..FitConfig::default()
    }
}

fn close(a: &LinearGaussianPoint, b: &LinearGaussianPoint, tolerance: f64) -> Result<(), String> {
    let mut worst: f64 = 0.0;
    for (x, y) in a.theta.iter().zip(&b.theta) {
        worst = worst.max((x - y).abs() / y.abs().max(1.0));
    }
    for i in 0..2 {
        for j in 0..2 {
            let scale = (b.omega[i][i] * b.omega[j][j]).sqrt();
            worst = worst.max((a.omega[i][j] - b.omega[i][j]).abs() / scale);
        }
    }
    worst = worst.max((a.sigma2 - b.sigma2).abs() / b.sigma2);
    if worst <= tolerance {
        Ok(())
    } else {
        Err(format!(
            "worst relative difference {worst:e}: {a:?} vs {b:?}"
        ))
    }
}

#[test]
fn on_a_linear_gaussian_model_the_stage_is_exact_em_iterate_by_iterate() {
    let plan = plan(LMM_MODEL);
    let (reference, population) = lmm_data(40);
    let mut expected = point_of(&serde_json::to_value(&plan.model).unwrap());
    for k in 1..=5 {
        expected = reference_linear_gaussian_em_step(&reference, &expected);
        let result = fit_iterative_two_stage(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &exact_config(k),
        )
        .unwrap();
        assert_eq!(result.stop, IterativeTwoStageStop::Budget, "iteration {k}");
        assert!(result.iterations.iter().all(|i| i.accepted));
        let got = point_of(&serde_json::to_value(&result.model).unwrap());
        close(&got, &expected, 1e-8).unwrap_or_else(|e| panic!("iteration {k}: {e}"));
    }
}

#[test]
fn on_a_linear_gaussian_model_the_fixed_point_is_the_exact_maximum_likelihood_estimate() {
    let plan = plan(LMM_MODEL);
    let (reference, population) = lmm_data(40);
    let config = FitConfig {
        iterative_two_stage: Some(IterativeTwoStagePolicy {
            conditional_maximization_steps: 60,
            fixed_point_tolerance: 1e-9,
            ..IterativeTwoStagePolicy::default()
        }),
        ..exact_config(2000)
    };
    let result =
        fit_iterative_two_stage(&plan, &population, &RuntimePolicy::default(), &config).unwrap();
    assert!(result.converged, "{:?}", result.stop);
    let point = point_of(&serde_json::to_value(&result.model).unwrap());
    let (_, d_theta, d_omega, d_sigma2) =
        reference_linear_gaussian_marginal_score(&reference, &point);
    // The exact marginal score, in units of each coordinate's own scale.
    for (k, d) in d_theta.iter().enumerate() {
        assert!(
            (d * point.omega[k][k].sqrt()).abs() < 1e-4,
            "theta {k}: {d}"
        );
    }
    for i in 0..2 {
        for j in 0..2 {
            let scale = (point.omega[i][i] * point.omega[j][j]).sqrt();
            assert!(
                (d_omega[i][j] * scale).abs() < 1e-4,
                "omega {i}{j}: {d_omega:?}"
            );
        }
    }
    assert!((d_sigma2 * point.sigma2).abs() < 1e-4, "sigma2: {d_sigma2}");
    // Laplace is exact here, so the reported value is the exact marginal at the MLE.
    let (loglik, ..) = reference_linear_gaussian_marginal_score(&reference, &point);
    assert!(
        (result.objective + loglik).abs() < 1e-8 * loglik.abs(),
        "{} vs {}",
        result.objective,
        -loglik
    );
}

// ---------------------------------------------------------------------------------------------
// The shared M-step from weighted points (the interface #54 and #304 call): against the
// reference M-step where every effect is mu-referenced, and against the complete-data
// likelihood's own stationarity (by finite differences of the reference log-likelihood) where
// structure, replicas and effects that are not mu-referenced make the closed form non-trivial.

use mantra_engine::solve_cholesky_forward_substitution;
use mantra_fit::expectation_maximization::{
    closed_form_m_step, LatentPoint, MuDesign, SubjectLatentSet, SufficientStatistics,
};
use mantra_fit::FailedSubjectPolicy;
use mantra_reference::em::{
    reference_complete_data_loglik, reference_m_step_all_mu_referenced, WeightedLatentPoint,
};
use mantra_types::{ReductionOrder, SubjectId};

/// Deterministic latent points in latent units: subject `i` gets one Gaussian point (a mean and
/// a covariance) when `i` is even, three equally weighted draws with no covariance when odd.
fn synthetic_points(q: usize, subjects: usize) -> Vec<Vec<WeightedLatentPoint>> {
    let mut normals = Normals(9001);
    (0..subjects)
        .map(|i| {
            if i % 2 == 0 {
                let eta: Vec<f64> = (0..q).map(|_| 0.4 * normals.next()).collect();
                // A positive definite covariance: B B^T / q + 0.01 I.
                let b: Vec<Vec<f64>> = (0..q)
                    .map(|_| (0..q).map(|_| 0.2 * normals.next()).collect())
                    .collect();
                let c = (0..q)
                    .map(|r| {
                        (0..q)
                            .map(|s| {
                                (0..q).map(|k| b[r][k] * b[s][k]).sum::<f64>() / q as f64
                                    + if r == s { 0.01 } else { 0.0 }
                            })
                            .collect()
                    })
                    .collect();
                vec![(eta, 1.0, Some(c))]
            } else {
                (0..3)
                    .map(|_| {
                        let eta: Vec<f64> = (0..q).map(|_| 0.4 * normals.next()).collect();
                        (eta, 1.0 / 3.0, None)
                    })
                    .collect()
            }
        })
        .collect()
}

/// The points as the M-step takes them: whitened by the plan's factor.
fn latent_sets(lower: &[Vec<f64>], points: &[Vec<WeightedLatentPoint>]) -> Vec<SubjectLatentSet> {
    let whiten = |c: &Vec<Vec<f64>>| -> Vec<Vec<f64>> {
        let q = lower.len();
        let mut left = vec![vec![0.0; q]; q];
        for j in 0..q {
            let column: Vec<f64> = (0..q).map(|i| c[i][j]).collect();
            let solved = solve_cholesky_forward_substitution(lower, &column).unwrap();
            for i in 0..q {
                left[i][j] = solved[i];
            }
        }
        left.iter()
            .map(|row| solve_cholesky_forward_substitution(lower, row).unwrap())
            .collect()
    };
    points
        .iter()
        .enumerate()
        .map(|(i, set)| SubjectLatentSet::Points {
            subject: SubjectId(format!("s{i}")),
            points: set
                .iter()
                .map(|(eta, weight, c)| LatentPoint {
                    z: solve_cholesky_forward_substitution(lower, eta).unwrap(),
                    weight: *weight,
                    covariance: c.as_ref().map(whiten),
                })
                .collect(),
        })
        .collect()
}

#[test]
fn the_weighted_point_m_step_is_the_reference_m_step_where_every_effect_is_mu_referenced() {
    let plan = plan("validation/basic/fixtures/simple_initial.model.json");
    let lower = plan.omega_lower().unwrap().to_vec();
    let points = synthetic_points(lower.len(), 12);
    let stats = SufficientStatistics::accumulate(
        &latent_sets(&lower, &points),
        &lower,
        ReductionOrder::OrderedLeftFold,
    )
    .unwrap();
    let update = closed_form_m_step(
        &plan,
        &stats,
        &MuDesign::new(&plan, vec![Default::default(); stats.subjects]),
        ReductionOrder::OrderedLeftFold,
    )
    .unwrap();
    let (mean, omega) = reference_m_step_all_mu_referenced(&points);
    for (j, effect) in plan.eta_ids.iter().enumerate() {
        let moved = update.moves.iter().find(|m| m.effect == *effect).unwrap();
        // Log charts: theta' = theta exp(mean_j).
        let expected = moved.from * mantra_types::math::exp(mean[j]);
        assert!(
            (moved.to - expected).abs() < 1e-12 * expected,
            "{}: {} vs {expected}",
            effect.0,
            moved.to
        );
    }
    for i in 0..lower.len() {
        for j in 0..lower.len() {
            let scale = (omega[i][i] * omega[j][j]).sqrt();
            assert!(
                (update.plan.omega[i][j] - omega[i][j]).abs() < 1e-12 * scale,
                "omega[{i}][{j}]: {} vs {}",
                update.plan.omega[i][j],
                omega[i][j]
            );
        }
    }
    // Rebased to another factor, the statistics are the same moments in latent units.
    let other = vec![
        vec![0.5, 0.0, 0.0],
        vec![0.1, 0.3, 0.0],
        vec![-0.2, 0.05, 0.7],
    ];
    let rebased = stats.rebased(&other).unwrap();
    let latent = |s: &SufficientStatistics| {
        let b = &s.blocks[0];
        let q = b.basis.len();
        (0..q)
            .map(|i| {
                (0..q)
                    .map(|j| {
                        (0..q)
                            .flat_map(|a| (0..q).map(move |c| (a, c)))
                            .map(|(a, c)| b.basis[i][a] * b.second[a][c] * b.basis[j][c])
                            .sum::<f64>()
                    })
                    .collect::<Vec<f64>>()
            })
            .collect::<Vec<_>>()
    };
    let (before, after) = (latent(&stats), latent(&rebased));
    for i in 0..3 {
        for j in 0..3 {
            assert!((before[i][j] - after[i][j]).abs() < 1e-12 * before[i][i].abs().max(1.0));
        }
    }
}

/// `structure` and `same` replicas, with effects that are and are not mu-referenced: the new
/// Omega maximizes the complete-data log-likelihood over the declared structure at the new means
/// (its gradient along every free cell is zero), and the new means maximize it at the old Omega.
#[test]
fn the_constrained_m_step_is_stationary_for_the_complete_data_likelihood() {
    let mut block_diagonal: Value = serde_json::from_slice(
        &std::fs::read(root().join("validation/basic/fixtures/simple_initial.model.json")).unwrap(),
    )
    .unwrap();
    block_diagonal["scientific_model"]["random_effects"][0]["structure"] =
        json!({"kind": "block_diagonal", "blocks": [["ETA_CL", "ETA_V"], ["ETA_KA"]]});
    let block_diagonal = load_model_package(&serde_json::to_vec(&block_diagonal).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    for (name, plan) in [
        (
            "dense",
            plan("validation/basic/fixtures/simple_initial.model.json"),
        ),
        ("block_diagonal", block_diagonal),
        (
            "same_replicas",
            plan("fixtures/one_compartment_oral_iov_same.model.json"),
        ),
    ] {
        let lower = plan.omega_lower().unwrap().to_vec();
        let q = lower.len();
        let points = synthetic_points(q, 14);
        let stats = SufficientStatistics::accumulate(
            &latent_sets(&lower, &points),
            &lower,
            ReductionOrder::OrderedLeftFold,
        )
        .unwrap();
        let update = closed_form_m_step(
            &plan,
            &stats,
            &MuDesign::new(&plan, vec![Default::default(); stats.subjects]),
            ReductionOrder::OrderedLeftFold,
        )
        .unwrap();
        // The mean shift in latent units, per effect (zero where not mu-referenced).
        let mut delta = vec![0.0; q];
        for moved in &update.moves {
            let j = plan
                .eta_ids
                .iter()
                .position(|e| *e == moved.effect)
                .unwrap();
            delta[j] = mantra_types::math::ln(moved.to / moved.from);
        }
        let loglik = |omega: &[Vec<f64>], delta: &[f64]| {
            reference_complete_data_loglik(&points, delta, omega)
        };
        // Omega's free cells, moved inside the declared structure.
        let free = plan.omega_free_indices();
        let new_free: Vec<Vec<f64>> = free
            .iter()
            .map(|&i| free.iter().map(|&j| update.plan.omega[i][j]).collect())
            .collect();
        let groups = plan.free_omega_structure();
        let same_group = |a: usize, b: usize| {
            groups
                .as_ref()
                .is_none_or(|g| g.iter().any(|m| m.contains(&a) && m.contains(&b)))
        };
        for a in 0..free.len() {
            for b in 0..=a {
                if !same_group(a, b) {
                    continue;
                }
                let at = |h: f64| {
                    let mut cells = new_free.clone();
                    cells[a][b] += h;
                    if a != b {
                        cells[b][a] += h;
                    }
                    loglik(&plan.expand_omega_like(&cells), &delta)
                };
                let h = 1e-6 * (new_free[a][a] * new_free[b][b]).sqrt();
                let gradient = (at(h) - at(-h)) / (2.0 * h);
                let scale = (new_free[a][a] * new_free[b][b]).sqrt();
                assert!(
                    (gradient * scale).abs() < 1e-5,
                    "{name}: d loglik / d omega[{a}][{b}] = {gradient}"
                );
            }
        }
        // The means, at the old Omega.
        for moved in &update.moves {
            let j = plan
                .eta_ids
                .iter()
                .position(|e| *e == moved.effect)
                .unwrap();
            let at = |h: f64| {
                let mut shifted = delta.clone();
                shifted[j] += h;
                loglik(&plan.omega, &shifted)
            };
            let h = 1e-6 * plan.omega[j][j].sqrt();
            let gradient = (at(h) - at(-h)) / (2.0 * h);
            assert!(
                (gradient * plan.omega[j][j].sqrt()).abs() < 1e-5,
                "{name}: d loglik / d mean[{j}] = {gradient}"
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Failed subjects, refusals and the declared contract.

#[test]
fn a_failed_subject_update_is_named_and_stays_in_the_denominator() {
    let plan = plan("validation/error-handling/fixtures/oral_1eta_lognormal.model.json");
    let population = population("validation/error-handling/fixtures/mixed_population.events.json");
    for policy in [
        FailedSubjectPolicy::RefuseIteration,
        FailedSubjectPolicy::CarryPrevious,
    ] {
        let config = FitConfig {
            iterative_two_stage: Some(IterativeTwoStagePolicy {
                failed_subject: policy,
                ..IterativeTwoStagePolicy::default()
            }),
            ..config(10)
        };
        let result =
            fit_iterative_two_stage(&plan, &population, &RuntimePolicy::default(), &config)
                .unwrap();
        // The failing subject fails from the start, so there is nothing to carry either.
        assert_eq!(
            result.stop,
            IterativeTwoStageStop::FailedSubjectUpdate,
            "{policy:?}"
        );
        assert!(!result.converged);
        assert_eq!(result.total_subjects, 3);
        assert_eq!(result.failures.len(), 1, "{policy:?}");
        assert_eq!(result.iterations[0].failed_subjects.len(), 1);
        assert!(!result.finite_accepted_point);
        assert!(result.latent_seed.is_none());
    }
}

#[test]
fn every_unsupported_feature_and_request_is_refused_by_name() {
    let simple = population("validation/basic/fixtures/simple_population.events.json");
    // Every record family but process noise is taken (`tests/record_family_consumers.rs`).
    // Mixtures are taken but for a class covariance (`tests/mixture_em_stages.rs`).
    for (model, needle) in [
        (
            "fixtures/one_compartment_iv_bolus_group_only.model.json",
            "group",
        ),
        (
            "fixtures/one_compartment_oral_bounded_iov.model.json",
            "occasion",
        ),
    ] {
        let error =
            fit_iterative_two_stage(&plan(model), &simple, &RuntimePolicy::default(), &config(5))
                .unwrap_err()
                .to_string();
        assert!(error.contains(needle), "{model}: {error}");
    }
    let plan = plan("validation/basic/fixtures/simple_initial.model.json");
    let refused = |config: FitConfig, needle: &str| {
        let error = fit_iterative_two_stage(&plan, &simple, &RuntimePolicy::default(), &config)
            .unwrap_err()
            .to_string();
        assert!(error.contains(needle), "{needle}: {error}");
    };
    refused(
        FitConfig {
            marginal_approximation: mantra_model::MarginalApproximation::from_nodes(3).unwrap(),
            ..config(5)
        },
        "marginal_approximation",
    );
    refused(
        FitConfig {
            stopping: mantra_fit::StoppingPolicy {
                conditional_hessian_stop_below: Some(0.1),
                ..Default::default()
            },
            ..config(5)
        },
        "conditional_hessian_stop_below",
    );
    refused(
        FitConfig {
            population_objective: PopulationObjective::MarginalIntegral,
            ..config(5)
        },
        "declare it",
    );
    refused(
        FitConfig {
            iterative_two_stage: Some(IterativeTwoStagePolicy {
                conditional_maximization_steps: 0,
                ..IterativeTwoStagePolicy::default()
            }),
            ..config(5)
        },
        "conditional_maximization_steps",
    );
    // A marginal optimizer refuses the stage's objective, and a marginal fit refuses its rules.
    let error = mantra_fit::fit_with_optimizer(
        mantra_fit::OptimizerKind::Rtr,
        &plan,
        &simple,
        &RuntimePolicy::default(),
        &config(5),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("IterativeTwoStageGaussian"), "{error}");
    let error = mantra_fit::fit_with_optimizer(
        mantra_fit::OptimizerKind::Rtr,
        &plan,
        &simple,
        &RuntimePolicy::default(),
        &FitConfig {
            iterative_two_stage: Some(IterativeTwoStagePolicy::default()),
            ..FitConfig::default()
        },
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("iterative_two_stage rules"), "{error}");
}

/// Strict mode is bitwise thread-invariant: the reduction order is the policy's, not the pool's.
#[test]
fn the_stage_is_bitwise_identical_at_every_thread_count() {
    let plan = plan("validation/basic/fixtures/simple_initial.model.json");
    let population = population("validation/basic/fixtures/simple_population.events.json");
    let at = |threads| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        serde_json::to_string(
            &fit_iterative_two_stage(&plan, &population, &policy, &config(20)).unwrap(),
        )
        .unwrap()
    };
    let reference = at(1);
    for threads in [2, 4, 8] {
        assert_eq!(at(threads), reference, "{threads} threads");
    }
}

// ---------------------------------------------------------------------------------------------
// Mu-referenced covariate terms (owner decision, issue #307): a time-invariant covariate's
// coefficient that no other parameter shares is part of the mu, beside fixed adjustments.

/// `A_i = A + BETA * X + ETA_A`, `B_i = B + ETA_B`, X a covariate declared once per subject.
fn lmm_covariate_plan() -> ExecutableModelPlan {
    let mut document: Value =
        serde_json::from_slice(&std::fs::read(root().join(LMM_MODEL)).unwrap()).unwrap();
    let model = &mut document["scientific_model"];
    model["parameters"].as_array_mut().unwrap().push(json!(
        {"id": "BETA", "value": 0.0, "unit": {"symbol": "mg"}, "domain": "real", "role": "structural"}
    ));
    model["individual_parameters"][0]["expression"] = json!({"op": "add", "args": [
        {"op": "fixed", "id": "A"},
        {"op": "multiply", "args": [{"op": "fixed", "id": "BETA"}, {"op": "covariate", "id": "X"}]},
        {"op": "random_effect", "id": "ETA_A"}
    ]});
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn lmm_covariate_data(
    subjects: usize,
) -> (Vec<LinearGaussianSubject>, Vec<f64>, SegmentedPopulation) {
    let mut normals = Normals(4242);
    let mut records = Vec::new();
    let mut reference = Vec::new();
    let mut xs = Vec::new();
    let mut row = 0;
    for i in 0..subjects {
        let x = 0.5 * ((i % 5) as f64 - 2.0);
        xs.push(x);
        let z1 = normals.next();
        let z2 = normals.next();
        let eta_a = z1;
        let eta_b = 0.05 * z1 + (0.04f64 - 0.0025).sqrt() * z2;
        records.push(json!({"subject": format!("s{i:03}"), "time": 0.0, "order": null,
                            "source_row": row, "kind": "covariate_value", "covariate": "X", "value": x}));
        row += 1;
        let mut y = Vec::new();
        for &t in &TIMES {
            let value = 10.0 + 0.8 * x + eta_a + (0.5 + eta_b) * t + 0.3 * normals.next();
            y.push(value);
            records.push(
                json!({"subject": format!("s{i:03}"), "time": t, "order": null,
                                "source_row": row, "kind": "observation", "value": value}),
            );
            row += 1;
        }
        reference.push(LinearGaussianSubject {
            design: TIMES.iter().map(|&t| vec![1.0, t]).collect(),
            y,
        });
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "X", "value": {"type": "numeric", "unit": "1", "lower": -10.0, "upper": 10.0},
                        "missingness": {"policy": "forbidden"}}],
        "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    (
        reference,
        xs,
        compile_event_document(&events.document).unwrap(),
    )
}

fn covariate_point_of(model: &Value) -> LinearGaussianCovariatePoint {
    let base = point_of(model);
    let beta = model["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "BETA")
        .unwrap()["value"]
        .as_f64()
        .unwrap();
    LinearGaussianCovariatePoint {
        theta: base.theta,
        beta,
        omega: base.omega,
        sigma2: base.sigma2,
    }
}

#[test]
fn a_time_invariant_covariate_coefficient_is_regressed_and_the_stage_is_exact_ecm() {
    let plan = lmm_covariate_plan();
    let reference_term = &plan
        .mu_reference
        .of_population(&mantra_model::SemanticId("A".into()))
        .unwrap()
        .covariate_terms;
    assert_eq!(reference_term.len(), 1);
    assert_eq!(reference_term[0].coefficient.0, "BETA");
    let (reference, xs, population) = lmm_covariate_data(40);
    let mut expected = covariate_point_of(&serde_json::to_value(&plan.model).unwrap());
    for k in 1..=4 {
        expected = reference_linear_gaussian_ecm_step_with_covariate(&reference, &xs, &expected);
        let result = fit_iterative_two_stage(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &exact_config(k),
        )
        .unwrap();
        assert_eq!(result.regressed_coefficients, vec!["BETA".to_string()]);
        assert!(result.iterations[0]
            .population_moves
            .iter()
            .any(|m| m.population.0 == "BETA"));
        let got = covariate_point_of(&serde_json::to_value(&result.model).unwrap());
        assert!(
            (got.beta - expected.beta).abs() < 1e-8,
            "iteration {k}: beta {} vs {}",
            got.beta,
            expected.beta
        );
        let as_plain = |p: &LinearGaussianCovariatePoint| LinearGaussianPoint {
            theta: p.theta.clone(),
            omega: p.omega.clone(),
            sigma2: p.sigma2,
        };
        close(&as_plain(&got), &as_plain(&expected), 1e-8)
            .unwrap_or_else(|e| panic!("iteration {k}: {e}"));
    }
    // At its fixed point the exact marginal score vanishes, beta's included.
    let config = FitConfig {
        iterative_two_stage: Some(IterativeTwoStagePolicy {
            conditional_maximization_steps: 60,
            fixed_point_tolerance: 1e-9,
            ..IterativeTwoStagePolicy::default()
        }),
        ..exact_config(3000)
    };
    let result =
        fit_iterative_two_stage(&plan, &population, &RuntimePolicy::default(), &config).unwrap();
    assert!(result.converged, "{:?}", result.stop);
    let point = covariate_point_of(&serde_json::to_value(&result.model).unwrap());
    let (_, d_theta, d_beta, d_omega, d_sigma2) =
        reference_linear_gaussian_marginal_score_with_covariate(&reference, &xs, &point);
    let sd = point.omega[0][0].sqrt();
    assert!((d_beta * sd).abs() < 1e-4, "beta: {d_beta}");
    assert!((d_theta[0] * sd).abs() < 1e-4 && (d_theta[1] * point.omega[1][1].sqrt()).abs() < 1e-4);
    assert!((d_sigma2 * point.sigma2).abs() < 1e-4);
    for i in 0..2 {
        for j in 0..2 {
            let scale = (point.omega[i][i] * point.omega[j][j]).sqrt();
            assert!((d_omega[i][j] * scale).abs() < 1e-4, "omega {i}{j}");
        }
    }
}

#[test]
fn allometric_adjustments_and_exponents_are_read_on_the_log_chart() {
    // A fixed adjustment, (WT/70) with no coefficient, is an offset: CL stays mu-referenced with
    // no covariate term.
    let fixed = plan("validation/basic/fixtures/simple_covariate.model.json");
    let cl = fixed
        .mu_reference
        .of_population(&mantra_model::SemanticId("CL".into()))
        .unwrap();
    assert!(cl.covariate_terms.is_empty());
    // An estimated exponent, (WT/70)^THETA_ALLO, is THETA_ALLO * ln(WT/70) on the log chart.
    let estimated = plan(
        "validation/covariates_time_varying/fixtures/oracle_one_compartment_linear.model.json",
    );
    let cl = estimated
        .mu_reference
        .of_population(&mantra_model::SemanticId("CL".into()))
        .unwrap();
    assert_eq!(cl.covariate_terms.len(), 1);
    assert_eq!(cl.covariate_terms[0].coefficient.0, "THETA_ALLO");
    assert!(matches!(
        cl.covariate_terms[0].regressor,
        mantra_model::Expression::Log { .. }
    ));
}

#[test]
fn a_time_varying_covariate_coefficient_is_left_to_the_surrogate_and_named() {
    let plan = plan(
        "validation/covariates_time_varying/fixtures/oracle_one_compartment_linear.model.json",
    );
    let population =
        population("validation/covariates_time_varying/fixtures/population_series.events.json");
    let result =
        fit_iterative_two_stage(&plan, &population, &RuntimePolicy::default(), &config(3)).unwrap();
    assert!(result.regressed_coefficients.is_empty());
    let (coefficient, why) = &result.unregressed_coefficients[0];
    assert_eq!(coefficient, "THETA_ALLO");
    assert!(why.contains("time-varying covariate WT"), "{why}");
    // The intercept keeps its closed form all the same.
    assert!(result.iterations[0]
        .population_moves
        .iter()
        .any(|m| m.population.0 == "CL"));
}

#[test]
fn a_coefficient_shared_by_two_parameters_is_not_in_either_mu() {
    let mut document: Value =
        serde_json::from_slice(&std::fs::read(root().join(LMM_MODEL)).unwrap()).unwrap();
    let model = &mut document["scientific_model"];
    model["parameters"].as_array_mut().unwrap().push(json!(
        {"id": "BETA", "value": 0.0, "unit": {"symbol": "mg"}, "domain": "real", "role": "structural"}
    ));
    let term = json!({"op": "multiply", "args": [{"op": "fixed", "id": "BETA"}, {"op": "covariate", "id": "X"}]});
    model["individual_parameters"][0]["expression"] = json!({"op": "add", "args": [
        {"op": "fixed", "id": "A"}, term.clone(), {"op": "random_effect", "id": "ETA_A"}]});
    model["individual_parameters"][1]["expression"] = json!({"op": "add", "args": [
        {"op": "fixed", "id": "B"}, term, {"op": "random_effect", "id": "ETA_B"}]});
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    for population in ["A", "B"] {
        let reference = plan
            .mu_reference
            .of_population(&mantra_model::SemanticId(population.into()))
            .unwrap();
        assert!(reference.covariate_terms.is_empty(), "{population}");
    }
}

/// The relaxed numerical mode (docs/execution-contract.md): every sum of the stage, the E-step's,
/// the M-step's statistics and the surrogate's, goes through the declared pairwise tree, the
/// result is the same bits at every thread count and says so, and it ends where the strict stage
/// does to its fixed-point tolerance.
#[test]
fn the_relaxed_mode_is_thread_invariant_named_and_ends_where_strict_does() {
    use mantra_types::{ExecutionPolicy, NumericalMode};
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(20);
    let config = FitConfig {
        iterative_two_stage: Some(IterativeTwoStagePolicy {
            conditional_maximization_steps: 60,
            fixed_point_tolerance: 1e-9,
            ..IterativeTwoStagePolicy::default()
        }),
        ..exact_config(3000)
    };
    let fit = |mode: NumericalMode, threads: usize| {
        let policy = RuntimePolicy {
            execution: ExecutionPolicy {
                numerical_mode: mode,
                ..ExecutionPolicy::default()
            },
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        fit_iterative_two_stage(&plan, &population, &policy, &config).unwrap()
    };
    let strict = fit(NumericalMode::Strict, 2);
    assert!(strict.execution.is_none());
    let recording = mantra_exec::recording::Recording::new();
    let relaxed = recording.run(|| fit(NumericalMode::Relaxed, 2));
    let counted = recording.counters();
    assert!(counted.reductions_pairwise_tree > 0, "{counted:?}");
    assert_eq!(counted.reductions_left_fold, 0, "{counted:?}");
    let written = serde_json::to_value(&relaxed).unwrap();
    assert_eq!(
        written["execution"],
        json!({"numerical_mode": "relaxed", "reduction": "pairwise_tree"})
    );
    for threads in [1, 5] {
        assert_eq!(
            serde_json::to_value(fit(NumericalMode::Relaxed, threads)).unwrap(),
            written
        );
    }
    assert!(strict.converged && relaxed.converged);
    let (a, b) = (
        point_of(&serde_json::to_value(&strict.model).unwrap()),
        point_of(&serde_json::to_value(&relaxed.model).unwrap()),
    );
    close(&b, &a, 1e-7).unwrap();
}

/// Issue #56/#103: a network's output reaches its individual parameter only through the synthetic
/// `__network::` definitions it is lowered to, so on `CL * network(WT, AGE) * exp(ETA_CL)` the
/// mu-reference proves `CL` with no covariate term: no weight is ever a regressed coefficient,
/// whatever the network's shape. The M-step's closed form moves `CL` (the shear keeps the network
/// factor as it is) and the surrogate moves the weights, and the Laplace value falls.
#[test]
fn a_network_parameter_is_mu_referenced_without_terms_and_its_weights_are_the_surrogates() {
    let package = load_model_package(include_bytes!(
        "../../../fixtures/neural_covariate.model.json"
    ))
    .unwrap()
    .package;
    let weights: Vec<String> = package.scientific_model.networks[0]
        .parameters()
        .iter()
        .map(|id| id.0.clone())
        .collect();
    let events = load_event_document(include_bytes!(
        "../../../fixtures/neural_covariate.events.json"
    ))
    .unwrap();
    let population = compile_event_document(&events.document).unwrap();
    let plan = package.compile().unwrap();
    let result =
        fit_iterative_two_stage(&plan, &population, &RuntimePolicy::default(), &config(4)).unwrap();

    let cl = result
        .mu_reference
        .referenced
        .iter()
        .find(|r| r.parameter.0 == "CL_i")
        .expect("CL_i is mu-referenced");
    assert_eq!(cl.population.0, "CL");
    assert!(cl.covariate_terms.is_empty(), "{:?}", cl.covariate_terms);
    for weight in &weights {
        assert!(!result.regressed_coefficients.contains(weight), "{weight}");
        assert!(
            result
                .unregressed_coefficients
                .iter()
                .all(|(id, _)| id != weight),
            "{weight}"
        );
    }

    let first = &result.iterations[0];
    assert!(first.accepted, "{:?}", first.refusal);
    assert!(first
        .population_moves
        .iter()
        .any(|m| m.population.0 == "CL" && m.from != m.to));
    let before = |id: &str| {
        package
            .scientific_model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    let after = |id: &str| {
        result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    assert!(weights.iter().any(|w| after(w) != before(w)));
    assert!(result.objective < first.laplace_objective);
}

// ---------------------------------------------------------------------------------------------
// Issue #440: left-censored records. The E-step is no longer exact, so the stage is held to an
// independent two-stage iteration written from its definition (`mantra-reference`'s
// `reference_censored_linear_gaussian_its_step`: its own Newton mode with `-ln Phi` terms, the
// inverse conditional Hessian, the closed-form moments and a golden-section sigma), iterate by
// iterate.

use mantra_reference::em::{
    reference_censored_linear_gaussian_its_step, CensoredLinearGaussianSubject,
};

const CENSORING_LIMIT: f64 = 10.5;

/// The linear-Gaussian data with every observation below `CENSORING_LIMIT` reported only as
/// below it, in the population and in the oracle's subjects alike.
fn censored_lmm_data(
    subjects: usize,
) -> (
    Vec<CensoredLinearGaussianSubject>,
    mantra_data::SegmentedPopulation,
    usize,
) {
    let (reference, mut population) = lmm_data(subjects);
    let mut censored = 0;
    let mut out = Vec::new();
    for (subject, record_set) in reference.iter().zip(population.subjects.iter_mut()) {
        let mut lloq = Vec::new();
        let observations: Vec<_> = record_set
            .events
            .iter_mut()
            .filter(|r| matches!(r.event, mantra_data::EventKind::Observation { .. }))
            .collect();
        assert_eq!(observations.len(), subject.y.len());
        for (record, &y) in observations.into_iter().zip(&subject.y) {
            if y < CENSORING_LIMIT {
                record.event = mantra_data::EventKind::left_censored(CENSORING_LIMIT);
                lloq.push(Some(CENSORING_LIMIT));
                censored += 1;
            } else {
                lloq.push(None);
            }
        }
        out.push(CensoredLinearGaussianSubject {
            design: subject.design.clone(),
            y: subject.y.clone(),
            lloq,
        });
    }
    (out, population, censored)
}

#[test]
fn with_left_censored_records_the_stage_is_the_independent_two_stage_iteration() {
    let plan = plan(LMM_MODEL);
    let (reference, population, censored) = censored_lmm_data(40);
    assert!(
        censored > 20 && censored < 100,
        "{censored} censored of 200"
    );
    let mut expected = point_of(&serde_json::to_value(&plan.model).unwrap());
    let mut accepted = 0;
    for k in 1..=4 {
        let result = fit_iterative_two_stage(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &exact_config(k),
        )
        .unwrap();
        // An approximate E-step does not make the iteration monotone in the Laplace value: where
        // an iterate raises it the stage stops and reports the last accepted one, by name.
        if result.stop == IterativeTwoStageStop::LaplaceIncrease {
            break;
        }
        assert_eq!(result.stop, IterativeTwoStageStop::Budget, "iteration {k}");
        expected = reference_censored_linear_gaussian_its_step(&reference, &expected);
        let got = point_of(&serde_json::to_value(&result.model).unwrap());
        close(&got, &expected, 1e-7).unwrap_or_else(|e| panic!("iteration {k}: {e}"));
        accepted += 1;
    }
    assert!(accepted >= 2, "{accepted} iterates compared");
}

#[test]
fn without_a_censored_record_the_censored_oracle_is_exact_em() {
    let (reference, _) = lmm_data(10);
    let censored: Vec<_> = reference
        .iter()
        .map(|s| CensoredLinearGaussianSubject {
            design: s.design.clone(),
            y: s.y.clone(),
            lloq: vec![None; s.y.len()],
        })
        .collect();
    let plan = plan(LMM_MODEL);
    let start = point_of(&serde_json::to_value(&plan.model).unwrap());
    close(
        &reference_censored_linear_gaussian_its_step(&censored, &start),
        &reference_linear_gaussian_em_step(&reference, &start),
        1e-10,
    )
    .unwrap();
}

#[test]
fn a_right_censored_record_is_refused_by_name() {
    let plan = plan(LMM_MODEL);
    let (_, mut population) = lmm_data(6);
    let record = population.subjects[0]
        .events
        .iter_mut()
        .find(|r| matches!(r.event, mantra_data::EventKind::Observation { .. }))
        .unwrap();
    record.event = mantra_data::EventKind::right_censored(20.0);
    let error = fit_iterative_two_stage(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &exact_config(3),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("right"), "{error}");
}

#[path = "support/omega_sigma.rs"]
mod omega_sigma;

/// A free Omega cell in an expression makes the records depend on Omega once the effects are
/// given. The Laplace chain folds that read onto the covariance chart; no EM, sampling or support
/// step does, so each refuses the plan rather than return an estimate without the term.
#[test]
fn a_free_omega_read_is_refused_by_every_stage_that_would_drop_it() {
    use mantra_fit::{fit_with_optimizer, OptimizerKind, PopulationObjective};
    let plan = omega_sigma::OmegaModel::VarianceForm.start_plan();
    let population = omega_sigma::omega_cohort(1, 6);
    for (optimizer, objective) in [
        (
            OptimizerKind::IterativeTwoStage,
            PopulationObjective::IterativeTwoStageGaussian,
        ),
        (
            OptimizerKind::Saem,
            PopulationObjective::StochasticApproximationEm,
        ),
        (
            OptimizerKind::ImportanceEm,
            PopulationObjective::ImportanceSamplingEm,
        ),
    ] {
        let config = FitConfig {
            population_objective: objective,
            ..FitConfig::default()
        };
        let error = match optimizer {
            OptimizerKind::IterativeTwoStage => {
                fit_iterative_two_stage(&plan, &population, &RuntimePolicy::default(), &config)
                    .err()
            }
            OptimizerKind::Saem => {
                mantra_fit::fit_saem(&plan, &population, &RuntimePolicy::default(), &config).err()
            }
            _ => mantra_fit::fit_importance_em(
                &plan,
                &population,
                &RuntimePolicy::default(),
                &config,
            )
            .err(),
        }
        .expect("refused")
        .to_string();
        assert!(
            error.contains("reads omega[ETA_CL, ETA_CL]") && error.contains("second moment"),
            "{}: {error}",
            optimizer.name()
        );
    }
    // The marginal fit takes it.
    fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &FitConfig {
            max_iterations: 1,
            ..FitConfig::default()
        },
    )
    .unwrap();
}
