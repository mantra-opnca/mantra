//! Issue #304's evidence for importance-sampling EM and the evaluation's diagnostics. Writes
//! `validation/importance_em/reports/evidence.json` (every commit), which
//! `render_importance_em.py` turns into the README's tables and `importance_em_evidence.py` into
//! its figures; with `--recovery`, `validation/importance_em/reports/recovery.json` (on demand).
//!
//! 1. `exact_em`: on a mu-referenced linear-Gaussian model the shared M-step is exact EM (holding
//!    the individual parameters, the complete-data likelihood separates into the prior's part and
//!    the observations'), so the stage's path must approach the exact EM path from the same start
//!    (`mantra-reference`'s `em.rs`) as its sample grows, its distance shrinking as `1/sqrt(S)`; a
//!    systematic error stops shrinking. The stage's end against the exact estimate, over seeds.
//! 2. `ascent`: a run whose small samples need the ascent rule: every ascent, the draws appended,
//!    the next start, the stop.
//! 3. `nonlinear`: the stage, a `LaplaceContinuous` fit and an adaptive Gauss-Hermite fit of the
//!    same data, in the Laplace fit's standard errors, for each proposal policy; a fixture whose
//!    conditional distributions are skewed, where Laplace is off.
//! 4. `diagnostics`: the evaluation's Pareto `k`, effective sample sizes and probes under a
//!    covering and a too-narrow proposal (designed to fail qualification), and the coverage of
//!    its reported standard error against 15-node quadrature over seeds.

#![allow(clippy::needless_range_loop)]

#[path = "support/agq_models.rs"]
mod agq_models;
#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;
#[path = "../tests/support/linear_gaussian.rs"]
mod linear_gaussian;

use std::num::NonZeroUsize;
use std::path::PathBuf;

use agq_models::Config;
use linear_gaussian::{lmm_data, plan as plan_at, point_of, LMM_MODEL};
use mantra_data::SegmentedPopulation;
use mantra_engine::importance_sampling::ImportanceProposal;
use mantra_fit::{
    evaluate_importance_sampling, fit_importance_em, fit_with_optimizer, AscentRule, FitConfig,
    ImportanceDiagnosticsRequest, ImportanceEmFitResult, ImportanceEmPolicy,
    ImportanceSamplingPolicy, OptimizerKind, PopulationObjective, ProposalPolicy, TailProbe,
};
use mantra_information::population_laplace_nll_implicit_function_theorem_closure;
use mantra_manifolds::CovarianceChart;
use mantra_model::{
    load_model_package, ExecutableModelPlan, MarginalApproximation, ModelPackage, RuntimePolicy,
};
use mantra_reference::em::{
    reference_linear_gaussian_em_step, LinearGaussianPoint, LinearGaussianSubject,
};
use mantra_reference::saem::reference_linear_gaussian_chart_of;
use serde_json::{json, Value};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn threads(count: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(count),
        ..RuntimePolicy::default()
    }
}

fn em_config(rules: ImportanceEmPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingEm,
        importance_em: Some(rules),
        ..FitConfig::default()
    }
}

fn evaluation_config(rules: ImportanceSamplingPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(rules),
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

fn agq(nodes: usize) -> MarginalApproximation {
    MarginalApproximation::AdaptiveGaussHermiteContinuous {
        nodes_per_dimension: NonZeroUsize::new(nodes).unwrap(),
        grid_factor: Default::default(),
        anchor: mantra_model::GridAnchor::default(),
    }
}

// ---------------------------------------------------------------------------------------------
// 1. The exact EM path.

fn exact_path(
    reference: &[LinearGaussianSubject],
    start: &LinearGaussianPoint,
    steps: usize,
) -> Vec<LinearGaussianPoint> {
    let mut path = vec![start.clone()];
    for _ in 0..steps {
        let next = reference_linear_gaussian_em_step(reference, path.last().unwrap());
        path.push(next);
    }
    path
}

/// The largest difference between two chart points, a mean and the log-Cholesky coordinates
/// in their own units: every coordinate here is a log or a mean in prior standard deviations of
/// order one.
fn chart_distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0f64, |worst, (x, y)| worst.max((x - y).abs()))
}

fn exact_em() -> Value {
    let plan = plan_at(LMM_MODEL);
    let (reference, population) = lmm_data(40);
    let start = point_of(&serde_json::to_value(&plan.model).unwrap());
    // Six iterates: far enough from the estimate that every step is resolved at the nominal sample
    // (the ascent rule enlarges the sample only near the estimate), so `S` is the one varied.
    let iterations = 6;
    let path: Vec<Vec<f64>> = exact_path(&reference, &start, iterations)
        .iter()
        .map(reference_linear_gaussian_chart_of)
        .collect();
    let mut mle = start.clone();
    for _ in 0..5000 {
        mle = reference_linear_gaussian_em_step(&reference, &mle);
    }
    let mle_chart = reference_linear_gaussian_chart_of(&mle);
    let policy = RuntimePolicy::default();
    // A fixed sample per iterate (the ascent rule accepts every step of an exact posterior's
    // proposal far from the estimate) and enough conditional-maximization steps that sigma's
    // update is the exact one.
    let rules_at = |draws: usize, seed: u64| ImportanceEmPolicy {
        seed,
        draws,
        proposal: ImportanceProposal::Normal,
        iterations,
        conditional_maximization_steps: 20,
        ascent: AscentRule {
            tolerance: 1e-12,
            maximum_draws: 4 * draws,
            ..AscentRule::default()
        },
        final_evaluation: final_evaluation(200),
        ..ImportanceEmPolicy::default()
    };
    let mut by_sample = Vec::new();
    let mut parameters = Vec::new();
    for draws in [250usize, 1000, 4000] {
        let result =
            fit_importance_em(&plan, &population, &policy, &em_config(rules_at(draws, 1))).unwrap();
        parameters = result.parameters.clone();
        // Iterate k's start against exact EM's k-th point, over the iterates after the first
        // whose previous step was taken at the nominal sample.
        let distances: Vec<f64> = result
            .iterations
            .iter()
            .map(|i| chart_distance(&i.coordinates, &path[i.iteration]))
            .collect();
        let nominal: Vec<f64> = result
            .iterations
            .windows(2)
            .filter(|pair| pair[0].ascents.iter().all(|a| a.draws_per_subject == draws))
            .map(|pair| distances[pair[1].iteration])
            .collect();
        assert!(nominal.len() >= 4, "too few iterates at the nominal sample");
        let rms = (nominal.iter().map(|d| d * d).sum::<f64>() / nominal.len() as f64).sqrt();
        by_sample.push(json!({
            "draws": draws,
            "iterations": result.iterations.len(),
            "stop": result.stop.name(),
            "draws_per_iterate": result.iterations.iter()
                .map(|i| i.ascents.last().map_or(0, |a| a.draws_per_subject)).collect::<Vec<_>>(),
            "distance_from_exact_em": distances,
            "rms_distance_from_exact_em": rms,
            "iterates_at_nominal_sample": nominal.len(),
            "coordinates": result.iterations.iter().map(|i| i.coordinates.clone()).collect::<Vec<_>>(),
        }));
    }
    // The stage to its own stop over seeds, at its defaults but an exact-posterior proposal: its
    // end against the exact estimate.
    let seeds: Vec<Value> = (1..=5u64)
        .map(|seed| {
            let result = fit_importance_em(
                &plan,
                &population,
                &policy,
                &em_config(ImportanceEmPolicy {
                    seed,
                    iterations: 60,
                    conditional_maximization_steps: 20,
                    final_evaluation: final_evaluation(500),
                    ..ImportanceEmPolicy::default()
                }),
            )
            .unwrap();
            let end = result
                .iterations
                .iter()
                .rev()
                .find(|i| i.accepted)
                .map(|_| {
                    let fitted = point_of(&serde_json::to_value(&result.model).unwrap());
                    reference_linear_gaussian_chart_of(&fitted)
                })
                .unwrap();
            json!({
                "seed": seed,
                "stop": result.stop.name(),
                "iterations": result.iterations.len(),
                "draws_evaluated": result.draws_evaluated,
                "distance_from_exact_estimate": chart_distance(&end, &mle_chart),
                "objective_standard_error": result.objective_standard_error,
            })
        })
        .collect();
    let bytes = |count: usize| {
        let result = fit_importance_em(
            &plan,
            &population,
            &threads(count),
            &em_config(rules_at(250, 1)),
        )
        .unwrap();
        let mut value = serde_json::to_value(&result).unwrap();
        value.as_object_mut().unwrap().remove("execution");
        serde_json::to_string(&value).unwrap()
    };
    let one = bytes(1);
    let thread_invariance: Vec<Value> = [2usize, 4, 8]
        .iter()
        .map(|&count| json!({"threads": count, "identical_to_one_thread": bytes(count) == one}))
        .collect();
    // The slope of log rms distance on log S: -1/2 is Monte Carlo error alone.
    let points: Vec<(f64, f64)> = by_sample
        .iter()
        .map(|b| {
            (
                mantra_types::math::ln(b["draws"].as_f64().unwrap()),
                mantra_types::math::ln(b["rms_distance_from_exact_em"].as_f64().unwrap()),
            )
        })
        .collect();
    let n = points.len() as f64;
    let (mx, my) = (
        points.iter().map(|p| p.0).sum::<f64>() / n,
        points.iter().map(|p| p.1).sum::<f64>() / n,
    );
    let slope = points.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>()
        / points.iter().map(|p| (p.0 - mx) * (p.0 - mx)).sum::<f64>();
    json!({
        "subjects": population.subjects.len(),
        "parameters": parameters,
        "log_log_slope": slope,
        "exact_em_path": path,
        "exact_estimate": mle_chart,
        "by_sample": by_sample,
        "seeds": seeds,
        "thread_invariance": thread_invariance,
    })
}

// ---------------------------------------------------------------------------------------------
// 2. The ascent rule.

fn ascent() -> Value {
    let plan = plan_at(LMM_MODEL);
    let (_, population) = lmm_data(20);
    let rules = ImportanceEmPolicy {
        draws: 12,
        iterations: 30,
        ascent: AscentRule {
            alpha: 0.05,
            beta: 0.45,
            maximum_draws: 4000,
            ..AscentRule::default()
        },
        final_evaluation: final_evaluation(500),
        ..ImportanceEmPolicy::default()
    };
    let result = fit_importance_em(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &em_config(rules.clone()),
    )
    .unwrap();
    json!({
        "subjects": population.subjects.len(),
        "ascent_rule": rules.ascent,
        "starting_draws": rules.draws,
        "stop": result.stop.name(),
        "iterations": result.iterations.iter().map(|i| json!({
            "iteration": i.iteration,
            "accepted": i.accepted,
            "ascents": i.ascents,
            "next_draws": i.next_draws,
            "refusal": i.refusal,
        })).collect::<Vec<_>>(),
        "draws_evaluated": result.draws_evaluated,
    })
}

// ---------------------------------------------------------------------------------------------
// 3. Nonlinear models.

/// The package of a cell with every structural population value moved by a factor.
fn moved_package(config: Config, factor: f64) -> Value {
    let mut document = agq_models::package(config);
    for parameter in document["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["role"] == "structural" {
            parameter["value"] = (parameter["value"].as_f64().unwrap() * factor).into();
        }
    }
    document
}

fn load(document: &Value) -> ModelPackage {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
}

fn plan_of(model: &mantra_model::ScientificModel, package: &Value) -> ExecutableModelPlan {
    let mut document = package.clone();
    document["scientific_model"] = serde_json::to_value(model).unwrap();
    load(&document).compile().unwrap()
}

/// A plan's chart coordinates in the closures' order.
fn chart(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut values = plan.free_fixed_coordinates();
    values.extend(plan.free_residual_log_coordinates());
    values.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    values
}

/// The standard errors the inverse of an observed Hessian gives, or none where it has no factor.
fn standard_errors(information: &[Vec<f64>]) -> Option<Vec<f64>> {
    let factor = mantra_model::cholesky(information).ok()?;
    let n = information.len();
    Some(
        (0..n)
            .map(|k| {
                let mut unit = vec![0.0; n];
                unit[k] = 1.0;
                let solved = mantra_engine::solve_cholesky(&factor, &unit).unwrap();
                solved[k].sqrt()
            })
            .collect(),
    )
}

fn agq_objective(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    nodes: usize,
) -> f64 {
    let evaluation = mantra_engine::evaluate_population_with_approximation(
        plan,
        population,
        &RuntimePolicy::default(),
        agq(nodes),
        None,
        None,
    )
    .unwrap();
    assert!(evaluation.failures.is_empty(), "{:?}", evaluation.failures);
    evaluation.subjects.iter().map(|s| s.laplace_nll).sum()
}

fn policies() -> [ProposalPolicy; 3] {
    [
        ProposalPolicy::ModeCurvature,
        ProposalPolicy::MomentAdaptation {
            refresh_below_effective_sample_size: 50.0,
        },
        ProposalPolicy::Hybrid {
            mode_refresh_every: 5,
            refresh_below_effective_sample_size: 50.0,
        },
    ]
}

/// One nonlinear case: the Laplace and quadrature fits, then the stage under each policy and
/// seed, each run's distance from the quadrature fit in the Laplace fit's standard errors.
fn nonlinear(label: &str, config: Config, nodes: usize, seeds: &[u64]) -> Value {
    let truth = agq_models::plan(config);
    let population = agq_models::population(config, &truth);
    let document = moved_package(config, 1.25);
    let start = load(&document).compile().unwrap();
    let policy = RuntimePolicy::default();
    let laplace_config = FitConfig {
        max_iterations: 200,
        ..FitConfig::default()
    };
    let agq_config = FitConfig {
        marginal_approximation: agq(nodes),
        ..laplace_config.clone()
    };
    let laplace = fit_with_optimizer(
        OptimizerKind::Rtr,
        &start,
        &population,
        &policy,
        &laplace_config,
    )
    .unwrap();
    let quadrature = fit_with_optimizer(
        OptimizerKind::Rtr,
        &start,
        &population,
        &policy,
        &agq_config,
    )
    .unwrap();
    let laplace_plan = plan_of(&laplace.model, &document);
    let (_, hessian) = population_laplace_nll_implicit_function_theorem_closure(
        &laplace_plan,
        &population,
        &policy,
    )
    .unwrap();
    let names = hessian.information.parameters.clone();
    // Distances in the Laplace fit's standard errors; in chart units where its observed Hessian
    // has no factor (said in the report).
    let (errors, scale) = match standard_errors(&hessian.information.values) {
        Some(errors) => (errors, "the Laplace fit's standard errors"),
        None => (
            vec![1.0; names.len()],
            "chart units: the Laplace fit's observed Hessian has no Cholesky factor",
        ),
    };
    let at_laplace = chart(&laplace_plan);
    let quadrature_plan = plan_of(&quadrature.model, &document);
    let at_agq = chart(&quadrature_plan);
    let scaled = |at: &[f64]| -> Vec<f64> {
        (0..names.len())
            .map(|k| (at[k] - at_agq[k]) / errors[k])
            .collect()
    };
    let rms = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt();
    let worst = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let laplace_scaled = scaled(&at_laplace);
    let mut runs = Vec::new();
    let mut shown = Value::Null;
    for proposal_policy in policies() {
        for &seed in seeds {
            let rules = ImportanceEmPolicy {
                seed,
                proposal_policy,
                iterations: 60,
                final_evaluation: final_evaluation(1000),
                ..ImportanceEmPolicy::default()
            };
            let outcome = fit_importance_em(&start, &population, &policy, &em_config(rules));
            let result: ImportanceEmFitResult = match outcome {
                Ok(result) => result,
                Err(error) => {
                    runs.push(json!({"policy": proposal_policy.name(), "seed": seed,
                                     "failed": error.to_string()}));
                    continue;
                }
            };
            let at = chart(&plan_of(&result.model, &document));
            let distance = scaled(&at);
            // The quadrature objective at the stage's own estimate, against its final evaluation.
            let agq_at_estimate =
                agq_objective(&plan_of(&result.model, &document), &population, 15);
            if shown.is_null() {
                shown = json!({
                    "policy": proposal_policy.name(), "seed": seed,
                    "parameters": (0..names.len()).map(|k| json!({
                        "parameter": names[k],
                        "laplace": at_laplace[k], "agq": at_agq[k], "importance_em": at[k],
                        "laplace_standard_error": errors[k],
                        "importance_em_minus_agq_in_standard_errors": distance[k],
                        "laplace_minus_agq_in_standard_errors": laplace_scaled[k],
                    })).collect::<Vec<_>>(),
                });
            }
            runs.push(json!({
                "policy": proposal_policy.name(),
                "seed": seed,
                "stop": result.stop.name(),
                "converged": result.converged,
                "iterations": result.iterations.len(),
                "draws_evaluated": result.draws_evaluated,
                "laplace_evaluations": result.laplace_evaluations,
                "rms_from_agq_in_standard_errors": rms(&distance),
                "worst_from_agq_in_standard_errors": worst(&distance),
                "final_objective_minus_agq_15": result.objective - agq_at_estimate,
                "final_objective_standard_error": result.objective_standard_error,
                "final_evaluation_qualified": result.final_evaluation.qualified,
            }));
        }
    }
    json!({
        "case": label,
        "subjects": population.subjects.len(),
        "random_effects": config.q,
        "quadrature_nodes": nodes,
        "distance_scale": scale,
        "laplace_rms_from_agq_in_standard_errors": rms(&laplace_scaled),
        "laplace_worst_from_agq_in_standard_errors": worst(&laplace_scaled),
        "runs": runs,
        "shown": shown,
    })
}

// ---------------------------------------------------------------------------------------------
// 4. The evaluation's diagnostics.

fn diagnostics(label: &str, config: Config) -> Value {
    let plan = agq_models::plan(config);
    let population = agq_models::population(config, &plan);
    let policy = RuntimePolicy::default();
    let agq_15 = agq_objective(&plan, &population, 15);
    let request = ImportanceDiagnosticsRequest {
        pareto_k: true,
        tail_probe: Some(TailProbe {
            degrees_of_freedom: 3.0,
        }),
        mode_probe: true,
    };
    let case = |name: &str, proposal: ImportanceProposal, scale: f64| {
        let rules = ImportanceSamplingPolicy {
            seed: 304,
            draws: 1000,
            proposal,
            proposal_scale: scale,
            diagnostics: request,
            ..ImportanceSamplingPolicy::default()
        };
        let result =
            evaluate_importance_sampling(&plan, &population, &policy, &evaluation_config(rules))
                .unwrap();
        let summary = result.diagnostics.clone().unwrap();
        json!({
            "proposal": name,
            "objective_minus_agq_15": result.objective - agq_15,
            "standard_error": result.standard_error,
            "qualified": result.qualified,
            "unqualified": result.unqualified,
            "smallest_effective_sample_size": result.smallest_effective_sample_size,
            "pareto_k_threshold": summary.pareto_k_threshold,
            "largest_pareto_k": summary.largest_pareto_k,
            "subjects_above_pareto_threshold": summary.subjects_above_pareto_threshold.len(),
            "tail_probe": summary.tail_probe,
            "mode_probe": summary.mode_probe,
            "by_subject": result.subjects.iter().map(|s| json!({
                "subject": s.subject.0,
                "effective_sample_size": s.estimate.effective_sample_size,
                "pareto_k": s.diagnostics.as_ref().and_then(|d| d.pareto_k),
            })).collect::<Vec<_>>(),
        })
    };
    let cases = vec![
        case(
            "Student's t, 4 degrees of freedom, at the conditional covariance",
            ImportanceProposal::StudentT {
                degrees_of_freedom: 4.0,
            },
            1.0,
        ),
        case(
            "normal at 0.3 of the conditional scale (designed to fail)",
            ImportanceProposal::Normal,
            0.3,
        ),
    ];
    // The reported standard error's coverage: independent seeds against the quadrature value.
    let seeds = 60u64;
    let draws = 300;
    let z: Vec<f64> = (1..=seeds)
        .map(|seed| {
            let result = evaluate_importance_sampling(
                &plan,
                &population,
                &policy,
                &evaluation_config(ImportanceSamplingPolicy {
                    seed,
                    draws,
                    minimum_effective_sample_size: 1.0,
                    ..ImportanceSamplingPolicy::default()
                }),
            )
            .unwrap();
            (result.objective - agq_15) / result.standard_error
        })
        .collect();
    let within = z
        .iter()
        .filter(|v| v.abs() <= 1.959_963_984_540_054)
        .count();
    json!({
        "case": label,
        "subjects": population.subjects.len(),
        "agq_15_objective": agq_15,
        "cases": cases,
        "coverage": {
            "seeds": seeds,
            "draws": draws,
            "z": z,
            "within_95_percent_interval": within,
        },
    })
}

/// The stage's estimates on the chain fixture, from the start `saem_evidence --export` writes, for
/// the on-demand comparison with nlmixr2 (`importance_em_nlmixr2.py`): each seed under the default
/// rules (hybrid proposals) and with every proposal placed by its mode, in the closures' chart.
fn estimates(config: Config, directory: &std::path::Path) {
    let truth = agq_models::plan(config);
    let population = agq_models::population(config, &truth);
    let document = moved_package(config, 1.25);
    let start = load(&document).compile().unwrap();
    let policy = RuntimePolicy::default();
    let mut runs = Vec::new();
    for proposal_policy in [
        ImportanceEmPolicy::default().proposal_policy,
        ProposalPolicy::ModeCurvature,
    ] {
        for seed in 1..=5u64 {
            let rules = ImportanceEmPolicy {
                seed,
                proposal_policy,
                iterations: 60,
                ..ImportanceEmPolicy::default()
            };
            let result =
                fit_importance_em(&start, &population, &policy, &em_config(rules.clone())).unwrap();
            runs.push(json!({
                "policy": proposal_policy.name(),
                "seed": seed,
                "stop": result.stop.name(),
                "iterations": result.iterations.len(),
                "draws_evaluated": result.draws_evaluated,
                "chart": chart(&plan_of(&result.model, &document)),
                "rules": rules,
            }));
        }
    }
    std::fs::write(
        directory.join("importance_em.json"),
        serde_json::to_vec_pretty(&json!({"runs": runs})).unwrap(),
    )
    .unwrap();
    println!("wrote {}", directory.display());
}

fn write(name: &str, mut report: Value, on_demand: bool) {
    if on_demand {
        evidence_provenance::stamp(&mut report, &root());
    }
    let dir = root().join("validation/importance_em/reports");
    std::fs::create_dir_all(&dir).unwrap();
    let mut bytes = serde_json::to_vec_pretty(&report).unwrap();
    bytes.push(b'\n');
    std::fs::write(dir.join(name), bytes).unwrap();
    println!("wrote validation/importance_em/reports/{name}");
}

fn main() {
    let skewed = Config {
        kernel: "matrix_exponential",
        q: 1,
        endpoints: 1,
        subjects: 8,
        observations: 2,
        sigma_add: 25.0,
        omega_scale: 3.0,
    };
    let chain = "parent-metabolite chain, two effects, two endpoints, 24 subjects";
    let skewed_label = "one effect, two records per subject, skewed";
    fn timed(label: &str, section: impl FnOnce() -> Value) -> Value {
        let started = std::time::Instant::now();
        let value = section();
        eprintln!("{label}: {:.1} s", started.elapsed().as_secs_f64());
        value
    }
    let arguments: Vec<String> = std::env::args().collect();
    if let Some(position) = arguments
        .iter()
        .position(|argument| argument == "--estimates")
    {
        estimates(
            agq_models::BASELINE,
            std::path::Path::new(&arguments[position + 1]),
        );
        return;
    }
    if std::env::args().any(|argument| argument == "--recovery") {
        let seeds: Vec<u64> = (1..=10).collect();
        write(
            "recovery.json",
            json!({
                "schema": "mantra.importance-em-recovery/v1alpha1",
                "issue": 304,
                "cases": [
                    timed("recovery chain", || nonlinear(chain, agq_models::BASELINE, 7, &seeds)),
                    timed("recovery skewed", || nonlinear(skewed_label, skewed, 15, &seeds)),
                ],
            }),
            true,
        );
        return;
    }
    let report = json!({
        "schema": "mantra.importance-em-evidence/v1alpha1",
        "issue": 304,
        "exact_em": timed("exact EM", exact_em),
        "ascent": timed("ascent", ascent),
        "nonlinear": [
            timed("nonlinear chain", || nonlinear(chain, agq_models::BASELINE, 7, &[1])),
            timed("nonlinear skewed", || nonlinear(skewed_label, skewed, 15, &[1])),
        ],
        "diagnostics": timed("diagnostics", || diagnostics(skewed_label, skewed)),
    });
    write("evidence.json", report, false);
}
