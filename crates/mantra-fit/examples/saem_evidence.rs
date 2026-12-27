//! Issue #54's evidence: the conditional sampler, the SAEM reference stage and the Louis
//! information against independent oracles and against the production marginal fitters. Writes
//! `validation/saem/reports/evidence.json`, which `render_saem.py` turns into the README's tables
//! and `saem_evidence.py` into its figure.
//!
//! 1. `sampler`: chain moments against the exact Gaussian posterior of linear-Gaussian subjects
//!    (`mantra-reference`'s `em.rs`), with acceptance, split R-hat and effective sample size.
//! 2. `saem_linear_gaussian`: the stage against the exact maximum-likelihood estimate (the
//!    reference EM at its fixed point) over seeds and over schedules, its trace, and its bytes at
//!    several thread counts.
//! 3. `saem_nonlinear`: the stage against `LaplaceContinuous` and adaptive Gauss-Hermite fits of
//!    the same data, and the Laplace stage that follows it in a pipeline.
//! 4. `louis`: the Louis information against the exact observed information (linear-Gaussian),
//!    its Monte Carlo error's calibration over seeds, what the latent centering buys, and against
//!    the Laplace and adaptive Gauss-Hermite observed Hessians where the conditional
//!    distributions are skewed.

#![allow(clippy::needless_range_loop)]

#[path = "support/agq_models.rs"]
mod agq_models;
#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;
#[path = "../tests/support/linear_gaussian.rs"]
mod linear_gaussian;

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use agq_models::Config;
use linear_gaussian::{lmm_data, plan as plan_at, point_of, LMM_MODEL};
use mantra_data::SegmentedPopulation;
use mantra_engine::chain_diagnostics::{batch_means_error, split_r_hat};
use mantra_engine::conditional_sampler::{
    subject_whitening, ConditionalChain, SweepKey, SweepSettings, KERNELS,
};
use mantra_engine::importance_sampling::ImportanceProposal;
use mantra_fit::expectation_maximization::{latent_centering, MuDesign};
use mantra_fit::pipeline::{
    run_pipeline, ContinuationPolicy, PipelineRequest, StageFailurePolicy, StageRequest,
    FIT_PIPELINE_REQUEST_SCHEMA,
};
use mantra_fit::{
    evaluate_importance_sampling, fit_saem, fit_with_optimizer, FitConfig,
    ImportanceSamplingPolicy, OptimizerKind, PopulationObjective, SaemFitResult, SaemPolicy,
};
use mantra_information::louis::{
    complete_data_louis_information, LatentCentering, LouisInformation, LouisRequest,
};
use mantra_information::{
    population_agq_nll_observed_hessian_cached,
    population_laplace_nll_implicit_function_theorem_closure,
};
use mantra_manifolds::CovarianceChart;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, MarginalApproximation,
    ModelPackage, RuntimePolicy,
};
use mantra_reference::em::{
    reference_linear_gaussian_em_step, reference_linear_gaussian_posterior, LinearGaussianPoint,
    LinearGaussianSubject,
};
use mantra_reference::saem::{
    reference_linear_gaussian_chart_of, reference_linear_gaussian_marginal_gradient,
    reference_linear_gaussian_observed_information,
};
use serde_json::{json, Value};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn threads(count: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(count),
        ..RuntimePolicy::default()
    }
}

fn saem_config(rules: SaemPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        saem: Some(rules),
        ..FitConfig::default()
    }
}

fn centering_of(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> LatentCentering {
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

// ---------------------------------------------------------------------------------------------
// 1. The sampler.

fn sampler() -> Value {
    let plan = plan_at(LMM_MODEL);
    let (reference, population) = lmm_data(40);
    let point = point_of(&serde_json::to_value(&plan.model).unwrap());
    let whitening = subject_whitening(&plan).unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let (chains, adaptation, draws) = (4usize, 200usize, 1000usize);
    let mut rows = Vec::new();
    let mut histogram = Value::Null;
    for (index, subject) in population.subjects.iter().enumerate().take(4) {
        let (mean, covariance) = reference_linear_gaussian_posterior(&reference[index], &point);
        let mut series = vec![vec![Vec::new(); chains]; 2];
        let mut counts = [[0usize; 2]; 3];
        for chain_index in 0..chains {
            let mut chain =
                ConditionalChain::start(&plan, subject, &whitening, vec![0.0, 0.0], solver)
                    .unwrap();
            for iteration in 0..adaptation + draws {
                let settings = SweepSettings {
                    adapt: iteration < adaptation,
                    ..SweepSettings::default()
                };
                let key = SweepKey {
                    seed: 54,
                    run: "saem-evidence/sampler",
                    iteration,
                    chain: chain_index,
                };
                chain.sweep(&plan, subject, &whitening, key, &settings, solver);
                if iteration >= adaptation {
                    let eta = chain.eta(&whitening);
                    series[0][chain_index].push(eta[0]);
                    series[1][chain_index].push(eta[1]);
                }
            }
            for kernel in 0..3 {
                counts[kernel][0] += chain.counts[kernel].proposed;
                counts[kernel][1] += chain.counts[kernel].accepted;
            }
        }
        if index == 0 {
            // The first subject's draws of its first effect, binned, beside the exact density's
            // mean and standard deviation: what the figure draws.
            let centre = mean[0] - point.theta[0];
            let spread = covariance[0][0].sqrt();
            let bins = 40usize;
            let (low, high) = (centre - 4.0 * spread, centre + 4.0 * spread);
            let mut counts = vec![0usize; bins];
            for value in series[0].iter().flatten() {
                let position = (value - low) / (high - low) * bins as f64;
                if position >= 0.0 && (position as usize) < bins {
                    counts[position as usize] += 1;
                }
            }
            histogram = json!({"subject": subject.subject.0, "effect": "ETA_A", "low": low,
                               "high": high, "counts": counts, "draws": chains * draws,
                               "exact_mean": centre, "exact_standard_deviation": spread});
        }
        let n = (chains * draws) as f64;
        let means: Vec<f64> = (0..2)
            .map(|j| series[j].iter().flatten().sum::<f64>() / n)
            .collect();
        let mut worst_z: f64 = 0.0;
        let mut worst_r_hat: f64 = 0.0;
        let mut least_effective = f64::INFINITY;
        for j in 0..2 {
            let (standard_error, effective) = batch_means_error(&series[j], 20).unwrap();
            worst_z = worst_z.max((means[j] - (mean[j] - point.theta[j])).abs() / standard_error);
            worst_r_hat = worst_r_hat.max(split_r_hat(&series[j]).unwrap());
            least_effective = least_effective.min(effective);
        }
        let mut worst_covariance: f64 = 0.0;
        for a in 0..2 {
            for b in 0..2 {
                let got = (0..chains)
                    .flat_map(|c| (0..draws).map(move |d| (c, d)))
                    .map(|(c, d)| (series[a][c][d] - means[a]) * (series[b][c][d] - means[b]))
                    .sum::<f64>()
                    / (n - 1.0);
                let scale = (covariance[a][a] * covariance[b][b]).sqrt();
                worst_covariance = worst_covariance.max((got - covariance[a][b]).abs() / scale);
            }
        }
        rows.push(json!({
            "subject": subject.subject.0,
            "worst_mean_error_in_standard_errors": worst_z,
            "worst_covariance_error_scaled": worst_covariance,
            "worst_split_r_hat": worst_r_hat,
            "smallest_effective_sample_size": least_effective,
            "acceptance": KERNELS.iter().zip(&counts)
                .map(|(kernel, c)| json!({"kernel": kernel, "rate": c[1] as f64 / c[0] as f64}))
                .collect::<Vec<_>>(),
        }));
    }
    json!({"model": "linear-Gaussian, two effects", "chains": chains,
           "adapting_sweeps": adaptation, "draws_per_chain": draws, "subjects": rows,
           "histogram": histogram})
}

// ---------------------------------------------------------------------------------------------
// 2. The stage on the linear-Gaussian model.

fn exact_mle(
    reference: &[LinearGaussianSubject],
    start: &LinearGaussianPoint,
) -> LinearGaussianPoint {
    let mut point = start.clone();
    for _ in 0..5000 {
        point = reference_linear_gaussian_em_step(reference, &point);
    }
    point
}

/// The largest difference between two points: a mean in its effect's standard deviations, a
/// covariance cell against its variances, the residual variance relative.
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

fn fitted(result: &SaemFitResult) -> LinearGaussianPoint {
    point_of(&serde_json::to_value(&result.model).unwrap())
}

fn saem_linear_gaussian() -> Value {
    let plan = plan_at(LMM_MODEL);
    let (reference, population) = lmm_data(40);
    let start = point_of(&serde_json::to_value(&plan.model).unwrap());
    let mle = exact_mle(&reference, &start);
    let mle_chart = reference_linear_gaussian_chart_of(&mle);
    let base = SaemPolicy {
        adaptation_iterations: 30,
        burn_in_iterations: 40,
        accumulation_iterations: 60,
        retained_iterations: 60,
        conditional_maximization_steps: 5,
        ..SaemPolicy::default()
    };
    let policy = RuntimePolicy::default();
    let run =
        |rules: SaemPolicy| fit_saem(&plan, &population, &policy, &saem_config(rules)).unwrap();
    let summary = |label: &str, result: &SaemFitResult| {
        let test = result.stationarity.as_ref();
        json!({
            "case": label,
            "stop": result.stop.name(),
            "worst_difference_from_exact_estimate": worst_difference(&fitted(result), &mle),
            "newton_decrement": test.and_then(|t| t.newton_decrement),
            "stationarity_passed": test.is_some_and(|t| t.passed),
        })
    };
    let mut seeds = Vec::new();
    let mut trace = Value::Null;
    for seed in 1..=3u64 {
        let result = run(SaemPolicy {
            seed,
            ..base.clone()
        });
        if seed == 1 {
            // The trace of the first seed: each iterate's distance from the exact estimate, in
            // chart coordinates.
            trace = json!({
                "parameters": result.parameters,
                "exact": mle_chart,
                "burn_in_iterations": base.burn_in_iterations,
                "coordinates": result.iterations.iter().map(|i| i.coordinates.clone())
                    .collect::<Vec<_>>(),
                "random_walk_acceptance": result.iterations.iter()
                    .map(|i| i.proposals[1].acceptance()).collect::<Vec<_>>(),
            });
        }
        seeds.push(summary(&format!("seed {seed}"), &result));
    }
    let variants = [
        (
            "burn-in of 10 iterations",
            SaemPolicy {
                burn_in_iterations: 10,
                adaptation_iterations: 10,
                ..base.clone()
            },
        ),
        (
            "step exponent 1 (a step of 1/k)",
            SaemPolicy {
                step_exponent: 1.0,
                ..base.clone()
            },
        ),
        (
            "one chain per subject",
            SaemPolicy {
                chains: 1,
                ..base.clone()
            },
        ),
        (
            "surrogate retains 10 iterations",
            SaemPolicy {
                retained_iterations: 10,
                ..base.clone()
            },
        ),
    ]
    .into_iter()
    .map(|(label, rules)| summary(label, &run(rules)))
    .collect::<Vec<_>>();

    // The stage's whole result at several thread counts: equal bytes.
    let short = SaemPolicy {
        adaptation_iterations: 10,
        burn_in_iterations: 15,
        accumulation_iterations: 10,
        ..SaemPolicy::default()
    };
    let bytes = |count: usize| {
        let result = fit_saem(
            &plan,
            &population,
            &threads(count),
            &saem_config(short.clone()),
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
    json!({
        "subjects": population.subjects.len(),
        "schedule": {"burn_in_iterations": base.burn_in_iterations,
                     "accumulation_iterations": base.accumulation_iterations,
                     "chains": base.chains},
        "exact_estimate": {"theta": mle.theta, "omega": mle.omega, "sigma2": mle.sigma2},
        "seeds": seeds,
        "variants": variants,
        "trace": trace,
        "thread_invariance": thread_invariance,
    })
}

// ---------------------------------------------------------------------------------------------
// 3. The stage on nonlinear models.

/// The package of a cell with every structural population value moved by a factor: a start a
/// fit that does not know the truth would have.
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

/// The plan of a fitted model, in the package it was fitted from.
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

fn saem_nonlinear(label: &str, config: Config) -> Value {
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
        marginal_approximation: MarginalApproximation::AdaptiveGaussHermiteContinuous {
            nodes_per_dimension: NonZeroUsize::new(7).unwrap(),
            grid_factor: Default::default(),
            anchor: mantra_model::GridAnchor::default(),
        },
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
    let agq = fit_with_optimizer(
        OptimizerKind::Rtr,
        &start,
        &population,
        &policy,
        &agq_config,
    )
    .unwrap();
    // Each estimate in chart coordinates, and differences in units of the Laplace fit's own
    // standard errors (the inverse of its exact observed Hessian).
    let laplace_plan = plan_of(&laplace.model, &document);
    let (_, hessian) = population_laplace_nll_implicit_function_theorem_closure(
        &laplace_plan,
        &population,
        &policy,
    )
    .unwrap();
    let errors = standard_errors(&hessian.information.values).unwrap();
    let names = hessian.information.parameters.clone();
    let at_laplace = chart(&laplace_plan);
    let at_agq = chart(&plan_of(&agq.model, &document));
    let rules_at = |seed: u64, step_exponent: f64| SaemPolicy {
        seed,
        chains: 2,
        adaptation_iterations: 30,
        burn_in_iterations: 40,
        accumulation_iterations: 60,
        retained_iterations: 60,
        step_exponent,
        ..SaemPolicy::default()
    };
    // The stage over seeds and step exponents: each run's distance from the quadrature fit.
    let mut runs = Vec::new();
    let mut shown = Value::Null;
    for step_exponent in [0.7, 1.0] {
        for seed in 1..=3u64 {
            let saem = fit_saem(
                &start,
                &population,
                &policy,
                &saem_config(rules_at(seed, step_exponent)),
            )
            .unwrap();
            let at_saem = chart(&plan_of(&saem.model, &document));
            let scaled: Vec<f64> = (0..names.len())
                .map(|k| (at_saem[k] - at_agq[k]) / errors[k])
                .collect();
            let rms = (scaled.iter().map(|v| v * v).sum::<f64>() / scaled.len() as f64).sqrt();
            let worst = scaled.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if seed == 1 && step_exponent == 0.7 {
                shown = json!({
                    "seed": seed, "step_exponent": step_exponent,
                    "parameters": (0..names.len()).map(|k| json!({
                        "parameter": names[k],
                        "laplace": at_laplace[k], "agq": at_agq[k], "saem": at_saem[k],
                        "laplace_standard_error": errors[k],
                        "saem_minus_laplace_in_standard_errors": (at_saem[k] - at_laplace[k]) / errors[k],
                        "saem_minus_agq_in_standard_errors": scaled[k],
                        "agq_minus_laplace_in_standard_errors": (at_agq[k] - at_laplace[k]) / errors[k],
                    })).collect::<Vec<_>>(),
                });
            }
            runs.push(json!({
                "seed": seed,
                "step_exponent": step_exponent,
                "stop": saem.stop.name(),
                "newton_decrement": saem.stationarity.as_ref().and_then(|t| t.newton_decrement),
                "rms_from_agq_in_standard_errors": rms,
                "worst_from_agq_in_standard_errors": worst,
                "laplace_objective_above_laplace_fit": saem.objective.expect("evaluated") - laplace.objective,
                "acceptance": saem.chains.proposals.iter().map(|p| p.acceptance()).collect::<Vec<_>>(),
                "failed_proposal_subjects": saem.chains.failed_proposals.len(),
            }));
        }
    }
    let rules = rules_at(1, 0.7);

    // The stage, then a Laplace stage from its model and latent seed, against the direct fit.
    let stage =
        |id: &str, optimizer: OptimizerKind, config: FitConfig, from: Option<&str>| StageRequest {
            id: id.into(),
            optimizer,
            config,
            from: from.map(str::to_string),
            on_failure: StageFailurePolicy::default(),
            continuation: ContinuationPolicy::AllowFiniteSeed,
            transfer: Default::default(),
            latent_seed: Default::default(),
            latent_structure: Default::default(),
        };
    let package = load(&document);
    let pipeline = run_pipeline(
        &package,
        &population,
        &policy,
        &PipelineRequest {
            schema_version: FIT_PIPELINE_REQUEST_SCHEMA.into(),
            stages: vec![
                stage("saem", OptimizerKind::Saem, saem_config(rules), None),
                stage(
                    "laplace",
                    OptimizerKind::Rtr,
                    laplace_config.clone(),
                    Some("saem"),
                ),
            ],
        },
        &|p: &ModelPackage| p.compile(),
    )
    .unwrap();
    let after = pipeline
        .stage("laplace")
        .unwrap()
        .marginal_fit()
        .unwrap()
        .clone();
    json!({
        "case": label,
        "subjects": population.subjects.len(),
        "random_effects": config.q,
        "schedule": {"burn_in_iterations": 40, "accumulation_iterations": 60, "chains": 2},
        "runs": runs,
        "shown": shown,
        "pipeline": {
            "laplace_after_saem": {"objective": after.objective, "converged": after.converged,
                                   "iterations": after.iterations.len()},
            "direct_laplace": {"objective": laplace.objective, "converged": laplace.converged,
                               "iterations": laplace.iterations.len()},
        },
    })
}

// ---------------------------------------------------------------------------------------------
// 4. The Louis information.

fn scaled_difference(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    let k = a.len();
    let mut worst: f64 = 0.0;
    for i in 0..k {
        for j in 0..k {
            worst = worst.max((a[i][j] - b[i][j]).abs() / (b[i][i] * b[j][j]).abs().sqrt());
        }
    }
    worst
}

fn standard_errors(information: &[Vec<f64>]) -> Option<Vec<f64>> {
    let factor = mantra_model::cholesky(information).ok()?;
    let covariance = mantra_engine::prior_whitening::inverse_from_cholesky(&factor).ok()?;
    Some(
        (0..covariance.len())
            .map(|k| covariance[k][k].sqrt())
            .collect(),
    )
}

fn louis_linear_gaussian() -> Value {
    let plan = plan_at(LMM_MODEL);
    let (reference, population) = lmm_data(20);
    let chart =
        reference_linear_gaussian_chart_of(&point_of(&serde_json::to_value(&plan.model).unwrap()));
    let exact = reference_linear_gaussian_observed_information(&reference, &chart);
    let exact_gradient = reference_linear_gaussian_marginal_gradient(&reference, &chart);
    let centering = centering_of(&plan, &population);
    let policy = RuntimePolicy::default();
    let request = |seed: u64| LouisRequest {
        seed,
        chains: 4,
        burn_in_sweeps: 100,
        draws: 300,
        ..LouisRequest::default()
    };
    let k = exact.len();
    let run = |seed: u64, centering: &LatentCentering| -> LouisInformation {
        complete_data_louis_information(&plan, &population, &policy, centering, &request(seed))
            .unwrap()
    };
    // Over seeds: how often an entry is within two and three of its own standard errors.
    let mut entries = 0usize;
    let (mut within_two, mut within_three) = (0usize, 0usize);
    let mut seeds = Vec::new();
    for seed in 1..=6u64 {
        let louis = run(seed, &centering);
        let mut worst_z: f64 = 0.0;
        for a in 0..k {
            for b in 0..=a {
                let z = (louis.information.values[a][b] - exact[a][b]).abs()
                    / louis.standard_error[a][b];
                entries += 1;
                within_two += usize::from(z <= 2.0);
                within_three += usize::from(z <= 3.0);
                worst_z = worst_z.max(z);
            }
        }
        let score_z = (0..k)
            .map(|a| (louis.score[a] - exact_gradient[a]).abs() / louis.score_standard_error[a])
            .fold(0.0, f64::max);
        seeds.push(json!({
            "seed": seed,
            "worst_scaled_difference": scaled_difference(&louis.information.values, &exact),
            "worst_entry_error_in_standard_errors": worst_z,
            "worst_score_error_in_standard_errors": score_z,
            "factorization_status": louis.information.factorization_status,
            "worst_split_r_hat": louis.worst_r_hat.as_ref().map(|r| r.0),
            "smallest_effective_sample_size": louis.smallest_effective_sample_size.as_ref().map(|e| e.0),
            "failed_proposals": louis.proposals.iter().map(|p| p.failed).sum::<usize>(),
            "proposals": louis.proposals.iter().map(|p| p.proposed).sum::<usize>(),
        }));
    }
    // What the centering buys: the same request with the random effects as the latent variable.
    let centered = run(1, &centering);
    let plain = run(1, &LatentCentering::none());
    let cancellation = |louis: &LouisInformation| -> Vec<Value> {
        (0..k)
            .map(|a| {
                json!({
                    "parameter": louis.information.parameters[a],
                    "expected_complete_information": louis.expected_complete_information[a][a],
                    "information": louis.information.values[a][a],
                    "exact": exact[a][a],
                    "standard_error": louis.standard_error[a][a],
                })
            })
            .collect()
    };
    let bytes = |count: usize| {
        let request = LouisRequest {
            seed: 3,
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
    let one = bytes(1);
    let louis_threads: Vec<Value> = [2usize, 4, 8]
        .iter()
        .map(|&count| json!({"threads": count, "identical_to_one_thread": bytes(count) == one}))
        .collect();
    json!({
        "subjects": population.subjects.len(),
        "request": request(1),
        "parameters": centered.information.parameters,
        "centered": centered.centered,
        "seeds": seeds,
        "calibration": {"entries": entries, "within_two_standard_errors": within_two,
                        "within_three_standard_errors": within_three},
        "with_centering": cancellation(&centered),
        "without_centering": cancellation(&plain),
        "thread_invariance": louis_threads,
    })
}

fn louis_nonlinear(label: &str, config: Config) -> Value {
    let plan = agq_models::plan(config);
    let population = agq_models::population(config, &plan);
    let policy = RuntimePolicy::default();
    let (_, laplace) =
        population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy)
            .unwrap();
    let agq = population_agq_nll_observed_hessian_cached(&plan, &population, &policy, 15, None)
        .unwrap()
        .hessian
        .unwrap();
    let request = LouisRequest {
        seed: 54,
        chains: 4,
        burn_in_sweeps: 200,
        draws: 600,
        ..LouisRequest::default()
    };
    let louis = complete_data_louis_information(
        &plan,
        &population,
        &policy,
        &centering_of(&plan, &population),
        &request,
    )
    .unwrap();
    let k = louis.information.parameters.len();
    let (laplace, agq) = (&laplace.information.values, &agq.information.values);
    let rows: Vec<Value> = (0..k)
        .map(|a| {
            json!({
                "parameter": louis.information.parameters[a],
                "laplace": laplace[a][a],
                "agq_15": agq[a][a],
                "louis": louis.information.values[a][a],
                "louis_standard_error": louis.standard_error[a][a],
                "louis_minus_agq_in_standard_errors":
                    (louis.information.values[a][a] - agq[a][a]) / louis.standard_error[a][a],
                "laplace_minus_agq_in_standard_errors":
                    (laplace[a][a] - agq[a][a]) / louis.standard_error[a][a],
            })
        })
        .collect();
    // A coordinate none of the three informs (a parameter the model does not read) has no
    // standard error: the comparison of standard errors is over the others.
    let informed: Vec<usize> = (0..k).filter(|&a| agq[a][a] != 0.0).collect();
    let uninformed: Vec<String> = (0..k)
        .filter(|a| !informed.contains(a))
        .map(|a| louis.information.parameters[a].clone())
        .collect();
    let restricted = |matrix: &[Vec<f64>]| -> Vec<Vec<f64>> {
        informed
            .iter()
            .map(|&a| informed.iter().map(|&b| matrix[a][b]).collect())
            .collect()
    };
    let restricted_status = match mantra_model::cholesky(&restricted(&louis.information.values)) {
        Ok(_) => "positive_definite".to_string(),
        Err(error) => format!("no Cholesky factor: {error}"),
    };
    json!({
        "case": label,
        "subjects": population.subjects.len(),
        "random_effects": config.q,
        "request": request,
        "centered": louis.centered,
        "diagonal": rows,
        "laplace_against_agq_scaled": scaled_difference(&restricted(laplace), &restricted(agq)),
        "louis_against_agq_scaled": scaled_difference(&restricted(&louis.information.values), &restricted(agq)),
        "uninformed": uninformed,
        "standard_errors": {
            "parameters": informed.iter().map(|&a| louis.information.parameters[a].clone())
                .collect::<Vec<_>>(),
            "laplace": standard_errors(&restricted(laplace)),
            "agq_15": standard_errors(&restricted(agq)),
            "louis": standard_errors(&restricted(&louis.information.values)),
        },
        "louis_factorization_status": restricted_status,
        "worst_split_r_hat": louis.worst_r_hat.as_ref().map(|r| r.0),
        "smallest_effective_sample_size": louis.smallest_effective_sample_size.as_ref().map(|e| e.0),
        "failed_proposals": louis.proposals.iter().map(|p| p.failed).sum::<usize>(),
    })
}

// ---------------------------------------------------------------------------------------------
// 5. The importance-sampling evaluation.

fn importance_config(rules: ImportanceSamplingPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(rules),
        ..FitConfig::default()
    }
}

fn agq_objective(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    nodes: usize,
) -> Vec<f64> {
    let evaluation = mantra_engine::evaluate_population_with_approximation(
        plan,
        population,
        &RuntimePolicy::default(),
        MarginalApproximation::AdaptiveGaussHermiteContinuous {
            nodes_per_dimension: NonZeroUsize::new(nodes).unwrap(),
            grid_factor: Default::default(),
            anchor: mantra_model::GridAnchor::default(),
        },
        None,
        None,
    )
    .unwrap();
    population
        .subjects
        .iter()
        .map(|subject| {
            evaluation
                .subjects
                .iter()
                .find(|s| s.subject == subject.subject)
                .unwrap()
                .laplace_nll
        })
        .collect()
}

fn importance_linear_gaussian() -> Value {
    let plan = plan_at(LMM_MODEL);
    let (reference, population) = lmm_data(20);
    let point = point_of(&serde_json::to_value(&plan.model).unwrap());
    let exact =
        -mantra_reference::em::reference_linear_gaussian_marginal_score(&reference, &point).0;
    let policy = RuntimePolicy::default();
    let normal = evaluate_importance_sampling(
        &plan,
        &population,
        &policy,
        &importance_config(ImportanceSamplingPolicy {
            draws: 50,
            proposal: ImportanceProposal::Normal,
            minimum_effective_sample_size: 49.0,
            ..ImportanceSamplingPolicy::default()
        }),
    )
    .unwrap();
    let seeds: Vec<Value> = (1..=5u64)
        .map(|seed| {
            let result = evaluate_importance_sampling(
                &plan,
                &population,
                &policy,
                &importance_config(ImportanceSamplingPolicy {
                    seed,
                    draws: 2000,
                    ..ImportanceSamplingPolicy::default()
                }),
            )
            .unwrap();
            json!({"seed": seed, "objective_minus_exact": result.objective - exact,
                   "standard_error": result.standard_error,
                   "expected_bias": result.expected_bias,
                   "smallest_effective_sample_size": result.smallest_effective_sample_size,
                   "qualified": result.qualified})
        })
        .collect();
    let bytes = |count: usize| {
        let result = evaluate_importance_sampling(
            &plan,
            &population,
            &threads(count),
            &importance_config(ImportanceSamplingPolicy {
                draws: 100,
                minimum_effective_sample_size: 1.0,
                ..ImportanceSamplingPolicy::default()
            }),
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
    json!({
        "subjects": population.subjects.len(),
        "exact_negative_log_likelihood": exact,
        "exact_posterior_as_proposal": {
            "draws": 50,
            "objective_minus_exact": normal.objective - exact,
            "smallest_effective_sample_size": normal.smallest_effective_sample_size,
        },
        "student_t": {"draws": 2000, "degrees_of_freedom": 4.0, "seeds": seeds},
        "thread_invariance": thread_invariance,
    })
}

fn importance_nonlinear(label: &str, config: Config) -> Value {
    let plan = agq_models::plan(config);
    let population = agq_models::population(config, &plan);
    let rules = ImportanceSamplingPolicy {
        seed: 54,
        draws: 2000,
        ..ImportanceSamplingPolicy::default()
    };
    let result = evaluate_importance_sampling(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &importance_config(rules.clone()),
    )
    .unwrap();
    let quadrature = agq_objective(&plan, &population, 15);
    let subjects: Vec<Value> = result
        .subjects
        .iter()
        .zip(&quadrature)
        .map(|(subject, agq)| {
            json!({
                "subject": subject.subject.0,
                "importance_minus_agq": subject.negative_log_likelihood - agq,
                "standard_error": subject.estimate.standard_error,
                "laplace_minus_agq": subject.laplace_negative_log_likelihood.expect("every subject has a mode") - agq,
                "effective_sample_size": subject.estimate.effective_sample_size,
                "largest_normalized_weight": subject.estimate.largest_normalized_weight,
            })
        })
        .collect();
    let agq_total: f64 = quadrature.iter().sum();
    json!({
        "case": label,
        "subjects": population.subjects.len(),
        "rules": rules,
        "agq_15_objective": agq_total,
        "importance_minus_agq": result.objective - agq_total,
        "standard_error": result.standard_error,
        "expected_bias": result.expected_bias,
        "laplace_minus_agq": result.laplace_objective - agq_total,
        "smallest_effective_sample_size": result.smallest_effective_sample_size,
        "failed_draws": result.failed_draws,
        "qualified": result.qualified,
        "unqualified": result.unqualified,
        "by_subject": subjects,
    })
}

/// The standard pair on the nonlinear fixture: the SAEM stage, then the importance-sampling
/// evaluation at its estimates, against the quadrature objective at the same estimates.
fn saem_then_importance(label: &str, config: Config) -> Value {
    let truth = agq_models::plan(config);
    let population = agq_models::population(config, &truth);
    let document = moved_package(config, 1.25);
    let policy = RuntimePolicy::default();
    let stage =
        |id: &str, optimizer: OptimizerKind, config: FitConfig, from: Option<&str>| StageRequest {
            id: id.into(),
            optimizer,
            config,
            from: from.map(str::to_string),
            on_failure: StageFailurePolicy::default(),
            continuation: ContinuationPolicy::AllowFiniteSeed,
            transfer: Default::default(),
            latent_seed: Default::default(),
            latent_structure: Default::default(),
        };
    let saem_rules = SaemPolicy {
        seed: 1,
        chains: 2,
        adaptation_iterations: 30,
        burn_in_iterations: 40,
        accumulation_iterations: 60,
        retained_iterations: 60,
        ..SaemPolicy::default()
    };
    let importance_rules = ImportanceSamplingPolicy {
        seed: 54,
        draws: 2000,
        ..ImportanceSamplingPolicy::default()
    };
    let pipeline = run_pipeline(
        &load(&document),
        &population,
        &policy,
        &PipelineRequest {
            schema_version: FIT_PIPELINE_REQUEST_SCHEMA.into(),
            stages: vec![
                stage(
                    "saem",
                    OptimizerKind::Saem,
                    saem_config(saem_rules.clone()),
                    None,
                ),
                stage(
                    "importance",
                    OptimizerKind::ImportanceSampling,
                    importance_config(importance_rules.clone()),
                    Some("saem"),
                ),
            ],
        },
        &|p: &ModelPackage| p.compile(),
    )
    .unwrap();
    let saem = pipeline.stage("saem").unwrap().saem().unwrap().clone();
    let evaluation = pipeline
        .stage("importance")
        .unwrap()
        .importance_evaluation()
        .unwrap()
        .clone();
    let at_saem = plan_of(&saem.model, &document);
    let quadrature: f64 = agq_objective(&at_saem, &population, 15).iter().sum();
    // The quadrature fit's own optimum, for what the SAEM estimates give up.
    let agq_fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &load(&document).compile().unwrap(),
        &population,
        &policy,
        &FitConfig {
            max_iterations: 200,
            marginal_approximation: MarginalApproximation::AdaptiveGaussHermiteContinuous {
                nodes_per_dimension: NonZeroUsize::new(15).unwrap(),
                grid_factor: Default::default(),
                anchor: mantra_model::GridAnchor::default(),
            },
            ..FitConfig::default()
        },
    )
    .unwrap();
    json!({
        "case": label,
        "subjects": population.subjects.len(),
        "saem_rules": saem_rules,
        "importance_rules": importance_rules,
        "saem_stop": saem.stop.name(),
        "authoritative_stage": pipeline.authoritative_stage,
        "importance_objective": evaluation.objective,
        "standard_error": evaluation.standard_error,
        "expected_bias": evaluation.expected_bias,
        "qualified": evaluation.qualified,
        "smallest_effective_sample_size": evaluation.smallest_effective_sample_size,
        "agq_15_objective_at_saem_estimates": quadrature,
        "laplace_objective_at_saem_estimates": saem.objective,
        "agq_15_objective_at_its_own_optimum": agq_fit.objective,
    })
}

// ---------------------------------------------------------------------------------------------
// On demand (`--schedules`): how the stage's accuracy depends on its schedule.

/// The time-spread and lag-one autocorrelation of each coordinate over the tail of a burn-in.
fn burn_in_wander(coordinates: &[Vec<f64>], errors: &[f64], names: &[String]) -> Vec<Value> {
    let tail = &coordinates[coordinates.len() / 4..];
    let n = tail.len() as f64;
    (0..names.len())
        .map(|j| {
            let mean = tail.iter().map(|c| c[j]).sum::<f64>() / n;
            let centred: Vec<f64> = tail.iter().map(|c| c[j] - mean).collect();
            let variance = centred.iter().map(|v| v * v).sum::<f64>() / n;
            let lag_one = centred.windows(2).map(|w| w[0] * w[1]).sum::<f64>() / (variance * n);
            json!({"parameter": names[j], "time_mean": mean,
                   "time_spread_in_standard_errors": variance.sqrt() / errors[j],
                   "lag_one_autocorrelation": lag_one})
        })
        .collect()
}

fn schedules(config: Config) -> Value {
    let truth = agq_models::plan(config);
    let population = agq_models::population(config, &truth);
    let document = moved_package(config, 1.25);
    let start = load(&document).compile().unwrap();
    let policy = RuntimePolicy::default();
    let agq = fit_with_optimizer(
        OptimizerKind::Rtr,
        &start,
        &population,
        &policy,
        &FitConfig {
            max_iterations: 200,
            marginal_approximation: MarginalApproximation::AdaptiveGaussHermiteContinuous {
                nodes_per_dimension: NonZeroUsize::new(7).unwrap(),
                grid_factor: Default::default(),
                anchor: mantra_model::GridAnchor::default(),
            },
            ..FitConfig::default()
        },
    )
    .unwrap();
    let laplace = fit_with_optimizer(
        OptimizerKind::Rtr,
        &start,
        &population,
        &policy,
        &FitConfig {
            max_iterations: 200,
            ..FitConfig::default()
        },
    )
    .unwrap();
    let laplace_plan = plan_of(&laplace.model, &document);
    let (_, hessian) = population_laplace_nll_implicit_function_theorem_closure(
        &laplace_plan,
        &population,
        &policy,
    )
    .unwrap();
    let errors = standard_errors(&hessian.information.values).unwrap();
    let names = hessian.information.parameters.clone();
    let at_agq = chart(&plan_of(&agq.model, &document));
    let distance = |result: &SaemFitResult| {
        let at = chart(&plan_of(&result.model, &document));
        ((0..names.len())
            .map(|k| ((at[k] - at_agq[k]) / errors[k]).powi(2))
            .sum::<f64>()
            / names.len() as f64)
            .sqrt()
    };
    // The package's default seed is among them: it is the worst of these at the short schedule.
    let seeds: Vec<u64> = (1..=11).chain([SaemPolicy::default().seed]).collect();
    let mut cells = Vec::new();
    for (chains, burn_in, accumulation) in [(2usize, 40usize, 60usize), (2, 40, 200), (8, 40, 200)]
    {
        for step_exponent in [1.0, 0.7, 0.55] {
            let mut runs = Vec::new();
            for &seed in &seeds {
                let rules = SaemPolicy {
                    seed,
                    chains,
                    adaptation_iterations: 30,
                    burn_in_iterations: burn_in,
                    accumulation_iterations: accumulation,
                    retained_iterations: accumulation,
                    step_exponent,
                    ..SaemPolicy::default()
                };
                let result = fit_saem(&start, &population, &policy, &saem_config(rules)).unwrap();
                runs.push(json!({
                    "seed": seed,
                    "rms_from_agq_in_standard_errors": distance(&result),
                    "laplace_objective_above_laplace_fit": result.objective.expect("evaluated") - laplace.objective,
                    "newton_decrement": result.stationarity.as_ref().and_then(|t| t.newton_decrement),
                    "stop": result.stop.name(),
                }));
            }
            eprintln!("{chains} chains, {burn_in}+{accumulation}, exponent {step_exponent}: done");
            cells.push(json!({"chains": chains, "burn_in_iterations": burn_in,
                              "accumulation_iterations": accumulation,
                              "step_exponent": step_exponent, "runs": runs}));
        }
    }
    // The burn-in alone: 400 iterations at step one, whose iterates wander about the estimate.
    let wander: Vec<Value> = [2usize, 8]
        .into_iter()
        .map(|chains| {
            let rules = SaemPolicy {
                seed: 1,
                chains,
                adaptation_iterations: 30,
                burn_in_iterations: 400,
                accumulation_iterations: 0,
                retained_iterations: 1,
                ..SaemPolicy::default()
            };
            let result = fit_saem(&start, &population, &policy, &saem_config(rules)).unwrap();
            let coordinates: Vec<Vec<f64>> = result
                .iterations
                .iter()
                .map(|i| i.coordinates.clone())
                .collect();
            // The first coordinate's iterates, for the figure.
            let trace: Vec<f64> = coordinates.iter().map(|c| c[0]).collect();
            json!({"chains": chains, "iterations": 400,
                   "coordinates": burn_in_wander(&coordinates, &errors, &names),
                   "trace": {"parameter": names[0], "values": trace}})
        })
        .collect();
    json!({
        "case": "parent-metabolite chain, two effects, two endpoints, 24 subjects",
        "subjects": population.subjects.len(),
        "parameters": names,
        "agq_estimate": at_agq,
        "laplace_standard_errors": errors,
        "seeds": seeds,
        "cells": cells,
        "burn_in_wander": wander,
    })
}

// ---------------------------------------------------------------------------------------------
// On demand (`--export DIR`): the nonlinear fixture's rows and MANTRA's three fits of them, for
// the comparison with another tool's SAEM (`saem_nlmixr2.py`).

fn export(config: Config, directory: &Path) {
    use mantra_data::EventKind;
    let truth = agq_models::plan(config);
    let population = agq_models::population(config, &truth);
    let document = moved_package(config, 1.25);
    let start = load(&document).compile().unwrap();
    let policy = RuntimePolicy::default();
    let mut rows = String::from("ID,TIME,EVID,AMT,CMT,DV\n");
    for (index, subject) in population.subjects.iter().enumerate() {
        for record in &subject.events {
            match &record.event {
                EventKind::Dose { amount, .. } => rows.push_str(&format!(
                    "{},{},1,{},parent,\n",
                    index + 1,
                    record.time,
                    amount.unwrap()
                )),
                EventKind::Observation { value } => rows.push_str(&format!(
                    "{},{},0,,{},{}\n",
                    index + 1,
                    record.time,
                    record.endpoint.as_ref().unwrap().0.to_lowercase(),
                    value
                )),
                other => panic!("the fixture has only doses and observations, not {other:?}"),
            }
        }
    }
    std::fs::write(directory.join("rows.csv"), rows).unwrap();
    let laplace_config = FitConfig {
        max_iterations: 200,
        ..FitConfig::default()
    };
    let laplace = fit_with_optimizer(
        OptimizerKind::Rtr,
        &start,
        &population,
        &policy,
        &laplace_config,
    )
    .unwrap();
    let agq = fit_with_optimizer(
        OptimizerKind::Rtr,
        &start,
        &population,
        &policy,
        &FitConfig {
            marginal_approximation: MarginalApproximation::AdaptiveGaussHermiteContinuous {
                nodes_per_dimension: NonZeroUsize::new(7).unwrap(),
                grid_factor: Default::default(),
                anchor: mantra_model::GridAnchor::default(),
            },
            ..laplace_config
        },
    )
    .unwrap();
    let rules = SaemPolicy {
        seed: 1,
        ..SaemPolicy::default()
    };
    let saem = fit_saem(&start, &population, &policy, &saem_config(rules.clone())).unwrap();
    let laplace_plan = plan_of(&laplace.model, &document);
    let (_, hessian) = population_laplace_nll_implicit_function_theorem_closure(
        &laplace_plan,
        &population,
        &policy,
    )
    .unwrap();
    let value = json!({
        "case": "parent-metabolite chain, two effects, two endpoints, 24 subjects",
        "subjects": population.subjects.len(),
        "parameters": hessian.information.parameters,
        "start": chart(&start),
        "laplace": chart(&laplace_plan),
        "agq_7": chart(&plan_of(&agq.model, &document)),
        "saem": chart(&plan_of(&saem.model, &document)),
        "saem_rules": rules,
        "saem_stop": saem.stop.name(),
        "laplace_standard_errors": standard_errors(&hessian.information.values).unwrap(),
    });
    std::fs::write(
        directory.join("mantra.json"),
        serde_json::to_vec_pretty(&value).unwrap(),
    )
    .unwrap();
    println!("wrote {}", directory.display());
}

/// Writes a report. An on-demand report is stamped with the revision it ran at (nothing reruns
/// it when the code moves); the every-commit one is not, since `just validation` reruns it and a
/// stamp would change with every commit.
fn write(name: &str, mut report: Value, on_demand: bool) {
    if on_demand {
        evidence_provenance::stamp(&mut report, &root());
    }
    let dir = root().join("validation/saem/reports");
    std::fs::create_dir_all(&dir).unwrap();
    let mut bytes = serde_json::to_vec_pretty(&report).unwrap();
    bytes.push(b'\n');
    std::fs::write(dir.join(name), bytes).unwrap();
    println!("wrote validation/saem/reports/{name}");
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    if let Some(position) = arguments.iter().position(|argument| argument == "--export") {
        export(agq_models::BASELINE, Path::new(&arguments[position + 1]));
        return;
    }
    if arguments.iter().any(|argument| argument == "--schedules") {
        write(
            "schedules.json",
            json!({"schema": "mantra.saem-schedules/v1alpha1", "issue": 54,
                   "study": schedules(agq_models::BASELINE)}),
            true,
        );
        return;
    }
    let well_identified = agq_models::BASELINE;
    let skewed = Config {
        kernel: "matrix_exponential",
        q: 1,
        endpoints: 1,
        subjects: 8,
        observations: 2,
        sigma_add: 25.0,
        omega_scale: 3.0,
    };
    // Each section's wall time goes to stderr, never into the report.
    fn timed(label: &str, section: impl FnOnce() -> Value) -> Value {
        let started = std::time::Instant::now();
        let value = section();
        eprintln!("{label}: {:.1} s", started.elapsed().as_secs_f64());
        value
    }
    let chain = "parent-metabolite chain, two effects, two endpoints, 24 subjects";
    let report = json!({
        "schema": "mantra.saem-evidence/v1alpha1",
        "issue": 54,
        "sampler": timed("sampler", sampler),
        "saem_linear_gaussian": timed("saem linear-Gaussian", saem_linear_gaussian),
        "saem_nonlinear": [
            timed("saem nonlinear", || saem_nonlinear(chain, well_identified)),
        ],
        "importance": {
            "linear_gaussian": timed("importance linear-Gaussian", importance_linear_gaussian),
            "nonlinear": [
                timed("importance nonlinear", || importance_nonlinear(chain, well_identified)),
                timed("importance skewed", || importance_nonlinear("one effect, two records per subject, skewed", skewed)),
            ],
            "saem_then_importance": timed("saem then importance", || saem_then_importance(chain, well_identified)),
        },
        "louis": {
            "linear_gaussian": timed("louis linear-Gaussian", louis_linear_gaussian),
            "nonlinear": [
                timed("louis nonlinear", || louis_nonlinear(chain, well_identified)),
                timed("louis skewed", || louis_nonlinear("one effect, two records per subject, skewed", skewed)),
            ],
        },
    });
    write("evidence.json", report, false);
}
