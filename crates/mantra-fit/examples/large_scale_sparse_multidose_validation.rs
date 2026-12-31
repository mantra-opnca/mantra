//! Large-scale sparse multidose population validation and optimizer benchmark (Issue #16).
//!
//! Evaluates NLME optimization performance on a chronic daily dosing cohort:
//! - 300 subjects across 3 pooled designs (intensive multi-dose, jittered clinical troughs, sparse opportunistic)
//! - 180 days (4,320 h) of QD dosing (~56,400 events)
//! - Correlated clearance and volume IIV (Pearson r = 0.3)
//! - Parallel scaling sweep across thread counts (1, 2, 4, 8, 14 cores)
//! - Multi-core vs Single-core speedup benchmark across all 8 optimizers (including issue #159's
//!   `rtr-matrix-free` row, RTR's matrix-free `ImplicitAdjoint` `RtrHessianAction`)
//! - Convergence and robustness from 5 wrong initial parameter regimes

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use mantra_data::compile_events;
use mantra_engine::{evaluate_population, PopulationEvaluation};
use mantra_fit::{
    fit_with_optimizer, FitConfig, FixedEffectMetric, LatentCoordinates, OptimizerKind,
    SaddleAuditRequest, SaddleMetric, SaddlePolicy,
};
use mantra_information::{
    population_laplace_nll_implicit_function_theorem_closure,
    population_laplace_nll_implicit_function_theorem_closure_subject_level_cached,
    InformationDecomposition, PopulationGradientDecomposition, SubjectLevelInformation,
};
use mantra_model::{
    load_model_package, EtaOptimizerMode, ExecutableModelPlan, LaplaceGradientBackend,
    RuntimePolicy,
};

const BENCHMARK_REPETITIONS: usize = 3;
/// One generation of a population-search row: two candidates per thread at 14 threads.
const SEARCH_POPULATION: usize = 28;

#[cfg(feature = "memory-benchmark")]
#[path = "support/heap.rs"]
mod heap;

#[cfg(feature = "memory-benchmark")]
#[global_allocator]
static GLOBAL_ALLOCATOR: heap::TrackingAllocator = heap::TrackingAllocator;

#[cfg(feature = "memory-benchmark")]
fn run_benchmark<T>(operation: impl FnOnce() -> T) -> (T, Option<serde_json::Value>) {
    let (result, memory) = heap::measure(operation);
    (result, Some(memory))
}

#[cfg(not(feature = "memory-benchmark"))]
fn run_benchmark<T>(operation: impl FnOnce() -> T) -> (T, Option<serde_json::Value>) {
    (operation(), None)
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn max_abs_vector_diff(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn max_abs_matrix_diff(left: &[Vec<f64>], right: &[Vec<f64>]) -> f64 {
    left.iter()
        .zip(right)
        .flat_map(|(a, b)| a.iter().zip(b))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[derive(Debug, Clone)]
struct InitialRegime {
    name: &'static str,
    description: &'static str,
    cl: f64,
    v: f64,
    ka: f64,
    sigma_add: f64,
    sigma_prop: f64,
    omega: [[f64; 3]; 3],
}

/// One thread count of the strong-scaling sweep: its raw samples and the last result of each
/// timed operation.
struct SweepPoint {
    threads: usize,
    evaluation_samples: Vec<f64>,
    closure_samples: Vec<f64>,
    closure_report_samples: Vec<f64>,
    evaluation: PopulationEvaluation,
    closure: (PopulationGradientDecomposition, SubjectLevelInformation),
    closure_report: (PopulationGradientDecomposition, InformationDecomposition),
    evaluation_memory: Option<serde_json::Value>,
    closure_memory: Option<serde_json::Value>,
    closure_report_memory: Option<serde_json::Value>,
}

fn make_regime_model(
    base_package: &mantra_model::ModelPackage,
    regime: &InitialRegime,
) -> ExecutableModelPlan {
    let mut package = base_package.clone();
    for p in &mut package.scientific_model.parameters {
        match p.id.0.as_str() {
            "CL" => p.value = regime.cl,
            "V" => p.value = regime.v,
            "Ka" => p.value = regime.ka,
            "SIGMA_ADD" => p.value = regime.sigma_add,
            "SIGMA_PROP" => p.value = regime.sigma_prop,
            _ => {}
        }
    }
    package.scientific_model.random_effects[0].covariance =
        regime.omega.iter().map(|row| row.to_vec()).collect();
    package.compile().expect("failed to compile regime model")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixtures_dir = root.join("validation/large_scale/fixtures");
    let parallel_reports_dir = root.join("validation/parallel/reports");
    let parallel_assets_dir = root.join("validation/parallel/assets");
    let large_scale_reports_dir = root.join("validation/large_scale/reports");

    fs::create_dir_all(&parallel_reports_dir)?;
    fs::create_dir_all(&parallel_assets_dir)?;
    fs::create_dir_all(&large_scale_reports_dir)?;

    let events_path = fixtures_dir.join("sparse_multidose_study.events.json");
    let truth_model_path = fixtures_dir.join("sparse_multidose_study.model.json");
    let initial_model_path = fixtures_dir.join("sparse_multidose_study_initial.model.json");

    println!("================================================================================");
    println!("MANTRA G0 Parallel Scaling & Large-Scale Multidose Validation");
    println!("300 Subjects, 180 Days (4,320 h), 56,401 Events, Correlated IIV (r = 0.3)");
    println!("================================================================================");

    println!("Loading dataset and compiled model packages...");
    let events_bytes = fs::read(&events_path)?;
    let truth_bytes = fs::read(&truth_model_path)?;
    let initial_bytes = fs::read(&initial_model_path)?;

    let event_res = mantra_data::load_event_document(&events_bytes)?;
    let population = compile_events(&event_res.document.records)?;
    let _truth_package = load_model_package(&truth_bytes)?.package;
    let initial_package = load_model_package(&initial_bytes)?.package;
    let initial_plan = initial_package.compile()?;

    println!(
        "Population loaded: {} subjects, {} total events/records.",
        population.subjects.len(),
        population.total_records
    );

    let truth_cl = 1.0;
    let truth_v = 10.0;
    let truth_ka = 0.8;
    let truth_sigma_add = 0.02;
    let truth_sigma_prop = 0.10;

    let available_cpus = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4);
    println!("Available logical CPU cores: {available_cpus}");

    // -------------------------------------------------------------------------
    // Phase 1: Multi-Thread Strong Scaling Sweep (1, 2, 4, 8, 14 cores)
    // -------------------------------------------------------------------------
    println!("\n--------------------------------------------------------------------------------");
    println!("Phase 1: Strong Scaling Sweep across Thread Counts (300 subjects, 56.4k events)");
    println!("--------------------------------------------------------------------------------");

    // Every reported number below is measured by this executable. "Closure" is one
    // population-wide exact gradient + observed-Hessian pass, not an iterative fit: the numbers a
    // fit calls for (the matrix, the gradient and each subject's contribution). The report of the
    // same closure adds one entry per source record, built on the calling thread, and is timed
    // beside it (issue #17).
    let mut thread_counts = if cfg!(feature = "memory-benchmark") {
        vec![1]
    } else {
        vec![1, 2, 4, 8, available_cpus.min(14)]
    };
    thread_counts.retain(|threads| *threads <= available_cpus);
    thread_counts.sort_unstable();
    thread_counts.dedup();

    let mut raw_scaling = Vec::new();
    for threads in thread_counts {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        let repetitions = if cfg!(feature = "memory-benchmark") {
            1
        } else {
            BENCHMARK_REPETITIONS
        };
        let mut evaluation_samples = Vec::with_capacity(repetitions);
        let mut closure_samples = Vec::with_capacity(repetitions);
        let mut closure_report_samples = Vec::with_capacity(repetitions);
        let mut evaluation_memory = None;
        let mut closure_memory = None;
        let mut closure_report_memory = None;
        let mut evaluation = None;
        let mut closure = None;
        let mut closure_report = None;
        for _ in 0..repetitions {
            let start = Instant::now();
            let (current_evaluation, memory) =
                run_benchmark(|| evaluate_population(&initial_plan, &population, &policy));
            let current_evaluation = current_evaluation?;
            evaluation_samples.push(start.elapsed().as_secs_f64());
            evaluation = Some(current_evaluation);
            evaluation_memory = memory;

            let start = Instant::now();
            let (current_closure, memory) = run_benchmark(|| {
                population_laplace_nll_implicit_function_theorem_closure_subject_level_cached(
                    &initial_plan,
                    &population,
                    &policy,
                    None,
                )
            });
            let current_closure = current_closure?;
            closure_samples.push(start.elapsed().as_secs_f64());
            closure = Some((current_closure.0, current_closure.1));
            closure_memory = memory;

            let start = Instant::now();
            let (current_report, memory) = run_benchmark(|| {
                population_laplace_nll_implicit_function_theorem_closure(
                    &initial_plan,
                    &population,
                    &policy,
                )
            });
            let current_report = current_report?;
            closure_report_samples.push(start.elapsed().as_secs_f64());
            closure_report = Some(current_report);
            closure_report_memory = memory;
        }
        raw_scaling.push(SweepPoint {
            threads,
            evaluation_samples,
            closure_samples,
            closure_report_samples,
            evaluation: evaluation.expect("at least one evaluation repetition"),
            closure: closure.expect("at least one closure repetition"),
            closure_report: closure_report.expect("at least one closure report repetition"),
            evaluation_memory,
            closure_memory,
            closure_report_memory,
        });
    }

    let baseline_evaluation_time = median(raw_scaling[0].evaluation_samples.clone());
    let baseline_closure_time = median(raw_scaling[0].closure_samples.clone());
    let baseline_objective = raw_scaling[0].evaluation.objective_value()?;
    let baseline_gradient = raw_scaling[0].closure.0.gradient.values.clone();
    let baseline_hessian = raw_scaling[0].closure.1.information.values.clone();
    let mut scaling_sweep_results = Vec::new();

    for SweepPoint {
        threads,
        evaluation_samples,
        closure_samples,
        closure_report_samples,
        evaluation,
        closure,
        closure_report,
        evaluation_memory,
        closure_memory,
        closure_report_memory,
    } in raw_scaling
    {
        let repetitions = evaluation_samples.len();
        let t_eval = median(evaluation_samples.clone());
        let t_closure = median(closure_samples.clone());
        let t_closure_report = median(closure_report_samples.clone());
        // The report is the numbers with the record entries: the same gradient and matrix, to the
        // bit, and one entry per source record of the population.
        let report_matches_numbers = closure_report.0.gradient.values == closure.0.gradient.values
            && closure_report.1.information.values == closure.1.information.values;
        let report_record_entries = closure_report.1.records.len();
        let s_eval = baseline_evaluation_time / t_eval;
        let s_closure = baseline_closure_time / t_closure;
        let e_eval = 100.0 * s_eval / threads as f64;
        let e_closure = 100.0 * s_closure / threads as f64;
        let objective = evaluation.objective_value()?;
        let diff = (objective - baseline_objective).abs();
        let gradient_diff = max_abs_vector_diff(&baseline_gradient, &closure.0.gradient.values);
        let hessian_diff = max_abs_matrix_diff(&baseline_hessian, &closure.1.information.values);
        println!(
            "  Threads: {:>2} | Eval: {:>5.2}s (Speedup: {:>4.2}x, Eff: {:>5.1}%, diff: {:.1e}) | Closure: {:>6.2}s (Speedup: {:>4.2}x, Eff: {:>5.1}%)",
            threads, t_eval, s_eval, e_eval, diff, t_closure, s_closure, e_closure
        );

        let mut entry = serde_json::json!({
            "threads": threads,
            "repetitions": repetitions,
            "evaluation_time_samples_s": evaluation_samples,
            "evaluation_time_s": t_eval,
            "evaluation_speedup": s_eval,
            "evaluation_efficiency_pct": e_eval,
            "evaluation_objective": objective,
            "objective_diff_from_single_thread": diff,
            "closure_time_samples_s": closure_samples,
            "closure_time_s": t_closure,
            "closure_speedup": s_closure,
            "closure_efficiency_pct": e_closure,
            "closure_gradient_max_abs_diff_from_single_thread": gradient_diff,
            "closure_hessian_max_abs_diff_from_single_thread": hessian_diff,
            "closure_bitwise_agreement": gradient_diff == 0.0 && hessian_diff == 0.0,
            "closure_report_time_samples_s": closure_report_samples,
            "closure_report_time_s": t_closure_report,
            "closure_report_matches_numbers": report_matches_numbers,
            "closure_report_record_entries": report_record_entries,
        });
        if let Some(memory) = evaluation_memory {
            entry["evaluation_memory"] = memory;
        }
        if let Some(memory) = closure_memory {
            entry["closure_memory"] = memory;
        }
        if let Some(memory) = closure_report_memory {
            entry["closure_report_memory"] = memory;
        }
        scaling_sweep_results.push(entry);
    }

    // -------------------------------------------------------------------------
    // Phase 2: Optimizer Parallel Benchmark across All 9 Optimizers
    // -------------------------------------------------------------------------
    println!("\n--------------------------------------------------------------------------------");
    println!("Phase 2: All 9 Optimizers - Multi-Core vs Single-Core Step Scaling Benchmark");
    println!("--------------------------------------------------------------------------------");

    let max_benchmark_threads = available_cpus.min(14);
    let parallel_policy = RuntimePolicy {
        num_threads: Some(max_benchmark_threads),
        eta_optimizer: EtaOptimizerMode::DampedNewton,
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };

    let single_policy = RuntimePolicy {
        num_threads: Some(1),
        eta_optimizer: EtaOptimizerMode::DampedNewton,
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };
    // Issue #159's matrix-free `RtrHessianAction` row exercises `laplace_gradient_backend =
    // ImplicitAdjoint`, which `full_gradient` also reads for five other optimizers
    // (NaturalGradient/Fisher/Euclidean/Bfgs/Lbfgs) — kept on separate policy values rather than
    // applied to `parallel_policy`/`single_policy` directly, so only the `rtr-matrix-free` row's
    // measurement changes.
    let rtr_matrix_free_parallel_policy = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
        ..parallel_policy.clone()
    };
    let rtr_matrix_free_single_policy = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
        ..single_policy.clone()
    };
    let optimizer_config = FitConfig {
        max_iterations: 1,
        ..FitConfig::default()
    };
    // Twenty recovery steps, not one: a single first-order step takes about ten milliseconds on
    // this cohort, too short for its serial time to be read from two wall clocks (issue #305).
    let first_order_config = FitConfig {
        max_iterations: 20,
        gradient_tolerance: 0.0,
        population_objective: mantra_fit::PopulationObjective::FirstOrderGaussianContinuous {
            information: mantra_information::FirstOrderInformationVariant::Full,
        },
        ..optimizer_config.clone()
    };
    // Issue #307: three iterations, the fixed-point stop out of reach so each row runs all three.
    let iterative_two_stage_config = FitConfig {
        max_iterations: 3,
        population_objective: mantra_fit::PopulationObjective::IterativeTwoStageGaussian,
        iterative_two_stage: Some(mantra_fit::IterativeTwoStagePolicy {
            fixed_point_tolerance: 1e-300,
            ..mantra_fit::IterativeTwoStagePolicy::default()
        }),
        ..optimizer_config.clone()
    };
    // Issue #54: three SAEM iterations (two burn-in, one averaging, the stationarity pass
    // included), then the one evaluation of the stage's last iterate.
    let saem_config = FitConfig {
        population_objective: mantra_fit::PopulationObjective::StochasticApproximationEm,
        saem: Some(mantra_fit::SaemPolicy {
            adaptation_iterations: 2,
            burn_in_iterations: 2,
            accumulation_iterations: 1,
            ..mantra_fit::SaemPolicy::default()
        }),
        ..optimizer_config.clone()
    };
    // Issue #54: the importance-sampling evaluation at the cohort's start, 200 draws per subject.
    let importance_config = FitConfig {
        population_objective: mantra_fit::PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(mantra_fit::ImportanceSamplingPolicy {
            draws: 200,
            minimum_effective_sample_size: 1.0,
            ..mantra_fit::ImportanceSamplingPolicy::default()
        }),
        ..optimizer_config.clone()
    };
    // Issue #304: two importance-sampling EM iterates of 100 draws per subject, every subject's
    // draws and the ascent rule's terms in parallel over subjects, then the final evaluation.
    let variational_config = FitConfig {
        population_objective: mantra_fit::PopulationObjective::GaussianVariationalBound,
        variational: Some(mantra_fit::VariationalPolicy {
            iterations: 2,
            evaluation_draws: 20,
            ..mantra_fit::VariationalPolicy::default()
        }),
        ..FitConfig::default()
    };
    let importance_em_config = FitConfig {
        population_objective: mantra_fit::PopulationObjective::ImportanceSamplingEm,
        importance_em: Some(mantra_fit::ImportanceEmPolicy {
            draws: 100,
            iterations: 2,
            final_evaluation: mantra_fit::ImportanceSamplingPolicy {
                draws: 100,
                minimum_effective_sample_size: 1.0,
                ..mantra_fit::ImportanceSamplingPolicy::default()
            },
            ..mantra_fit::ImportanceEmPolicy::default()
        }),
        ..optimizer_config.clone()
    };
    // Issue #304: two short chains of each posterior sampler under a proper prior on every
    // coordinate; the row's objective is the posterior mean of the observation term, the same
    // bits at every thread count.
    let posterior_prior: mantra_fit::population_prior::PopulationPriorDocument =
        serde_json::from_value(serde_json::json!({
            "schema_version": "mantra.population-prior/v1alpha1",
            "factors": [
                {"kind": "scalar", "parameter": "CL", "measure": "natural",
                 "family": {"kind": "lognormal", "mu": 0.2, "sigma": 0.5}},
                {"kind": "scalar", "parameter": "V", "measure": "natural",
                 "family": {"kind": "lognormal", "mu": 2.2, "sigma": 0.5}},
                {"kind": "scalar", "parameter": "Ka", "measure": "natural",
                 "family": {"kind": "lognormal", "mu": -0.4, "sigma": 0.5}},
                {"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "natural",
                 "family": {"kind": "lognormal", "mu": -3.5, "sigma": 0.8}},
                {"kind": "scalar", "parameter": "SIGMA_PROP", "measure": "natural",
                 "family": {"kind": "lognormal", "mu": -2.1, "sigma": 0.8}},
                {"kind": "inverse_wishart", "block": "IIV",
                 "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
                 "input": {"convention": "mode", "df": 8.0,
                           "matrix": [[0.1, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05]]}}
            ]
        }))?;
    let posterior_config = FitConfig {
        population_objective: mantra_fit::PopulationObjective::BayesianJointContinuous,
        population_prior: Some(Box::new(posterior_prior)),
        posterior_sampling: Some(mantra_fit::PosteriorSamplingPolicy {
            chains: 2,
            warmup: 10,
            draws: 10,
            ..mantra_fit::PosteriorSamplingPolicy::default()
        }),
        ..optimizer_config.clone()
    };
    // Issue #304: NPAG on a small grid (32 Sobol' points, two cycles, the shared parameters held),
    // every support point's subjects on the subject axis and the interior point's rows likewise.
    let effects = initial_plan.eta_dimension();
    let support_config = FitConfig {
        population_objective: mantra_fit::PopulationObjective::DiscreteMixingContinuous,
        support_distribution: Some(
            serde_json::from_value(serde_json::json!({
                "box": {"lower": vec![-1.0; effects], "upper": vec![1.0; effects]},
                "initial_points": 32,
                "probes": 8,
                "grid": {"max_cycles": 2},
                "shared": {"update": false},
            }))
            .expect("the NPAG row's request"),
        ),
        ..optimizer_config.clone()
    };
    // Issue #190's opt-in fixed-effect metric block (conditional Gauss-Newton at the accepted
    // iterate's conditional modes): a new preconditioner, so it gets its own scaling/bitwise row.
    let conditional_gauss_newton_config = FitConfig {
        fixed_effect_metric: FixedEffectMetric::ConditionalGaussNewton,
        ..optimizer_config.clone()
    };
    // Issue #282's opt-in state of the joint simultaneous step (the random effects carried as
    // `w`, `eta = B(c) w`): its blocks are assembled by other functions, so it gets its own
    // scaling/bitwise row.
    let non_centered_config = FitConfig {
        latent_coordinates: LatentCoordinates::NonCentered,
        ..optimizer_config.clone()
    };

    // Issue #286's opt-in saddle audit: the start declared converged (`gradient_tolerance` above
    // any gradient), so the row times one audit of the whole cohort (the observed Hessian at the
    // fit's modes and at its stationary reference, cold evaluations, the metric) under the default
    // optimizer, and checks it is the same on one thread and on all of them.
    let saddle_audit_config = FitConfig {
        gradient_tolerance: 1e300,
        saddle_audit: SaddleAuditRequest {
            policy: SaddlePolicy::Audit,
            metric: Some(SaddleMetric::UnitReference {
                scales: Default::default(),
            }),
            ..Default::default()
        },
        ..optimizer_config.clone()
    };

    // Issue #306's population searches: one generation each (the budget is the population, no
    // polish), every coordinate in a box of half-width one chart unit around the start. The row
    // times one generation of cold candidate evaluations run across `Axis::Candidate`, each of
    // which fans its subjects out in turn, and checks it is the same on one thread and on all.
    let search_chart = mantra_fit::geometric_uncertainty::PopulationMetricField::new(
        &initial_plan,
        &population,
        &single_policy,
        mantra_fit::geometric_uncertainty::ExperimentalMetricKind::ObservedLaplaceHessian,
        1e-4,
        0.0,
    )?
    .chart_coordinates();
    // Issue #413's declared step for rtr: the same one iteration as the `rtr` row, over the box the
    // searches use, so the row times the dense Hessian and the two-dimensional subproblem.
    let conventional_config = FitConfig {
        trust_region_step: mantra_fit::TrustRegionStep::Conventional(
            mantra_fit::ConventionalTrustRegion {
                bounds: search_chart
                    .iter()
                    .map(|coordinate| mantra_fit::global_search::CoordinateBox {
                        target: coordinate.target.clone(),
                        range: mantra_fit::global_search::CoordinateRange::chart_offset(-1.0, 1.0),
                        scale: None,
                    })
                    .collect(),
                scales: Vec::new(),
            },
        ),
        ..optimizer_config.clone()
    };
    let search_config = |algorithm: mantra_fit::global_search::SearchAlgorithm| {
        use mantra_fit::global_search::*;
        FitConfig {
            global_search: Some(Box::new(GlobalSearchRequest {
                schema_version: GLOBAL_SEARCH_REQUEST_SCHEMA.into(),
                algorithm,
                coordinates: search_chart
                    .iter()
                    .map(|coordinate| CoordinateBox {
                        target: coordinate.target.clone(),
                        range: CoordinateRange::chart_offset(-1.0, 1.0),
                        scale: None,
                    })
                    .collect(),
                held: HeldCoordinates::PackageValues,
                box_policy: BoxPolicy::Reflect,
                budget: SearchBudget {
                    evaluations: SEARCH_POPULATION,
                },
                seed: 306,
                stops: Some(SearchStops {
                    sigma_tolerance: 1e-3,
                    flat_window: 10,
                    flat_resolution: 1e-3,
                    max_consecutive_refusals: 5,
                }),
                inventory: None,
                polish: None,
            })),
            ..FitConfig::default()
        }
    };
    let gage_config = search_config(mantra_fit::global_search::SearchAlgorithm::Gage(
        mantra_fit::global_search::GageSpec {
            population: SEARCH_POPULATION,
            elite_fraction: 0.1,
            max_parents: 3,
            archive_size: 5,
            initial_population: mantra_fit::global_search::InitialPopulation::Uniform,
            include_package_start: true,
            crossover: mantra_fit::global_search::Crossover::FixedFraction { split: 0.5 },
            mutation: mantra_fit::global_search::Mutation::RandomReset {
                per_gene_probability: 0.1,
            },
            engineering: Default::default(),
        },
    ));
    let cma_es_config = search_config(mantra_fit::global_search::SearchAlgorithm::CmaEs(
        mantra_fit::global_search::CmaEsSpec {
            population: Some(SEARCH_POPULATION),
            initial_step: 0.5,
            initial_mean: mantra_fit::global_search::InitialMean::PackageStart,
            constants: None,
            restarts: mantra_fit::global_search::Restarts::None,
            injection: Default::default(),
        },
    ));
    // Multistart scores its starts as one generation over `Axis::Candidate` (the package start
    // and 27 Sobol' points, the same box and count), then fits the best start by `rtr` at the
    // rtr row's one iteration.
    let multistart_config = {
        let mut config = search_config(mantra_fit::global_search::SearchAlgorithm::Multistart(
            mantra_fit::global_search::MultistartSpec {
                starts: SEARCH_POPULATION - 1,
                include_package_start: true,
                same_optimum_radius: 0.05,
            },
        ));
        let request = config.global_search.as_mut().unwrap();
        request.stops = None;
        request.polish = Some(mantra_fit::global_search::PolishSpec {
            optimizer: OptimizerKind::Rtr,
            representatives: 1,
            alternative_optimum_tolerance: 1e-3,
        });
        config.max_iterations = optimizer_config.max_iterations;
        config
    };

    #[derive(Clone, Copy)]
    enum PolicyVariant {
        Default,
        RtrMatrixFree,
        ConditionalGaussNewtonMetric,
        NonCenteredLatentCoordinates,
        SaddleAudit,
        ConventionalTrustRegion,
        GageGeneration,
        CmaEsGeneration,
        MultistartStarts,
        FirstOrderRecovery,
        IterativeTwoStage,
        Saem,
        ImportanceSampling,
        ImportanceEm,
        Variational,
        PosteriorSampling,
        SupportDistribution,
    }

    let optimizers = [
        (
            OptimizerKind::NaturalGradient,
            "natural-gradient",
            PolicyVariant::Default,
        ),
        (OptimizerKind::Fisher, "fisher", PolicyVariant::Default),
        (OptimizerKind::Bfgs, "bfgs", PolicyVariant::Default),
        (OptimizerKind::Lbfgs, "lbfgs", PolicyVariant::Default),
        (OptimizerKind::Rbfgs, "rbfgs", PolicyVariant::Default),
        (OptimizerKind::Rtr, "rtr", PolicyVariant::Default),
        (
            OptimizerKind::Rtr,
            "rtr-matrix-free",
            PolicyVariant::RtrMatrixFree,
        ),
        (
            OptimizerKind::Rtr,
            "rtr-conditional-gauss-newton",
            PolicyVariant::ConditionalGaussNewtonMetric,
        ),
        (
            OptimizerKind::Euclidean,
            "euclidean",
            PolicyVariant::Default,
        ),
        (
            OptimizerKind::JointSimultaneous,
            "joint-simultaneous",
            PolicyVariant::Default,
        ),
        (
            OptimizerKind::JointSimultaneous,
            "joint-simultaneous-non-centered",
            PolicyVariant::NonCenteredLatentCoordinates,
        ),
        (
            OptimizerKind::Rtr,
            "rtr-saddle-audit",
            PolicyVariant::SaddleAudit,
        ),
        // Issue #413: one `rtr` iteration under the declared Coleman-Li step, every coordinate in a
        // box of one chart unit about the start (the searches' box).
        (
            OptimizerKind::Rtr,
            "rtr-conventional-trust-region",
            PolicyVariant::ConventionalTrustRegion,
        ),
        (
            OptimizerKind::Gage,
            "gage-generation",
            PolicyVariant::GageGeneration,
        ),
        (
            OptimizerKind::CmaEs,
            "cma-es-generation",
            PolicyVariant::CmaEsGeneration,
        ),
        (
            OptimizerKind::Multistart,
            "multistart-starts",
            PolicyVariant::MultistartStarts,
        ),
        // Issue #305: one first-order Fisher-Rao recovery step on the FirstOrderGaussianContinuous
        // objective; its objective is that objective's, never compared with a Laplace row's.
        (
            OptimizerKind::FullFisherRaoTrustRegion,
            "full-fisher-rao-trust-region",
            PolicyVariant::FirstOrderRecovery,
        ),
        // Issue #307: three iterative two-stage iterations, each a complete LaplaceContinuous
        // E-step, the closed-form M-step and the surrogate's conditional maximization.
        (
            OptimizerKind::IterativeTwoStage,
            "iterative-two-stage",
            PolicyVariant::IterativeTwoStage,
        ),
        // Issue #54: three SAEM iterations, every chain of every subject swept and scored in
        // parallel over subjects, the shared M-step, and one LaplaceContinuous evaluation.
        (OptimizerKind::Saem, "saem", PolicyVariant::Saem),
        // Issue #54: one importance-sampling evaluation, every subject's draws in parallel over
        // subjects after the Laplace evaluation that places the proposals.
        (
            OptimizerKind::ImportanceSampling,
            "importance-sampling",
            PolicyVariant::ImportanceSampling,
        ),
        // Issue #304: two importance-sampling EM iterates and the final evaluation.
        (
            OptimizerKind::ImportanceEm,
            "importance-em",
            PolicyVariant::ImportanceEm,
        ),
        // Issue #55: two profiled iterations of the variational stage, every subject's posterior
        // searched on the subject axis.
        (
            OptimizerKind::Variational,
            "variational",
            PolicyVariant::Variational,
        ),
        // Issue #304: two chains of ten warm-up and ten retained transitions per sampler, the
        // chains on the chain axis and every potential's subjects inside each chain's worker.
        (
            OptimizerKind::Nuts,
            "nuts",
            PolicyVariant::PosteriorSampling,
        ),
        (
            OptimizerKind::MetropolisGibbs,
            "metropolis-gibbs",
            PolicyVariant::PosteriorSampling,
        ),
        // Issue #304: two NPAG cycles from 32 Sobol' points, the shared parameters held.
        (
            OptimizerKind::Npag,
            "npag",
            PolicyVariant::SupportDistribution,
        ),
    ];
    OptimizerKind::require_accounted_for(
        &optimizers.map(|(kind, _, _)| kind),
        &[
            (OptimizerKind::GroupLasso, "a penalized fit (issue #368) needs declared groups of real-domain coefficients, which this model has none of; it is held in tests/group_lasso_catalog.rs and timed in validation/covariates_bayesian"),
            (OptimizerKind::Ess, "an experimental population search (issue #418): its candidates are scored as the gage, cma-es and multistart rows' are (one generation over Axis::Candidate), and its local fits are the local optimizer's rows; it is held in tests/global_search_ess.rs"),
        ],
    )
        .expect("every catalog optimizer is run or explicitly excluded");

    let mut optimizer_scaling_results = Vec::new();

    for (kind, label, policy_variant) in
        optimizers
            .iter()
            .copied()
            .take(if cfg!(feature = "memory-benchmark") {
                0
            } else {
                optimizers.len()
            })
    {
        let (row_single_policy, row_parallel_policy) = match policy_variant {
            PolicyVariant::Default
            | PolicyVariant::ConditionalGaussNewtonMetric
            | PolicyVariant::NonCenteredLatentCoordinates
            | PolicyVariant::SaddleAudit
            | PolicyVariant::ConventionalTrustRegion
            | PolicyVariant::GageGeneration
            | PolicyVariant::CmaEsGeneration
            | PolicyVariant::MultistartStarts
            | PolicyVariant::FirstOrderRecovery
            | PolicyVariant::IterativeTwoStage
            | PolicyVariant::Saem
            | PolicyVariant::ImportanceSampling
            | PolicyVariant::ImportanceEm
            | PolicyVariant::Variational
            | PolicyVariant::PosteriorSampling
            | PolicyVariant::SupportDistribution => (&single_policy, &parallel_policy),
            PolicyVariant::RtrMatrixFree => (
                &rtr_matrix_free_single_policy,
                &rtr_matrix_free_parallel_policy,
            ),
        };
        let row_config = match policy_variant {
            PolicyVariant::ConditionalGaussNewtonMetric => &conditional_gauss_newton_config,
            PolicyVariant::NonCenteredLatentCoordinates => &non_centered_config,
            PolicyVariant::SaddleAudit => &saddle_audit_config,
            PolicyVariant::ConventionalTrustRegion => &conventional_config,
            PolicyVariant::GageGeneration => &gage_config,
            PolicyVariant::CmaEsGeneration => &cma_es_config,
            PolicyVariant::MultistartStarts => &multistart_config,
            PolicyVariant::FirstOrderRecovery => &first_order_config,
            PolicyVariant::IterativeTwoStage => &iterative_two_stage_config,
            PolicyVariant::Saem => &saem_config,
            PolicyVariant::ImportanceSampling => &importance_config,
            PolicyVariant::ImportanceEm => &importance_em_config,
            PolicyVariant::Variational => &variational_config,
            PolicyVariant::PosteriorSampling => &posterior_config,
            PolicyVariant::SupportDistribution => &support_config,
            _ => &optimizer_config,
        };
        // The row's objective at its reported point, under its own objective.
        let run_row = |policy: &RuntimePolicy| -> mantra_types::Result<f64> {
            if kind.fits_marginal_objective() {
                fit_with_optimizer(kind, &initial_plan, &population, policy, row_config)
                    .map(|fit| fit.objective)
            } else {
                mantra_fit::stage::fit_stage(
                    label,
                    kind,
                    &initial_plan,
                    &population,
                    policy,
                    row_config,
                )
                .map(|stage| stage.header.standing.objective.unwrap_or(f64::NAN))
            }
        };
        let start = Instant::now();
        let (sequential, sequential_memory) = run_benchmark(|| run_row(row_single_policy));
        let sequential = sequential?;
        let t_seq = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let (parallel, parallel_memory) = run_benchmark(|| run_row(row_parallel_policy));
        let parallel = parallel?;
        let t_par = start.elapsed().as_secs_f64();
        let speedup = t_seq / t_par;
        let objective_diff = (parallel - sequential).abs();
        println!(
            "  Testing {:<18} | Multi-Core ({}T) ... {:>5.1}s | Single-Core (1T): {:>6.1}s | Speedup: {:>4.2}x | diff: {:.1e}",
            label, max_benchmark_threads, t_par, t_seq, speedup, objective_diff
        );

        let mut entry = serde_json::json!({
            "optimizer": label,
            "parallel_threads": max_benchmark_threads,
            "parallel_wall_clock_s": t_par,
            "single_core_wall_clock_s": t_seq,
            "parallel_speedup": speedup,
            "parallel_efficiency_pct": 100.0 * (speedup / max_benchmark_threads as f64),
            "parallel_objective": parallel,
            "single_core_objective": sequential,
            "objective_absolute_diff": objective_diff,
            "bitwise_agreement": objective_diff == 0.0,
        });
        if let Some(memory) = sequential_memory {
            entry["single_core_memory"] = memory;
        }
        if let Some(memory) = parallel_memory {
            entry["parallel_memory"] = memory;
        }
        optimizer_scaling_results.push(entry);
    }

    // -------------------------------------------------------------------------
    // Phase 3: Robustness Across 5 Extreme Initial Parameter Regimes
    // -------------------------------------------------------------------------
    println!("\n--------------------------------------------------------------------------------");
    println!("Phase 3: Robustness & Convergence from 5 Extreme/Wrong Starting Regimes (3 iters)");
    println!("--------------------------------------------------------------------------------");

    let regimes = [
        InitialRegime {
            name: "near_truth",
            description: "Standard initial values near truth (within 20%)",
            cl: 1.2,
            v: 9.0,
            ka: 0.7,
            sigma_add: 0.03,
            sigma_prop: 0.12,
            omega: [[0.10, 0.01, 0.0], [0.01, 0.05, 0.0], [0.0, 0.0, 0.05]],
        },
        InitialRegime {
            name: "overestimated_10x",
            description: "Fixed effects 10x higher than truth; high residual variance",
            cl: 10.0,
            v: 100.0,
            ka: 8.0,
            sigma_add: 0.20,
            sigma_prop: 0.50,
            omega: [[0.25, 0.03, 0.0], [0.03, 0.15, 0.0], [0.0, 0.0, 0.15]],
        },
        InitialRegime {
            name: "underestimated_0_1x",
            description: "Fixed effects 0.1x lower than truth; low residual variance",
            cl: 0.10,
            v: 1.0,
            ka: 0.08,
            sigma_add: 0.005,
            sigma_prop: 0.02,
            omega: [[0.04, 0.005, 0.0], [0.005, 0.02, 0.0], [0.0, 0.0, 0.02]],
        },
        InitialRegime {
            name: "anisotropic_misleading",
            description:
                "Anisotropic error: CL 5x high, V 5x low, absorption inverted (ka=0.15 1/h)",
            cl: 5.0,
            v: 2.0,
            ka: 0.15,
            sigma_add: 0.05,
            sigma_prop: 0.25,
            omega: [[0.15, -0.01, 0.0], [-0.01, 0.08, 0.0], [0.0, 0.0, 0.08]],
        },
        InitialRegime {
            name: "extreme_omega",
            description: "Massive random effects (omega ~10x variance) and high residual noise",
            cl: 1.0,
            v: 10.0,
            ka: 0.8,
            sigma_add: 0.10,
            sigma_prop: 0.30,
            omega: [[0.90, 0.18, 0.0], [0.18, 0.40, 0.0], [0.0, 0.0, 0.40]],
        },
    ];

    let robustness_config = FitConfig {
        max_iterations: 2,
        gradient_tolerance: 1e-4,
        objective_tolerance: 1e-4,
        initial_step: 1.0,
        ..FitConfig::default()
    };

    let mut robustness_results = Vec::new();

    for regime in regimes.iter().take(if cfg!(feature = "memory-benchmark") {
        0
    } else {
        regimes.len()
    }) {
        println!("\nRegime: '{}' - {}", regime.name, regime.description);
        let regime_plan = make_regime_model(&initial_package, regime);

        print!("  Fitting Natural Gradient (14T Parallel)... ");
        io::stdout().flush().unwrap();
        let t0 = Instant::now();
        let (fit_res, memory) = run_benchmark(|| {
            fit_with_optimizer(
                OptimizerKind::NaturalGradient,
                &regime_plan,
                &population,
                &parallel_policy,
                &robustness_config,
            )
        });
        let t_fit = t0.elapsed().as_secs_f64();

        match fit_res {
            Ok(fit) => {
                let initial_nll = fit
                    .iterations
                    .first()
                    .map(|i| i.objective)
                    .unwrap_or(fit.objective);
                let final_nll = fit.objective;
                let delta_nll = initial_nll - final_nll;

                println!(
                    "done in {:>5.1}s ({} iters, NLL {:.2} -> {:.2}, ΔNLL: {:.2})",
                    t_fit,
                    fit.iterations.len(),
                    initial_nll,
                    final_nll,
                    delta_nll
                );

                let mut final_params = BTreeMap::new();
                for p in &fit.model.parameters {
                    final_params.insert(p.id.0.clone(), p.value);
                }

                let cl_est = *final_params.get("CL").unwrap_or(&0.0);
                let v_est = *final_params.get("V").unwrap_or(&0.0);
                let ka_est = *final_params.get("Ka").unwrap_or(&0.0);
                let sa_est = *final_params.get("SIGMA_ADD").unwrap_or(&0.0);
                let sp_est = *final_params.get("SIGMA_PROP").unwrap_or(&0.0);

                println!(
                    "    Progress: CL={:.3} (init {:.2} -> truth {:.2}), V={:.2} (init {:.1} -> truth {:.1}), Ka={:.3} (init {:.2} -> truth {:.2})",
                    cl_est, regime.cl, truth_cl, v_est, regime.v, truth_v, ka_est, regime.ka, truth_ka
                );
                println!(
                    "    Residuals: SIGMA_ADD={:.4} (truth {:.4}), SIGMA_PROP={:.3} (truth {:.3}), Diagnostics: {} warnings",
                    sa_est, truth_sigma_add, sp_est, truth_sigma_prop, fit.boundary_diagnostics.len()
                );

                let mut entry = serde_json::json!({
                    "regime": regime.name,
                    "description": regime.description,
                    "initial_parameters": {
                        "CL": regime.cl,
                        "V": regime.v,
                        "Ka": regime.ka,
                        "SIGMA_ADD": regime.sigma_add,
                        "SIGMA_PROP": regime.sigma_prop,
                    },
                    "initial_objective": initial_nll,
                    "final_objective": final_nll,
                    "objective_reduction": delta_nll,
                    "iterations_count": fit.iterations.len(),
                    "converged": fit.converged,
                    "wall_clock_s": t_fit,
                    "final_parameters": final_params,
                    "boundary_diagnostics": fit.boundary_diagnostics,
                    "population_evaluation_counts": {
                        "objective_name": fit.population_evaluation.objective_name,
                        "total_subjects": fit.population_evaluation.total_subjects,
                        "evaluated_subjects": fit.population_evaluation.evaluated_subjects,
                        "failed_subjects": fit.population_evaluation.failed_subjects,
                        "unconverged_modes": fit
                            .population_evaluation
                            .subjects
                            .iter()
                            .filter(|s| !s.converged)
                            .count(),
                    },
                    "iterations": fit.iterations,
                });
                if let Some(memory) = memory {
                    entry["memory"] = memory;
                }
                robustness_results.push(entry);
            }
            Err(e) => {
                println!("FAILED (captured in report, not a suite failure): {e}");
                let mut entry = serde_json::json!({
                    "regime": regime.name,
                    "description": regime.description,
                    "error": e.to_string(),
                    "converged": false,
                    "wall_clock_s": t_fit,
                    "objective_reduction": 0.0,
                });
                if let Some(memory) = memory {
                    entry["memory"] = memory;
                }
                robustness_results.push(entry);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 4: Write JSON Reports
    // -------------------------------------------------------------------------
    let benchmark_payload = serde_json::json!({
        "validation_layer": "parallel",
        "cohort": {
            "total_subjects": 300,
            "total_records": population.total_records,
            "duration_days": 180,
            "duration_hours": 4320,
            "dosing": "181 QD doses per subject",
            "designs": [
                {"name": "Study 1", "subjects": 50, "dose_levels": [50.0, 100.0, 200.0], "protocol": "Intensive PK day 1 and 90 + monthly troughs"},
                {"name": "Study 2", "subjects": 100, "dose_levels": [100.0, 200.0], "protocol": "Jittered clinical visit troughs"},
                {"name": "Study 3", "subjects": 150, "dose_levels": [100.0], "protocol": "Sparse opportunistic 2-4 random unscheduled samples"}
            ],
            "correlation_cl_v_pearson_r": 0.3,
            "covariance_cl_v": 0.018
        },
        "hardware": {
            "available_cores": available_cpus,
            "benchmark_threads": max_benchmark_threads,
            "os": std::env::consts::OS,
            "architecture": std::env::consts::ARCH
        },
        "method": {
            "timing_repetitions": if cfg!(feature = "memory-benchmark") { 1 } else { BENCHMARK_REPETITIONS },
            "timing_aggregation": "median",
            "closure": "population_laplace_nll_implicit_function_theorem_closure_subject_level_cached: the gradient, the observed Hessian and each subject's contribution, which is what a fit calls",
            "closure_report": "population_laplace_nll_implicit_function_theorem_closure: the same numbers plus one report entry per source record",
            "optimizer_single_core_times": "measured",
            "memory_measurement": if cfg!(feature = "memory-benchmark") {
                serde_json::json!({
                    "metric": "peak live Rust heap",
                    "scope": "each operation after model and population fixture loading",
                    "excludes": ["thread stacks", "native-library allocations", "allocator bookkeeping", "process RSS"],
                    "timing_note": "memory-instrumented timings are not performance evidence"
                })
            } else {
                serde_json::Value::Null
            }
        },
        "scaling_sweep": scaling_sweep_results,
        "optimizer_scaling": optimizer_scaling_results,
        "robustness_regimes": robustness_results
    });

    let (report_file_parallel, report_file_large_scale) = if cfg!(feature = "memory-benchmark") {
        (
            parallel_reports_dir.join("parallel_scaling_memory.json"),
            large_scale_reports_dir.join("large_scale_memory.json"),
        )
    } else {
        (
            parallel_reports_dir.join("parallel_scaling_report.json"),
            large_scale_reports_dir.join("large_scale_validation_benchmark.json"),
        )
    };

    let payload_bytes = serde_json::to_vec_pretty(&benchmark_payload)?;
    fs::write(&report_file_parallel, &payload_bytes)?;
    fs::write(&report_file_large_scale, &payload_bytes)?;

    println!("\n================================================================================");
    println!("Benchmark completed successfully.");
    println!("Reports written to:");
    println!("  - {}", report_file_parallel.display());
    println!("  - {}", report_file_large_scale.display());
    println!("================================================================================");

    Ok(())
}
