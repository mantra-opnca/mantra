//! Issue #190 RQ3 research spike: is `heavy_tail`'s inner-problem damage (unconverged conditional
//! modes, non-positive-definite Laplace Hessians, path-sensitive fits) a property of the
//! transform's non-C² behavior at `z = 0`, and does a smooth near-zero treatment remove it?
//!
//! Pre-registered predictions and the write-up live in
//! `validation/random_effect_transforms/heavy_tail_inner/README.md`. On-demand only
//! (`just heavy-tail-inner-spike`), not part of `just validation`.
//!
//! Three sections, all written to one JSON report:
//! 1. **Census** — cold `evaluate_population` failure/unconverged counts across a `nu` grid, for
//!    every candidate near-zero treatment and every eta optimizer, on three datasets.
//! 2. **Laplace accuracy** — per-subject Laplace NLL against the independent 3-D quadrature
//!    oracle (`mantra_reference::reference_marginal_loglik_3d`).
//! 3. **Fits** — default `rtr` from the #110 perturbed start per candidate and dataset, plus a
//!    fresh-solve failure count at each fitted point.
//!
//! Every candidate other than the declared `heavy_tail_t_dist` enters as a plain
//! individual-parameter expression `CL_i = CL * exp(T(ETA_CL))` built from existing grammar
//! operators. That includes `htt` itself. The first run used the declared `heavy_tail` kind, which
//! was removed after this spike (issue #190 RQ3 gate). Its composed form at the same `1e-6` floor
//! had reproduced it in 97 of 99 census cells, and in the other two the difference was only in
//! the 11th significant digit. Since the removal, `htt` is that composed form.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{evaluate_population, observation_nll, simulate_subject, PopulationEvaluation};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{
    cholesky, load_model_package, EtaOptimizerMode, ExecutableModelPlan, Expression, ModelPackage,
    ParameterDomain, PopulationParameter, RandomEffectTransform, RandomEffectTransformDeclaration,
    RuntimePolicy, SemanticId, Unit,
};
use mantra_reference::marginal_likelihood::reference_marginal_loglik_3d;
use rayon::prelude::*;
use serde_json::{json, Value};

const NU_GRID: [f64; 11] = [-0.5, -0.25, 0.0, 0.1, 0.2, 0.36, 0.5, 0.75, 1.0, 1.5, 2.0];
const ACCURACY_NU: [f64; 4] = [0.2, 0.36, 0.75, 1.5];
const CENSUS_CANDIDATES: [Candidate; 5] = [
    Candidate::Htt,
    Candidate::HttComposed(1e-2),
    Candidate::HttComposed(1e-1),
    Candidate::HttSmooth,
    Candidate::ShashSymmetric,
];
const FIT_CANDIDATES: [Candidate; 4] = [
    Candidate::Htt,
    Candidate::HttSmooth,
    Candidate::ShashSymmetric,
    Candidate::TDist,
];
const EXTRA_ACCURACY_SUBJECTS: usize = 20;
const QUADRATURE_TRUNCATION: f64 = 8.0;

struct Args {
    max_iterations: usize,
    quadrature_intervals: usize,
    only: Option<String>,
    skip_census: bool,
    skip_accuracy: bool,
    skip_fits: bool,
    output: PathBuf,
}

fn parse_args(root: &Path) -> Args {
    let mut args = Args {
        max_iterations: 150,
        quadrature_intervals: 40,
        only: None,
        skip_census: false,
        skip_accuracy: false,
        skip_fits: false,
        output: root.join(
            "validation/random_effect_transforms/heavy_tail_inner/reports/heavy_tail_inner_spike.json",
        ),
    };
    let argv: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "--max-iterations" => {
                args.max_iterations = argv[i + 1].parse().expect("integer");
                i += 2;
            }
            "--quadrature-intervals" => {
                args.quadrature_intervals = argv[i + 1].parse().expect("integer");
                i += 2;
            }
            "--only" => {
                args.only = Some(argv[i + 1].clone());
                i += 2;
            }
            "--skip-census" => {
                args.skip_census = true;
                i += 1;
            }
            "--skip-accuracy" => {
                args.skip_accuracy = true;
                i += 1;
            }
            "--skip-fits" => {
                args.skip_fits = true;
                i += 1;
            }
            "--output" => {
                args.output = PathBuf::from(&argv[i + 1]);
                i += 2;
            }
            other => panic!("unknown argument {other}"),
        }
    }
    args
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Candidate {
    /// Petersson's `z * |z|^nu` exactly as the removed `heavy_tail` primitive evaluated it:
    /// `HttComposed(1e-6)`.
    Htt,
    /// `z * exp(nu * log(max(abs(z), floor)))` with the floor as a free choice.
    HttComposed(f64),
    /// `z * (1 + z^2)^(nu/2)`.
    HttSmooth,
    /// `sinh((1 + nu) * asinh(z))` — symmetric SHASH with `delta = 1/(1+nu)`.
    ShashSymmetric,
    /// The declared `heavy_tail_t_dist` transform (fits only; `df` in place of `nu`).
    TDist,
}

impl Candidate {
    fn name(self) -> String {
        match self {
            Self::Htt => "htt".into(),
            Self::HttComposed(floor) => format!("htt_floor_{floor:e}"),
            Self::HttSmooth => "htt_smooth".into(),
            Self::ShashSymmetric => "shash_symmetric".into(),
            Self::TDist => "t_dist".into(),
        }
    }
}

const NU: &str = "ETA_CL_NU";
const DF: &str = "ETA_CL_DF";
const DF_START: f64 = 30.0;

fn id(name: &str) -> SemanticId {
    SemanticId(name.into())
}

fn boxed(expression: Expression) -> Box<Expression> {
    Box::new(expression)
}

fn constant(value: f64) -> Expression {
    Expression::Constant { value }
}

fn transformed_eta(candidate: Candidate) -> Option<Expression> {
    let z = || Expression::RandomEffect { id: id("ETA_CL") };
    let nu = || Expression::Fixed { id: id(NU) };
    match candidate {
        Candidate::TDist => None,
        Candidate::Htt => transformed_eta(Candidate::HttComposed(1e-6)),
        Candidate::HttComposed(floor) => Some(Expression::Multiply {
            args: vec![
                z(),
                Expression::Exp {
                    arg: boxed(Expression::Multiply {
                        args: vec![
                            nu(),
                            Expression::Log {
                                arg: boxed(Expression::Max {
                                    left: boxed(Expression::Abs { arg: boxed(z()) }),
                                    right: boxed(constant(floor)),
                                }),
                            },
                        ],
                    }),
                },
            ],
        }),
        Candidate::HttSmooth => Some(Expression::Multiply {
            args: vec![
                z(),
                Expression::Pow {
                    base: boxed(Expression::Add {
                        args: vec![
                            constant(1.0),
                            Expression::Multiply {
                                args: vec![z(), z()],
                            },
                        ],
                    }),
                    exponent: boxed(Expression::Multiply {
                        args: vec![constant(0.5), nu()],
                    }),
                },
            ],
        }),
        Candidate::ShashSymmetric => Some(Expression::Sinh {
            arg: boxed(Expression::Multiply {
                args: vec![
                    Expression::Add {
                        args: vec![constant(1.0), nu()],
                    },
                    Expression::Asinh { arg: boxed(z()) },
                ],
            }),
        }),
    }
}

/// Builds `candidate` from a package carrying `htt` in composed form on `ETA_CL` with shape
/// `ETA_CL_NU` (`generate_heavy_tail_inner_fixtures.py`), at `nu` (or, for `TDist`, a declared
/// `heavy_tail_t_dist` at `df = DF_START`); every other parameter is taken from `base`.
fn candidate_package(base: &ModelPackage, candidate: Candidate, nu: Option<f64>) -> ModelPackage {
    let mut package = base.clone();
    let model = &mut package.scientific_model;
    let nu_parameter = model
        .parameters
        .iter_mut()
        .find(|p| p.id.0 == NU)
        .expect("base package declares ETA_CL_NU");
    if let Some(nu) = nu {
        nu_parameter.value = nu;
    }
    nu_parameter.domain = ParameterDomain::GreaterThan { lower: -1.0 };
    if candidate == Candidate::TDist {
        model.parameters.retain(|p| p.id.0 != NU);
        model.parameters.push(PopulationParameter {
            id: id(DF),
            value: DF_START,
            unit: Unit { symbol: "1".into() },
            domain: ParameterDomain::GreaterThan { lower: 0.25 },
            role: mantra_model::ParameterRole::Structural,
        });
        model
            .random_effect_transforms
            .push(RandomEffectTransformDeclaration {
                id: id("ETA_CL_TRANSFORM"),
                effect: id("ETA_CL"),
                transform: RandomEffectTransform::HeavyTailTDist { df: id(DF) },
            });
    }
    let clearance = model
        .individual_parameters
        .iter_mut()
        .find(|p| p.id.0 == "CL_i")
        .expect("CL_i");
    let eta = transformed_eta(candidate).unwrap_or(Expression::RandomEffect { id: id("ETA_CL") });
    clearance.expression = Expression::Multiply {
        args: vec![
            Expression::Fixed { id: id("CL") },
            Expression::Exp { arg: boxed(eta) },
        ],
    };
    package
}

fn read_package(root: &Path, path: &str) -> ModelPackage {
    load_model_package(&fs::read(root.join(path)).expect(path))
        .expect("valid model package")
        .package
}

fn read_population(root: &Path, path: &str) -> SegmentedPopulation {
    let document = load_event_document(&fs::read(root.join(path)).expect(path))
        .expect("valid events")
        .document;
    compile_event_document(&document).expect("compiles")
}

struct Dataset {
    name: &'static str,
    population: SegmentedPopulation,
    /// Census/accuracy base point.
    base: ModelPackage,
    /// Fit start.
    start: ModelPackage,
}

fn datasets(root: &Path) -> Vec<Dataset> {
    let transforms = "validation/random_effect_transforms";
    let inner = "validation/random_effect_transforms/heavy_tail_inner/fixtures";
    // The #110 heavy_tail fit's fitted point and perturbed start, kept here after heavy_tail was
    // removed from the #110 study.
    let mut out = vec![Dataset {
        name: "shash_kurtosis_only",
        population: read_population(
            root,
            &format!("{transforms}/fixtures/shash_kurtosis_only.events.json"),
        ),
        base: read_package(
            root,
            &format!("{inner}/shash_kurtosis_only.htt_fitted.model.json"),
        ),
        start: read_package(
            root,
            &format!("{inner}/shash_kurtosis_only.htt_start.model.json"),
        ),
    }];
    for name in ["htt_nu_0p36", "htt_nu_1p5"] {
        out.push(Dataset {
            name,
            population: read_population(root, &format!("{inner}/{name}.events.json")),
            base: read_package(root, &format!("{inner}/{name}.truth.model.json")),
            start: read_package(root, &format!("{inner}/{name}.start.model.json")),
        });
    }
    out
}

fn census_policy(eta_optimizer: EtaOptimizerMode) -> RuntimePolicy {
    RuntimePolicy {
        capture_subject_failures: true,
        retry_captured_subjects: false,
        eta_optimizer,
        ..RuntimePolicy::default()
    }
}

/// `mantra fit --capture-failures`'s policy, as #110's truth-recovery study fits with.
fn fit_policy(eta_optimizer: EtaOptimizerMode) -> RuntimePolicy {
    RuntimePolicy {
        capture_subject_failures: true,
        retry_captured_subjects: true,
        eta_optimizer,
        ..RuntimePolicy::default()
    }
}

fn median(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Some(values[values.len() / 2])
}

fn evaluation_summary(evaluation: &PopulationEvaluation) -> Value {
    let (unconverged, converged): (Vec<_>, Vec<_>) =
        evaluation.subjects.iter().partition(|s| !s.converged);
    let mut failure_kinds: BTreeMap<String, usize> = BTreeMap::new();
    for failure in &evaluation.failures {
        // Group by the message's leading clause; the tail usually carries subject-specific numbers.
        let key: String = failure
            .message
            .split([':', '('])
            .next()
            .unwrap_or("")
            .trim()
            .into();
        *failure_kinds.entry(key).or_default() += 1;
    }
    json!({
        "objective": evaluation.objective,
        "failed_subjects": evaluation.failed_subjects,
        "unconverged_subjects": unconverged.len(),
        "failure_kinds": failure_kinds,
        "median_abs_eta_cl_unconverged": median(unconverged.iter().map(|s| s.eta[0].abs()).collect()),
        "median_abs_eta_cl_converged": median(converged.iter().map(|s| s.eta[0].abs()).collect()),
    })
}

fn optimizer_name(mode: EtaOptimizerMode) -> &'static str {
    match mode {
        EtaOptimizerMode::DampedNewton => "damped_newton",
        EtaOptimizerMode::FisherScoring => "fisher_scoring",
        EtaOptimizerMode::TrustRegion => "trust_region",
    }
}

fn compile(package: &ModelPackage) -> Result<ExecutableModelPlan, String> {
    package.compile().map_err(|e| e.to_string())
}

fn census(dataset: &Dataset) -> Value {
    let mut out = json!({});
    for candidate in CENSUS_CANDIDATES {
        for nu in NU_GRID {
            let key = format!("nu={nu}");
            let plan = compile(&candidate_package(&dataset.base, candidate, Some(nu)));
            for mode in [
                EtaOptimizerMode::DampedNewton,
                EtaOptimizerMode::FisherScoring,
                EtaOptimizerMode::TrustRegion,
            ] {
                let entry = match &plan {
                    Err(e) => json!({"compile_error": e}),
                    Ok(plan) => {
                        match evaluate_population(plan, &dataset.population, &census_policy(mode)) {
                            Ok(evaluation) => evaluation_summary(&evaluation),
                            Err(e) => json!({"error": e.to_string()}),
                        }
                    }
                };
                eprintln!(
                    "[census] {} {} {key} {}: failed={} unconverged={}",
                    dataset.name,
                    candidate.name(),
                    optimizer_name(mode),
                    entry["failed_subjects"],
                    entry["unconverged_subjects"]
                );
                out[candidate.name()][&key][optimizer_name(mode)] = entry;
            }
        }
    }
    out
}

/// Data-only NLL of one subject at a full eta vector (never `conditional_nll`, which folds in the
/// prior — the oracle integrates against the prior itself).
fn data_nll(plan: &ExecutableModelPlan, subject: &mantra_data::SubjectEvents, eta: &[f64]) -> f64 {
    simulate_subject(plan, subject, eta, Default::default())
        .and_then(|predictions| observation_nll(&predictions, plan.primary_residual()))
        .unwrap_or(f64::INFINITY)
}

fn laplace_accuracy(dataset: &Dataset, intervals: usize) -> Value {
    let base_nu = dataset
        .base
        .scientific_model
        .parameters
        .iter()
        .find(|p| p.id.0 == NU)
        .unwrap()
        .value;
    // Subsample: every subject `htt` fails or leaves unconverged at the base point, plus a fixed,
    // evenly spaced set of others.
    let htt_plan = compile(&candidate_package(&dataset.base, Candidate::Htt, None)).unwrap();
    let htt_eval = evaluate_population(
        &htt_plan,
        &dataset.population,
        &census_policy(EtaOptimizerMode::DampedNewton),
    )
    .unwrap();
    let mut chosen: Vec<String> = htt_eval
        .failures
        .iter()
        .map(|f| f.subject.0.clone())
        .chain(
            htt_eval
                .subjects
                .iter()
                .filter(|s| !s.converged)
                .map(|s| s.subject.0.clone()),
        )
        .collect();
    let stride = dataset.population.subjects.len() / EXTRA_ACCURACY_SUBJECTS;
    for subject in dataset.population.subjects.iter().step_by(stride.max(1)) {
        if chosen.len() >= 80 {
            break;
        }
        if !chosen.contains(&subject.subject.0) {
            chosen.push(subject.subject.0.clone());
        }
    }
    let subsample = dataset
        .population
        .filter_subjects(|s| chosen.contains(&s.subject.0));
    eprintln!(
        "[accuracy] {} subsample of {} subjects (base nu={base_nu})",
        dataset.name,
        subsample.subjects.len()
    );

    let mut out =
        json!({"base_nu": base_nu, "subjects": chosen, "quadrature_intervals": intervals});
    for candidate in [
        Candidate::Htt,
        Candidate::HttSmooth,
        Candidate::ShashSymmetric,
    ] {
        for nu in ACCURACY_NU.iter().copied().chain([base_nu]) {
            let plan = compile(&candidate_package(&dataset.base, candidate, Some(nu))).unwrap();
            let lower = cholesky(&plan.omega).unwrap();
            let chol = [
                [lower[0][0], 0.0, 0.0],
                [lower[1][0], lower[1][1], 0.0],
                [lower[2][0], lower[2][1], lower[2][2]],
            ];
            // Fisher scoring: the census shows it reaches the conditional mode for every subject
            // where damped Newton stalls, and the Laplace value is only meaningful at the mode
            // (the log-determinant uses the exact observed Hessian either way).
            let evaluation = evaluate_population(
                &plan,
                &subsample,
                &census_policy(EtaOptimizerMode::FisherScoring),
            )
            .unwrap();
            let laplace: BTreeMap<String, (f64, bool, f64)> = evaluation
                .subjects
                .iter()
                .map(|s| (s.subject.0.clone(), (s.laplace_nll, s.converged, s.eta[0])))
                .collect();
            let rows: Vec<Value> = subsample
                .subjects
                .par_iter()
                .map(|subject| {
                    let oracle = -reference_marginal_loglik_3d(
                        |a, b, c| data_nll(&plan, subject, &[a, b, c]),
                        chol,
                        QUADRATURE_TRUNCATION,
                        intervals,
                    );
                    let entry = laplace.get(&subject.subject.0);
                    json!({
                        "subject": subject.subject.0,
                        "oracle_nll": oracle,
                        "laplace_nll": entry.map(|e| e.0),
                        "converged": entry.map(|e| e.1),
                        "mode_eta_cl": entry.map(|e| e.2),
                        "laplace_minus_oracle": entry.map(|e| e.0 - oracle),
                    })
                })
                .collect();
            // Oracle resolution check (added after the first run, README §6): recompute the five
            // worst rows with twice the Simpson panels. A row whose oracle moves materially is a
            // quadrature-resolution artefact, not a Laplace error.
            let mut rows = rows;
            let mut order: Vec<usize> = (0..rows.len()).collect();
            order.sort_by(|&a, &b| {
                let err = |i: usize| {
                    rows[i]["laplace_minus_oracle"]
                        .as_f64()
                        .map_or(0.0, f64::abs)
                };
                err(b).partial_cmp(&err(a)).unwrap()
            });
            let refined: Vec<(usize, f64)> = order
                .iter()
                .take(5)
                .copied()
                .collect::<Vec<_>>()
                .par_iter()
                .map(|&i| {
                    let subject = &subsample.subjects[i];
                    let oracle = -reference_marginal_loglik_3d(
                        |a, b, c| data_nll(&plan, subject, &[a, b, c]),
                        chol,
                        QUADRATURE_TRUNCATION,
                        2 * intervals,
                    );
                    (i, oracle)
                })
                .collect();
            for (i, oracle) in refined {
                let previous = rows[i]["oracle_nll"].as_f64().unwrap();
                rows[i]["oracle_nll_double_resolution"] = json!(oracle);
                rows[i]["oracle_resolution_shift"] = json!(oracle - previous);
            }
            let errors: Vec<f64> = rows
                .iter()
                .filter_map(|r| r["laplace_minus_oracle"].as_f64())
                .map(f64::abs)
                .collect();
            let near_zero: Vec<f64> = rows
                .iter()
                .filter(|r| r["mode_eta_cl"].as_f64().is_some_and(|e| e.abs() < 0.1))
                .filter_map(|r| r["laplace_minus_oracle"].as_f64())
                .map(f64::abs)
                .collect();
            let max = |v: &[f64]| {
                v.iter()
                    .cloned()
                    .fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.max(x))))
            };
            let summary = json!({
                "failed_subjects": evaluation.failed_subjects,
                "unconverged_subjects": evaluation.subjects.iter().filter(|s| !s.converged).count(),
                "max_abs_error": max(&errors),
                "median_abs_error": median(errors.clone()),
                "max_abs_error_mode_near_zero": max(&near_zero),
                "subjects_mode_near_zero": near_zero.len(),
                "sum_laplace_minus_oracle": rows.iter().filter_map(|r| r["laplace_minus_oracle"].as_f64()).sum::<f64>(),
                "rows": rows,
            });
            eprintln!(
                "[accuracy] {} {} nu={nu}: median |err|={} max |err|={} failed={}",
                dataset.name,
                candidate.name(),
                summary["median_abs_error"],
                summary["max_abs_error"],
                summary["failed_subjects"]
            );
            out[candidate.name()][format!("nu={nu}")] = summary;
        }
    }
    out
}

fn fits(dataset: &Dataset, max_iterations: usize) -> Value {
    let mut out = json!({});
    // Added after the first census run (README §6): the default damped-Newton inner optimizer
    // stalls on these datasets for every candidate, so each fit runs under both it and Fisher
    // scoring.
    for (candidate, fit_mode) in FIT_CANDIDATES.iter().flat_map(|&c| {
        [
            EtaOptimizerMode::DampedNewton,
            EtaOptimizerMode::FisherScoring,
        ]
        .map(|m| (c, m))
    }) {
        let package = candidate_package(&dataset.start, candidate, None);
        let plan = compile(&package).unwrap();
        let config = FitConfig {
            max_iterations,
            ..FitConfig::default()
        };
        let start = Instant::now();
        let result = fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan,
            &dataset.population,
            &fit_policy(fit_mode),
            &config,
        );
        let wall = start.elapsed().as_secs_f64();
        let entry = match result {
            Err(e) => json!({"error": e.to_string(), "wall_seconds": wall}),
            Ok(fit) => {
                let parameters: BTreeMap<String, f64> = fit
                    .model
                    .parameters
                    .iter()
                    .map(|p| (p.id.0.clone(), p.value))
                    .collect();
                let fitted = ModelPackage {
                    scientific_model: fit.model.clone(),
                    ..package.clone()
                };
                // What `mantra diagnostics` would do: a fresh (cold) solve at the fitted point, under
                // each eta optimizer.
                let fresh = |mode| {
                    compile(&fitted)
                        .and_then(|plan| {
                            evaluate_population(&plan, &dataset.population, &census_policy(mode))
                                .map_err(|e| e.to_string())
                        })
                        .map(|e| evaluation_summary(&e))
                        .unwrap_or_else(|e| json!({"error": e}))
                };
                let hard_failure_note = fit
                    .boundary_diagnostics
                    .iter()
                    .find(|d| d.contains("failed evaluation entirely"))
                    .cloned();
                json!({
                    "objective": fit.objective,
                    "converged": fit.converged,
                    "iterations": fit.iterations.len(),
                    "accepted_steps": fit.iterations.iter().filter(|it| it.step > 0.0).count(),
                    "parameters": parameters,
                    "intermediate_hard_failures": hard_failure_note,
                    "fresh_solve_at_fitted_point": {
                        "damped_newton": fresh(EtaOptimizerMode::DampedNewton),
                        "fisher_scoring": fresh(EtaOptimizerMode::FisherScoring),
                    },
                    "wall_seconds": wall,
                })
            }
        };
        eprintln!(
            "[fit] {} {} eta={}: objective={} converged={} fresh failed dn/fs={}/{} ({wall:.1}s)",
            dataset.name,
            candidate.name(),
            optimizer_name(fit_mode),
            entry["objective"],
            entry["converged"],
            entry["fresh_solve_at_fitted_point"]["damped_newton"]["failed_subjects"],
            entry["fresh_solve_at_fitted_point"]["fisher_scoring"]["failed_subjects"]
        );
        out[candidate.name()][optimizer_name(fit_mode)] = entry;
    }
    out
}

fn write(output: &Path, report: &Value) {
    fs::create_dir_all(output.parent().unwrap()).unwrap();
    fs::write(output, serde_json::to_string_pretty(report).unwrap()).unwrap();
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let args = parse_args(&root);
    let datasets: Vec<Dataset> = datasets(&root)
        .into_iter()
        .filter(|d| args.only.as_ref().is_none_or(|only| d.name.contains(only)))
        .collect();
    let mut report = json!({
        "issue": 190,
        "research_question": "RQ3",
        "nu_grid": NU_GRID,
        "max_iterations": args.max_iterations,
        "census": {},
        "laplace_accuracy": {},
        "fits": {},
    });
    if !args.skip_census {
        for dataset in &datasets {
            report["census"][dataset.name] = census(dataset);
            write(&args.output, &report);
        }
    }
    if !args.skip_accuracy {
        // `htt_nu_0p36` added after the first run (README §6): the shash dataset's base point has
        // almost no conditional modes near ETA_CL = 0, so it cannot test prediction 5.
        for dataset in datasets
            .iter()
            .filter(|d| ["shash_kurtosis_only", "htt_nu_0p36"].contains(&d.name))
        {
            report["laplace_accuracy"][dataset.name] =
                laplace_accuracy(dataset, args.quadrature_intervals);
            write(&args.output, &report);
        }
    }
    if !args.skip_fits {
        for dataset in &datasets {
            report["fits"][dataset.name] = fits(dataset, args.max_iterations);
            write(&args.output, &report);
        }
    }
    write(&args.output, &report);
    eprintln!("wrote {}", args.output.display());
}
