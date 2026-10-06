//! Cost of the adaptive Gauss-Hermite objective (issue #252), one axis at a time.
//!
//! `agq_benchmark [OUTPUT.json]` varies subjects, observations per subject, random-effect dimension
//! `q`, nodes per dimension `n`, kernel, endpoint count and threads independently around a
//! baseline, timing the value, the exact gradient and the exact observed Hessian (median of
//! repeats, after a warm-up) and complete `rtr` fits (wall time, iterations, objective and gradient
//! evaluation counts). It also records bitwise thread invariance of the objective, gradient,
//! Hessian and a complete fit, and, in a subprocess under `/usr/bin/time -l`, peak resident memory
//! at several node counts (the grid is streamed, so memory must not grow with `n^q`).
//!
//! The node count of a subject is `n^q`; node likelihood evaluations per objective are
//! `subjects * n^q` (the mode's own evaluation is the centre node for odd `n`, so it is not repeated).
//!
//! `agq_benchmark --peak-memory NODES` is the subprocess entry point used for the memory section.

#[path = "support/agq_models.rs"]
mod agq_models;

use agq_models::{plan, population, Config, BASELINE};
use mantra_engine::evaluate_population_with_approximation;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::{
    population_agq_nll_gradient_cached, population_agq_nll_observed_hessian_cached,
};
use mantra_model::{MarginalApproximation, RuntimePolicy};
use serde_json::{json, Value};
use std::time::Instant;

fn policy(threads: Option<usize>) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    }
}

/// Median wall seconds of `f` over `repeats` runs after one warm-up.
fn median_seconds(repeats: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut times: Vec<f64> = (0..repeats)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn nodes_per_subject(nodes: usize, q: usize) -> u64 {
    (nodes as u64).pow(q as u32)
}

struct Row {
    label: String,
    config: Config,
    nodes: usize,
    threads: Option<usize>,
}

fn derivative_row(row: &Row, with_hessian: bool, repeats: usize) -> Value {
    let truth = plan(row.config);
    let people = population(row.config, &truth);
    let approx = MarginalApproximation::from_nodes(row.nodes).unwrap();
    let pol = policy(row.threads);
    let value = median_seconds(repeats, || {
        evaluate_population_with_approximation(&truth, &people, &pol, approx, None, None).unwrap();
    });
    let gradient = (row.nodes >= 2).then(|| {
        median_seconds(repeats, || {
            population_agq_nll_gradient_cached(&truth, &people, &pol, row.nodes, None).unwrap();
        })
    });
    let hessian = (with_hessian && row.nodes >= 2).then(|| {
        median_seconds(repeats, || {
            population_agq_nll_observed_hessian_cached(&truth, &people, &pol, row.nodes, None)
                .unwrap();
        })
    });
    json!({
        "label": row.label, "kernel": row.config.kernel, "q": row.config.q,
        "endpoints": row.config.endpoints, "subjects": row.config.subjects,
        "observations_per_subject": row.config.observations, "nodes_per_dimension": row.nodes,
        "nodes_per_subject": nodes_per_subject(row.nodes, row.config.q),
        "node_likelihood_evaluations_per_objective": row.config.subjects as u64 * nodes_per_subject(row.nodes, row.config.q),
        "threads": row.threads,
        "value_seconds": value, "gradient_seconds": gradient, "observed_hessian_seconds": hessian,
    })
}

fn fit_row(row: &Row, optimizer: OptimizerKind) -> Value {
    let truth = plan(row.config);
    let people = population(row.config, &truth);
    let initial = {
        // A start away from the truth: scale the structural rates and the residual scales.
        let mut model = truth.model.clone();
        for parameter in &mut model.parameters {
            parameter.value *= if parameter.id.0.starts_with("SIG") {
                1.4
            } else {
                0.8
            };
        }
        model.compile().unwrap()
    };
    let config = FitConfig {
        max_iterations: 60,
        marginal_approximation: MarginalApproximation::from_nodes(row.nodes).unwrap(),
        ..FitConfig::default()
    };
    let start = Instant::now();
    let result = fit_with_optimizer(optimizer, &initial, &people, &policy(row.threads), &config);
    let seconds = start.elapsed().as_secs_f64();
    match result {
        Ok(fit) => {
            let (objective, gradient, trial) = fit.iterations.iter().fold((0, 0, 0), |a, i| {
                (
                    a.0 + i.evaluations.objective,
                    a.1 + i.evaluations.gradient,
                    a.2 + i.evaluations.trial,
                )
            });
            json!({
                "label": row.label, "optimizer": format!("{optimizer:?}"), "kernel": row.config.kernel,
                "q": row.config.q, "subjects": row.config.subjects, "nodes_per_dimension": row.nodes,
                "threads": row.threads, "wall_seconds": seconds, "converged": fit.converged,
                "iterations": fit.iterations.len(), "objective_evaluations": objective,
                "trial_evaluations": trial, "gradient_evaluations": gradient,
                "objective": fit.objective, "failed_subjects": fit.population_evaluation.failed_subjects,
            })
        }
        Err(error) => json!({
            "label": row.label, "optimizer": format!("{optimizer:?}"), "nodes_per_dimension": row.nodes,
            "wall_seconds": seconds, "error": error.to_string(),
        }),
    }
}

fn thread_invariance() -> Value {
    let truth = plan(BASELINE);
    let people = population(BASELINE, &truth);
    let nodes = 5;
    let approx = MarginalApproximation::from_nodes(nodes).unwrap();
    let capture = |threads: usize| {
        let pol = policy(Some(threads));
        let value =
            evaluate_population_with_approximation(&truth, &people, &pol, approx, None, None)
                .unwrap()
                .objective
                .unwrap();
        let gradient = population_agq_nll_gradient_cached(&truth, &people, &pol, nodes, None)
            .unwrap()
            .gradient
            .gradient
            .values;
        let hessian =
            population_agq_nll_observed_hessian_cached(&truth, &people, &pol, nodes, None)
                .unwrap()
                .hessian
                .unwrap()
                .information
                .values;
        let initial = {
            let mut model = truth.model.clone();
            for parameter in &mut model.parameters {
                parameter.value *= if parameter.id.0.starts_with("SIG") {
                    1.4
                } else {
                    0.8
                };
            }
            model.compile().unwrap()
        };
        let fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &initial,
            &people,
            &pol,
            &FitConfig {
                max_iterations: 8,
                marginal_approximation: approx,
                ..FitConfig::default()
            },
        )
        .unwrap();
        (
            value,
            gradient,
            hessian,
            fit.objective,
            serde_json::to_string(&fit.iterations).unwrap(),
        )
    };
    let reference = capture(1);
    let mut rows = Vec::new();
    for threads in [2usize, 4, 8] {
        let other = capture(threads);
        let bits = |a: &(f64, Vec<f64>, Vec<Vec<f64>>, f64, String),
                    b: &(f64, Vec<f64>, Vec<Vec<f64>>, f64, String)| {
            let value = a.0.to_bits() == b.0.to_bits();
            let gradient =
                a.1.iter()
                    .zip(&b.1)
                    .all(|(x, y)| x.to_bits() == y.to_bits());
            let hessian =
                a.2.iter()
                    .flatten()
                    .zip(b.2.iter().flatten())
                    .all(|(x, y)| x.to_bits() == y.to_bits());
            let fit = a.3.to_bits() == b.3.to_bits();
            (value, gradient, hessian, fit)
        };
        let (value, gradient, hessian, fit) = bits(&reference, &other);
        rows.push(json!({
            "threads": threads, "objective_bitwise_equal": value, "gradient_bitwise_equal": gradient,
            "hessian_bitwise_equal": hessian, "fit_objective_bitwise_equal": fit,
            "max_abs_objective_difference": (reference.0 - other.0).abs(),
        }));
    }
    json!({"nodes_per_dimension": nodes, "baseline_threads": 1, "comparisons": rows})
}

/// Subprocess entry point: one gradient plus one short fit at `nodes`, then exit; the parent reads
/// `/usr/bin/time -l`'s "maximum resident set size".
fn peak_memory_run(nodes: usize) {
    let truth = plan(BASELINE);
    let people = population(BASELINE, &truth);
    let pol = policy(Some(1));
    let _ = population_agq_nll_gradient_cached(&truth, &people, &pol, nodes, None).unwrap();
    let _ = population_agq_nll_observed_hessian_cached(&truth, &people, &pol, nodes, None).unwrap();
    println!("done");
}

fn peak_memory() -> Value {
    let exe = std::env::current_exe().unwrap();
    let mut rows = Vec::new();
    for nodes in [2usize, 5, 9, 15, 21] {
        let output = std::process::Command::new("/usr/bin/time")
            .arg("-l")
            .arg(&exe)
            .args(["--peak-memory", &nodes.to_string()])
            .output();
        let peak = output.ok().and_then(|o| {
            String::from_utf8_lossy(&o.stderr)
                .lines()
                .find(|l| l.contains("maximum resident set size"))
                .and_then(|l| l.split_whitespace().next().map(str::to_string))
                .and_then(|v| v.parse::<u64>().ok())
        });
        rows.push(json!({
            "nodes_per_dimension": nodes,
            "nodes_per_subject": nodes_per_subject(nodes, BASELINE.q),
            "peak_resident_bytes": peak,
        }));
    }
    json!({"note": "gradient + observed Hessian of the baseline configuration, one thread; /usr/bin/time -l maximum resident set size (bytes on macOS)", "rows": rows})
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--peak-memory") {
        peak_memory_run(args[1].parse().unwrap());
        return;
    }
    if args.first().map(String::as_str) == Some("--only-nodes") {
        // Just the node-count rows at the baseline (to time one change without the whole sweep).
        let rows: Vec<Value> = [1usize, 3, 5, 9, 15]
            .iter()
            .map(|&nodes| {
                derivative_row(
                    &Row {
                        label: "nodes".to_string(),
                        config: BASELINE,
                        nodes,
                        threads: Some(1),
                    },
                    true,
                    5,
                )
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&rows).unwrap());
        return;
    }
    let output = args.first().cloned();
    let row = |label: &str, config: Config, nodes: usize, threads: Option<usize>| Row {
        label: label.to_string(),
        config,
        nodes,
        threads,
    };
    let repeats = 3;
    let mut derivative = Vec::new();
    // Cost split at the baseline across node counts, with the Hessian.
    for nodes in [1usize, 3, 5, 9, 15] {
        derivative.push(derivative_row(
            &row("nodes", BASELINE, nodes, Some(1)),
            true,
            repeats,
        ));
    }
    // Subjects.
    for subjects in [6usize, 24, 96] {
        derivative.push(derivative_row(
            &row(
                "subjects",
                Config {
                    subjects,
                    ..BASELINE
                },
                5,
                Some(1),
            ),
            true,
            repeats,
        ));
    }
    // Observations per subject.
    for observations in [3usize, 6, 12] {
        derivative.push(derivative_row(
            &row(
                "observations",
                Config {
                    observations,
                    ..BASELINE
                },
                5,
                Some(1),
            ),
            true,
            repeats,
        ));
    }
    // Random-effect dimension (n^q).
    for q in [1usize, 2, 3] {
        derivative.push(derivative_row(
            &row(
                "random_effect_dimension",
                Config { q, ..BASELINE },
                5,
                Some(1),
            ),
            true,
            repeats,
        ));
    }
    // Kernel.
    for kernel in ["matrix_exponential", "generic_ode"] {
        derivative.push(derivative_row(
            &row("kernel", Config { kernel, ..BASELINE }, 5, Some(1)),
            true,
            repeats,
        ));
    }
    // Endpoints.
    for endpoints in [1usize, 2] {
        derivative.push(derivative_row(
            &row(
                "endpoints",
                Config {
                    endpoints,
                    ..BASELINE
                },
                5,
                Some(1),
            ),
            true,
            repeats,
        ));
    }
    // Threads.
    for threads in [1usize, 2, 4, 8] {
        derivative.push(derivative_row(
            &row("threads", BASELINE, 5, Some(threads)),
            true,
            repeats,
        ));
    }
    // Complete fits: nodes, kernel and threads.
    let mut fits = Vec::new();
    for nodes in [1usize, 3, 5, 9] {
        fits.push(fit_row(
            &row("nodes", BASELINE, nodes, Some(1)),
            OptimizerKind::Rtr,
        ));
    }
    for kernel in ["matrix_exponential", "generic_ode"] {
        fits.push(fit_row(
            &row(
                "kernel",
                Config {
                    kernel,
                    subjects: 12,
                    ..BASELINE
                },
                5,
                Some(1),
            ),
            OptimizerKind::Rtr,
        ));
    }
    for threads in [1usize, 2, 4, 8] {
        fits.push(fit_row(
            &row("threads", BASELINE, 5, Some(threads)),
            OptimizerKind::Rtr,
        ));
    }
    for optimizer in [OptimizerKind::Lbfgs, OptimizerKind::Bfgs] {
        fits.push(fit_row(&row("optimizer", BASELINE, 5, Some(1)), optimizer));
    }
    let report = json!({
        "schema": "agq-benchmark/v1",
        "baseline": {"kernel": BASELINE.kernel, "q": BASELINE.q, "endpoints": BASELINE.endpoints,
                     "subjects": BASELINE.subjects, "observations_per_subject": BASELINE.observations},
        "repeats": repeats,
        "derivative_cost": derivative,
        "complete_fits": fits,
        "thread_invariance": thread_invariance(),
        "peak_memory": peak_memory(),
    });
    let text = serde_json::to_string_pretty(&report).unwrap();
    match output {
        Some(path) => std::fs::write(path, text + "\n").unwrap(),
        None => println!("{text}"),
    }
}
