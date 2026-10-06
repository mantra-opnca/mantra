//! Parallel efficiency of the adaptive Gauss-Hermite objective against the node count (issue #252).
//!
//! `agq_parallel_scaling [OUTPUT.json]` times the value, the exact gradient and the exact observed
//! Hessian at every `(cell, n, threads)` of a grid (median of repeats after a warm-up), the cost of
//! building the rayon pool that `RuntimePolicy::num_threads` creates on every call, and complete
//! `rtr` and `lbfgs` fits across threads at several node counts. Every result is also compared
//! bitwise with the one-thread result of the same cell, so a speed-up that changed an answer
//! cannot be reported. Subjects are the unit of parallelism (`par_iter` over subjects, reduced in
//! canonical order), so the cells vary the subject count and `q` as well as `n`.
//!
//! Efficiency, speed-up and the fitted Amdahl serial fraction are derived from this report by
//! `validation/scripts/agq_efficiency.py`.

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

const THREADS: [usize; 5] = [1, 2, 4, 8, 14];

fn policy(threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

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

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

struct Cell {
    label: &'static str,
    config: Config,
    nodes: &'static [usize],
}

fn cells() -> Vec<Cell> {
    vec![
        Cell {
            label: "q=2 matrix_exponential, 24 subjects",
            config: BASELINE,
            nodes: &[3, 5, 9, 15],
        },
        Cell {
            label: "q=2 matrix_exponential, 96 subjects",
            config: Config {
                subjects: 96,
                ..BASELINE
            },
            nodes: &[5, 9],
        },
        Cell {
            label: "q=3 matrix_exponential, 24 subjects",
            config: Config { q: 3, ..BASELINE },
            nodes: &[3, 5],
        },
        Cell {
            label: "q=2 generic_ode, 24 subjects",
            config: Config {
                kernel: "generic_ode",
                ..BASELINE
            },
            nodes: &[5, 9],
        },
    ]
}

fn derivative_rows() -> Vec<Value> {
    let mut rows = Vec::new();
    for cell in cells() {
        let truth = plan(cell.config);
        let people = population(cell.config, &truth);
        for &n in cell.nodes {
            let approximation = MarginalApproximation::from_nodes(n).unwrap();
            let repeats = if n >= 9 && cell.config.subjects >= 96 {
                3
            } else {
                5
            };
            let reference = {
                let p = policy(1);
                let gradient = population_agq_nll_gradient_cached(&truth, &people, &p, n, None)
                    .unwrap()
                    .gradient
                    .gradient
                    .values;
                let hessian =
                    population_agq_nll_observed_hessian_cached(&truth, &people, &p, n, None)
                        .unwrap()
                        .hessian
                        .unwrap()
                        .information
                        .values;
                let objective = evaluate_population_with_approximation(
                    &truth,
                    &people,
                    &p,
                    approximation,
                    None,
                    None,
                )
                .unwrap()
                .objective
                .unwrap();
                (
                    bits(&gradient),
                    hessian.iter().map(|r| bits(r)).collect::<Vec<_>>(),
                    objective.to_bits(),
                )
            };
            for &threads in &THREADS {
                let p = policy(threads);
                let value = median_seconds(repeats, || {
                    evaluate_population_with_approximation(
                        &truth,
                        &people,
                        &p,
                        approximation,
                        None,
                        None,
                    )
                    .unwrap();
                });
                let gradient = median_seconds(repeats, || {
                    population_agq_nll_gradient_cached(&truth, &people, &p, n, None).unwrap();
                });
                let hessian = median_seconds(repeats, || {
                    population_agq_nll_observed_hessian_cached(&truth, &people, &p, n, None)
                        .unwrap();
                });
                let g = population_agq_nll_gradient_cached(&truth, &people, &p, n, None)
                    .unwrap()
                    .gradient
                    .gradient
                    .values;
                let h = population_agq_nll_observed_hessian_cached(&truth, &people, &p, n, None)
                    .unwrap()
                    .hessian
                    .unwrap()
                    .information
                    .values;
                let o = evaluate_population_with_approximation(
                    &truth,
                    &people,
                    &p,
                    approximation,
                    None,
                    None,
                )
                .unwrap()
                .objective
                .unwrap();
                rows.push(json!({
                    "cell": cell.label, "kernel": cell.config.kernel, "q": cell.config.q,
                    "subjects": cell.config.subjects, "nodes_per_dimension": n,
                    "node_evaluations": cell.config.subjects as u64 * (n as u64).pow(cell.config.q as u32),
                    "threads": threads, "repeats": repeats,
                    "value_seconds": value, "gradient_seconds": gradient, "observed_hessian_seconds": hessian,
                    "bitwise_equal_to_one_thread": {
                        "objective": o.to_bits() == reference.2,
                        "gradient": bits(&g) == reference.0,
                        "hessian": h.iter().map(|r| bits(r)).collect::<Vec<_>>() == reference.1,
                    },
                }));
                eprintln!("{} n={n} threads={threads}: g {gradient:.4}s", cell.label);
            }
        }
    }
    rows
}

/// The per-call cost of `RuntimePolicy::num_threads`: building (and dropping) the rayon pool.
fn pool_rows() -> Vec<Value> {
    THREADS
        .iter()
        .map(|&t| {
            let seconds = median_seconds(15, || {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(t)
                    .build()
                    .unwrap();
                pool.install(|| ());
            });
            json!({"threads": t, "pool_build_seconds": seconds})
        })
        .collect()
}

fn fit_rows() -> Vec<Value> {
    let config_cell = BASELINE;
    let truth = plan(config_cell);
    let people = population(config_cell, &truth);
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
    let mut rows = Vec::new();
    for (optimizer, nodes) in [
        (OptimizerKind::Rtr, vec![3usize, 5, 9]),
        (OptimizerKind::Lbfgs, vec![3, 5, 9]),
    ] {
        for &n in &nodes {
            let mut one_thread: Option<(u64, usize)> = None;
            for &threads in &[1usize, 2, 4, 8] {
                let config = FitConfig {
                    max_iterations: 60,
                    marginal_approximation: MarginalApproximation::from_nodes(n).unwrap(),
                    ..FitConfig::default()
                };
                let start = Instant::now();
                let fit =
                    fit_with_optimizer(optimizer, &initial, &people, &policy(threads), &config)
                        .unwrap();
                let seconds = start.elapsed().as_secs_f64();
                let signature = (fit.objective.to_bits(), fit.iterations.len());
                let equal = *one_thread.get_or_insert(signature) == signature;
                rows.push(json!({
                    "optimizer": format!("{optimizer:?}"), "nodes_per_dimension": n, "threads": threads,
                    "subjects": config_cell.subjects, "q": config_cell.q,
                    "wall_seconds": seconds, "iterations": fit.iterations.len(), "converged": fit.converged,
                    "objective": fit.objective, "bitwise_equal_to_one_thread": equal,
                }));
                eprintln!("{optimizer:?} n={n} threads={threads}: {seconds:.2}s");
            }
        }
    }
    rows
}

fn main() {
    let output = std::env::args().nth(1);
    let report = json!({
        "schema": "agq-parallel-scaling/v1",
        "note": "median wall seconds of the whole call, including the per-call rayon pool build that RuntimePolicy::num_threads performs; subjects are the unit of parallelism",
        "available_parallelism": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
        "threads": THREADS,
        "derivative_cells": derivative_rows(),
        "pool_build": pool_rows(),
        "fits": fit_rows(),
    });
    let text = serde_json::to_string_pretty(&report).unwrap();
    match output {
        Some(path) => std::fs::write(path, text + "\n").unwrap(),
        None => println!("{text}"),
    }
}
