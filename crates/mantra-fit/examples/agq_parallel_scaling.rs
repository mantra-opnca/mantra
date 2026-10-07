//! Parallel efficiency of the adaptive Gauss-Hermite objective against the node count (issue #252).
//!
//! `agq_parallel_scaling [OUTPUT.json]` times the value, the exact gradient and the exact observed
//! Hessian at every `(cell, n, threads)` of a grid (median of repeats after a warm-up), the cost of
//! building a thread pool, and complete `rtr` and `lbfgs` fits across threads at several node
//! counts. Every result is also compared bitwise with the one-thread result of the same cell, so a
//! speed-up that changed an answer cannot be reported. Subjects are the unit of parallelism (one
//! leaf task per subject, reduced in canonical order), so the cells vary the subject count and `q`
//! as well as `n`, and the report carries the ceiling that unit sets: each subject's own
//! one-thread gradient time, and the speed-up of the best assignment of whole subjects to threads.
//!
//! A requested thread count is a region the calling thread enters and keeps (`mantra_exec`,
//! issue #17), so the repeated calls timed here share one pool; before that every call built its
//! own. `agq_parallel_scaling_before_execution_layer.json` is this report from before the change.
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

/// Each subject's one-thread gradient time, and the speed-up of assigning whole subjects to
/// threads as evenly as their times allow (longest first onto the least-loaded thread). No
/// schedule that keeps a subject on one thread can beat the time of the slowest thread, so this
/// is what "one task per subject" can reach before any other cost.
fn granularity_rows() -> Vec<Value> {
    let mut rows = Vec::new();
    for cell in cells() {
        let truth = plan(cell.config);
        let people = population(cell.config, &truth);
        for &n in cell.nodes {
            let p = policy(1);
            let seconds: Vec<f64> = people
                .subjects
                .iter()
                .map(|subject| {
                    let alone = mantra_data::SegmentedPopulation {
                        subjects: vec![subject.clone()],
                        ..people.clone()
                    };
                    median_seconds(3, || {
                        population_agq_nll_gradient_cached(&truth, &alone, &p, n, None).unwrap();
                    })
                })
                .collect();
            let total: f64 = seconds.iter().sum();
            let mut longest_first = seconds.clone();
            longest_first.sort_by(|a, b| b.total_cmp(a));
            let ceiling: serde_json::Map<String, Value> = THREADS
                .iter()
                .map(|&threads| {
                    let mut load = vec![0.0_f64; threads];
                    for &time in &longest_first {
                        let lightest = (0..threads)
                            .min_by(|&a, &b| load[a].total_cmp(&load[b]))
                            .unwrap();
                        load[lightest] += time;
                    }
                    let slowest = load.iter().copied().fold(0.0, f64::max);
                    (threads.to_string(), json!(total / slowest))
                })
                .collect();
            rows.push(json!({
                "cell": cell.label, "nodes_per_dimension": n, "subjects": cell.config.subjects,
                "gradient_seconds_per_subject": seconds,
                "whole_subject_speedup_ceiling": ceiling,
            }));
            eprintln!("{} n={n}: granularity", cell.label);
        }
    }
    rows
}

/// What building (and dropping) a thread pool costs. A calling thread now pays it once per
/// width; before the execution layer every call that named a thread count paid it.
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
        "note": "median wall seconds of the whole call; the calling thread keeps the pool of its thread request between calls; subjects are the unit of parallelism",
        "available_parallelism": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
        "threads": THREADS,
        "derivative_cells": derivative_rows(),
        "granularity": granularity_rows(),
        "pool_build": pool_rows(),
        "fits": fit_rows(),
    });
    let text = serde_json::to_string_pretty(&report).unwrap();
    match output {
        Some(path) => std::fs::write(path, text + "\n").unwrap(),
        None => println!("{text}"),
    }
}
