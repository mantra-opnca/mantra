//! The adaptive gradient before and after first-order node blocks (issue #252 follow-up).
//!
//! `agq_first_order_nodes LABEL [OUTPUT.json]` times only `population_agq_nll_gradient_cached`, the
//! one entry point that exists both before and after the change, and writes its gradient vector
//! beside the time, so the same example can be built at the commit before the change and at the
//! change and the two reports compared cell by cell (`validation/scripts/agq_first_order_nodes.py`).
//! One thread, medians of five, a warm-up call first.

#[path = "support/agq_models.rs"]
mod agq_models;

use agq_models::{plan, population, Config, BASELINE};
use mantra_information::population_agq_nll_gradient_cached;
use mantra_model::RuntimePolicy;
use serde_json::{json, Value};
use std::time::Instant;

fn median_seconds(repeats: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut times: Vec<f64> = (0..repeats)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(|a, b| a.total_cmp(b));
    times[times.len() / 2]
}

fn cell(label: &str, config: Config, nodes: usize) -> Value {
    let truth = plan(config);
    let people = population(config, &truth);
    let policy = RuntimePolicy {
        num_threads: Some(1),
        ..RuntimePolicy::default()
    };
    let mut gradient = Vec::new();
    let seconds = median_seconds(5, || {
        gradient = population_agq_nll_gradient_cached(&truth, &people, &policy, nodes, None)
            .unwrap()
            .gradient
            .gradient
            .values
            .clone();
    });
    json!({
        "label": label, "kernel": config.kernel, "q": config.q, "subjects": config.subjects,
        "nodes_per_dimension": nodes, "gradient_seconds": seconds, "gradient": gradient,
    })
}

fn main() {
    let mut args = std::env::args().skip(1);
    let label = args.next().expect("LABEL (e.g. before, after)");
    let output = args.next();
    let mut cells = Vec::new();
    for nodes in [3usize, 5, 9] {
        cells.push(cell("q=2 matrix_exponential", BASELINE, nodes));
    }
    for nodes in [3usize, 5] {
        cells.push(cell(
            "q=3 matrix_exponential",
            Config { q: 3, ..BASELINE },
            nodes,
        ));
    }
    for nodes in [3usize, 5, 9] {
        cells.push(cell(
            "q=2 generic_ode",
            Config {
                kernel: "generic_ode",
                ..BASELINE
            },
            nodes,
        ));
    }
    cells.push(cell(
        "q=1 matrix_exponential",
        Config { q: 1, ..BASELINE },
        9,
    ));
    let report = json!({"schema": "agq-first-order-nodes-run/v1", "run": label, "cells": cells});
    let text = serde_json::to_string_pretty(&report).unwrap();
    match output {
        Some(path) => std::fs::write(path, text + "\n").unwrap(),
        None => println!("{text}"),
    }
}
