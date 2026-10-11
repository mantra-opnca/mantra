//! How much of the adaptive gradient is per-node derivative blocks (issue #252 follow-up, T5).
//!
//! `agq_node_share [OUTPUT.json]` times, per kernel and random-effect dimension, the adaptive
//! gradient (`population_agq_nll_gradient_cached`) against the cost of the per-node second-order
//! blocks it evaluates (`subject_whitened_joint_blocks_at` once per non-centre node, at the conditional
//! mode, times the subject count). The implicit-adjoint form of the gradient contracts the
//! `p` per-parameter node moves into one `q x q` accumulation, so it can only remove the
//! non-block part of the time: the share below bounds what an adjoint could ever save. Timing only
//! this question, one thread, medians of five.

#[path = "support/agq_models.rs"]
mod agq_models;

use agq_models::{plan, population, Config, BASELINE};
use mantra_information::{
    population_agq_nll_gradient_cached, subject_whitened_joint_blocks_at,
    OmegaPrecomputedDerivatives,
};
use mantra_model::{GenericOdeSolverPolicy, RuntimePolicy};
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

fn row(label: &str, config: Config, nodes: usize) -> Value {
    let truth = plan(config);
    let people = population(config, &truth);
    let policy = RuntimePolicy {
        num_threads: Some(1),
        ..RuntimePolicy::default()
    };
    let gradient = median_seconds(5, || {
        population_agq_nll_gradient_cached(&truth, &people, &policy, nodes, None).unwrap();
    });
    let pre = OmegaPrecomputedDerivatives::for_omega(&truth).unwrap();
    let eta = vec![0.02; config.q];
    let per_node = median_seconds(5, || {
        for subject in &people.subjects {
            subject_whitened_joint_blocks_at(
                &truth,
                subject,
                &eta,
                &pre,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
        }
    }) / people.subjects.len() as f64;
    // The centre node reuses the mode's own blocks, so it is not evaluated again.
    let node_count = (nodes as u64).pow(config.q as u32) - u64::from(nodes % 2 == 1);
    let blocks = per_node * node_count as f64 * people.subjects.len() as f64;
    json!({
        "label": label, "kernel": config.kernel, "q": config.q, "nodes_per_dimension": nodes,
        "non_centre_nodes_per_subject": node_count,
        "gradient_seconds": gradient,
        "node_block_seconds": blocks,
        "node_block_share": (blocks / gradient).min(1.0),
        "node_block_share_uncapped": blocks / gradient,
    })
}

fn main() {
    let output = std::env::args().nth(1);
    let mut rows = Vec::new();
    for nodes in [3usize, 5, 9] {
        rows.push(row("baseline q=2 matrix_exponential", BASELINE, nodes));
    }
    rows.push(row(
        "q=3 matrix_exponential",
        Config { q: 3, ..BASELINE },
        5,
    ));
    rows.push(row(
        "q=2 generic_ode",
        Config {
            kernel: "generic_ode",
            ..BASELINE
        },
        5,
    ));
    let report = json!({
        "schema": "agq-node-share/v1",
        "note": "node_block_share = (second-order blocks per non-centre node x nodes x subjects) / adaptive gradient seconds, capped at 1 (the uncapped value can exceed 1 because the block timing at one fixed eta is cache-friendlier than the grid's); one thread, medians of five",
        "rows": rows,
    });
    let text = serde_json::to_string_pretty(&report).unwrap();
    match output {
        Some(path) => std::fs::write(path, text + "\n").unwrap(),
        None => println!("{text}"),
    }
}
