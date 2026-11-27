//! The cost of the general first-order evaluation path with its engine passes in lanes (issue
//! #362): microseconds and heap allocations per gradient at 2, 4 and 8 lanes, on the two workloads
//! `first_order_gradient_cost` times per subject, single-threaded.
//!
//! - `sbc`: the posterior sampler's potential and gradient (`PosteriorTarget::potential_with_gradient`)
//!   under a runtime policy that asks for lanes, every subject's engine pass taken in one batch.
//! - `large_scale`: `mantra_engine::lane_passes::observation_nll_joint_gradients` over the
//!   large-scale cohort, the subjects that can share a lane pass in one.
//!
//! Each row carries the hash of every output's bits, which must be the per-subject example's, and
//! how many engine passes a lane pass computed.
//!
//!     cargo run --release -p mantra-fit --example first_order_lane_cost [-- ROOT]
//!
//! Writes one JSON object to stdout. Built only at the stages that have the lane passes
//! (`validation/scripts/first_order_cost.py`).

#[path = "support/first_order_cost.rs"]
mod support;

use std::path::{Path, PathBuf};

use mantra_engine::lane_passes::{observation_nll_joint_gradients, SubjectPass};
use mantra_fit::population_prior::PopulationPriorDocument;
use mantra_fit::posterior_sampling::PosteriorTarget;
use mantra_model::RuntimePolicy;
use serde_json::json;
use support::{
    cohort_etas, measure, plan, population, sbc_state, Bits, CountingAllocator, LARGE_EVENTS,
    LARGE_MODEL, SBC_EVENTS, SBC_MODEL, SBC_PRIOR,
};

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

const LANES: [usize; 3] = [2, 4, 8];

fn sbc(root: &Path) -> serde_json::Value {
    let plan = plan(root, SBC_MODEL);
    let population = population(root, SBC_EVENTS);
    let prior: PopulationPriorDocument =
        serde_json::from_slice(&std::fs::read(root.join(SBC_PRIOR)).unwrap()).unwrap();
    let subjects = population.subjects.len();
    let rows: Vec<serde_json::Value> = LANES
        .into_iter()
        .map(|lanes| {
            let policy = RuntimePolicy {
                lanes: Some(lanes),
                ..RuntimePolicy::default()
            };
            mantra_engine::prepared::region(&population.subjects, Some(1), || {
                let target =
                    PosteriorTarget::new(&plan, &population, &policy, &prior, "nuts").unwrap();
                let state = sbc_state(target.start().unwrap());
                let evaluated = target.potential_with_gradient(&state).unwrap();
                let mut bits = Bits::new();
                bits.add(evaluated.parts.total());
                for value in &evaluated.gradient {
                    bits.add(*value);
                }
                let first = target.lane_use().unwrap();
                let (seconds, allocations, bytes) = measure(200, 9, 400, || {
                    std::hint::black_box(target.potential_with_gradient(&state).unwrap());
                });
                json!({
                    "lanes": lanes,
                    "microseconds_per_gradient": seconds * 1e6,
                    "microseconds_per_subject": seconds * 1e6 / subjects as f64,
                    "allocations_per_gradient": allocations,
                    "bytes_per_gradient": bytes,
                    "passes_in_lanes_per_gradient": first.passes_in_lanes,
                    "bits": format!("{:016x}", bits.0),
                })
            })
            .unwrap()
        })
        .collect();
    json!({
        "what": "PosteriorTarget::potential_with_gradient with lanes asked for",
        "subjects": subjects,
        "lanes": rows,
    })
}

fn large_scale(root: &Path) -> serde_json::Value {
    let plan = plan(root, LARGE_MODEL);
    let population = population(root, LARGE_EVENTS);
    let subjects = &population.subjects;
    let etas = cohort_etas(&plan, subjects.len());
    let solver = RuntimePolicy::default().generic_ode_solver;
    let passes: Vec<SubjectPass<'_>> = subjects
        .iter()
        .zip(&etas)
        .map(|(subject, eta)| SubjectPass {
            model: &plan,
            subject,
            eta,
        })
        .collect();
    let n = subjects.len() as f64;
    let rows: Vec<serde_json::Value> = LANES
        .into_iter()
        .map(|lanes| {
            mantra_engine::prepared::region(subjects, Some(1), || {
                let batch = observation_nll_joint_gradients(subjects, &passes, lanes, solver);
                let mut bits = Bits::new();
                for result in &batch.results {
                    let (value, gradient) = result.as_ref().unwrap();
                    bits.add(*value);
                    for g in gradient {
                        bits.add(*g);
                    }
                }
                let (seconds, allocations, bytes) = measure(1, 5, 1, || {
                    std::hint::black_box(observation_nll_joint_gradients(
                        subjects, &passes, lanes, solver,
                    ));
                });
                json!({
                    "lanes": lanes,
                    "microseconds_per_subject": seconds * 1e6 / n,
                    "allocations_per_subject": allocations / n,
                    "bytes_per_subject": bytes / n,
                    "passes_in_lanes": batch.in_lanes,
                    "bits": format!("{:016x}", bits.0),
                })
            })
            .unwrap()
        })
        .collect();
    json!({
        "what": "mantra_engine::lane_passes::observation_nll_joint_gradients over the cohort",
        "subjects": subjects.len(),
        "lanes": rows,
    })
}

fn main() {
    let root: PathBuf = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."));
    let report = json!({
        "sbc": sbc(&root),
        "large_scale": large_scale(&root),
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}
