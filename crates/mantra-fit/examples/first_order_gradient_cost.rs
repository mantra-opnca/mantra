//! The cost of the general first-order evaluation path (issue #341): microseconds and heap
//! allocations per gradient, on two workloads, single-threaded.
//!
//! - `sbc`: the posterior sampler's potential and gradient (`PosteriorTarget::potential_with_gradient`,
//!   what one NUTS leapfrog step evaluates) on the calibration study's one-compartment IV bolus
//!   posterior, eight subjects of six records (`validation/first_order_cost/fixtures`, written by
//!   `validation/scripts/first_order_cost.py` from `posterior_sbc.py`'s generator, replicate 0).
//! - `large_scale`: one first-order engine pass per subject (`observation_nll_joint_gradient`) over
//!   the large-scale cohort (`validation/large_scale/fixtures`, 300 subjects, 56,401 records).
//!
//! Each workload is warmed up, then timed in batches; the median batch gives the time per call. The
//! allocations are counted over every timed call by a counting global allocator. `bits` is a hash of
//! every output's bits, so a run at another revision says whether its results are the same.
//!
//!     cargo run --release -p mantra-fit --example first_order_gradient_cost [-- ROOT [--loop sbc|large_scale SECONDS]]
//!
//! Writes one JSON object to stdout. `--loop` instead evaluates one workload for that many seconds
//! and prints nothing, for an outside sampler (`sample(1)`) on a `--profile profiling` build.

use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_fit::population_prior::PopulationPriorDocument;
use mantra_fit::posterior_sampling::PosteriorTarget;
use mantra_model::RuntimePolicy;
use serde_json::json;

#[path = "support/first_order_cost.rs"]
mod support;

use support::{
    cohort_etas, measure, plan, population, sbc_state, Bits, CountingAllocator, LARGE_EVENTS,
    LARGE_MODEL, SBC_EVENTS, SBC_MODEL, SBC_PRIOR,
};

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn sbc(root: &Path, policy: &RuntimePolicy) -> serde_json::Value {
    let plan = plan(root, SBC_MODEL);
    let population = population(root, SBC_EVENTS);
    let prior: PopulationPriorDocument =
        serde_json::from_slice(&std::fs::read(root.join(SBC_PRIOR)).unwrap()).unwrap();
    let subjects = population.subjects.len();
    mantra_engine::prepared::region(&population.subjects, Some(1), || {
        let target = PosteriorTarget::new(&plan, &population, policy, &prior, "nuts").unwrap();
        let state = sbc_state(target.start().unwrap());
        let evaluated = target.potential_with_gradient(&state).unwrap();
        let mut bits = Bits::new();
        bits.add(evaluated.parts.total());
        for value in &evaluated.gradient {
            bits.add(*value);
        }
        let (seconds, allocations, bytes) = measure(200, 9, 400, || {
            std::hint::black_box(target.potential_with_gradient(&state).unwrap());
        });
        json!({
            "what": "PosteriorTarget::potential_with_gradient (one NUTS leapfrog step's evaluation)",
            "model": SBC_MODEL,
            "events": SBC_EVENTS,
            "subjects": subjects,
            "dimension": state.len(),
            "microseconds_per_gradient": seconds * 1e6,
            "microseconds_per_subject": seconds * 1e6 / subjects as f64,
            "allocations_per_gradient": allocations,
            "bytes_per_gradient": bytes,
            "bits": format!("{:016x}", bits.0),
        })
    })
    .unwrap()
}

fn large_scale(root: &Path, policy: &RuntimePolicy) -> serde_json::Value {
    let plan = plan(root, LARGE_MODEL);
    let population = population(root, LARGE_EVENTS);
    let subjects = &population.subjects;
    let etas = cohort_etas(&plan, subjects.len());
    let solver = policy.generic_ode_solver;
    let records: usize = subjects.iter().map(|subject| subject.events.len()).sum();
    mantra_engine::prepared::region(subjects, Some(1), || {
        let pass = |bits: Option<&mut Bits>| {
            let mut bits = bits;
            for (subject, eta) in subjects.iter().zip(&etas) {
                let (value, gradient) =
                    mantra_engine::observation_nll_joint_gradient(&plan, subject, eta, solver)
                        .unwrap();
                if let Some(bits) = bits.as_deref_mut() {
                    bits.add(value);
                    for g in &gradient {
                        bits.add(*g);
                    }
                }
                std::hint::black_box((value, gradient));
            }
        };
        let mut bits = Bits::new();
        pass(Some(&mut bits));
        let (seconds, allocations, bytes) = measure(1, 5, 1, || pass(None));
        let n = subjects.len() as f64;
        json!({
            "what": "mantra_engine::observation_nll_joint_gradient, once per subject",
            "model": LARGE_MODEL,
            "events": LARGE_EVENTS,
            "subjects": subjects.len(),
            "records": records,
            "microseconds_per_subject": seconds * 1e6 / n,
            "allocations_per_subject": allocations / n,
            "bytes_per_subject": bytes / n,
            "microseconds_per_record": seconds * 1e6 / records as f64,
            "allocations_per_record": allocations / records as f64,
            "bits": format!("{:016x}", bits.0),
        })
    })
    .unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root: PathBuf = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."));
    let policy = RuntimePolicy::default();
    if args.get(2).map(String::as_str) == Some("--loop") {
        let seconds: f64 = args[4].parse().unwrap();
        let start = Instant::now();
        while start.elapsed().as_secs_f64() < seconds {
            match args[3].as_str() {
                "sbc" => std::hint::black_box(sbc(&root, &policy)),
                _ => std::hint::black_box(large_scale(&root, &policy)),
            };
        }
        return;
    }
    let report = json!({
        "sbc": sbc(&root, &policy),
        "large_scale": large_scale(&root, &policy),
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}
