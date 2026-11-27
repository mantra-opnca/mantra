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

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::population_prior::PopulationPriorDocument;
use mantra_fit::posterior_sampling::PosteriorTarget;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::json;

struct CountingAllocator;

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

const SBC_MODEL: &str = "validation/posterior_sbc/fixtures/iv_bolus.model.json";
const SBC_EVENTS: &str = "validation/first_order_cost/fixtures/sbc.events.json";
const SBC_PRIOR: &str = "validation/first_order_cost/fixtures/sbc.prior.json";
const LARGE_MODEL: &str = "validation/large_scale/fixtures/sparse_multidose_study.model.json";
const LARGE_EVENTS: &str = "validation/large_scale/fixtures/sparse_multidose_study.events.json";

/// FNV-1a over the bits of every output, in order.
#[derive(Default)]
struct Bits(u64);

impl Bits {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn add(&mut self, value: f64) {
        for byte in value.to_bits().to_le_bytes() {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn plan(root: &Path, path: &str) -> ExecutableModelPlan {
    let bytes = std::fs::read(root.join(path)).unwrap();
    load_model_package(&bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(root: &Path, path: &str) -> SegmentedPopulation {
    let bytes = std::fs::read(root.join(path)).unwrap();
    compile_event_document(&load_event_document(&bytes).unwrap().document).unwrap()
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Times `call` in `batches` batches of `per_batch` calls after `warmup` calls, counting the
/// allocations of every timed call. Returns (seconds per call, allocations per call, bytes per
/// call).
fn measure(
    warmup: usize,
    batches: usize,
    per_batch: usize,
    mut call: impl FnMut(),
) -> (f64, f64, f64) {
    for _ in 0..warmup {
        call();
    }
    let allocations = ALLOCATIONS.load(Ordering::Relaxed);
    let bytes = ALLOCATED_BYTES.load(Ordering::Relaxed);
    let mut seconds = Vec::with_capacity(batches);
    for _ in 0..batches {
        let start = Instant::now();
        for _ in 0..per_batch {
            call();
        }
        seconds.push(start.elapsed().as_secs_f64() / per_batch as f64);
    }
    let calls = (batches * per_batch) as f64;
    (
        median(seconds),
        (ALLOCATIONS.load(Ordering::Relaxed) - allocations) as f64 / calls,
        (ALLOCATED_BYTES.load(Ordering::Relaxed) - bytes) as f64 / calls,
    )
}

fn sbc(root: &Path, policy: &RuntimePolicy) -> serde_json::Value {
    let plan = plan(root, SBC_MODEL);
    let population = population(root, SBC_EVENTS);
    let prior: PopulationPriorDocument =
        serde_json::from_slice(&std::fs::read(root.join(SBC_PRIOR)).unwrap()).unwrap();
    let subjects = population.subjects.len();
    mantra_engine::prepared::region(&population.subjects, Some(1), || {
        let target = PosteriorTarget::new(&plan, &population, policy, &prior, "nuts").unwrap();
        // The plan's start moved off its declared point, every latent vector away from zero.
        let mut state = target.start().unwrap();
        for (i, value) in state.iter_mut().enumerate() {
            *value += 0.15 * mantra_types::math::sin(0.9 * i as f64 + 0.3);
        }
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
    let q = plan.eta_ids.len();
    let etas: Vec<Vec<f64>> = (0..subjects.len())
        .map(|i| {
            (0..q)
                .map(|j| 0.1 * mantra_types::math::sin(0.7 * (i * q + j) as f64 + 0.2))
                .collect()
        })
        .collect();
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
