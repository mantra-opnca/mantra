//! What the first-order cost examples share (issues #341 and #362): the counting allocator, the
//! fixtures, the output hash and the timer. Included by `first_order_gradient_cost` and
//! `first_order_lane_cost` with `#[path]`; each declares the allocator as its global allocator.

#![allow(dead_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_model::{load_model_package, ExecutableModelPlan};

pub struct CountingAllocator;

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

pub const SBC_MODEL: &str = "validation/posterior_sbc/fixtures/iv_bolus.model.json";
pub const SBC_EVENTS: &str = "validation/first_order_cost/fixtures/sbc.events.json";
pub const SBC_PRIOR: &str = "validation/first_order_cost/fixtures/sbc.prior.json";
pub const LARGE_MODEL: &str = "validation/large_scale/fixtures/sparse_multidose_study.model.json";
pub const LARGE_EVENTS: &str = "validation/large_scale/fixtures/sparse_multidose_study.events.json";

/// FNV-1a over the bits of every output, in order.
#[derive(Default)]
pub struct Bits(pub u64);

impl Bits {
    pub fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    pub fn add(&mut self, value: f64) {
        for byte in value.to_bits().to_le_bytes() {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

pub fn plan(root: &Path, path: &str) -> ExecutableModelPlan {
    let bytes = std::fs::read(root.join(path)).unwrap();
    load_model_package(&bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

pub fn population(root: &Path, path: &str) -> SegmentedPopulation {
    let bytes = std::fs::read(root.join(path)).unwrap();
    compile_event_document(&load_event_document(&bytes).unwrap().document).unwrap()
}

pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Times `call` in `batches` batches of `per_batch` calls after `warmup` calls, counting the
/// allocations of every timed call. Returns (seconds per call, allocations per call, bytes per
/// call).
pub fn measure(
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

/// The large-scale cohort's random effects, one vector per subject.
pub fn cohort_etas(plan: &ExecutableModelPlan, subjects: usize) -> Vec<Vec<f64>> {
    let q = plan.eta_ids.len();
    (0..subjects)
        .map(|i| {
            (0..q)
                .map(|j| 0.1 * mantra_types::math::sin(0.7 * (i * q + j) as f64 + 0.2))
                .collect()
        })
        .collect()
}

/// The calibration posterior's state: the plan's start moved off its declared point, every
/// latent vector away from zero.
pub fn sbc_state(mut state: Vec<f64>) -> Vec<f64> {
    for (i, value) in state.iter_mut().enumerate() {
        *value += 0.15 * mantra_types::math::sin(0.9 * i as f64 + 0.3);
    }
    state
}
