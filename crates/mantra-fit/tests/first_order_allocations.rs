//! The heap allocations of one posterior-sampler gradient (issue #341): the potential and its
//! gradient over the whole state, `PosteriorTarget::potential_with_gradient`, which one NUTS
//! leapfrog step evaluates, on the calibration study's one-compartment IV bolus posterior (eight
//! subjects of six records). The general first-order path was allocation-bound; this holds what
//! #341 removed, so a change that brings allocations back fails here by count, deterministically,
//! where a timing would only drift. `validation/first_order_cost/` has the timings.
//!
//! The counting allocator is this test binary's own, and the binary holds this one test, so no
//! other test's allocations are counted.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use mantra_data::{compile_event_document, load_event_document};
use mantra_fit::population_prior::PopulationPriorDocument;
use mantra_fit::posterior_sampling::PosteriorTarget;
use mantra_model::{load_model_package, RuntimePolicy};

struct CountingAllocator;

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

const MODEL: &[u8] =
    include_bytes!("../../../validation/posterior_sbc/fixtures/iv_bolus.model.json");
const EVENTS: &[u8] =
    include_bytes!("../../../validation/first_order_cost/fixtures/sbc.events.json");
const PRIOR: &[u8] = include_bytes!("../../../validation/first_order_cost/fixtures/sbc.prior.json");

/// Allocations per gradient at this commit, rounded up. Lower it with each change that removes
/// allocations; never raise it without saying why.
const BOUND: u64 = 1301;

#[test]
fn one_sampler_gradient_allocates_no_more_than_recorded() {
    let plan = load_model_package(MODEL)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population =
        compile_event_document(&load_event_document(EVENTS).unwrap().document).unwrap();
    let prior: PopulationPriorDocument = serde_json::from_slice(PRIOR).unwrap();
    let policy = RuntimePolicy::default();
    let per_gradient = mantra_engine::prepared::region(&population.subjects, Some(1), || {
        let target = PosteriorTarget::new(&plan, &population, &policy, &prior, "nuts").unwrap();
        let mut state = target.start().unwrap();
        for (i, value) in state.iter_mut().enumerate() {
            *value += 0.15 * mantra_types::math::sin(0.9 * i as f64 + 0.3);
        }
        // Thread-local scratch and the pool's own allocations are made on first use.
        for _ in 0..20 {
            std::hint::black_box(target.potential_with_gradient(&state).unwrap());
        }
        let calls = 50;
        let before = ALLOCATIONS.load(Ordering::Relaxed);
        for _ in 0..calls {
            std::hint::black_box(target.potential_with_gradient(&state).unwrap());
        }
        (ALLOCATIONS.load(Ordering::Relaxed) - before).div_ceil(calls)
    })
    .unwrap();
    println!("allocations per gradient: {per_gradient}");
    assert!(
        per_gradient <= BOUND,
        "one sampler gradient made {per_gradient} heap allocations, more than the {BOUND} \
         recorded (issue #341)"
    );
}
