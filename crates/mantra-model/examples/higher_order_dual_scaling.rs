use std::alloc::{GlobalAlloc, Layout, System};
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use mantra_model::{DualNumber, HigherOrderDual};

struct CountingAllocator;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static ALLOCATED_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn binomial(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    (0..k).fold(1, |value, i| value * (n - i) / (i + 1))
}

fn packed_entries(n: usize) -> usize {
    1 + n + n * n + binomial(n + 2, 3) + binomial(n + 3, 4)
}

fn dense_entries(n: usize) -> usize {
    1 + n + n.pow(2) + n.pow(3) + n.pow(4)
}

fn seeded(n: usize, index: usize, value: f64) -> HigherOrderDual {
    let mut dual = HigherOrderDual::constant(value, n);
    dual.d1[index] = 1.0;
    dual
}

fn allocation_snapshot() -> (usize, usize) {
    (
        ALLOCATIONS.load(Ordering::Relaxed),
        ALLOCATED_BYTES.load(Ordering::Relaxed),
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let report_path = root.join("validation/profiling/reports/higher_order_dual_scaling.json");
    let mut measured = Vec::new();

    for n in [5usize, 10, 13, 20, 32, 56] {
        let left = seeded(n, 0, 1.2);
        let right = seeded(n, n - 1, 0.8);

        let before = allocation_snapshot();
        let product = black_box(left.clone().multiply(&right));
        let after = allocation_snapshot();
        let borrowed_allocations = after.0 - before.0;
        let borrowed_allocated_bytes = after.1 - before.1;
        drop(product);

        let owned_left = left.clone();
        let before = allocation_snapshot();
        let product = black_box(owned_left.multiply_owned(&right));
        let after = allocation_snapshot();
        let owned_multiply_allocations = after.0 - before.0;
        let owned_multiply_allocated_bytes = after.1 - before.1;
        drop(product);

        // The owned operations replay a per-thread slot plan built on first use at each
        // (dimension, grading); one unmeasured pass makes the chain below the steady state
        // the zero-allocation claim is about.
        drop(black_box(
            left.clone()
                .multiply_owned(&right)
                .exp_owned()
                .divide_owned(&right),
        ));

        let owned_left = left.clone();
        let start = Instant::now();
        let before = allocation_snapshot();
        let result = black_box(
            owned_left
                .multiply_owned(&right)
                .exp_owned()
                .divide_owned(&right),
        );
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let after = allocation_snapshot();
        let owned_chain_allocations = after.0 - before.0;
        let owned_chain_allocated_bytes = after.1 - before.1;
        drop(result);

        let packed = packed_entries(n);
        let dense = dense_entries(n);
        measured.push(serde_json::json!({
            "dimension": n,
            "dense_entries": dense,
            "packed_entries": packed,
            "dense_bytes": dense * size_of::<f64>(),
            "packed_bytes": packed * size_of::<f64>(),
            "storage_reduction_ratio": dense as f64 / packed as f64,
            "borrowed_multiply_allocations": borrowed_allocations,
            "borrowed_multiply_allocated_bytes": borrowed_allocated_bytes,
            "owned_multiply_allocations": owned_multiply_allocations,
            "owned_multiply_allocated_bytes": owned_multiply_allocated_bytes,
            "owned_composite_allocations": owned_chain_allocations,
            "owned_composite_allocated_bytes": owned_chain_allocated_bytes,
            "owned_composite_elapsed_ms": elapsed_ms,
        }));
    }

    const REFERENCE_SINGLE_DUAL_BUDGET_BYTES: usize = 256 * 1024 * 1024;
    let projected: Vec<_> = [64usize, 128, 192, 256, 512, 1_024]
        .into_iter()
        .map(|n| {
            let bytes = packed_entries(n) * size_of::<f64>();
            serde_json::json!({
                "dimension": n,
                "packed_entries": packed_entries(n),
                "packed_bytes": bytes,
                "exceeds_256_mib_reference_single_dual_budget": bytes > REFERENCE_SINGLE_DUAL_BUDGET_BYTES,
            })
        })
        .collect();

    fs::write(
        &report_path,
        serde_json::to_vec_pretty(&serde_json::json!({
            "benchmark": "higher_order_dual_storage_and_allocation_scaling",
            "derivative_order": 4,
            "storage_contract": "dense d2 plus permutation-unique symmetric d3/d4",
            "reference_single_dual_budget_bytes": REFERENCE_SINGLE_DUAL_BUDGET_BYTES,
            "budget_interpretation": "illustrative per-carrier marker, not a MANTRA limit; compare exact bytes and live-carrier count with the user's workstation or HPC capacity",
            "timing_policy": "informational_only",
            "measured": measured,
            "projected": projected,
        }))?,
    )?;
    println!("wrote {}", report_path.display());
    Ok(())
}
