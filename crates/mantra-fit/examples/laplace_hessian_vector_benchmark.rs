//! Issue #129 research question 3: measured wall-time and peak-memory crossover for
//! `SubjectLaplaceHessianVectorOperator` against the two paths it sits between —
//! `subject_laplace_implicit_function_theorem_closure` (the dense closure) and
//! `subject_laplace_implicit_adjoint_gradient` (the plain O(1)-in-`p` adjoint gradient) — the one
//! decision-gate item `validation/laplace_hessian_vector_spike/README.md` left unmeasured
//! ("structural/asymptotic argument... no benchmark numbers are published this round").
//!
//! Uses `support::synthetic_generic_ode`'s chain family (issue #128 round 2), the same fixture
//! `checkpointed_adjoint_benchmark.rs` sweeps, so these numbers sit on the same axis as that
//! benchmark's own dense-vs-adjoint comparison.
//!
//! **What "crossover" means here**: the operator's construction (`new`, one `Gradient`-graded
//! third-order jet — the same cost the adjoint gradient itself pays) is a *fixed* per-iterate cost
//! paid once regardless of how many directions are requested; each `apply()` call is a further,
//! separate cost. The fair comparison against the dense closure (also a fixed per-iterate cost,
//! read for as many directions as wanted afterward) is therefore "how many directions `k` would it
//! take before `construction + k*apply` catches up to `dense`" — reported as
//! `crossover_directions`.
//!
//! Run with `cargo run --release -p mantra-fit --example laplace_hessian_vector_benchmark` (wall
//! time) or `cargo run --release -p mantra-fit --features memory-benchmark --example
//! laplace_hessian_vector_benchmark` (peak live heap, at a coarser subset of points — see the
//! `checkpointed_adjoint_benchmark`/`adjoint_gradient_backend_scaling_round2` precedent for why
//! the instrumented pass stays smaller). Commit the regenerated
//! `validation/laplace_hessian_vector_spike/reports/laplace_hessian_vector_benchmark.json`.

use std::fs;
use std::time::Instant;

use mantra_information::{
    subject_laplace_implicit_adjoint_gradient, subject_laplace_implicit_function_theorem_closure,
    SubjectLaplaceHessianVectorOperator,
};
use mantra_model::RuntimePolicy;
use serde::Serialize;

#[path = "support/synthetic_generic_ode.rs"]
mod synthetic_generic_ode;
use synthetic_generic_ode::{synthetic_chain_model, synthetic_chain_subject, SyntheticChainSpec};

#[cfg(feature = "memory-benchmark")]
#[path = "support/heap.rs"]
mod heap;

#[cfg(feature = "memory-benchmark")]
#[global_allocator]
static GLOBAL_ALLOCATOR: heap::TrackingAllocator = heap::TrackingAllocator;

#[cfg(feature = "memory-benchmark")]
fn measure<T>(operation: impl FnOnce() -> T) -> (T, Option<serde_json::Value>) {
    let (result, memory) = heap::measure(operation);
    (result, Some(memory))
}

#[cfg(not(feature = "memory-benchmark"))]
fn measure<T>(operation: impl FnOnce() -> T) -> (T, Option<serde_json::Value>) {
    (operation(), None)
}

// Dense closure's own cost grows steeply with dimension (that growth is exactly what this
// benchmark measures against), so REPEATS is deliberately small at the timing pass, and 1 under
// the (30-1000x slower) memory-benchmark instrumentation — the same convention
// `checkpointed_adjoint_benchmark.rs`/`adjoint_gradient_backend_scaling_round2.rs` both use.
const REPEATS: usize = 5;

#[derive(Serialize)]
struct SweepPoint {
    n_states: usize,
    n_fixed: usize,
    n_eta: usize,
    dense_closure_wall_time_us: f64,
    adjoint_gradient_wall_time_us: f64,
    operator_construction_wall_time_us: f64,
    operator_apply_wall_time_us: f64,
    dense_vs_adjoint_gradient_ratio: f64,
    operator_construction_vs_adjoint_gradient_ratio: f64,
    /// `(dense - construction) / apply`: the number of directions `k` at which
    /// `construction + k*apply` first exceeds `dense` — i.e. below this many directions per
    /// outer iterate, this operator is cheaper than the dense closure; above it, the dense
    /// closure (read for as many directions as wanted, at no further cost) wins. Negative means
    /// construction alone already exceeds the dense closure at this dimension.
    crossover_directions: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    dense_closure_peak_bytes: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    operator_construction_peak_bytes: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    operator_apply_peak_bytes: Option<serde_json::Value>,
}

fn time_repeated<F: FnMut()>(mut f: F, repeats: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..repeats {
        f();
    }
    start.elapsed().as_secs_f64() * 1e6 / repeats as f64
}

fn measure_point(spec: SyntheticChainSpec) -> SweepPoint {
    let plan = synthetic_chain_model(spec);
    let subject = synthetic_chain_subject(100.0, &[0.5, 1.0, 2.0, 4.0, 8.0]);
    let policy = RuntimePolicy::default();
    let p = plan.fixed_parameter_ids.len();
    let repeats = if cfg!(feature = "memory-benchmark") {
        1
    } else {
        REPEATS
    };

    let (_, dense_closure_peak_bytes) = measure(|| {
        subject_laplace_implicit_function_theorem_closure(&plan, &subject, &policy)
            .expect("dense closure")
    });
    let dense_closure_wall_time_us = time_repeated(
        || {
            subject_laplace_implicit_function_theorem_closure(&plan, &subject, &policy)
                .expect("dense closure");
        },
        repeats,
    );

    let adjoint_gradient_wall_time_us = time_repeated(
        || {
            subject_laplace_implicit_adjoint_gradient(&plan, &subject, &policy)
                .expect("adjoint gradient");
        },
        repeats,
    );

    let (_, operator_construction_peak_bytes) = measure(|| {
        SubjectLaplaceHessianVectorOperator::new(&plan, &subject, &policy, None)
            .expect("operator construction")
    });
    let operator_construction_wall_time_us = time_repeated(
        || {
            SubjectLaplaceHessianVectorOperator::new(&plan, &subject, &policy, None)
                .expect("operator construction");
        },
        repeats,
    );

    let operator =
        SubjectLaplaceHessianVectorOperator::new(&plan, &subject, &policy, None).unwrap();
    let direction: Vec<f64> = (0..p).map(|i| 1.0 + 0.1 * i as f64).collect();
    let (_, operator_apply_peak_bytes) =
        measure(|| operator.apply(&direction).expect("operator apply"));
    let operator_apply_wall_time_us = time_repeated(
        || {
            operator.apply(&direction).expect("operator apply");
        },
        repeats,
    );

    let dense_vs_adjoint_gradient_ratio =
        dense_closure_wall_time_us / adjoint_gradient_wall_time_us;
    let operator_construction_vs_adjoint_gradient_ratio =
        operator_construction_wall_time_us / adjoint_gradient_wall_time_us;
    let crossover_directions = (dense_closure_wall_time_us - operator_construction_wall_time_us)
        / operator_apply_wall_time_us;

    println!(
        "n_states={} n_fixed={p} n_eta={} dense={dense_closure_wall_time_us:.1}us adjoint_grad={adjoint_gradient_wall_time_us:.1}us op_new={operator_construction_wall_time_us:.1}us op_apply={operator_apply_wall_time_us:.1}us crossover_k={crossover_directions:.2}",
        spec.n_states, spec.n_eta
    );

    SweepPoint {
        n_states: spec.n_states,
        n_fixed: p,
        n_eta: spec.n_eta,
        dense_closure_wall_time_us,
        adjoint_gradient_wall_time_us,
        operator_construction_wall_time_us,
        operator_apply_wall_time_us,
        dense_vs_adjoint_gradient_ratio,
        operator_construction_vs_adjoint_gradient_ratio,
        crossover_directions,
        dense_closure_peak_bytes,
        operator_construction_peak_bytes,
        operator_apply_peak_bytes,
    }
}

fn main() {
    // The actual crossover-point measurement: n_fixed grows at n_states=3, n_eta=1 fixed --
    // matches checkpointed_adjoint_benchmark.rs's own "dimension_axis" exactly, so the two
    // reports sit on a directly comparable axis.
    let dimension_points: &[usize] = if cfg!(feature = "memory-benchmark") {
        // A coarser, smaller-dimension subset under the (30-1000x slower) allocator-tracking
        // instrumentation: the timing pass shows the *dense* closure alone costs ~11.6s at
        // n_fixed=24, so instrumented that point could run anywhere from several minutes to
        // multiple hours (`adjoint_gradient_backend_scaling_round2.rs`'s own precedent measured
        // 30-40x at its D=13 tier and disclosed a killed run at D=19) -- stopping at n_fixed=12
        // keeps this pass safely bounded while still spanning a real dimension range.
        &[4, 8, 12]
    } else {
        &[2, 4, 6, 9, 12, 16, 20, 24]
    };
    let mut dimension_axis = Vec::new();
    for &n_fixed in dimension_points {
        let spec = SyntheticChainSpec {
            n_states: 3,
            n_fixed,
            n_eta: 1,
            stiff: false,
        };
        dimension_axis.push(measure_point(spec));
    }

    let report = serde_json::json!({
        "description": "issue #129 research question 3: wall time (and, under the memory-benchmark feature, peak live heap) for SubjectLaplaceHessianVectorOperator's construction and per-direction apply(), against the dense closure (subject_laplace_implicit_function_theorem_closure) and the plain adjoint gradient (subject_laplace_implicit_adjoint_gradient), sweeping n_fixed at n_states=3/n_eta=1 -- the same axis checkpointed_adjoint_benchmark.rs uses.",
        "repeats_per_measurement": if cfg!(feature = "memory-benchmark") { 1 } else { REPEATS },
        "memory_instrumented": cfg!(feature = "memory-benchmark"),
        "dimension_axis_fixed_n_states": dimension_axis,
    });
    let path = if cfg!(feature = "memory-benchmark") {
        "validation/laplace_hessian_vector_spike/reports/laplace_hessian_vector_benchmark_memory.json"
    } else {
        "validation/laplace_hessian_vector_spike/reports/laplace_hessian_vector_benchmark.json"
    };
    fs::create_dir_all("validation/laplace_hessian_vector_spike/reports")
        .expect("create report directory");
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
}
