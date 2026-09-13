//! Issue #153 research question 4: measured wall-time (and peak-memory) crossover for
//! `SubjectLaplaceHessianVectorOperator::apply_joint` — the exact matrix-free Hessian-vector
//! product over the full joint `[fixed_log; residual_log; omega_log_cholesky]` coordinate —
//! against `subject_laplace_implicit_function_theorem_closure` (the dense closure it would replace
//! as RTR's per-iterate curvature source), sweeping the fixed-effect count `p`, the eta count `q`
//! (Omega log-Cholesky dimension `m = q(q+1)/2`), and the residual count `r` **independently**.
//!
//! Uses `support::synthetic_generic_ode`'s chain family on the same `n_states=3` axis
//! `laplace_hessian_vector_benchmark.rs` (issue #129 research question 3) uses, so the `p` axis
//! here is directly comparable with that report. The `r` axis uses the support module's
//! `SyntheticResidual::PowerSumVariance` custom likelihood (the built-in likelihoods top out at
//! `r = 2`).
//!
//! Per point: dense closure, plain adjoint gradient, operator construction (`new`), and one
//! `apply_joint` along (a) a direction mixing every block, (b) a pure-Omega direction, (c) a
//! pure-residual direction, plus (d) the fixed-block `apply` for reference. Two crossover readings:
//! - `crossover_directions = (dense - new) / apply_joint_mixed`: how many joint Hessian-vector
//!   products fit in one dense closure's cost.
//! - `rtr_tcg_iterations_before_dense_wins = crossover_directions - 2`: RTR's
//!   `fit_rtr` spends one action on `curvature_disagreement_ratio` and one on the predicted
//!   reduction on top of one per Steihaug-Toint tCG iteration, so this is the tCG iteration budget
//!   per outer iterate below which the matrix-free action is cheaper than today's
//!   `DenseHessianAction` (production wiring itself is issue #152).
//!
//! Run with `cargo run --release -p mantra-fit --example laplace_joint_hessian_vector_benchmark`
//! (wall time) or add `--features memory-benchmark` (peak live heap, at a coarser subset of
//! points). Commit the regenerated reports under
//! `validation/laplace_joint_hessian_vector_spike/reports/`.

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
use synthetic_generic_ode::{
    synthetic_chain_model_with_residual, synthetic_chain_subject, SyntheticChainSpec,
    SyntheticResidual,
};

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

// Same convention as `laplace_hessian_vector_benchmark.rs`: few repeats because the dense
// closure's own cost is exactly the steep growth being measured; 1 under memory instrumentation.
const REPEATS: usize = 5;

#[derive(Serialize)]
struct SweepPoint {
    n_states: usize,
    n_fixed: usize,
    n_eta: usize,
    omega_coordinates: usize,
    n_residual: usize,
    joint_dimension: usize,
    residual_family: String,
    dense_closure_wall_time_us: f64,
    adjoint_gradient_wall_time_us: f64,
    operator_construction_wall_time_us: f64,
    apply_joint_mixed_wall_time_us: f64,
    apply_joint_omega_only_wall_time_us: f64,
    apply_joint_residual_only_wall_time_us: f64,
    apply_fixed_block_wall_time_us: f64,
    /// `(dense - construction) / apply_joint_mixed`. Negative means construction alone already
    /// exceeds the dense closure.
    crossover_directions: f64,
    /// `crossover_directions - 2` (see the module doc).
    rtr_tcg_iterations_before_dense_wins: f64,
    /// `d = p + r + m`: the number of joint applies `to_explicit_matrix` would need — the
    /// break-even for reconstructing the *whole* dense Hessian matrix-free, and the worst-case
    /// (unpreconditioned, exact-arithmetic) tCG iteration count.
    dense_reconstruction_vs_dense_ratio: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    dense_closure_peak_bytes: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    operator_construction_peak_bytes: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    apply_joint_mixed_peak_bytes: Option<serde_json::Value>,
}

fn time_repeated<F: FnMut()>(mut f: F, repeats: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..repeats {
        f();
    }
    start.elapsed().as_secs_f64() * 1e6 / repeats as f64
}

fn measure_point(spec: SyntheticChainSpec, residual: SyntheticResidual) -> SweepPoint {
    let plan = synthetic_chain_model_with_residual(spec, residual);
    let subject = synthetic_chain_subject(100.0, &[0.5, 1.0, 2.0, 4.0, 8.0]);
    let policy = RuntimePolicy::default();
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let q = plan.eta_dimension();
    let m = q * (q + 1) / 2;
    let d = p + r + m;
    let repeats = if cfg!(feature = "memory-benchmark") {
        1
    } else {
        REPEATS
    };

    let (dense, dense_closure_peak_bytes) = measure(|| {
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
    let (operator, operator_construction_peak_bytes) = measure(|| {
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

    let mixed: Vec<f64> = (0..d).map(|i| 1.0 + 0.1 * i as f64).collect();
    let mut omega_only = vec![0.0; d];
    for (i, value) in omega_only[p + r..].iter_mut().enumerate() {
        *value = 1.0 + 0.1 * i as f64;
    }
    let mut residual_only = vec![0.0; d];
    for (i, value) in residual_only[p..p + r].iter_mut().enumerate() {
        *value = 1.0 + 0.1 * i as f64;
    }
    let fixed_only: Vec<f64> = (0..p).map(|i| 1.0 + 0.1 * i as f64).collect();

    // Guard the benchmark against timing a wrong answer: the mixed action must match the dense
    // closure's own matrix-vector product (tolerance matches the unit test's generic_ode gate).
    let got = operator.apply_joint(&mixed).expect("apply_joint");
    for (c, (value, row)) in got.iter().zip(&dense.hessian).enumerate() {
        let expected: f64 = row.iter().zip(&mixed).map(|(h, w)| h * w).sum();
        assert!(
            (value - expected).abs() < 1e-5 * expected.abs().max(1.0),
            "p={p} q={q} r={r} row {c}: apply_joint={value}, dense={expected}"
        );
    }

    let (_, apply_joint_mixed_peak_bytes) =
        measure(|| operator.apply_joint(&mixed).expect("apply_joint"));
    let apply_joint_mixed_wall_time_us = time_repeated(
        || {
            operator.apply_joint(&mixed).expect("apply_joint");
        },
        repeats,
    );
    let apply_joint_omega_only_wall_time_us = time_repeated(
        || {
            operator.apply_joint(&omega_only).expect("apply_joint");
        },
        repeats,
    );
    let apply_joint_residual_only_wall_time_us = time_repeated(
        || {
            operator.apply_joint(&residual_only).expect("apply_joint");
        },
        repeats,
    );
    let apply_fixed_block_wall_time_us = time_repeated(
        || {
            operator.apply(&fixed_only).expect("apply");
        },
        repeats,
    );

    let crossover_directions = (dense_closure_wall_time_us - operator_construction_wall_time_us)
        / apply_joint_mixed_wall_time_us;
    let dense_reconstruction_vs_dense_ratio = (operator_construction_wall_time_us
        + d as f64 * apply_joint_mixed_wall_time_us)
        / dense_closure_wall_time_us;
    let residual_family = match residual {
        SyntheticResidual::Additive => "additive_normal".to_string(),
        SyntheticResidual::PowerSumVariance(_) => "custom_power_sum_variance".to_string(),
    };

    println!(
        "p={p} q={q} (m={m}) r={r} d={d} dense={dense_closure_wall_time_us:.0}us adj={adjoint_gradient_wall_time_us:.0}us new={operator_construction_wall_time_us:.0}us joint={apply_joint_mixed_wall_time_us:.0}us omega={apply_joint_omega_only_wall_time_us:.0}us resid={apply_joint_residual_only_wall_time_us:.0}us fixed={apply_fixed_block_wall_time_us:.0}us crossover_k={crossover_directions:.2}"
    );

    SweepPoint {
        n_states: spec.n_states,
        n_fixed: p,
        n_eta: q,
        omega_coordinates: m,
        n_residual: r,
        joint_dimension: d,
        residual_family,
        dense_closure_wall_time_us,
        adjoint_gradient_wall_time_us,
        operator_construction_wall_time_us,
        apply_joint_mixed_wall_time_us,
        apply_joint_omega_only_wall_time_us,
        apply_joint_residual_only_wall_time_us,
        apply_fixed_block_wall_time_us,
        crossover_directions,
        rtr_tcg_iterations_before_dense_wins: crossover_directions - 2.0,
        dense_reconstruction_vs_dense_ratio,
        dense_closure_peak_bytes,
        operator_construction_peak_bytes,
        apply_joint_mixed_peak_bytes,
    }
}

fn spec(n_fixed: usize, n_eta: usize) -> SyntheticChainSpec {
    SyntheticChainSpec {
        n_states: 3,
        n_fixed,
        n_eta,
        stiff: false,
    }
}

fn main() {
    let memory = cfg!(feature = "memory-benchmark");
    // Coarser subsets under the (30-1000x slower) allocator instrumentation, following
    // `laplace_hessian_vector_benchmark.rs`'s own tier cut.
    let fixed_points: &[usize] = if memory {
        &[4, 8, 12]
    } else {
        &[2, 4, 6, 9, 12, 16, 20, 24]
    };
    let eta_points: &[usize] = if memory { &[1, 2, 3] } else { &[1, 2, 3, 4, 6] };
    let residual_points: &[usize] = if memory { &[1, 4] } else { &[1, 2, 4, 8] };
    let eta_axis_fixed = 8;
    let residual_axis_fixed = 8;

    let residual_axis: Vec<SweepPoint> = residual_points
        .iter()
        .map(|&n_residual| {
            measure_point(
                spec(residual_axis_fixed, 1),
                SyntheticResidual::PowerSumVariance(n_residual),
            )
        })
        .collect();
    let fixed_axis: Vec<SweepPoint> = fixed_points
        .iter()
        .map(|&n_fixed| measure_point(spec(n_fixed, 1), SyntheticResidual::Additive))
        .collect();
    let eta_axis: Vec<SweepPoint> = eta_points
        .iter()
        .map(|&n_eta| measure_point(spec(eta_axis_fixed, n_eta), SyntheticResidual::Additive))
        .collect();
    // One combined corner at the top of every axis this pass covers.
    let corner: Vec<SweepPoint> = if memory {
        Vec::new()
    } else {
        vec![measure_point(
            spec(24, 4),
            SyntheticResidual::PowerSumVariance(4),
        )]
    };

    let report = serde_json::json!({
        "description": "issue #153 research question 4: wall time (and, under the memory-benchmark feature, peak live heap) for SubjectLaplaceHessianVectorOperator's construction and joint-coordinate apply_joint(), against the dense closure (subject_laplace_implicit_function_theorem_closure) and the plain adjoint gradient, sweeping n_fixed (n_eta=1, additive residual), n_eta (n_fixed=8, additive residual), and n_residual (n_fixed=8, n_eta=1, custom power-sum-variance likelihood) independently at n_states=3, plus one combined corner.",
        "repeats_per_measurement": if memory { 1 } else { REPEATS },
        "memory_instrumented": memory,
        "fixed_axis": fixed_axis,
        "eta_axis_n_fixed": eta_axis_fixed,
        "eta_axis": eta_axis,
        "residual_axis_n_fixed": residual_axis_fixed,
        "residual_axis": residual_axis,
        "corner": corner,
    });
    let directory = "validation/laplace_joint_hessian_vector_spike/reports";
    let path = if memory {
        format!("{directory}/laplace_joint_hessian_vector_benchmark_memory.json")
    } else {
        format!("{directory}/laplace_joint_hessian_vector_benchmark.json")
    };
    fs::create_dir_all(directory).expect("create report directory");
    fs::write(
        &path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
}
