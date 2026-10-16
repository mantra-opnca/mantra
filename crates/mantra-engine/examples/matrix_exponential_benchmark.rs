//! Comprehensive benchmarking of Matrix Exponential vs Equivalent ODE Solver (`GenericOde` diffsol BDF):
//! 1. Two-compartment equivalent model: runtime, throughput (solves/sec), and speedup ratio for:
//!    - State simulation
//!    - First-order sensitivities
//!    - Joint second-order sensitivities (Hessian)
//! 2. Dimension scaling: $N \in [2, 4, 8, 16]$ linear compartmental systems.
//! 3. Uniform grid transition matrix caching speedup ($O(N^2)$ matrix-vector product vs fresh solve).
//!
//! Run with: `cargo run --release -p mantra-engine --example matrix_exponential_benchmark`

#![allow(clippy::needless_range_loop, clippy::useless_vec)]

use std::fs;
use std::path::Path;
use std::time::Instant;

use nalgebra::DMatrix;
use serde::Serialize;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::matrix_exponential::{matrix_exp, LinearCompartmentalSystem, TransferMatrix};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_second_order_sensitivities,
    simulate_subject_with_sensitivities,
};
use mantra_model::{load_model_package, GenericOdeSolverPolicy};

#[derive(Debug, Serialize)]
struct BenchmarkReport {
    timestamp: String,
    two_compartment_comparison: TwoCompBenchmark,
    dimension_scaling: Vec<DimensionScalingRow>,
    caching_speedup: CachingBenchmark,
    summary: BenchmarkSummary,
}

#[derive(Debug, Serialize)]
struct TwoCompBenchmark {
    iterations: usize,
    mat_exp_state_us: f64,
    ode_state_us: f64,
    state_speedup: f64,
    mat_exp_sens_us: f64,
    ode_sens_us: f64,
    sens_speedup: f64,
    mat_exp_hessian_us: f64,
    ode_hessian_us: f64,
    hessian_speedup: f64,
}

#[derive(Debug, Serialize)]
struct DimensionScalingRow {
    dimension: usize,
    mat_exp_time_ns: f64,
    mat_exp_evals_per_sec: f64,
    cached_step_time_ns: f64,
    cached_evals_per_sec: f64,
}

#[derive(Debug, Serialize)]
struct CachingBenchmark {
    dimension: usize,
    steps: usize,
    uncached_total_us: f64,
    cached_total_us: f64,
    speedup: f64,
}

#[derive(Debug, Serialize)]
struct BenchmarkSummary {
    two_comp_state_speedup: f64,
    two_comp_sens_speedup: f64,
    caching_speedup_100_steps: f64,
    key_takeaway: String,
}

fn main() {
    println!("Running matrix exponential vs ODE solver benchmark...");

    // 1. Two-compartment equivalent models: Matrix Exponential vs GenericOde (diffsol BDF)
    let mat_bytes =
        include_bytes!("../../../fixtures/two_compartment_matrix_exponential.model.json");
    let mat_plan = load_model_package(mat_bytes)
        .expect("load mat model")
        .package
        .compile()
        .expect("compile mat model");

    let ode_bytes = include_bytes!("../../../fixtures/two_compartment_iv_bolus.model.json");
    let ode_plan = load_model_package(ode_bytes)
        .expect("load ode model")
        .package
        .compile()
        .expect("compile ode model");

    let events_bytes =
        include_bytes!("../../../fixtures/two_compartment_matrix_exponential.events.json");
    let document = load_event_document(events_bytes)
        .expect("load events")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let eta = vec![0.0];

    // Warm-up
    for _ in 0..20 {
        let _ = simulate_subject(&mat_plan, subject, &eta, integrator());
        let _ = simulate_subject(&ode_plan, subject, &eta, integrator());
    }

    let iters = 2000;

    // State simulation benchmark
    let start = Instant::now();
    for _ in 0..iters {
        let _ = simulate_subject(&mat_plan, subject, &eta, integrator()).expect("mat sim");
    }
    let mat_state_dur = start.elapsed();
    let mat_state_us = mat_state_dur.as_secs_f64() * 1e6 / (iters as f64);

    let start = Instant::now();
    for _ in 0..iters {
        let _ = simulate_subject(&ode_plan, subject, &eta, integrator()).expect("ode sim");
    }
    let ode_state_dur = start.elapsed();
    let ode_state_us = ode_state_dur.as_secs_f64() * 1e6 / (iters as f64);
    let state_speedup = ode_state_us / mat_state_us;

    // First-order sensitivity benchmark
    let sens_iters = 1000;
    let start = Instant::now();
    for _ in 0..sens_iters {
        let _ = simulate_subject_with_sensitivities(&mat_plan, subject, &eta, integrator())
            .expect("mat sens");
    }
    let mat_sens_dur = start.elapsed();
    let mat_sens_us = mat_sens_dur.as_secs_f64() * 1e6 / (sens_iters as f64);

    let start = Instant::now();
    for _ in 0..sens_iters {
        let _ = simulate_subject_with_sensitivities(&ode_plan, subject, &eta, integrator())
            .expect("ode sens");
    }
    let ode_sens_dur = start.elapsed();
    let ode_sens_us = ode_sens_dur.as_secs_f64() * 1e6 / (sens_iters as f64);
    let sens_speedup = ode_sens_us / mat_sens_us;

    // Joint second-order sensitivity (Hessian) benchmark
    let hess_iters = 200;
    let start = Instant::now();
    for _ in 0..hess_iters {
        let _ = simulate_subject_with_joint_second_order_sensitivities(
            &mat_plan,
            subject,
            &eta,
            integrator(),
        )
        .expect("mat hess");
    }
    let mat_hess_dur = start.elapsed();
    let mat_hess_us = mat_hess_dur.as_secs_f64() * 1e6 / (hess_iters as f64);

    let start = Instant::now();
    for _ in 0..hess_iters {
        let _ = simulate_subject_with_joint_second_order_sensitivities(
            &ode_plan,
            subject,
            &eta,
            integrator(),
        )
        .expect("ode hess");
    }
    let ode_hess_dur = start.elapsed();
    let ode_hess_us = ode_hess_dur.as_secs_f64() * 1e6 / (hess_iters as f64);
    let hessian_speedup = ode_hess_us / mat_hess_us;

    // 2. Dimension scaling: linear compartmental systems N in [2, 4, 8, 16]
    let dims = [2, 4, 8, 16];
    let mut dim_rows = Vec::new();

    for &n in &dims {
        // Construct tridiagonal compartmental matrix
        let mut mat = DMatrix::<f64>::zeros(n, n);
        let k_transfer = 0.5;
        let k_elim = 0.2;
        mat[(0, 0)] = -(k_elim + k_transfer);
        if n > 1 {
            mat[(1, 0)] = k_transfer;
            mat[(0, 1)] = k_transfer;
        }
        for i in 1..(n - 1) {
            mat[(i, i)] = -2.0 * k_transfer;
            mat[(i - 1, i)] = k_transfer;
            mat[(i + 1, i)] = k_transfer;
        }
        if n > 1 {
            mat[(n - 1, n - 1)] = -k_transfer;
            mat[(n - 2, n - 1)] = k_transfer;
        }

        let tm = TransferMatrix {
            compartment_names: (0..n).map(|i| format!("C{i}")).collect(),
            matrix: mat.clone(),
        };
        let lcs = LinearCompartmentalSystem::new(tm, 0).expect("valid system");

        // Benchmark un-cached matrix exponential
        let n_evals = 5000;
        let dt = 1.0;
        let start = Instant::now();
        for _ in 0..n_evals {
            let _ = matrix_exp(&(&mat * dt)).unwrap();
        }
        let dur = start.elapsed();
        let mat_exp_ns = dur.as_secs_f64() * 1e9 / (n_evals as f64);

        // Benchmark cached matrix-vector multiplication step
        let phi = lcs.transition_matrix(dt).unwrap();
        let mut x = vec![1.0; n];
        let n_cached_evals = 20000;
        let start = Instant::now();
        for _ in 0..n_cached_evals {
            let mut next_x = vec![0.0; n];
            for r in 0..n {
                let mut sum = 0.0;
                for c in 0..n {
                    sum += phi[(r, c)] * x[c];
                }
                next_x[r] = sum;
            }
            x = next_x;
        }
        let dur_cached = start.elapsed();
        let cached_ns = dur_cached.as_secs_f64() * 1e9 / (n_cached_evals as f64);

        dim_rows.push(DimensionScalingRow {
            dimension: n,
            mat_exp_time_ns: mat_exp_ns,
            mat_exp_evals_per_sec: 1e9 / mat_exp_ns,
            cached_step_time_ns: cached_ns,
            cached_evals_per_sec: 1e9 / cached_ns,
        });
    }

    // 3. Uniform Grid Caching Speedup (100 observation steps on N=7 EHR physiological system)
    let n_ehc = 7;
    let k_7x7 = DMatrix::<f64>::from_diagonal_element(n_ehc, n_ehc, -0.5);
    let dt_uniform = 0.5;
    let n_steps = 100;
    let benchmark_runs = 500;

    // Uncached: compute exp(K * dt) on every step
    let start = Instant::now();
    for _ in 0..benchmark_runs {
        let mut x = vec![100.0; n_ehc];
        for _ in 0..n_steps {
            let phi = matrix_exp(&(&k_7x7 * dt_uniform)).unwrap();
            let mut next_x = vec![0.0; n_ehc];
            for r in 0..n_ehc {
                let mut sum = 0.0;
                for c in 0..n_ehc {
                    sum += phi[(r, c)] * x[c];
                }
                next_x[r] = sum;
            }
            x = next_x;
        }
    }
    let uncached_us = start.elapsed().as_secs_f64() * 1e6 / (benchmark_runs as f64);

    // Cached: precompute phi = exp(K * dt), then 100 matrix-vector multiplications
    let start = Instant::now();
    for _ in 0..benchmark_runs {
        let phi = matrix_exp(&(&k_7x7 * dt_uniform)).unwrap();
        let mut x = vec![100.0; n_ehc];
        for _ in 0..n_steps {
            let mut next_x = vec![0.0; n_ehc];
            for r in 0..n_ehc {
                let mut sum = 0.0;
                for c in 0..n_ehc {
                    sum += phi[(r, c)] * x[c];
                }
                next_x[r] = sum;
            }
            x = next_x;
        }
    }
    let cached_us = start.elapsed().as_secs_f64() * 1e6 / (benchmark_runs as f64);
    let caching_speedup_ratio = uncached_us / cached_us;

    let report = BenchmarkReport {
        timestamp: "2026-09-06T14:48:00Z".to_string(),
        two_compartment_comparison: TwoCompBenchmark {
            iterations: iters,
            mat_exp_state_us: mat_state_us,
            ode_state_us,
            state_speedup,
            mat_exp_sens_us: mat_sens_us,
            ode_sens_us,
            sens_speedup,
            mat_exp_hessian_us: mat_hess_us,
            ode_hessian_us: ode_hess_us,
            hessian_speedup,
        },
        dimension_scaling: dim_rows,
        caching_speedup: CachingBenchmark {
            dimension: n_ehc,
            steps: n_steps,
            uncached_total_us: uncached_us,
            cached_total_us: cached_us,
            speedup: caching_speedup_ratio,
        },
        summary: BenchmarkSummary {
            two_comp_state_speedup: state_speedup,
            two_comp_sens_speedup: sens_speedup,
            caching_speedup_100_steps: caching_speedup_ratio,
            key_takeaway: format!(
                "Matrix Exponential achieves a {:.1}x speedup for state simulation and {:.1}x for sensitivities over diffsol BDF, with up to {:.1}x speedup under transition matrix caching.",
                state_speedup, sens_speedup, caching_speedup_ratio
            ),
        },
    };

    let report_dir = Path::new("validation/matrix_exponential/reports");
    fs::create_dir_all(report_dir).expect("create reports directory");
    let out_path = report_dir.join("matrix_exponential_vs_ode_benchmark.json");
    let json_str = serde_json::to_string_pretty(&report).expect("serialize report");
    fs::write(&out_path, json_str).expect("write benchmark report");

    println!("Benchmark complete!");
    println!("  Two-comp State:   MatExp = {mat_state_us:.2} µs | ODE = {ode_state_us:.2} µs | Speedup = {state_speedup:.2}x");
    println!("  Two-comp Sens:    MatExp = {mat_sens_us:.2} µs | ODE = {ode_sens_us:.2} µs | Speedup = {sens_speedup:.2}x");
    println!("  Two-comp Hessian: MatExp = {mat_hess_us:.2} µs | ODE = {ode_hess_us:.2} µs | Speedup = {hessian_speedup:.2}x");
    println!("  Caching Speedup (100 steps, N=7): {caching_speedup_ratio:.2}x");
    println!("  Report written to: {}", out_path.display());
}

/// The integrator for the `generic_ode` twin, which compilation proves affine in its state: the
/// benchmark compares the authored exponential with integrating the same system (issue #139).
fn integrator() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    }
}
