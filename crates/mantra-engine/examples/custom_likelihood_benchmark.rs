//! Performance benchmark comparing exact forward-mode AD evaluation against finite differences
//! for custom and convenience observation likelihoods.
//!
//! Measures throughput and latency across:
//! 1. Scalar NLL evaluation vs dual numbers (orders 1..2 via SecondOrderDual, orders 1..4 via HigherOrderDual)
//! 2. Exact conditional-mode gradient and Hessian vs finite-difference stencil
//!
//! Run with:
//! `cargo run --release -p mantra-engine --example custom_likelihood_benchmark`

use std::collections::BTreeMap;
use std::fs;
use std::hint::black_box;
use std::time::Instant;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::custom_likelihood::{
    evaluate_custom_nll, evaluate_custom_nll_derivatives, evaluate_custom_nll_dual,
};
use mantra_engine::{
    conditional_nll, conditional_nll_gradient_hessian, evaluate_subject, Prediction,
    PredictionRecordState,
};
use mantra_model::{
    load_model_package, resolve_likelihood, DualNumber, GenericOdeSolverPolicy, HigherOrderDual,
    ObservationLikelihood, ResidualError, RuntimePolicy,
};
use mantra_reference::finite_difference_gradient_hessian;
use mantra_reference::likelihood::reference_custom_higher_order_derivatives;
use mantra_types::SubjectId;

fn seed_higher_order_1d(val: f64) -> HigherOrderDual {
    let mut dual = HigherOrderDual::constant(val, 1);
    dual.d1[0] = 1.0;
    dual
}

fn main() {
    println!("=== MANTRA Custom Likelihood Performance Benchmark ===");

    // -----------------------------------------------------------------------
    // 1. Record-level Microbenchmark
    // -----------------------------------------------------------------------
    let poisson_spec = ObservationLikelihood::Poisson;
    let poisson_compiled =
        resolve_likelihood(&poisson_spec, &BTreeMap::new()).expect("compile poisson likelihood");
    let ResidualError::Custom(ref poisson_custom) = poisson_compiled else {
        panic!("expected Custom residual error");
    };

    let lambda = 3.5;
    let y_obs = 4.0;
    let pred_record = Prediction {
        record_values: Default::default(),
        state: None,
        clocks: None,
        subject: SubjectId("subject-1".to_string()),
        time: 1.0,
        source_row: 1,
        endpoint: 0,
        prediction: lambda,
        record_state: PredictionRecordState::Observed,
        observation: Some(y_obs),
        lloq: None,
        uloq: None,
        exclusion_reason: None,
        lag: None,
        summary: None,
    };

    let warmup = 1_000;
    let iterations = 100_000;

    // Warmup
    for _ in 0..warmup {
        black_box(evaluate_custom_nll(&pred_record, poisson_custom).unwrap());
    }

    // Benchmark scalar NLL
    let start = Instant::now();
    for _ in 0..iterations {
        black_box(evaluate_custom_nll(&pred_record, poisson_custom).unwrap());
    }
    let scalar_elapsed = start.elapsed();
    let scalar_ns_per_eval = scalar_elapsed.as_nanos() as f64 / iterations as f64;

    // Benchmark 2nd-order AD (d1, d2)
    let start = Instant::now();
    for _ in 0..iterations {
        black_box(evaluate_custom_nll_derivatives(&pred_record, poisson_custom).unwrap());
    }
    let second_order_elapsed = start.elapsed();
    let second_order_ns_per_eval = second_order_elapsed.as_nanos() as f64 / iterations as f64;

    // Benchmark 4th-order AD (HigherOrderDual)
    let higher_order_iterations = 20_000;
    let pred_dual = seed_higher_order_1d(lambda);
    let start = Instant::now();
    for _ in 0..higher_order_iterations {
        black_box(evaluate_custom_nll_dual(&pred_record, poisson_custom, &pred_dual, &[]).unwrap());
    }
    let higher_order_elapsed = start.elapsed();
    let higher_order_ns_per_eval =
        higher_order_elapsed.as_nanos() as f64 / higher_order_iterations as f64;

    // Benchmark 4th-order 5-point stencil FD
    let fd_iterations = 20_000;
    let start = Instant::now();
    for _ in 0..fd_iterations {
        black_box(
            reference_custom_higher_order_derivatives(
                &poisson_compiled,
                lambda,
                Some(y_obs),
                mantra_model::CensoringLimits::NONE,
                1e-4,
            )
            .unwrap(),
        );
    }
    let fd_elapsed = start.elapsed();
    let fd_ns_per_eval = fd_elapsed.as_nanos() as f64 / fd_iterations as f64;

    println!("\nRecord-Level Microbenchmarks:");
    println!(
        "  Scalar NLL:            {:.1} ns/eval ({:.1} M evals/sec)",
        scalar_ns_per_eval,
        1000.0 / scalar_ns_per_eval
    );
    println!(
        "  2nd-Order AD (d1, d2): {:.1} ns/eval ({:.1} M evals/sec)",
        second_order_ns_per_eval,
        1000.0 / second_order_ns_per_eval
    );
    println!(
        "  4th-Order AD (d1..d4): {:.1} ns/eval ({:.1} M evals/sec)",
        higher_order_ns_per_eval,
        1000.0 / higher_order_ns_per_eval
    );
    println!(
        "  4th-Order 5-pt FD:     {:.1} ns/eval ({:.1} M evals/sec)",
        fd_ns_per_eval,
        1000.0 / fd_ns_per_eval
    );

    // -----------------------------------------------------------------------
    // 2. Subject Conditional-Mode Gradient & Hessian Benchmark
    // -----------------------------------------------------------------------
    let model_bytes = include_bytes!(
        "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
    );
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");

    let events_bytes = include_bytes!(
        "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.events.json"
    );
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let eval =
        evaluate_subject(&plan, subject, &RuntimePolicy::default()).expect("evaluate subject");
    let eta = eval.eta;

    let sub_iterations = 5_000;

    // Warmup
    for _ in 0..100 {
        black_box(
            conditional_nll_gradient_hessian(
                &plan,
                subject,
                &eta,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap(),
        );
    }

    // Benchmark exact AD gradient + Hessian
    let start = Instant::now();
    for _ in 0..sub_iterations {
        black_box(
            conditional_nll_gradient_hessian(
                &plan,
                subject,
                &eta,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap(),
        );
    }
    let exact_grad_hess_elapsed = start.elapsed();
    let exact_grad_hess_us = exact_grad_hess_elapsed.as_micros() as f64 / sub_iterations as f64;

    // Benchmark finite-difference gradient + Hessian
    let obj = |point: &[f64]| {
        conditional_nll(&plan, subject, point, GenericOdeSolverPolicy::default())
            .map_err(|e| e.to_string())
    };
    let start = Instant::now();
    for _ in 0..sub_iterations {
        black_box(finite_difference_gradient_hessian(&eta, 1e-5, &obj).unwrap());
    }
    let fd_grad_hess_elapsed = start.elapsed();
    let fd_grad_hess_us = fd_grad_hess_elapsed.as_micros() as f64 / sub_iterations as f64;

    let speedup = fd_grad_hess_us / exact_grad_hess_us;

    println!("\nSubject Conditional-Mode Gradient + Hessian:");
    println!(
        "  Exact AD (conditional_nll_gradient_hessian): {:.2} µs/eval",
        exact_grad_hess_us
    );
    println!(
        "  Central Difference (finite_difference_gradient_hessian): {:.2} µs/eval",
        fd_grad_hess_us
    );
    println!("  AD Speedup vs FD: {:.2}x", speedup);

    let report = serde_json::json!({
        "record_microbenchmark": {
            "iterations_scalar": iterations,
            "scalar_ns_per_eval": scalar_ns_per_eval,
            "second_order_ns_per_eval": second_order_ns_per_eval,
            "higher_order_ns_per_eval": higher_order_ns_per_eval,
            "fd_5pt_ns_per_eval": fd_ns_per_eval,
        },
        "subject_gradient_hessian": {
            "iterations": sub_iterations,
            "exact_ad_us_per_eval": exact_grad_hess_us,
            "finite_difference_us_per_eval": fd_grad_hess_us,
            "speedup_ratio": speedup,
        }
    });

    let report_dir = "validation/custom_likelihood/reports";
    fs::create_dir_all(report_dir).expect("create report directory");
    let report_path = format!("{report_dir}/custom_likelihood_benchmark.json");
    fs::write(
        &report_path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("\nWrote report to {report_path}");
}
