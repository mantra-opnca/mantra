//! Step-size error grid for custom and convenience likelihood formulations against independent
//! finite-difference oracles in `mantra-reference`.
//!
//! Evaluates central-difference approximation errors across step sizes $h \in [10^{-2}, \dots, 10^{-8}]$:
//! 1. Record-level higher-order derivatives (orders 1..4) for Poisson likelihood
//! 2. Subject-level conditional-mode gradient and Hessian on `one_compartment_poisson`
//!
//! Demonstrates the characteristic $O(h^2)$ truncation convergence transitioning to roundoff noise,
//! verifying that production forward-mode AD achieves exact step-independent derivatives.
//!
//! Run with:
//! `cargo run --release -p mantra-engine --example custom_likelihood_step_size_grid`

use std::collections::BTreeMap;
use std::fs;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::custom_likelihood::{evaluate_custom_nll_derivatives, evaluate_custom_nll_dual};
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
    println!("=== MANTRA Custom Likelihood Step-Size Error Grid ===");

    // -----------------------------------------------------------------------
    // 1. Record-Level Higher-Order Derivatives Step-Size Grid (Poisson)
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

    // Exact AD derivatives
    let (_, exact_d1, exact_d2) = evaluate_custom_nll_derivatives(&pred_record, poisson_custom)
        .expect("exact 1st and 2nd derivatives");
    let pred_dual = seed_higher_order_1d(lambda);
    let ad_dual = evaluate_custom_nll_dual(&pred_record, poisson_custom, &pred_dual, &[])
        .expect("exact higher order dual");
    let exact_d3 = ad_dual.d3[[0, 0, 0]];
    let exact_d4 = ad_dual.d4[[0, 0, 0, 0]];

    let steps = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8];
    let mut record_rows = Vec::new();

    println!("\nRecord-level derivative errors vs FD step size (Poisson lambda=3.5, y=4.0):");
    for &step in &steps {
        let (_, fd_d1, fd_d2, fd_d3, fd_d4) = reference_custom_higher_order_derivatives(
            &poisson_compiled,
            lambda,
            Some(y_obs),
            mantra_model::CensoringLimits::NONE,
            step,
        )
        .expect("fd derivatives");

        let err_d1 = (exact_d1 - fd_d1).abs();
        let err_d2 = (exact_d2 - fd_d2).abs();
        let err_d3 = (exact_d3 - fd_d3).abs();
        let err_d4 = (exact_d4 - fd_d4).abs();

        println!(
            "  h={step:e} | d1_err={err_d1:e} | d2_err={err_d2:e} | d3_err={err_d3:e} | d4_err={err_d4:e}"
        );

        record_rows.push(serde_json::json!({
            "step": step,
            "d1_abs_error": err_d1,
            "d2_abs_error": err_d2,
            "d3_abs_error": err_d3,
            "d4_abs_error": err_d4,
        }));
    }

    // -----------------------------------------------------------------------
    // 2. Population Conditional-Mode Gradient and Hessian Step-Size Grid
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

    let (_, exact_gradient, exact_hessian) =
        conditional_nll_gradient_hessian(&plan, subject, &eta, GenericOdeSolverPolicy::default())
            .expect("exact conditional-mode gradient and hessian");

    let obj = |point: &[f64]| {
        conditional_nll(&plan, subject, point, GenericOdeSolverPolicy::default())
            .map_err(|e| e.to_string())
    };

    let mut subject_rows = Vec::new();
    println!("\nSubject conditional-mode gradient/Hessian errors vs FD step size:");
    for &step in &steps {
        let (fd_grad, fd_hess) =
            finite_difference_gradient_hessian(&eta, step, &obj).expect("finite-difference oracle");

        let grad_max_err = exact_gradient
            .iter()
            .zip(&fd_grad)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        let hess_max_err = exact_hessian
            .iter()
            .flatten()
            .zip(fd_hess.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        println!("  h={step:e} | grad_max_err={grad_max_err:e} | hess_max_err={hess_max_err:e}");

        subject_rows.push(serde_json::json!({
            "step": step,
            "gradient_max_abs_error": grad_max_err,
            "hessian_max_abs_error": hess_max_err,
        }));
    }

    let report = serde_json::json!({
        "description": "Step-size error grid: exact custom/convenience AD derivatives vs independent central-difference oracles",
        "record_higher_order": {
            "likelihood": "poisson",
            "lambda": lambda,
            "y": y_obs,
            "exact_derivatives": {
                "d1": exact_d1,
                "d2": exact_d2,
                "d3": exact_d3,
                "d4": exact_d4,
            },
            "rows": record_rows,
        },
        "subject_conditional_mode": {
            "fixture": "one_compartment_poisson",
            "eta": eta,
            "rows": subject_rows,
        }
    });

    let report_dir = "validation/custom_likelihood/reports";
    fs::create_dir_all(report_dir).expect("create report directory");
    let report_path = format!("{report_dir}/custom_likelihood_step_size_grid.json");
    fs::write(
        &report_path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("\nWrote report to {report_path}");
}
