//! Step-size error grid for the conditional-mode objective's exact gradient/Hessian
//! (`conditional_nll_gradient_hessian`) against the independent finite-difference oracle in
//! `mantra-reference`, for `validation/derivatives/`.
//!
//! Run with `cargo run --release -p mantra-engine --example derivative_step_size_grid` and
//! commit the regenerated `validation/derivatives/reports/conditional_mode_step_size_grid.json`
//! whenever the underlying algorithms change enough to move the numbers.

use std::fs;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::{conditional_nll, conditional_nll_gradient_hessian, evaluate_subject};
use mantra_model::{load_model_package, GenericOdeSolverPolicy, RuntimePolicy};

fn main() {
    let model_bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");

    let events_bytes = include_bytes!("../../../fixtures/one_compartment_oral.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    // A representative, non-degenerate eta point: the actual conditional mode for this subject,
    // not eta=0 (which would leave several second-order terms accidentally near zero).
    let evaluation = evaluate_subject(&plan, subject, &RuntimePolicy::default())
        .expect("evaluate subject conditional mode");
    let eta = evaluation.eta;

    let (_, exact_gradient, exact_hessian) =
        conditional_nll_gradient_hessian(&plan, subject, &eta, GenericOdeSolverPolicy::default())
            .expect("exact conditional-mode gradient/Hessian");

    let objective = |value: &[f64]| {
        conditional_nll(&plan, subject, value, GenericOdeSolverPolicy::default())
            .map_err(|error| error.to_string())
    };

    let steps = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8];
    let mut rows = Vec::new();
    for &step in &steps {
        let (fd_gradient, fd_hessian) =
            mantra_reference::finite_difference_gradient_hessian(&eta, step, &objective)
                .expect("finite-difference oracle");
        let gradient_max_abs_error = exact_gradient
            .iter()
            .zip(&fd_gradient)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let hessian_max_abs_error = exact_hessian
            .iter()
            .flatten()
            .zip(fd_hessian.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "step={step:e} gradient_max_abs_error={gradient_max_abs_error:e} hessian_max_abs_error={hessian_max_abs_error:e}"
        );
        rows.push(serde_json::json!({
            "step": step,
            "gradient_max_abs_error": gradient_max_abs_error,
            "hessian_max_abs_error": hessian_max_abs_error,
        }));
    }

    let report = serde_json::json!({
        "description": "Step-size error grid: exact conditional-mode gradient/Hessian (conditional_nll_gradient_hessian, step-independent) vs. the independent central-difference oracle (mantra_reference::finite_difference_gradient_hessian) at each step, for fixtures/one_compartment_oral.model.json's first subject at its converged conditional mode.",
        "fixture": "fixtures/one_compartment_oral.model.json + fixtures/one_compartment_oral.events.json",
        "eta": eta,
        "rows": rows,
    });
    let path = "validation/derivatives/reports/conditional_mode_step_size_grid.json";
    fs::create_dir_all("validation/derivatives/reports").expect("create report directory");
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
}
