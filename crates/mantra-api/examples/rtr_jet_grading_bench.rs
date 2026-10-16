//! Issue #256, gate A step 1: what one `rtr` closure Hessian pays for the log-determinant's second derivative.
//!
//! Usage: rtr_jet_grading_bench MODEL EVENTS [--repeats 5] [--output report.json]
//!
//! The exact `rtr` closure (`laplace_closure_without_omega_reads`) solves one `GradingPolicy::Hessian` fourth-order jet per subject
//! at the conditional mode; the log-determinant *gradient* alone needs the `GradingPolicy::Gradient` third-order jet. This times
//! both per subject at the converged mode (best of --repeats), and the second-order joint pass the closure's base also needs, so the
//! upper bound on what a curvature model without the `d4` / `d2_eta_hat` terms can save per outer iteration is read off directly.
//! It also counts the solves by order that one cold-start closure evaluation makes (mode search plus closure) against the mode search
//! alone, so the solves a closure adds beyond the search (the first-order ones in particular) are attributed to a call site.
//! On-demand only.

use std::fs;
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::covariates::resolve_subject_covariates;
use mantra_engine::telemetry;
use mantra_engine::{
    conditional_nll_gradient_hessian, conditional_nll_joint_higher_order_derivatives,
    conditional_nll_joint_third_order_derivatives, evaluate_population,
};
use mantra_information::subject_laplace_implicit_function_theorem_closure;
use mantra_model::{load_model_package, GradingPolicy, RuntimePolicy};
use serde_json::json;

fn best_of<F: FnMut()>(repeats: usize, mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..repeats {
        let start = Instant::now();
        f();
        best = best.min(start.elapsed().as_secs_f64() * 1e3);
    }
    best
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 2,
        "usage: rtr_jet_grading_bench MODEL EVENTS [--repeats N] [--output FILE]"
    );
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
    };
    let repeats: usize = flag("--repeats").map_or(5, |v| v.parse().expect("--repeats"));

    let plan = load_model_package(&fs::read(&args[0]).expect("read model"))
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let document = load_event_document(&fs::read(&args[1]).expect("read events"))
        .expect("load events")
        .document;
    let population = compile_event_document(&document).expect("compile events");
    // The study measures the integrator, also on a model proved affine in its state (issue #139).
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.backend = mantra_model::GenericOdeBackendChoice::Integrator;
    let evaluation = evaluate_population(&plan, &population, &policy).expect("evaluate population");

    // Solves by order: the mode search alone (`evaluate_population`, run once per subject here) against the full closure.
    let counts = |recorder: &telemetry::Recorder| -> Vec<(String, u64)> {
        recorder
            .snapshot()
            .by_order
            .iter()
            .map(|o| (o.order.to_string(), o.solves))
            .collect()
    };
    let search = telemetry::Recorder::new();
    search.run(|| {
        evaluate_population(&plan, &population, &policy).expect("evaluate population");
    });
    let search_counts = counts(&search);
    let closure = telemetry::Recorder::new();
    closure.run(|| {
        for subject in &population.subjects {
            subject_laplace_implicit_function_theorem_closure(&plan, subject, &policy)
                .expect("closure");
        }
    });
    let closure_counts = counts(&closure);

    let mut rows = Vec::new();
    for (subject, evaluated) in population.subjects.iter().zip(&evaluation.subjects) {
        let subject_plan = plan
            .with_covariates(&resolve_subject_covariates(subject))
            .expect("bind subject covariates");
        let eta = &evaluated.eta;
        let second = best_of(repeats, || {
            conditional_nll_gradient_hessian(
                &subject_plan,
                subject,
                eta,
                policy.generic_ode_solver,
            )
            .expect("second order");
        });
        let gradient_graded = best_of(repeats, || {
            conditional_nll_joint_third_order_derivatives(
                &subject_plan,
                subject,
                eta,
                GradingPolicy::Gradient,
                policy.generic_ode_solver,
            )
            .expect("gradient-graded third order");
        });
        let hessian_graded = best_of(repeats, || {
            conditional_nll_joint_higher_order_derivatives(
                &subject_plan,
                subject,
                eta,
                GradingPolicy::Hessian,
                policy.generic_ode_solver,
            )
            .expect("hessian-graded fourth order");
        });
        rows.push(json!({
            "subject": evaluated.subject,
            "second_order_ms": second,
            "gradient_graded_third_order_ms": gradient_graded,
            "hessian_graded_fourth_order_ms": hessian_graded,
        }));
    }
    let total = |key: &str| -> f64 { rows.iter().map(|r| r[key].as_f64().unwrap()).sum() };
    let report = json!({
        "subjects": rows.len(),
        "repeats": repeats,
        "total_second_order_ms": total("second_order_ms"),
        "total_gradient_graded_third_order_ms": total("gradient_graded_third_order_ms"),
        "total_hessian_graded_fourth_order_ms": total("hessian_graded_fourth_order_ms"),
        "mode_search_solves_by_order": search_counts,
        "search_plus_closure_solves_by_order": closure_counts,
        "rows": rows,
    });
    let text = serde_json::to_string_pretty(&report).unwrap();
    match flag("--output") {
        Some(path) => fs::write(path, text).expect("write report"),
        None => println!("{text}"),
    }
}
