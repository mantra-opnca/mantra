//! Issue #251: accuracy and cost of every `generic_ode` stepper at every derivative order.
//!
//! `generic_ode_stepper_grid MODEL EVENTS ARMS [REPEATS]` runs, for each arm `METHOD:RTOL[:ATOL]` in the
//! comma-separated `ARMS` (for example `bdf:1e-8,tsit45:1e-8`) and each subject, the four raw
//! derivative-order solves at the eta declared by the model (zero) and prints one JSON document:
//!
//! - `value_only`: `simulate_subject` predictions;
//! - `first_order`: `simulate_subject_with_sensitivities` predictions and joint gradient;
//! - `second_order`: `simulate_subject_with_joint_second_order_sensitivities` predictions, gradient and
//!   Hessian in the joint `[fixed_log; eta]` coordinate;
//! - `higher_order`: `simulate_subject_with_joint_higher_order_sensitivities` predictions, gradient and
//!   Hessian from the third/fourth-order carrier (the same jet that feeds the Laplace log-determinant).
//!
//! One stepper is applied at all four orders per arm, so each order's numbers are that stepper's own.
//! A failed solve is a result (`ok: false` plus the error), never a harness error. The scoring against an
//! independent oracle lives in `validation/scripts/generic_ode_stepper_grid.py`; this binary shares no
//! scientific code with it and prints raw numbers only.
//!
//! Run with: `cargo run --release -p mantra-api --example generic_ode_stepper_grid -- MODEL EVENTS ARMS`

use std::fs;
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities, simulate_subject_with_sensitivities,
    telemetry,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, GenericOdeTolerances, GradingPolicy,
};
use serde_json::{json, Value};

fn parse_method(name: &str) -> GenericOdeSolverMethod {
    match name {
        "bdf" => GenericOdeSolverMethod::Bdf,
        "auto" => GenericOdeSolverMethod::Auto,
        "tsit45" => GenericOdeSolverMethod::Tsit45,
        "esdirk34" => GenericOdeSolverMethod::Esdirk34,
        "rodas4" => GenericOdeSolverMethod::Rodas4,
        other => panic!("unknown stepper {other}"),
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

/// One order's call: the flattened outputs `{prediction, gradient, hessian}` or the error text.
type Run = Result<Value, String>;

fn run_order(
    order: &str,
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    policy: GenericOdeSolverPolicy,
) -> Run {
    match order {
        "value_only" => simulate_subject(plan, subject, eta, policy)
            .map(|rows| {
                json!({ "prediction": rows.iter().map(|p| p.prediction).collect::<Vec<_>>() })
            })
            .map_err(|e| e.to_string()),
        "first_order" => simulate_subject_with_sensitivities(plan, subject, eta, policy)
            .map(|rows| {
                json!({
                    "prediction": rows.iter().map(|p| p.prediction.prediction).collect::<Vec<_>>(),
                    "gradient": rows.iter().map(|p| {
                        p.fixed_log_derivatives.iter().chain(&p.eta_derivatives).copied().collect::<Vec<_>>()
                    }).collect::<Vec<_>>(),
                })
            })
            .map_err(|e| e.to_string()),
        "second_order" => {
            simulate_subject_with_joint_second_order_sensitivities(plan, subject, eta, policy)
                .map(|rows| {
                    json!({
                        "prediction": rows.iter().map(|p| p.prediction.prediction).collect::<Vec<_>>(),
                        "gradient": rows.iter().map(|p| p.gradient.clone()).collect::<Vec<_>>(),
                        "hessian": rows.iter().map(|p| p.hessian.clone()).collect::<Vec<_>>(),
                    })
                })
                .map_err(|e| e.to_string())
        }
        "higher_order" => simulate_subject_with_joint_higher_order_sensitivities(
            plan,
            subject,
            eta,
            GradingPolicy::Dense,
            policy,
        )
        .map(|rows| {
            let dim = rows.first().map_or(0, |p| p.dual.d1.len());
            json!({
                "prediction": rows.iter().map(|p| p.prediction.prediction).collect::<Vec<_>>(),
                "gradient": rows.iter().map(|p| p.dual.d1.clone()).collect::<Vec<_>>(),
                "hessian": rows.iter().map(|p| {
                    p.dual.d2.as_flat_slice().chunks(dim.max(1)).map(<[f64]>::to_vec).collect::<Vec<_>>()
                }).collect::<Vec<_>>(),
            })
        })
        .map_err(|e| e.to_string()),
        other => unreachable!("unknown order {other}"),
    }
}

fn telemetry_label(order: &str) -> &'static str {
    match order {
        "value_only" => "value",
        "first_order" => "first",
        "second_order" => "second",
        _ => "higher",
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 3,
        "usage: generic_ode_stepper_grid MODEL EVENTS METHOD:RTOL,... [REPEATS]"
    );
    let repeats: usize = args.get(3).map_or(3, |text| text.parse().expect("REPEATS"));
    let plan = load_model_package(&fs::read(&args[0]).expect("read model"))
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let document = load_event_document(&fs::read(&args[1]).expect("read events"))
        .expect("load events")
        .document;
    let population = compile_event_document(&document).expect("compile events");
    let eta = vec![0.0; plan.eta_dimension()];

    let mut results = Vec::new();
    for arm in args[2].split(',') {
        let mut fields = arm.split(':');
        let name = fields.next().expect("arm is METHOD:RTOL[:ATOL]");
        let method = parse_method(name);
        let rtol: f64 = fields.next().expect("rtol").parse().expect("rtol");
        // ATOL defaults to rtol * 1e-2, the default policy's ratio.
        let atol: f64 = fields
            .next()
            .map_or(rtol * 1e-2, |text| text.parse().expect("atol"));
        let policy = GenericOdeSolverPolicy {
            value_only: method,
            first_order: method,
            second_order: method,
            higher_order: method,
            tolerances: GenericOdeTolerances {
                rtol,
                atol,
                ..GenericOdeTolerances::default()
            },
            // The grid measures the integrator's steppers, also on a model proved affine (#139).
            backend: GenericOdeBackendChoice::Integrator,
            guard_margin: mantra_model::DEFAULT_GUARD_MARGIN,
            linear_solver: mantra_model::GenericOdeLinearSolver::Dense,
        };
        policy.tolerances.validate().expect("tolerances");
        for subject in &population.subjects {
            for order in ["value_only", "first_order", "second_order", "higher_order"] {
                let recorder = telemetry::Recorder::new();
                let (first, first_ms) = recorder.run(|| {
                    let started = Instant::now();
                    let first = run_order(order, &plan, subject, &eta, policy);
                    (first, started.elapsed().as_secs_f64() * 1000.0)
                });
                let snapshot = recorder
                    .snapshot()
                    .by_order
                    .into_iter()
                    .find(|entry| entry.order == telemetry_label(order))
                    .map(|entry| serde_json::to_value(entry).unwrap());
                let mut times = vec![first_ms];
                if first.is_ok() {
                    for _ in 1..repeats {
                        let started = Instant::now();
                        let _ = run_order(order, &plan, subject, &eta, policy);
                        times.push(started.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                let (ok, error, outputs) = match first {
                    Ok(value) => (true, Value::Null, value),
                    Err(text) => (false, Value::String(text), Value::Null),
                };
                results.push(json!({
                    "method": name, "rtol": rtol, "subject": subject.subject, "order": order,
                    "ok": ok, "error": error, "wall_ms_median": median(times),
                    "telemetry": snapshot, "outputs": outputs,
                }));
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string(&json!({
            "fixed_parameter_ids": plan.fixed_parameter_ids.iter().map(|id| id.0.clone()).collect::<Vec<_>>(),
            "eta_dimension": plan.eta_dimension(),
            "results": results,
        }))
        .unwrap()
    );
}
