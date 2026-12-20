//! Issue #14: does a `generic_ode` stepper leave the admissible set, fail for it, or leave a cost
//! benefit on the table at a loose tolerance? Phase 0 measures the production steppers; phase 1
//! (`prototype`) runs fixture-local positivity-preserving schemes on the same events.
//!
//! `generic_ode_admissibility REQUEST` reads one JSON request and prints one JSON document. The
//! request names its `mode`:
//!
//! - `solve`: each run solves one subject at one derivative order with one stepper, tolerance and
//!   eta, under a state watch (`mantra_engine::step_trace::watched_states`) and telemetry, and
//!   reports what the stepper reached and wrote out, the minima of its rejected trials and of every
//!   right-hand-side evaluation point, its domain errors, its work and its typed failure. Wall time
//!   is the median of `repeats` calls made with nothing watching.
//! - `objective`: each run evaluates the population's `LaplaceContinuous` objective with one
//!   stepper at every order, from the conditional modes' zero start or from a given start, and
//!   reports the objective and every subject that failed, with its kind.
//! - `prototype`: see `prototype.rs`.
//!
//! What is admissible (which amounts must stay nonnegative, which linear combinations are
//! conserved) is the scoring script's declaration, never inferred here: this binary reports raw
//! amounts only. `validation/scripts/generic_ode_admissibility.py` builds the requests, holds the
//! independent SciPy oracle and scores; it shares no scientific code with this binary.
//!
//! Run with: `cargo run --release -p mantra-fit --example generic_ode_admissibility -- REQUEST`

mod mprk;
mod nsfd;
mod pds;
mod prototype;

use std::fs;
use std::time::Instant;

use mantra_data::{
    compile_event_document, load_event_document, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::{
    evaluate_population_with_cache, simulate_subject,
    simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities, simulate_subject_with_sensitivities,
    step_trace, telemetry, SubjectErrorKind, SubjectModeCache,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, GenericOdeTolerances, GradingPolicy, RuntimePolicy,
};
use mantra_types::MantraError;
use serde_json::{json, Value};

pub(crate) fn parse_method(name: &str) -> GenericOdeSolverMethod {
    match name {
        "bdf" => GenericOdeSolverMethod::Bdf,
        "auto" => GenericOdeSolverMethod::Auto,
        "tsit45" => GenericOdeSolverMethod::Tsit45,
        "esdirk34" => GenericOdeSolverMethod::Esdirk34,
        "rodas4" => GenericOdeSolverMethod::Rodas4,
        "rodas4_jet" => GenericOdeSolverMethod::Rodas4Jet,
        other => panic!("unknown stepper {other}"),
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

pub(crate) fn load_plan(path: &str) -> ExecutableModelPlan {
    load_model_package(&fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}")))
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package")
}

pub(crate) fn load_population(path: &str) -> SegmentedPopulation {
    let document =
        load_event_document(&fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}")))
            .expect("load events")
            .document;
    compile_event_document(&document).expect("compile events")
}

fn tolerances(run: &Value) -> GenericOdeTolerances {
    let rtol = run["rtol"].as_f64().expect("rtol");
    GenericOdeTolerances {
        rtol,
        atol: run["atol"].as_f64().unwrap_or(rtol * 1e-2),
        ..Default::default()
    }
}

/// One stepper at one order, the other orders at their defaults.
fn single_order_policy(
    method: GenericOdeSolverMethod,
    order: &str,
    run: &Value,
) -> GenericOdeSolverPolicy {
    // The study measures the integrator's steppers, also on a model proved affine (issue #139).
    let mut policy = GenericOdeSolverPolicy {
        tolerances: tolerances(run),
        backend: GenericOdeBackendChoice::Integrator,
        ..Default::default()
    };
    match order {
        "value_only" => policy.value_only = method,
        "first_order" => policy.first_order = method,
        "second_order" => policy.second_order = method,
        "higher_order" => policy.higher_order = method,
        other => panic!("unknown order {other}"),
    }
    policy
}

/// One stepper at every order. `rodas4_jet` has no value-only path (a permanent scope boundary,
/// `rodas4_jet.rs`), so its arm solves value-only with the widened `rodas4`, the same stages.
fn every_order_policy(method: GenericOdeSolverMethod, run: &Value) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: if method == GenericOdeSolverMethod::Rodas4Jet {
            GenericOdeSolverMethod::Rodas4
        } else {
            method
        },
        first_order: method,
        second_order: method,
        higher_order: method,
        tolerances: tolerances(run),
        backend: GenericOdeBackendChoice::Integrator,
        guard_margin: mantra_model::DEFAULT_GUARD_MARGIN,
        linear_solver: mantra_model::GenericOdeLinearSolver::Dense,
    }
}

/// The error a run returned, as the typed kind the engine gave it.
pub(crate) fn error_json(error: &MantraError) -> Value {
    match error {
        MantraError::OdeSolverFailure { kind, message } => {
            json!({ "kind": "ode_solver_failure", "ode_failure": kind, "message": message })
        }
        MantraError::Numerical(message) => json!({ "kind": "numerical", "message": message }),
        MantraError::Unsupported(message) => json!({ "kind": "unsupported", "message": message }),
        MantraError::Validation(message) => json!({ "kind": "validation", "message": message }),
        other => json!({ "kind": "other", "message": other.to_string() }),
    }
}

/// The predictions of one order's solve.
fn solve_order(
    order: &str,
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    policy: GenericOdeSolverPolicy,
) -> Result<Vec<f64>, MantraError> {
    Ok(match order {
        "value_only" => simulate_subject(plan, subject, eta, policy)?
            .iter()
            .map(|p| p.prediction)
            .collect(),
        "first_order" => simulate_subject_with_sensitivities(plan, subject, eta, policy)?
            .iter()
            .map(|p| p.prediction.prediction)
            .collect(),
        "second_order" => {
            simulate_subject_with_joint_second_order_sensitivities(plan, subject, eta, policy)?
                .iter()
                .map(|p| p.prediction.prediction)
                .collect()
        }
        "higher_order" => simulate_subject_with_joint_higher_order_sensitivities(
            plan,
            subject,
            eta,
            GradingPolicy::Dense,
            policy,
        )?
        .iter()
        .map(|p| p.prediction.prediction)
        .collect(),
        other => panic!("unknown order {other}"),
    })
}

fn finite_or_null(value: f64) -> Value {
    if value.is_finite() {
        json!(value)
    } else {
        Value::Null
    }
}

fn amounts_json(values: &[f64]) -> Value {
    Value::Array(values.iter().map(|&v| finite_or_null(v)).collect())
}

fn states_json(states: &[step_trace::WatchedState]) -> Value {
    Value::Array(
        states
            .iter()
            .map(|s| json!({ "time": s.time, "amounts": amounts_json(&s.amounts) }))
            .collect(),
    )
}

/// Per-compartment minimum of `states`, and the time it was reached.
fn minima(states: &[step_trace::WatchedState]) -> (Vec<f64>, Vec<f64>) {
    let n = states.first().map_or(0, |s| s.amounts.len());
    let mut low = vec![f64::INFINITY; n];
    let mut at = vec![f64::NAN; n];
    for state in states {
        for (i, &amount) in state.amounts.iter().enumerate() {
            if amount < low[i] {
                low[i] = amount;
                at[i] = state.time;
            }
        }
    }
    (low, at)
}

fn order_label(order: &str) -> &'static str {
    match order {
        "value_only" => "value",
        "first_order" => "first",
        "second_order" => "second",
        _ => "higher",
    }
}

fn solve(request: &Value) -> Value {
    let plan = load_plan(request["model"].as_str().expect("model"));
    let population = load_population(request["events"].as_str().expect("events"));
    let compartments = request["compartments"].as_u64().expect("compartments") as usize;
    let repeats = request["repeats"].as_u64().unwrap_or(3) as usize;
    let subject = &population.subjects[0];
    let mut results = Vec::new();
    for run in request["runs"].as_array().expect("runs") {
        let method = parse_method(run["method"].as_str().expect("method"));
        let order = run["order"].as_str().expect("order");
        let eta: Vec<f64> = match run.get("eta") {
            Some(eta) => serde_json::from_value(eta.clone()).expect("eta"),
            None => vec![0.0; plan.eta_dimension()],
        };
        let policy = single_order_policy(method, order, run);

        // One watched call with telemetry on: what the stepper did.
        let recorder = telemetry::Recorder::new();
        let (outcome, watch) = recorder.run(|| {
            step_trace::watched_states(compartments, || {
                solve_order(order, &plan, subject, &eta, policy)
            })
        });
        let snapshot = recorder.snapshot();
        let row = snapshot
            .by_order
            .iter()
            .find(|row| row.order == order_label(order))
            .cloned();

        // Then the cost, with nothing watching.
        let times: Vec<f64> = (0..repeats)
            .map(|_| {
                let started = Instant::now();
                let _ = solve_order(order, &plan, subject, &eta, policy);
                started.elapsed().as_secs_f64() * 1e3
            })
            .collect();

        let (accepted_min, accepted_min_time) = minima(&watch.accepted);
        let (output_min, output_min_time) = minima(&watch.outputs);
        let mut result = json!({
            "run": run,
            "ok": outcome.is_ok(),
            "wall_ms": median(times),
            "predictions": outcome.as_ref().map(|p| amounts_json(p)).unwrap_or(Value::Null),
            "outputs": states_json(&watch.outputs),
            "accepted_steps": watch.accepted.len(),
            "accepted_min": amounts_json(&accepted_min),
            "accepted_min_time": amounts_json(&accepted_min_time),
            "output_min": amounts_json(&output_min),
            "output_min_time": amounts_json(&output_min_time),
            "rejected_trials": watch.rejected_trials,
            "rejected_min": amounts_json(&watch.min_rejected),
            "evaluated_min": amounts_json(&watch.min_evaluated),
            "tape_evaluations": watch.tape_evaluations,
            "domain_errors": watch.domain_errors,
            "domain_errors_at_negative": watch.domain_errors_at_negative,
            "telemetry": row,
            "solver_failures": snapshot.solver_failures,
            "auto_explicit_fallbacks": snapshot.auto_explicit_fallbacks,
        });
        if let Err(error) = &outcome {
            result["error"] = error_json(error);
        }
        results.push(result);
    }
    json!({ "mode": "solve", "results": results })
}

fn subject_error_kind(kind: &SubjectErrorKind) -> Value {
    match kind {
        SubjectErrorKind::OdeSolverFailure(kind) => json!({ "ode_solver_failure": kind }),
        other => json!(format!("{other:?}")),
    }
}

fn objective(request: &Value) -> Value {
    let plan = load_plan(request["model"].as_str().expect("model"));
    let compartments = request["compartments"].as_u64().expect("compartments") as usize;
    let population = load_population(request["events"].as_str().expect("events"));
    let repeats = request["repeats"].as_u64().unwrap_or(1) as usize;
    let mut results = Vec::new();
    for run in request["runs"].as_array().expect("runs") {
        let method = parse_method(run["method"].as_str().expect("method"));
        let policy = RuntimePolicy {
            generic_ode_solver: every_order_policy(method, run),
            capture_subject_failures: true,
            ..Default::default()
        };
        // A start other than zero is handed to every subject as its last accepted mode.
        let cache = run.get("eta_start").map(|start| {
            let start: Vec<f64> = serde_json::from_value(start.clone()).expect("eta_start");
            let mut cache = SubjectModeCache::new();
            for subject in &population.subjects {
                cache.record(subject.subject.clone(), start.clone());
            }
            cache
        });

        let recorder = telemetry::Recorder::new();
        let (outcome, watch, first_ms) = recorder.run(|| {
            let started = Instant::now();
            // The state watch is thread-local: the evaluation runs in a one-thread region entered
            // here, whose thread `mantra_exec` then works on in place (a thread count never
            // changes a result).
            let (outcome, watch) = mantra_exec::scope(Some(1), || {
                step_trace::watched_states(compartments, || {
                    evaluate_population_with_cache(&plan, &population, &policy, cache.as_ref())
                })
            })
            .expect("a one-thread region");
            (outcome, watch, started.elapsed().as_secs_f64() * 1e3)
        });
        let snapshot = recorder.snapshot();
        let mut times = vec![first_ms];
        for _ in 1..repeats {
            let started = Instant::now();
            let _ = evaluate_population_with_cache(&plan, &population, &policy, cache.as_ref());
            times.push(started.elapsed().as_secs_f64() * 1e3);
        }

        let mut result = json!({
            "run": run,
            "wall_ms": median(times),
            "telemetry": snapshot.by_order.iter().filter(|row| row.solves + row.failed_solves > 0).collect::<Vec<_>>(),
            "solver_failures": snapshot.solver_failures,
            "subject_evaluations_unconverged": snapshot.subject_evaluations_unconverged,
            "tape_evaluations": watch.tape_evaluations,
            "domain_errors": watch.domain_errors,
            "domain_errors_at_negative": watch.domain_errors_at_negative,
            "evaluated_min": amounts_json(&watch.min_evaluated),
            "accepted_min": amounts_json(&minima(&watch.accepted).0),
        });
        match outcome {
            Ok(evaluation) => {
                result["ok"] = json!(true);
                result["objective"] = evaluation.objective.map_or(Value::Null, finite_or_null);
                result["total_subjects"] = json!(evaluation.total_subjects);
                result["failed_subjects"] = json!(evaluation.failed_subjects);
                result["unconverged_subjects"] =
                    json!(evaluation.subjects.iter().filter(|s| !s.converged).count());
                result["failures"] = Value::Array(
                    evaluation
                        .failures
                        .iter()
                        .map(|f| {
                            json!({
                                "subject": f.subject,
                                "kind": subject_error_kind(&f.error_kind),
                                "message": f.message,
                            })
                        })
                        .collect(),
                );
            }
            Err(error) => {
                result["ok"] = json!(false);
                result["error"] = error_json(&error);
            }
        }
        results.push(result);
    }
    json!({ "mode": "objective", "results": results })
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: generic_ode_admissibility REQUEST");
    let request: Value =
        serde_json::from_slice(&fs::read(&path).expect("read request")).expect("parse request");
    let output = match request["mode"].as_str().expect("mode") {
        "solve" => solve(&request),
        "objective" => objective(&request),
        "prototype" => prototype::run(&request),
        "twin" => prototype::twin(&request),
        other => panic!("unknown mode {other}"),
    };
    println!("{}", serde_json::to_string(&output).expect("serialize"));
}
