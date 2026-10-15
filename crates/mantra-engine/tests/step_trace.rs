//! The step trace sees every attempt of the Rosenbrock steppers, and a shared error norm steers
//! them (issue #17, stage 5): what the measurement behind the `generic_ode` lane decision reads.

use std::cell::Cell;
use std::fs;
use std::path::Path;
use std::rc::Rc;
use std::sync::Mutex;

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::step_trace::{traced, under_shared_error, RunTrace};
use mantra_engine::telemetry::{self, SolveOrder};
use mantra_engine::{simulate_subject, simulate_subject_with_joint_second_order_sensitivities};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
};

/// The telemetry counters are one per process: the tests here take turns.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn fixture() -> (ExecutableModelPlan, SubjectEvents) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let plan = load_model_package(
        &fs::read(root.join("one_compartment_iv_bolus_michaelis_menten.model.json")).unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let document = load_event_document(
        &fs::read(root.join("one_compartment_iv_bolus_michaelis_menten.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let subject = compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0);
    (plan, subject)
}

fn rosenbrock() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: GenericOdeSolverMethod::Rodas4,
        second_order: GenericOdeSolverMethod::Rodas4Jet,
        ..GenericOdeSolverPolicy::default()
    }
}

/// The two passes, one per stepper: the times they report and every number they return.
type Pass = fn(&ExecutableModelPlan, &SubjectEvents) -> (Vec<f64>, Vec<u64>);

fn value_pass(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> (Vec<f64>, Vec<u64>) {
    let rows = simulate_subject(plan, subject, &[0.1], rosenbrock()).unwrap();
    (
        rows.iter().map(|row| row.time).collect(),
        rows.iter().map(|row| row.prediction.to_bits()).collect(),
    )
}

fn second_order_pass(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> (Vec<f64>, Vec<u64>) {
    let rows =
        simulate_subject_with_joint_second_order_sensitivities(plan, subject, &[0.1], rosenbrock())
            .unwrap();
    (
        rows.iter().map(|row| row.prediction.time).collect(),
        rows.iter()
            .flat_map(|row| {
                std::iter::once(row.prediction.prediction)
                    .chain(row.gradient.iter().copied())
                    .chain(row.hessian.iter().flatten().copied())
            })
            .map(f64::to_bits)
            .collect(),
    )
}

const PASSES: [(&str, Pass, SolveOrder); 2] = [
    ("the value pass on rodas4", value_pass, SolveOrder::Value),
    (
        "the second-order pass on rodas4_jet",
        second_order_pass,
        SolveOrder::Second,
    ),
];

fn attempts(runs: &[RunTrace]) -> u64 {
    runs.iter().map(|run| run.accepted + run.rejected).sum()
}

#[test]
fn a_trace_holds_every_attempt_of_every_run_at_the_times_it_wrote_out() {
    let _turn = ONE_AT_A_TIME.lock().unwrap();
    let (plan, subject) = fixture();
    for (name, pass, order) in PASSES {
        telemetry::enable();
        telemetry::reset();
        let ((times, _), runs) = traced(|| pass(&plan, &subject));
        let counted = telemetry::snapshot();
        telemetry::disable();

        assert!(!runs.is_empty(), "{name}");
        assert!(runs.iter().all(|run| run.order == order), "{name}");
        // One dose at time zero: the runs write out the subject's sample times, in order.
        let written: Vec<f64> = runs.iter().flat_map(|run| run.targets.clone()).collect();
        assert_eq!(written, times, "{name}");
        for run in &runs {
            assert_eq!(run.attempts_at_target.len(), run.targets.len(), "{name}");
            assert!(run.attempts_at_target[0] >= 1, "{name}");
            assert!(run.attempts_at_target.is_sorted(), "{name}");
            // A run ends at its last time: every attempt it made is counted there.
            assert_eq!(
                *run.attempts_at_target.last().unwrap(),
                run.accepted + run.rejected,
                "{name}"
            );
        }
        // The stepper's own counters, taken apart from the trace.
        let of_order = counted
            .by_order
            .iter()
            .find(|row| row.solves > 0)
            .unwrap_or_else(|| panic!("{name}: no solve counted"));
        assert_eq!(of_order.solves, runs.len() as u64, "{name}");
        assert_eq!(
            (of_order.steps, of_order.error_test_failures),
            (
                runs.iter().map(|run| run.accepted).sum(),
                runs.iter().map(|run| run.rejected).sum()
            ),
            "{name}"
        );
        assert!(
            runs.iter().any(|run| run.rejected > 0),
            "{name}: a run with a rejected attempt"
        );
    }
}

#[test]
fn a_shared_error_norm_steers_every_attempt_and_a_runs_own_changes_nothing() {
    let _turn = ONE_AT_A_TIME.lock().unwrap();
    let (plan, subject) = fixture();
    for (name, pass, _) in PASSES {
        let (alone, alone_runs) = traced(|| pass(&plan, &subject));

        // Its own norm handed back: the same attempts and the same bits, one call per attempt.
        let calls = Rc::new(Cell::new(0u64));
        let counted = Rc::clone(&calls);
        let (own, own_runs) = under_shared_error(
            move |own| {
                counted.set(counted.get() + 1);
                own
            },
            || traced(|| pass(&plan, &subject)),
        );
        assert_eq!((&own, &own_runs), (&alone, &alone_runs), "{name}");
        assert_eq!(calls.get(), attempts(&alone_runs), "{name}");

        // A norm of zero accepts every attempt; the steps then grow as fast as the controller
        // lets them from the run's starting step (issue #14: no longer the whole run at once).
        let (loose, loose_runs) = under_shared_error(|_| 0.0, || traced(|| pass(&plan, &subject)));
        assert!(
            loose_runs.iter().all(|run| run.rejected == 0
                && run.accepted <= alone_runs.iter().map(|r| r.accepted).sum()),
            "{name}: {loose_runs:?}"
        );
        assert_ne!(loose.1, alone.1, "{name}");

        // A norm sixteen times its own is a tolerance sixteen times as tight: more attempts.
        let (_, strict_runs) =
            under_shared_error(|own| 16.0 * own, || traced(|| pass(&plan, &subject)));
        assert!(attempts(&strict_runs) > attempts(&alone_runs), "{name}");

        // And nothing is shared once the call returns.
        assert_eq!(
            traced(|| pass(&plan, &subject)),
            (alone, alone_runs),
            "{name}"
        );
    }
}
