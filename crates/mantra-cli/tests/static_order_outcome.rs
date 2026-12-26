//! What a run under `rodas4_static_bdf` (issue #483) says of the solves it handed to `bdf`: the
//! outcome record and the note on stderr, and nothing under another method.

use std::sync::Mutex;

use mantra_api::bundle;
use mantra_cli::outcome::{recorded, CommandOutcome, OutcomeStatus};
use mantra_cli::Frontend;

#[derive(Default)]
struct Kept {
    notes: Mutex<String>,
    warnings: Mutex<String>,
}

impl Frontend for Kept {
    fn stdout(&self, _: &str) {}
    fn warning(&self, text: &str) {
        self.warnings.lock().unwrap().push_str(text);
    }
    fn note(&self, text: &str) {
        self.notes.lock().unwrap().push_str(text);
    }
    fn environment(&self) -> bundle::BundleEnvironment {
        bundle::BundleEnvironment::capture(Vec::new())
    }
}

/// The outcome, notes and warnings of a simulation of 24 subjects.
fn simulate(flags: &[&str]) -> (CommandOutcome, String, String) {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let example = |file| format!("{root}/examples/models/indirect-response-type-1/{file}");
    let (model, events) = (example("model.json"), example("events.json"));
    let mut args = vec!["mantra", "simulate", &model, &events];
    args.extend(flags);
    let kept = Kept::default();
    let (outcome, _) = recorded(&kept, None, |frontend| mantra_cli::run_args(args, frontend));
    let (notes, warnings) = (kept.notes.into_inner(), kept.warnings.into_inner());
    (outcome, notes.unwrap(), warnings.unwrap())
}

const STATIC: [&str; 2] = ["--generic-ode-solver-value-only", "rodas4_static_bdf"];

#[test]
fn an_outcome_counts_the_solves_and_those_bdf_answered() {
    let (other, notes, _) = simulate(&[]);
    assert_eq!(other.static_order, None);
    assert!(!serde_json::to_string(&other)
        .unwrap()
        .contains("static_order"));
    assert!(!notes.contains("rodas4_static_bdf"), "{notes}");

    let (outcome, notes, warnings) = simulate(&STATIC);
    assert_eq!(outcome.status, OutcomeStatus::Success);
    let solves = outcome.static_order.clone().expect("the method solved");
    assert!(solves.solves > 0 && solves.returned_to_bdf.is_empty());
    let line = format!("{0} of {0} solves in the fixed", solves.solves);
    assert!(notes.contains(&line), "{notes}");
    assert!(!warnings.contains("rodas4_static_bdf"), "{warnings}");
    let written = serde_json::to_value(&outcome).unwrap();
    assert_eq!(
        serde_json::from_value::<CommandOutcome>(written).unwrap(),
        outcome
    );
}

/// A budget neither method meets: the command fails, and its outcome still says what was tried.
#[test]
fn an_error_keeps_the_count() {
    let budget = ["--generic-ode-step-budget", "2"];
    let (outcome, notes, _) = simulate(&[&STATIC[..], &budget].concat());
    assert_eq!(outcome.status, OutcomeStatus::Error);
    let solves = outcome.static_order.expect("the method was asked");
    assert!(solves.returned_to_bdf["the step budget ran out"] > 0);
    assert!(notes.contains("handed to bdf, as the method declares: the step budget ran out"));
}
