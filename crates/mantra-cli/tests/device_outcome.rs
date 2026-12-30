//! The `device` of an outcome record (issue #482) against a stand-in device that solves nothing:
//! every item is the host's, so the counts are known and no graphics card is needed. In a program
//! of its own, since a process is given its device once.

use std::sync::Arc;

use mantra_api::bundle;
use mantra_api::engine::ode_batch::{
    Installed, LaneEnd, LaneStates, OdeBatchBackend, OdeBatchProblem, OdeLanes,
};
use mantra_cli::outcome::{recorded, CommandOutcome, OutcomeStatus};
use mantra_cli::Frontend;

struct Idle;

impl OdeBatchBackend for Idle {
    fn name(&self) -> String {
        "stand-in".into()
    }
    fn compiler(&self) -> Option<String> {
        Some("stand-in compiler 1.2".into())
    }
    fn start_seconds(&self) -> f64 {
        0.25
    }
    fn solve(&self, _: &OdeBatchProblem, lanes: &OdeLanes) -> Result<Vec<LaneStates>, String> {
        let unfinished = |_: &usize| LaneStates {
            end: LaneEnd::Unfinished("the stand-in solves nothing"),
            states: Vec::new(),
        };
        Ok(lanes.schedule.iter().map(unfinished).collect())
    }
}

#[derive(Default)]
struct Kept {
    stdout: std::sync::Mutex<String>,
    notes: std::sync::Mutex<String>,
}

impl Frontend for Kept {
    fn stdout(&self, text: &str) {
        self.stdout.lock().unwrap().push_str(text);
    }
    fn warning(&self, _: &str) {}
    fn note(&self, text: &str) {
        self.notes.lock().unwrap().push_str(text);
    }
    fn environment(&self) -> bundle::BundleEnvironment {
        bundle::BundleEnvironment::capture(Vec::new())
    }
}

/// The outcome, stdout and notes of a two-replicate simulation of 24 subjects.
fn simulate(device: &str, method: &str) -> (CommandOutcome, String, String) {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let example = |file| format!("{root}/examples/models/indirect-response-type-1/{file}");
    let (model, events) = (example("model.json"), example("events.json"));
    let args = [
        "mantra",
        "--device",
        device,
        "simulate",
        &model,
        &events,
        "--replicates",
        "2",
        "--generic-ode-solver-value-only",
        method,
    ];
    let kept = Kept::default();
    let (outcome, ended) = recorded(&kept, None, |frontend| mantra_cli::run_args(args, frontend));
    assert_eq!(
        ended.unwrap().is_err(),
        outcome.status == OutcomeStatus::Error
    );
    let (stdout, notes) = (kept.stdout.into_inner(), kept.notes.into_inner());
    (outcome, stdout.unwrap(), notes.unwrap())
}

#[test]
fn an_outcome_says_what_the_device_did_and_what_the_host_did() {
    mantra_cli::device::set_cuda(|| Ok(Installed::new(Arc::new(Idle))));
    let (off, expected, _) = simulate("off", "tsit45_jet");
    assert_eq!(off.device, None);
    assert!(!serde_json::to_string(&off).unwrap().contains("device"));

    let (outcome, stdout, notes) = simulate("cuda", "tsit45_jet");
    assert_eq!(outcome.status, OutcomeStatus::Success);
    assert_eq!(stdout, expected);
    let device = outcome.device.clone().expect("a device was opened");
    assert_eq!(
        (device.name.as_str(), device.start_seconds),
        ("stand-in", 0.25)
    );
    assert_eq!(device.compiler.as_deref(), Some("stand-in compiler 1.2"));
    assert!(notes.contains("compiled in 0.250 s (stand-in compiler 1.2)"));
    assert_eq!(device.items_on_device, 0);
    let on_host: Vec<_> = device.items_on_host.iter().collect();
    let [(reason, items)] = on_host[..] else {
        panic!("one reason: {on_host:?}")
    };
    assert_eq!(reason, "the stand-in solves nothing");
    assert!(notes.contains(&format!(
        "stand-in: 0 of {items} items solved on the device"
    )));
    let records: serde_json::Value = serde_json::from_str(&expected).unwrap();
    let subjects = std::collections::BTreeSet::from_iter(
        records["records"].as_array().unwrap().iter().map(|record| {
            (
                record["replicate"].to_string(),
                record["subject"].to_string(),
            )
        }),
    );
    assert_eq!(*items, subjects.len() as u64);
    let written = serde_json::to_value(&outcome).unwrap();
    assert_eq!(
        serde_json::from_value::<CommandOutcome>(written).unwrap(),
        outcome
    );

    // Refused after the device opened: the error, and a device that was handed nothing.
    let (refused, _, _) = simulate("cuda", "bdf");
    assert_eq!(refused.status, OutcomeStatus::Error);
    let device = refused.device.expect("the device had opened");
    assert_eq!((device.items_on_device, device.items_on_host.len()), (0, 0));
}
