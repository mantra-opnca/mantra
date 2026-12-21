//! `mantra qsp surrogate-cohort` (issue #329, slice 5; `docs/qsp-sbi.md`): every row of its ledger
//! is the plain cohort's row for that candidate, or a candidate the screen spared, never simulated
//! and never accepted; the pilot and hold-out are simulated whatever the screen says; the screen's
//! extremes simulate everything or nothing past the hold-out; the hold-out's counts are the rows'
//! own; the ledger does not depend on the threads; and a pilot too small to train is refused.

use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::cohort::{read_ledger, CandidateStatus, CohortRequest};
use mantra_qsp::protocol::QspProtocol;
use mantra_qsp::surrogate::{run, SurrogateCohortRequest};
use serde_json::{json, Value};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/reactions/binding.model.json"
);
const TIMES: [f64; 4] = [0.5, 2.0, 8.0, 40.0];

fn fixture() -> Value {
    serde_json::from_slice(&std::fs::read(FIXTURE).unwrap()).unwrap()
}

fn package_from(value: &Value) -> ModelPackage {
    load_model_package(&serde_json::to_vec(value).unwrap())
        .unwrap()
        .package
}

/// The fixture with `values` written into its parameters' declarations.
#[allow(dead_code)]
fn package_with(values: &[(&str, f64)]) -> ModelPackage {
    let mut model = fixture();
    for (id, value) in values {
        let parameters = model["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap();
        let parameter = parameters.iter_mut().find(|p| p["id"] == *id).unwrap();
        parameter["value"] = json!(value);
    }
    package_from(&model)
}

fn protocol() -> QspProtocol {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "binding-cohort",
        "context_of_use": {
            "question": "Which binding constants give a plausible complex?",
            "intended_outputs": ["complex concentration"]
        },
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [{
            "id": "baseline",
            "condition": "baseline",
            "split": "calibration",
            "initial_state": {"policy": "declared"},
            "interventions": [],
            "outputs": [{"endpoint": "COMPLEX", "times": TIMES}]
        }]
    }))
    .unwrap()
}

fn request(candidates: usize) -> CohortRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-cohort-request/v1alpha1",
        "axes": [
            {"parameter": "KON", "unit": "L/(nmol.h)", "lower": 0.05, "upper": 5.0,
             "measure": {"kind": "uniform", "chart": "log"}},
            {"parameter": "KOFF", "unit": "1/h", "lower": 0.02, "upper": 2.0,
             "measure": {"kind": "log_normal", "median": 0.2, "sd_log": 1.5}}
        ],
        "constraints": [{
            "id": "affinity",
            "expression": {"op": "divide",
                           "numerator": {"op": "fixed", "id": "KOFF"},
                           "denominator": {"op": "fixed", "id": "KON"}},
            "upper": 2.0
        }],
        "rules": [
            {"id": "late_complex", "experiment": "baseline", "endpoint": "COMPLEX",
             "read": {"kind": "at", "time": 40.0}, "lower": 1.0, "upper": 2.2},
            {"id": "early_peak", "experiment": "baseline", "endpoint": "COMPLEX",
             "read": {"kind": "maximum_over", "times": [0.5, 2.0]}, "lower": 0.6}
        ],
        "candidates": candidates,
        "seed": 20261220
    }))
    .unwrap()
}

fn policy(threads: usize) -> RuntimePolicy {
    let mut policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    policy.generic_ode_solver.tolerances.rtol = 1e-10;
    policy.generic_ode_solver.tolerances.atol = 1e-12;
    policy
}

fn surrogate(candidates: usize, pilot: usize, holdout: usize, z: f64) -> SurrogateCohortRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-surrogate-cohort-request/v1alpha1",
        "cohort": request(candidates),
        "pilot": pilot,
        "holdout": holdout,
        "surrogate": {"length_scales": [0.05, 0.1, 0.2, 0.4, 0.8, 1.6], "sweeps": 2,
                      "nugget": 1e-6, "z": z}
    }))
    .unwrap()
}

#[test]
fn every_row_is_the_plain_cohort_s_or_a_screened_candidate_never_simulated() {
    let package = package_from(&fixture());
    let request = surrogate(120, 40, 30, 1.0);
    let run = run(&package, &protocol(), &request, &policy(2)).unwrap();
    let plain =
        mantra_qsp::cohort::run(&package, &protocol(), &request.cohort, &policy(2)).unwrap();
    let ours = read_ledger(&run.ledger, Some(&run.report.ledger_sha256)).unwrap();
    let theirs = read_ledger(&plain.ledger, None).unwrap();
    assert_eq!(ours.rows.len(), 120);
    let mut screened = 0;
    for (k, (row, truth)) in ours.rows.iter().zip(&theirs.rows).enumerate() {
        match &row.status {
            CandidateStatus::SurrogateScreened { rules } => {
                assert!(k >= 70, "candidate {k} is in the pilot or hold-out");
                assert_eq!(row.point, truth.point);
                assert!(row.outputs.is_empty() && row.rules.is_empty());
                assert_eq!(rules.len(), 2);
                assert!(rules.iter().any(|p| p.mean + p.sd < 0.0));
                assert!(!matches!(
                    truth.status,
                    CandidateStatus::ImpossibleBounds { .. }
                ));
                screened += 1;
            }
            _ => assert_eq!(row, truth, "candidate {k}"),
        }
    }
    assert_eq!(run.report.screened, screened);
    assert_eq!(run.report.counts["surrogate_screened"], screened);
    assert_eq!(run.report.counts.values().sum::<usize>(), 120);
    assert!(screened > 0, "the screen spared nothing");
    let impossible = run.report.counts["impossible_bounds"];
    assert_eq!(run.report.simulations, 120 - impossible - screened);
    // The hold-out's counts are its rows'.
    let h = &run.report.holdout;
    let rows = &theirs.rows[40..70];
    let accepted = rows
        .iter()
        .filter(|r| r.status == CandidateStatus::Accepted)
        .count();
    let implausible = rows
        .iter()
        .filter(|r| matches!(r.status, CandidateStatus::Implausible { .. }))
        .count();
    assert_eq!(h.proposed_accepted + h.screened_accepted, accepted);
    assert_eq!(h.proposed_implausible + h.screened_implausible, implausible);
    assert_eq!(h.not_scored, 30 - accepted - implausible);
}

#[test]
fn the_screen_s_extremes_simulate_everything_or_nothing_past_the_hold_out() {
    let package = package_from(&fixture());
    let all = run(
        &package,
        &protocol(),
        &surrogate(60, 20, 10, 1e6),
        &policy(2),
    )
    .unwrap();
    assert_eq!(all.report.screened, 0);
    let none = run(
        &package,
        &protocol(),
        &surrogate(60, 20, 10, -1e6),
        &policy(2),
    )
    .unwrap();
    let ledger = read_ledger(&none.ledger, None).unwrap();
    for row in &ledger.rows[30..] {
        assert!(matches!(
            row.status,
            CandidateStatus::SurrogateScreened { .. } | CandidateStatus::ImpossibleBounds { .. }
        ));
    }
    assert_eq!(none.report.holdout.proposed_accepted, 0);
    assert_eq!(none.report.holdout.false_reject_rate.unwrap_or(1.0), 1.0);
}

#[test]
fn the_ledger_does_not_depend_on_the_threads_and_a_small_pilot_is_refused() {
    let package = package_from(&fixture());
    let request = surrogate(60, 20, 10, 1.0);
    let one = run(&package, &protocol(), &request, &policy(1)).unwrap();
    let four = run(&package, &protocol(), &request, &policy(4)).unwrap();
    assert_eq!(one.ledger, four.ledger);
    assert_eq!(one.report, four.report);
    let small = run(
        &package,
        &protocol(),
        &surrogate(60, 5, 10, 1.0),
        &policy(1),
    );
    assert!(small
        .unwrap_err()
        .to_string()
        .contains("cannot train a surrogate"));
    let over = run(
        &package,
        &protocol(),
        &surrogate(30, 20, 20, 1.0),
        &policy(1),
    );
    assert!(over
        .unwrap_err()
        .to_string()
        .contains("exceed the candidates"));
}
