//! `mantra qsp cohort` (issue #329, slice 4; `docs/qsp-vpop.md`): each candidate's outputs are the
//! package's simulation with the candidate's values written into the model source (an
//! independent route to `with_fixed_coordinates`), each status follows from its draw, the
//! declared bounds, constraints and rules, every candidate is counted, candidate `k`'s draw does
//! not depend on how many were asked for, the ledger's bytes do not depend on the threads, and a
//! request that names what the package or protocol does not hold is refused by name.

use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::cohort::{read_ledger, run, CandidateStatus, CohortRequest};
use mantra_qsp::protocol::QspProtocol;
use mantra_qsp::trajectories::simulate;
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

#[test]
fn every_candidate_is_counted_and_each_status_follows_from_its_point_and_outputs() {
    let request = request(40);
    let cohort = run(&package_from(&fixture()), &protocol(), &request, &policy(2)).unwrap();
    let ledger = read_ledger(&cohort.ledger, Some(&cohort.report.ledger_sha256)).unwrap();
    assert_eq!(ledger.rows.len(), 40);
    assert_eq!(ledger.header.axes, ["KON", "KOFF"]);
    assert_eq!(cohort.report.counts.values().sum::<usize>(), 40);
    let mut seen = std::collections::BTreeMap::<&str, usize>::new();
    for row in &ledger.rows {
        *seen.entry(row.status.key()).or_default() += 1;
        let (kon, koff) = (row.point[0], row.point[1]);
        // The log-uniform axis stays in its box; the log-normal one is free to leave it.
        assert!((0.05..=5.0).contains(&kon));
        let outside: Vec<String> = [
            (!(0.02..=2.0).contains(&koff)).then(|| "KOFF".to_string()),
            (koff / kon > 2.0).then(|| "affinity".to_string()),
        ]
        .into_iter()
        .flatten()
        .collect();
        if !outside.is_empty() {
            assert_eq!(
                row.status,
                CandidateStatus::ImpossibleBounds { violated: outside }
            );
            assert!(row.outputs.is_empty() && row.rules.is_empty());
            continue;
        }
        // The simulated outputs: the package with the point written into its source.
        let direct = simulate(
            &package_with(&[("KON", kon), ("KOFF", koff)]),
            &protocol(),
            None,
            &policy(1),
        )
        .unwrap();
        let expected = &direct.experiments[0].endpoints[0];
        assert_eq!(row.outputs.len(), 1);
        assert_eq!(row.outputs[0].times, expected.times);
        assert_eq!(
            row.outputs[0].values, expected.values,
            "candidate {}",
            row.candidate
        );
        let at = |t: f64| expected.values[TIMES.iter().position(|x| *x == t).unwrap()];
        let late = at(40.0);
        let peak = at(0.5).max(at(2.0));
        let mut refused = Vec::new();
        if !(1.0..=2.2).contains(&late) {
            refused.push("late_complex".to_string());
        }
        if peak < 0.6 {
            refused.push("early_peak".to_string());
        }
        assert_eq!(row.rules[0].value, late);
        assert_eq!(row.rules[1].value, peak);
        assert_eq!(row.rules[0].margin, (late - 1.0).min(2.2 - late));
        assert_eq!(row.rules[1].margin, peak - 0.6);
        let status = if refused.is_empty() {
            CandidateStatus::Accepted
        } else {
            CandidateStatus::Implausible { rules: refused }
        };
        assert_eq!(row.status, status, "candidate {}", row.candidate);
    }
    // The draws reach each outcome this test checks.
    for key in ["accepted", "impossible_bounds", "implausible"] {
        assert!(
            seen.get(key).copied().unwrap_or(0) > 0,
            "no {key} candidate"
        );
        assert_eq!(cohort.report.counts[key], seen[key]);
    }
    let late = &cohort.report.rules[0];
    assert_eq!(
        late.held + late.refused,
        seen["accepted"] + seen["implausible"]
    );
}

#[test]
fn a_candidate_s_draw_does_not_depend_on_the_cohort_size_and_the_ledger_on_the_threads() {
    let package = package_from(&fixture());
    let small = run(&package, &protocol(), &request(6), &policy(1)).unwrap();
    let small = read_ledger(&small.ledger, None).unwrap();
    let one = run(&package, &protocol(), &request(16), &policy(1)).unwrap();
    for threads in [2, 8] {
        let many = run(&package, &protocol(), &request(16), &policy(threads)).unwrap();
        assert_eq!(many.ledger, one.ledger, "{threads} threads");
        assert_eq!(many.report, one.report);
    }
    let large = read_ledger(&one.ledger, None).unwrap();
    assert_eq!(large.rows[..6], small.rows[..]);
}

#[test]
fn a_ledger_that_is_not_the_one_named_is_refused() {
    let cohort = run(
        &package_from(&fixture()),
        &protocol(),
        &request(2),
        &policy(1),
    )
    .unwrap();
    let error = read_ledger(&cohort.ledger, Some(&"0".repeat(64)))
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("not the"), "{error}");
    let mut short = cohort.ledger.clone();
    let cut = short.len() - 1;
    let cut = short[..cut].iter().rposition(|b| *b == b'\n').unwrap();
    short.truncate(cut + 1);
    let error = read_ledger(&short, None).err().unwrap().to_string();
    assert!(error.contains("1 rows for the 2 candidates"), "{error}");
}

#[test]
fn a_request_naming_what_the_package_or_protocol_does_not_hold_is_refused_by_name() {
    let package = package_from(&fixture());
    let refused = |edit: &dyn Fn(&mut Value), needle: &str| {
        let mut value = serde_json::to_value(request(2)).unwrap();
        edit(&mut value);
        let request: CohortRequest = serde_json::from_value(value).unwrap();
        let error = run(&package, &protocol(), &request, &policy(1))
            .err()
            .unwrap_or_else(|| panic!("accepted where `{needle}` was expected"))
            .to_string();
        assert!(error.contains(needle), "{error}");
    };
    refused(
        &|v| v["axes"][0]["parameter"] = json!("KCAT"),
        "axis `KCAT`",
    );
    refused(
        &|v| v["axes"][0]["parameter"] = json!("PROP"),
        "axis `PROP`",
    );
    refused(
        &|v| v["axes"][1]["unit"] = json!("1/min"),
        "package's parameter is in `1/h`",
    );
    refused(
        &|v| v["axes"][1]["parameter"] = json!("KON"),
        "declared twice",
    );
    refused(
        &|v| v["axes"][0]["lower"] = json!(0.0),
        "lower bound must be positive",
    );
    refused(
        &|v| v["rules"][0]["read"]["time"] = json!(41.0),
        "not one of its declared output times",
    );
    refused(
        &|v| v["rules"][0]["endpoint"] = json!("FREE"),
        "no such output",
    );
    refused(
        &|v| v["rules"][1]["id"] = json!("late_complex"),
        "used twice",
    );
    refused(
        &|v| v["constraints"][0]["expression"] = json!({"op": "state", "id": "C"}),
        "from the parameters alone",
    );
    refused(&|v| v["candidates"] = json!(0), "at least one candidate");
}
