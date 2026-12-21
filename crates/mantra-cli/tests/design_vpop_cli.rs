//! `mantra design --vpop VPOP --ledger LEDGER` (issue #452, `docs/decision-analysis.md`): the
//! binary reads the VPop report and the cohort ledger and writes the library's decision over the
//! virtual population, candidate for candidate; `--sensitivities` takes the same pair; and a
//! flag without its partner is refused by the parser.

use mantra_api::design::{self, DecisionRequest};
use mantra_api::model::{load_model_package, RuntimePolicy};
use mantra_api::qsp;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::{Command, Output};

const MODEL: &str = "fixtures/reactions/binding.model.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-design-vpop-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn protocol() -> qsp::protocol::QspProtocol {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "binding-dose-decision",
        "context_of_use": {"question": "Which ligand dose?", "intended_outputs": ["complex"]},
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [{
            "id": "dosed", "condition": "baseline", "split": "calibration",
            "initial_state": {"policy": "declared"},
            "interventions": [{"time": 0.0, "order": 1, "action":
                {"kind": "dose", "administration": "iv", "amount": 2.0}}],
            "outputs": [{"endpoint": "COMPLEX", "times": [1.0, 2.0, 4.0]}]
        }]
    }))
    .unwrap()
}

fn policy() -> RuntimePolicy {
    let mut policy = RuntimePolicy {
        num_threads: Some(2),
        ..RuntimePolicy::default()
    };
    policy.generic_ode_solver.tolerances.rtol = 1e-10;
    policy.generic_ode_solver.tolerances.atol = 1e-12;
    policy
}

#[test]
fn design_over_a_vpop_on_the_command_line_is_the_library_decision() {
    let package = load_model_package(&std::fs::read(root().join(MODEL)).unwrap())
        .unwrap()
        .package;
    let protocol = protocol();
    let cohort_request: qsp::cohort::CohortRequest = serde_json::from_value(json!({
        "schema_version": "mantra.qsp-cohort-request/v1alpha1",
        "axes": [
            {"parameter": "KON", "unit": "L/(nmol.h)", "lower": 0.05, "upper": 5.0,
             "measure": {"kind": "uniform", "chart": "log"}},
            {"parameter": "KOFF", "unit": "1/h", "lower": 0.02, "upper": 2.0,
             "measure": {"kind": "uniform", "chart": "log"}}
        ],
        "rules": [{"id": "some_complex", "experiment": "dosed", "endpoint": "COMPLEX",
                   "read": {"kind": "at", "time": 4.0}, "lower": 0.05}],
        "candidates": 8,
        "seed": 452
    }))
    .unwrap();
    let cohort = qsp::cohort::run(&package, &protocol, &cohort_request, &policy()).unwrap();
    let ledger = qsp::cohort::read_ledger(&cohort.ledger, None).unwrap();
    let reads: Vec<f64> = ledger
        .rows
        .iter()
        .filter(|r| r.status == qsp::cohort::CandidateStatus::Accepted)
        .map(|r| r.outputs[0].values[1])
        .collect();
    let mean = reads.iter().sum::<f64>() / reads.len() as f64;
    let vpop_request: qsp::vpop::VpopRequest = serde_json::from_value(json!({
        "schema_version": "mantra.qsp-vpop-request/v1alpha1",
        "ledger_sha256": cohort.report.ledger_sha256,
        "targets": [{"id": "at_two", "experiment": "dosed", "endpoint": "COMPLEX", "time": 2.0,
                     "split": "calibration",
                     "statistic": {"kind": "mean", "value": mean, "standard_error": 0.05}}],
        "regularization": 0.05,
        "ess_floor": 1.0
    }))
    .unwrap();
    let vpop = qsp::vpop::run(&cohort.ledger, &vpop_request).unwrap();
    let outputs = qsp::trajectories::output_measurements(&protocol, None).unwrap();
    let events = qsp::compile(&package, &protocol, Some(&outputs), None)
        .unwrap()
        .events;
    let metric = json!({"target": {"endpoint": "COMPLEX"},
        "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 4.0},
                       "event_side": "after"},
        "metric": {"kind": "value_at_time", "time": 2.0}});
    let request = json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                        "domain": {"kind": "discrete", "values": [1.0, 2.0, 4.0]}, "unit": "nmol"}],
        "criteria": [{"id": "loss", "role": "objective",
                      "statistic": {"kind": "target_loss", "metric": metric, "error": "absolute",
                                    "target": 1.6, "reduction": "mean_squared_error"}}],
        "strategy": {"kind": "enumerate"},
        "virtual_population": {
            "ledger_sha256": vpop.ledger_sha256,
            "vpop_digest": qsp::vpop_simulation::vpop_digest(&vpop).unwrap()
        }
    });

    let dir = scratch();
    let path = |name: &str| dir.join(name).to_string_lossy().into_owned();
    std::fs::write(path("ledger.ndjson"), &cohort.ledger).unwrap();
    std::fs::write(path("vpop.json"), serde_json::to_vec(&vpop).unwrap()).unwrap();
    std::fs::write(path("events.json"), serde_json::to_vec(&events).unwrap()).unwrap();
    std::fs::write(path("request.json"), serde_json::to_vec(&request).unwrap()).unwrap();
    let base = [
        "design",
        MODEL,
        &path("events.json"),
        &path("request.json"),
        "--generic-ode-rtol",
        "1e-10",
        "--generic-ode-atol",
        "1e-12",
        "--threads",
        "2",
    ]
    .map(str::to_owned);
    let run = |extra: &[String]| -> Value {
        let mut args: Vec<String> = base.to_vec();
        args.extend_from_slice(extra);
        let out = mantra(&args.iter().map(String::as_str).collect::<Vec<_>>());
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&std::fs::read(path("out.json")).unwrap()).unwrap()
    };
    let vpop_args = [
        "--vpop".to_owned(),
        path("vpop.json"),
        "--ledger".to_owned(),
        path("ledger.ndjson"),
        "--output".to_owned(),
        path("out.json"),
    ];
    let cli = run(&vpop_args);

    let plan = package.compile().unwrap();
    let hash = package.semantic_hash().unwrap();
    let parsed: DecisionRequest = serde_json::from_value(request).unwrap();
    let library = design::run_decision_over_virtual_population(
        &plan,
        &events,
        &parsed,
        &policy(),
        &hash,
        &vpop,
        &cohort.ledger,
    )
    .unwrap();
    let library = serde_json::to_value(&library).unwrap();
    assert_eq!(cli["candidates"], library["candidates"]);
    assert_eq!(cli["virtual_population"], library["virtual_population"]);
    assert_eq!(
        cli["virtual_population"]["estimand"],
        "prevalence_weighted_virtual_population"
    );

    // The sensitivities take the same pair.
    let mut sensitivity_args = vpop_args.to_vec();
    sensitivity_args.extend(["--sensitivities".to_owned(), "--point".to_owned()]);
    std::fs::write(path("point.json"), br#"{"dose": [2.0]}"#).unwrap();
    sensitivity_args.push(path("point.json"));
    let sensitivities = run(&sensitivity_args);
    assert!(sensitivities["virtual_population"].is_object());

    // A VPop without its ledger is refused by the parser.
    let out = mantra(&[
        "design",
        MODEL,
        &path("events.json"),
        &path("request.json"),
        "--vpop",
        &path("vpop.json"),
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--ledger"));
    std::fs::remove_dir_all(dir).unwrap();
}
