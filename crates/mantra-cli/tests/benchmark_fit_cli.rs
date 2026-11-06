//! Issue #86: `benchmark-fit` times attempted outer iterations of the production fit, keeps every
//! requested slot, writes its report before it fails, and refuses what it cannot time by name.

use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::{Command, Output};

const MODEL: &str = "../../validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "../../validation/basic/fixtures/simple_population.events.json";
const FIXTURES: &str = "../../validation/benchmark_fit/fixtures";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-benchmark-fit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn request_file(name: &str, document: Value) -> PathBuf {
    let path = scratch(name);
    std::fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
    path
}

fn run(request: &str, report: &PathBuf, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args(["benchmark-fit", MODEL, EVENTS, request, "--output"])
        .arg(report)
        .args(extra)
        .output()
        .unwrap()
}

fn base(extra: Value) -> Value {
    let mut document = json!({
        "schema_version": "mantra.fit-benchmark-request/v1alpha1",
        "fit": {"schema_version": "mantra.fit-stage-request/v1alpha1", "stage_id": "b", "optimizer": "rtr"},
        "seed": 1,
        "data": {"mode": "actual"}
    });
    for (key, value) in extra.as_object().unwrap() {
        document[key] = value.clone();
    }
    document
}

#[test]
fn the_actual_data_example_reports_every_slot_and_prints_a_table() {
    let report_path = scratch("actual.report.json");
    let output = run(
        &format!("{FIXTURES}/actual.request.json"),
        &report_path,
        &[],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let table = String::from_utf8(output.stdout).unwrap();
    assert!(table.contains("first-iteration planning estimate"));
    assert!(table.contains("LaplaceContinuous"));
    let report: Value = serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
    assert_eq!(
        report["schema_version"],
        "mantra.fit-benchmark-report/v1alpha1"
    );
    assert_eq!(report["status"], "completed");
    // threads [1, 2] x repeats 2: four slots, each with its own raw attempt times.
    let arms = report["arms"].as_array().unwrap();
    assert_eq!(arms.len(), 4);
    for arm in arms {
        assert_eq!(arm["attempt_count"], 3);
        assert_eq!(arm["attempts"].as_array().unwrap().len(), 3);
    }
    assert_eq!(report["data"]["mode"], "actual");
    assert!(report["digests"]["request"].as_str().unwrap().len() > 8);
    assert_eq!(
        report["summary"]["label"],
        "first-iteration planning estimate"
    );
}

#[test]
fn the_synthetic_example_checks_the_design_before_timing() {
    let report_path = scratch("synthetic.report.json");
    let request = request_file(
        "synthetic.request.json",
        base(json!({
            "budget": {"attempted_iterations": 2},
            "threads": [1, 2],
            "data": {"mode": "synthetic", "subjects": 40, "random_effects": true,
                     "residual_noise": true, "residual_noise_multiplier": 1.5}
        })),
    );
    let output = run(request.to_str().unwrap(), &report_path, &[]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
    assert_eq!(report["preflight"]["verdict"], "locally_full_rank");
    assert_eq!(
        report["preflight"]["operator"],
        "laplace_expected_score_information"
    );
    assert_eq!(
        report["data"]["synthetic"]["residual_noise_multiplier"],
        1.5
    );
    assert_eq!(report["data"]["subjects"], 40);
}

#[test]
fn a_refused_request_writes_its_report_and_fails() {
    let report_path = scratch("refused.report.json");
    let mut document = base(json!({"threads": [1]}));
    document["fit"]["optimizer"] = json!("multistart");
    let request = request_file("refused.request.json", document);
    let output = run(request.to_str().unwrap(), &report_path, &[]);
    assert!(!output.status.success());
    let report: Value = serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
    assert_eq!(report["status"], "refused");
    assert_eq!(
        report["refusals"][0]["code"],
        "unsupported_population_search"
    );
    assert!(report["arms"].as_array().unwrap().is_empty());
}

#[test]
fn a_thread_count_beyond_the_machine_keeps_its_slot_and_fails_the_comparison() {
    let report_path = scratch("range.report.json");
    let request = request_file("range.request.json", base(json!({"threads": [1, 100000]})));
    let output = run(request.to_str().unwrap(), &report_path, &[]);
    assert!(
        !output.status.success(),
        "no comparison with the one-thread arm exists"
    );
    let report: Value = serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
    assert_eq!(report["status"], "no_usable_comparison");
    let arms = report["arms"].as_array().unwrap();
    assert_eq!(arms.len(), 2);
    assert_eq!(arms[1]["status"], "refused");
    assert!(arms[1]["reason"]
        .as_str()
        .unwrap()
        .starts_with("thread_count_exceeds_available_parallelism"));
    assert!(arms[1]["attempts"].is_null());
    assert!(report["hardware"]["logical_parallelism"].as_u64().unwrap() >= 1);
    assert!(report["summary"]["per_threads"][1]["speedup_vs_one_thread"].is_null());
}

#[test]
fn the_thread_count_is_the_requests_never_a_flag() {
    let report_path = scratch("flag.report.json");
    let output = run(
        &format!("{FIXTURES}/actual.request.json"),
        &report_path,
        &["--threads", "2"],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("varies the thread count itself"));
}

#[test]
fn a_rank_deficient_synthetic_design_is_refused_with_its_check_attached() {
    // An unused structural parameter is a coordinate no design informs.
    let mut model: Value = serde_json::from_slice(&std::fs::read(MODEL).unwrap()).unwrap();
    model["scientific_model"]["parameters"].as_array_mut().unwrap().push(json!({
        "id": "UNUSED", "value": 1.5, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"
    }));
    let model_path = scratch("unused.model.json");
    std::fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();
    let request = request_file(
        "deficient.request.json",
        base(
            json!({"threads": [1], "data": {"mode": "synthetic", "subjects": 24,
            "random_effects": true, "residual_noise": true}}),
        ),
    );
    let report_path = scratch("deficient.report.json");
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args(["benchmark-fit"])
        .arg(&model_path)
        .args([EVENTS])
        .arg(&request)
        .arg("--output")
        .arg(&report_path)
        .output()
        .unwrap();
    assert!(!output.status.success());
    let report: Value = serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
    assert_eq!(report["status"], "refused");
    assert_eq!(
        report["refusals"][0]["code"],
        "synthetic_design_rank_deficient"
    );
    assert_eq!(report["preflight"]["verdict"], "rank_deficient");
    assert!(
        report["arms"].as_array().unwrap().is_empty(),
        "nothing was timed"
    );
}

#[test]
fn without_output_the_report_itself_is_the_whole_of_stdout() {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args([
            "benchmark-fit",
            MODEL,
            EVENTS,
            &format!("{FIXTURES}/actual.request.json"),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        report["schema_version"],
        "mantra.fit-benchmark-report/v1alpha1"
    );
    assert_eq!(report["status"], "completed");
}
