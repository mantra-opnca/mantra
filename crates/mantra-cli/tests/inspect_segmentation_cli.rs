//! `mantra inspect-segmentation` (issue #293): the segmented analysis of an inferred occasion
//! process at the model's parameters, its candidates echoed, its posterior summaries consistent,
//! and a subject past the request's cap refused by name.

use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const MODEL: &str = "fixtures/one_compartment_oral_segmented_iov.model.json";
const EVENTS: &str = "fixtures/one_compartment_oral_iov.events.json";
const REQUEST: &str = "fixtures/one_compartment_oral_segmented_iov.segmentation-request.json";

fn run(arguments: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(arguments)
        .output()
        .unwrap()
}

#[test]
fn the_report_echoes_candidates_and_its_posteriors_are_consistent() {
    let output = run(&[
        "inspect-segmentation",
        MODEL,
        EVENTS,
        "--segmentation-request",
        REQUEST,
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        report["schema_version"],
        "mantra.segmentation-report/v1alpha1"
    );
    assert_eq!(report["objective"], "SegmentedIovMixtureLaplace");
    assert_eq!(report["boundary_support"], "compiled_record_cuts");
    let mixture = report["mixture_objective"].as_f64().unwrap();
    let profile = report["profile_objective"].as_f64().unwrap();
    assert!(profile >= mixture);
    for subject in report["subjects"].as_array().unwrap() {
        let posterior: f64 = subject["posterior_by_count"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .sum();
        assert!((posterior - 1.0).abs() < 1e-12, "{subject}");
        let prior: f64 = subject["prior_by_count"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .sum();
        assert!((prior - 1.0).abs() < 1e-12, "{subject}");
        assert!(subject["profile_gap"].as_f64().unwrap() >= 0.0);
        assert_eq!(
            subject["inclusion"].as_array().unwrap().len(),
            subject["candidates"].as_array().unwrap().len()
        );
        let top = subject["top"].as_array().unwrap();
        assert!(!top.is_empty() && top.len() <= 5);
        assert_eq!(top[0]["cuts"], subject["map"]["cuts"]);
    }
}

#[test]
fn a_subject_past_the_cap_and_a_model_without_the_block_are_refused() {
    let directory =
        std::env::temp_dir().join(format!("inspect-segmentation-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let mut request: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root().join(REQUEST)).unwrap()).unwrap();
    request["support"]["max_configurations"] = serde_json::json!(3);
    let capped = directory.join("capped.json");
    std::fs::write(&capped, serde_json::to_vec(&request).unwrap()).unwrap();
    let output = run(&[
        "inspect-segmentation",
        MODEL,
        EVENTS,
        "--segmentation-request",
        capped.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("max_configurations of 3"), "{stderr}");
    let output = run(&[
        "inspect-segmentation",
        "fixtures/one_compartment_oral_iov_formulation.model.json",
        EVENTS,
        "--segmentation-request",
        REQUEST,
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("inferred_occasion"), "{stderr}");
    let _ = std::fs::remove_dir_all(&directory);
}
