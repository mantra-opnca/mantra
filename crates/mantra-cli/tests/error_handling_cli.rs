use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temporary_path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!("mantra-{label}-{}.json", std::process::id()))
}

#[test]
fn evaluate_population_cli_short_circuits_by_default_with_actionable_hint() {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "evaluate-population",
            "validation/error-handling/fixtures/oral_lognormal.model.json",
            "validation/error-handling/fixtures/mixed_population.events.json",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("subject subject-2 failed during ConditionalModeSearch"));
    assert!(stderr.contains("--capture-failures"));
    assert!(stderr.contains("capture_subject_failures"));
    assert!(stderr.contains("opting in does not fix the error, it accepts and reports it"));
}

#[test]
fn evaluate_population_cli_captures_failures_when_flag_provided() {
    let report_path = temporary_path("eval-partial-success");
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "evaluate-population",
            "validation/error-handling/fixtures/oral_lognormal.model.json",
            "validation/error-handling/fixtures/mixed_population.events.json",
            "--capture-failures",
            "--output",
        ])
        .arg(&report_path)
        .status()
        .unwrap();

    assert!(status.success());
    let report: Value = serde_json::from_slice(&fs::read(&report_path).unwrap()).unwrap();
    assert_eq!(report["status"], "partial_success");
    assert_eq!(report["total_subjects"], 3);
    assert_eq!(report["evaluated_subjects"], 2);
    assert_eq!(report["failed_subjects"], 1);
    assert!(report["objective"].is_number());
    assert_eq!(report["subjects"].as_array().unwrap().len(), 2);
    let failures = report["failures"].as_array().unwrap();
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0]["subject"], "subject-2");
    assert_eq!(failures[0]["stage"], "conditional_mode_search");
    assert_eq!(failures[0]["error_kind"], "prediction_failed");
    assert!(report["population_failure"].is_null());

    let _ = fs::remove_file(report_path);
}

#[test]
fn evaluate_population_cli_documents_total_failure_when_all_fail() {
    let report_path = temporary_path("eval-total-failure");
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "evaluate-population",
            "validation/error-handling/fixtures/oral_lognormal.model.json",
            "validation/error-handling/fixtures/all_adversarial_population.events.json",
            "--capture-failures",
            "--output",
        ])
        .arg(&report_path)
        .status()
        .unwrap();

    assert!(status.success());
    let report: Value = serde_json::from_slice(&fs::read(&report_path).unwrap()).unwrap();
    assert_eq!(report["status"], "failed");
    assert_eq!(report["total_subjects"], 2);
    assert_eq!(report["evaluated_subjects"], 0);
    assert_eq!(report["failed_subjects"], 2);
    assert!(report["objective"].is_null());
    assert!(report["subjects"].as_array().unwrap().is_empty());
    let failures = report["failures"].as_array().unwrap();
    assert_eq!(failures.len(), 2);
    assert!(report["population_failure"]
        .as_str()
        .unwrap()
        .contains("all 2 subjects in the population failed"));

    let _ = fs::remove_file(report_path);
}

#[test]
fn simulate_cli_short_circuits_by_default_with_actionable_hint() {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "simulate",
            "validation/error-handling/fixtures/oral_lognormal.model.json",
            "validation/error-handling/fixtures/mixed_population.events.json",
            "--with-variability",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("replicate 0 subject subject-2 failed simulation"));
    assert!(stderr.contains("--capture-failures"));
}

#[test]
fn simulate_cli_captures_failures_when_flag_provided() {
    let report_path = temporary_path("sim-partial-success");
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "simulate",
            "validation/error-handling/fixtures/oral_lognormal.model.json",
            "validation/error-handling/fixtures/mixed_population.events.json",
            "--with-variability",
            "--capture-failures",
            "--output",
        ])
        .arg(&report_path)
        .status()
        .unwrap();

    assert!(status.success());
    let report: Value = serde_json::from_slice(&fs::read(&report_path).unwrap()).unwrap();
    assert_eq!(
        report["schema_version"],
        "mantra.simulation-report/v1alpha1"
    );
    let failures = report["failures"].as_array().unwrap();
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0]["subject"], "subject-2");
    assert_eq!(failures[0]["error_kind"], "observation_noise_failed");
    assert!(!report["records"].as_array().unwrap().is_empty());
    assert!(report["simulation_failure"].is_null());

    let _ = fs::remove_file(report_path);
}

#[test]
fn simulate_cli_documents_total_failure_when_all_fail() {
    let report_path = temporary_path("sim-total-failure");
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "simulate",
            "validation/error-handling/fixtures/oral_lognormal.model.json",
            "validation/error-handling/fixtures/all_adversarial_population.events.json",
            "--with-variability",
            "--capture-failures",
            "--output",
        ])
        .arg(&report_path)
        .status()
        .unwrap();

    assert!(status.success());
    let report: Value = serde_json::from_slice(&fs::read(&report_path).unwrap()).unwrap();
    assert_eq!(
        report["schema_version"],
        "mantra.simulation-report/v1alpha1"
    );
    let failures = report["failures"].as_array().unwrap();
    assert_eq!(failures.len(), 2);
    assert!(report["records"].as_array().unwrap().is_empty());
    assert!(report["simulation_failure"]
        .as_str()
        .unwrap()
        .contains("all 2 simulation tasks failed"));

    let _ = fs::remove_file(report_path);
}

#[test]
fn fit_cli_short_circuits_by_default_on_subject_failure() {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit",
            "validation/error-handling/fixtures/oral_1eta_lognormal.model.json",
            "validation/error-handling/fixtures/mixed_population.events.json",
            "--max-iterations",
            "5",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("subject subject-2 failed during ConditionalModeSearch"));
    assert!(stderr.contains("--capture-failures"));
    assert!(stderr.contains("capture_subject_failures"));
}

#[test]
fn fit_cli_captures_failures_when_flag_provided() {
    let report_path = temporary_path("fit-capture-failures");
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit",
            "validation/error-handling/fixtures/oral_1eta_lognormal.model.json",
            "validation/error-handling/fixtures/mixed_population.events.json",
            "--max-iterations",
            "5",
            "--capture-failures",
            "--output",
        ])
        .arg(&report_path)
        .status()
        .unwrap();

    assert!(status.success());
    let report: Value = serde_json::from_slice(&fs::read(&report_path).unwrap()).unwrap();
    let pop_eval = &report["population_evaluation"];
    assert_eq!(pop_eval["total_subjects"], 3);
    assert_eq!(pop_eval["evaluated_subjects"], 2);
    assert_eq!(pop_eval["failed_subjects"], 1);
    let failures = pop_eval["failures"].as_array().unwrap();
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0]["subject"], "subject-2");

    let _ = fs::remove_file(report_path);
}

#[test]
fn fit_cli_supports_no_retry_captured_subjects_flag() {
    let report_path = temporary_path("fit-no-retry-captured");
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit",
            "validation/error-handling/fixtures/oral_1eta_lognormal.model.json",
            "validation/error-handling/fixtures/mixed_population.events.json",
            "--max-iterations",
            "5",
            "--capture-failures",
            "--no-retry-captured-subjects",
            "--output",
        ])
        .arg(&report_path)
        .status()
        .unwrap();

    assert!(status.success());
    let report: Value = serde_json::from_slice(&fs::read(&report_path).unwrap()).unwrap();
    let pop_eval = &report["population_evaluation"];
    assert_eq!(pop_eval["total_subjects"], 3);
    assert_eq!(pop_eval["evaluated_subjects"], 2);
    assert_eq!(pop_eval["failed_subjects"], 1);
    let failures = pop_eval["failures"].as_array().unwrap();
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0]["subject"], "subject-2");

    let _ = fs::remove_file(report_path);
}
