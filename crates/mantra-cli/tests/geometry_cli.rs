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
fn geometry_command_accepts_request_file_and_writes_versioned_report() {
    let output = temporary_path("geometry-report");
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "geometry",
            "fixtures/one_compartment_oral.model.json",
            "fixtures/one_compartment_oral.events.json",
            "--request",
            "validation/geometry/fixtures/oral.geometry-request.json",
            "--output",
        ])
        .arg(&output)
        .status()
        .unwrap();
    assert!(status.success());
    let report: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert_eq!(report["schema_version"], "mantra.geometry-report/v1alpha1");
    assert_eq!(report["status"], "warning");
    assert_eq!(report["weak_direction_probes"].as_array().unwrap().len(), 2);
    fs::remove_file(output).unwrap();
}

#[test]
fn geometry_command_rejects_invalid_request_without_output() {
    let request = temporary_path("invalid-geometry-request");
    let output = temporary_path("invalid-geometry-report");
    fs::write(
        &request,
        r#"{"schema_version":"mantra.geometry-request/v1alpha1","fixed_chart_radius":-1}"#,
    )
    .unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "geometry",
            "fixtures/one_compartment_oral.model.json",
            "fixtures/one_compartment_oral.events.json",
            "--request",
        ])
        .arg(&request)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(!output.exists());
    fs::remove_file(request).unwrap();
}

#[test]
fn validate_data_command_migrates_legacy_event_array() {
    let output = temporary_path("legacy-events");
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "validate-data",
            "fixtures/one_compartment_oral.events.v1alpha1.json",
            "--output",
        ])
        .arg(&output)
        .status()
        .unwrap();
    assert!(status.success());
    let population: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert_eq!(population["total_records"], 4);
    assert_eq!(
        population["subjects"][0]["events"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    fs::remove_file(output).unwrap();
}

#[test]
fn validate_data_command_rejects_unsupported_event_version() {
    let events = temporary_path("unsupported-events");
    let output = temporary_path("unsupported-events-output");
    fs::write(
        &events,
        r#"{"schema_version":"mantra.events/v99","records":[]}"#,
    )
    .unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["validate-data"])
        .arg(&events)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(!output.exists());
    fs::remove_file(events).unwrap();
}
