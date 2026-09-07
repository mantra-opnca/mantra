use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn temporary_directory(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "mantra-{label}-{}-{}",
        std::process::id(),
        std::thread::current().name().unwrap_or("test")
    ));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

#[test]
fn bind_data_writes_events_and_versioned_report() {
    let directory = temporary_directory("bind-success");
    let events = directory.join("events.json");
    let report = directory.join("report.json");
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args([
            "bind-data",
            "../../fixtures/one_compartment_oral.csv",
            "--binding",
            "../../fixtures/one_compartment_oral.binding.json",
            "--output",
            events.to_str().unwrap(),
            "--report-output",
            report.to_str().unwrap(),
        ])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .status()
        .unwrap();
    assert!(status.success());
    let events: Value = serde_json::from_slice(&fs::read(events).unwrap()).unwrap();
    let report: Value = serde_json::from_slice(&fs::read(report).unwrap()).unwrap();
    assert_eq!(events["schema_version"], "mantra.events/v1alpha4");
    assert_eq!(
        report["schema_version"],
        "mantra.data-binding-report/v1alpha1"
    );
    assert_eq!(report["status"], "success");
}

#[test]
fn failed_bind_data_writes_report_without_event_output() {
    let directory = temporary_directory("bind-failure");
    let source = directory.join("bad.csv");
    let events = directory.join("events.json");
    let report = directory.join("report.json");
    fs::write(
        &source,
        "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER\ns1,0,99,,1,0,0,,\n",
    )
    .unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args([
            "bind-data",
            source.to_str().unwrap(),
            "--binding",
            "../../fixtures/one_compartment_oral.binding.json",
            "--output",
            events.to_str().unwrap(),
            "--report-output",
            report.to_str().unwrap(),
        ])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .status()
        .unwrap();
    assert!(!status.success());
    assert!(!events.exists());
    let report: Value = serde_json::from_slice(&fs::read(report).unwrap()).unwrap();
    assert_eq!(report["status"], "failed");
    assert_eq!(report["canonical_record_count"], 0);
}
