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
    assert_eq!(report["schema_version"], "mantra.geometry-report/v1alpha2");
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
        r#"{"schema_version":"mantra.geometry-request/v1alpha2","fixed_chart_radius":-1}"#,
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

fn run_geometry(model: &str, events: &str, request: &str, label: &str) -> (bool, Value) {
    let request_path = temporary_path(&format!("{label}-request"));
    let output = temporary_path(&format!("{label}-report"));
    fs::write(&request_path, request).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["geometry", model, events, "--request"])
        .arg(&request_path)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    let report = if output.exists() {
        let value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
        fs::remove_file(&output).unwrap();
        value
    } else {
        Value::Null
    };
    fs::remove_file(request_path).unwrap();
    (result.status.success(), report)
}

const MM_MODEL: &str = "fixtures/one_compartment_michaelis_menten_multi_dose.model.json";
const MM_EVENTS: &str = "fixtures/one_compartment_michaelis_menten_multi_dose.events.json";

#[test]
fn curvature_request_reports_provenance_curvature_and_no_geodesics_when_not_requested() {
    let (ok, report) = run_geometry(
        MM_MODEL,
        MM_EVENTS,
        r#"{"schema_version":"mantra.geometry-request/v1alpha2",
            "information_kind":"individual_expected_fim_at_eta_zero",
            "finite_difference_step":1e-5,"rank_relative_tolerance":1e-10,"ill_condition_threshold":1e8,
            "fixed_chart_radius":0.1,"information_distance":1.0,
            "information_scaled_chart_radius_cap":0.5,"weak_direction_count":2,
            "curvature":{"metric_derivative_step":0.001,"refinement_factor":2.0,
              "stability_tolerance":0.05,"stability_absolute_floor":1e-6,
              "sectional_plane_rule":"weak_vs_strongest","direction_count":1,
              "geodesic_information_distance":null,"geodesic_integration_steps":8,
              "max_path_samples":5,"regularization":{"policy":"none"}}}"#,
        "curvature-cli",
    );
    assert!(ok);
    let curvature = &report["curvature"];
    assert_eq!(curvature["status"], "ok");
    assert!(curvature["scalar_curvature"].as_f64().unwrap().is_finite());
    assert_eq!(curvature["metric_evaluations"]["failed"], 0);
    assert!(curvature["sign_convention"]
        .as_str()
        .unwrap()
        .contains("unit sphere K = +1"));
    let provenance = &report["metric_field_provenance"];
    assert_eq!(
        provenance["information_kind"],
        "individual_expected_fim_at_eta_zero"
    );
    assert_eq!(provenance["regularization"]["policy"], "none");
    assert!(report["geodesic_probes"].is_null());
}

#[test]
fn curvature_request_on_an_observed_hessian_is_explicitly_unsupported() {
    let (ok, report) = run_geometry(
        "fixtures/one_compartment_oral.model.json",
        "fixtures/one_compartment_oral.events.json",
        r#"{"schema_version":"mantra.geometry-request/v1alpha2",
            "information_kind":"population_observed_hessian",
            "finite_difference_step":1e-5,"rank_relative_tolerance":1e-10,"ill_condition_threshold":1e8,
            "fixed_chart_radius":0.1,"information_distance":1.0,
            "information_scaled_chart_radius_cap":0.5,"weak_direction_count":2,
            "curvature":{"metric_derivative_step":0.001,"refinement_factor":2.0,
              "stability_tolerance":0.05,"stability_absolute_floor":1e-6,
              "sectional_plane_rule":"weak_vs_strongest","direction_count":1,
              "geodesic_information_distance":null,"geodesic_integration_steps":8,
              "max_path_samples":5,"regularization":{"policy":"none"}}}"#,
        "curvature-observed-hessian-cli",
    );
    assert!(ok);
    assert_eq!(report["status"], "unsupported");
    assert!(report["curvature"].is_null());
    assert!(report["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["code"] == "curvature_unsupported_for_information_kind"));
}

#[test]
fn the_previous_request_version_is_rejected() {
    let (ok, report) = run_geometry(
        MM_MODEL,
        MM_EVENTS,
        r#"{"schema_version":"mantra.geometry-request/v1alpha1"}"#,
        "geometry-v1alpha1-cli",
    );
    assert!(!ok);
    assert!(report.is_null());
}
