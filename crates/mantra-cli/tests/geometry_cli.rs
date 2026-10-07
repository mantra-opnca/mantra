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

const BASIC_MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const BASIC_EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

/// `simple_initial` fitted with the default optimizer, as a model package at its maximum-likelihood
/// point: a profile probe is only meaningful where the first-order term vanishes.
fn fitted_basic_model(label: &str) -> PathBuf {
    let fit = temporary_path(&format!("{label}-fit"));
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["fit", BASIC_MODEL, BASIC_EVENTS, "--output"])
        .arg(&fit)
        .status()
        .unwrap();
    assert!(status.success());
    let fitted: Value = serde_json::from_slice(&fs::read(&fit).unwrap()).unwrap();
    fs::remove_file(fit).unwrap();
    let mut package: Value =
        serde_json::from_slice(&fs::read(root().join(BASIC_MODEL)).unwrap()).unwrap();
    package["scientific_model"] = fitted["model"].clone();
    let path = temporary_path(&format!("{label}-model"));
    fs::write(&path, serde_json::to_vec(&package).unwrap()).unwrap();
    path
}

const PROFILE_REQUEST: &str = r#"{"schema_version":"mantra.geometry-request/v1alpha2",
    "information_kind":"population_laplace_nll_observed_hessian",
    "finite_difference_step":1e-4,"rank_relative_tolerance":1e-10,"ill_condition_threshold":1e8,
    "fixed_chart_radius":0.1,"information_distance":1.0,
    "information_scaled_chart_radius_cap":0.5,"weak_direction_count":1,
    "profile_probes":{"points_per_side":2}}"#;

#[test]
fn profile_probes_follow_the_straight_probes_at_a_fitted_point() {
    let model = fitted_basic_model("profile-probes");
    let (ok, report) = run_geometry(
        model.to_str().unwrap(),
        BASIC_EVENTS,
        PROFILE_REQUEST,
        "profile",
    );
    fs::remove_file(model).unwrap();
    assert!(ok);
    let straight = report["weak_direction_probes"].as_array().unwrap();
    let profiles = report["profile_probes"].as_array().unwrap();
    // One profile per straight probe (two scalings of one weak direction), same direction and radius.
    assert_eq!(profiles.len(), straight.len());
    for (profile, straight) in profiles.iter().zip(straight) {
        assert_eq!(profile["direction_index"], straight["direction_index"]);
        assert_eq!(profile["scaling"], straight["scaling"]);
        assert_eq!(profile["chart_radius"], straight["chart_radius"]);
        assert_eq!(profile["status"], "ok", "{profile}");
        let denominators = &profile["denominators"];
        assert_eq!(denominators["requested"], 5);
        assert_eq!(denominators["evaluated"], 5);
        let points = profile["points"].as_array().unwrap();
        // The grid contains t = 0 and both ends exactly.
        assert_eq!(points[2]["t"], 0.0);
        let radius = profile["chart_radius"].as_f64().unwrap();
        assert!((points[4]["t"].as_f64().unwrap() - radius).abs() < 1e-12);
        // The profile minimizes over a set containing the straight endpoint, so it can never exceed
        // the straight objective there: p(t) <= f(x0 + t u) = anchor + straight change.
        let anchor = profile["anchor_objective"].as_f64().unwrap();
        for branch in straight["branches"].as_array().unwrap() {
            let endpoint = anchor + branch["objective_change"].as_f64().unwrap();
            let sign = branch["sign"].as_i64().unwrap();
            let point = if sign > 0 { &points[4] } else { &points[0] };
            let profiled = point["profiled_objective"].as_f64().unwrap();
            assert!(profiled <= endpoint + 1e-6, "{profiled} > {endpoint}");
        }
        // At the maximum of the likelihood with the exact Hessian of the scored objective, the
        // symmetric mean of the profile is the quadratic prediction up to O(radius^2).
        let ratio = profile["symmetric_mean_over_prediction"].as_f64().unwrap();
        assert!(
            (ratio - 1.0).abs() < 0.1,
            "profile / quadratic prediction = {ratio}"
        );
        assert!(profile["nuisance_treatment"]
            .as_str()
            .unwrap()
            .contains("orthogonal complement"));
        assert_eq!(profile["unit_direction"].as_array().unwrap().len(), 11);
    }
}

fn profile_request(profile_probes: Option<Value>) -> String {
    let mut request: Value = serde_json::from_str(PROFILE_REQUEST).unwrap();
    match profile_probes {
        Some(value) => request["profile_probes"] = value,
        None => {
            request.as_object_mut().unwrap().remove("profile_probes");
        }
    }
    request.to_string()
}

#[test]
fn profile_probes_are_absent_unless_requested() {
    let (ok, report) = run_geometry(
        BASIC_MODEL,
        BASIC_EVENTS,
        &profile_request(None),
        "no-profile",
    );
    assert!(ok);
    assert!(report.get("profile_probes").is_none());
}

#[test]
fn an_invalid_profile_probe_request_is_rejected_without_output() {
    let (ok, report) = run_geometry(
        BASIC_MODEL,
        BASIC_EVENTS,
        &profile_request(Some(serde_json::json!({"points_per_side": 0}))),
        "bad-profile",
    );
    assert!(!ok);
    assert!(report.is_null());
}
