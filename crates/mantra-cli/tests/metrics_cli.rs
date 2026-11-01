//! Issue #64: `mantra metrics` applies a derived-metric request to a scenario and writes a typed
//! report; a request never changes the model hash, and unsupported layers fail loudly.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temporary_path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "mantra-metrics-{label}-{}.json",
        std::process::id()
    ))
}

fn metrics(model: &str, events: &str, request: &str, extra: &[&str]) -> (Output, PathBuf) {
    let output = temporary_path(request.rsplit('/').next().unwrap());
    let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["metrics", model, events, request])
        .args(extra)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    (result, output)
}

fn read(path: &PathBuf) -> Value {
    let value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    fs::remove_file(path).unwrap();
    value
}

const ORAL_MODEL: &str = "fixtures/one_compartment_oral.model.json";
const ORAL_EVENTS: &str = "fixtures/one_compartment_oral.events.json";
const PD_MODEL: &str = "validation/derived_metrics/fixtures/indirect_response.model.json";
const PD_EVENTS: &str = "validation/derived_metrics/fixtures/indirect_response.events.json";

fn metric<'a>(report: &'a Value, subject: usize, id: &str) -> &'a Value {
    report["results"][subject]["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == id)
        .unwrap()
}

#[test]
fn writes_a_typed_report_with_provenance() {
    let (result, path) = metrics(
        ORAL_MODEL,
        ORAL_EVENTS,
        "validation/derived_metrics/fixtures/oral_continuous.derived-metric-request.json",
        &[],
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report = read(&path);
    // A v1alpha1 request is read losslessly and answered by the one v1alpha2 report (#255).
    assert_eq!(
        report["schema_version"],
        "mantra.derived-metric-report/v1alpha2"
    );
    assert_eq!(report["endpoint_id"], "DV");
    assert_eq!(report["results"].as_array().unwrap().len(), 2);
    assert_eq!(metric(&report, 0, "auc_0_24")["status"], "ok");
    assert_eq!(
        metric(&report, 0, "never_reaches_50")["status"],
        "no_crossing"
    );
    assert!(
        metric(&report, 0, "cmax")["certificate"]["evaluations"]
            .as_u64()
            .unwrap()
            > 0
    );
    for key in ["model_hash", "scenario_fingerprint", "request_hash"] {
        assert_eq!(report[key].as_str().unwrap().len(), 64, "{key}");
    }
}

#[test]
fn the_request_never_changes_the_model_hash_and_endpoint_selection_is_respected() {
    let (a, path_a) = metrics(
        PD_MODEL,
        PD_EVENTS,
        "validation/derived_metrics/fixtures/pd_response.derived-metric-request.json",
        &[],
    );
    let (b, path_b) = metrics(
        PD_MODEL,
        PD_EVENTS,
        "validation/derived_metrics/fixtures/pd_concentration.derived-metric-request.json",
        &[],
    );
    assert!(a.status.success() && b.status.success());
    let (response, concentration) = (read(&path_a), read(&path_b));
    assert_eq!(response["model_hash"], concentration["model_hash"]);
    assert_eq!(
        response["scenario_fingerprint"],
        concentration["scenario_fingerprint"]
    );
    assert_ne!(response["request_hash"], concentration["request_hash"]);
    assert_eq!(response["endpoint_id"], "RESP");
    assert_eq!(concentration["endpoint_id"], "CONC");
    let nadir = metric(&response, 0, "nadir")["value"].as_f64().unwrap();
    let peak_amount = metric(&concentration, 0, "peak_amount")["value"]
        .as_f64()
        .unwrap();
    assert!((nadir - 8.228).abs() < 1e-2, "{nadir}");
    assert!((peak_amount - 100.0).abs() < 1e-6, "{peak_amount}");
}

#[test]
fn unsupported_layers_and_missing_event_side_fail_with_an_explicit_message() {
    let request = temporary_path("bad-request");
    fs::write(
        &request,
        r#"{"schema_version": "mantra.derived-metric-request/v1alpha1",
            "target": {"endpoint": "DV"},
            "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0}},
            "metrics": [{"id": "auc", "kind": "integral"}]}"#,
    )
    .unwrap();
    let (result, _) = metrics(ORAL_MODEL, ORAL_EVENTS, request.to_str().unwrap(), &[]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("event_side"));

    fs::write(
        &request,
        r#"{"schema_version": "mantra.derived-metric-request/v1alpha1",
            "target": {"endpoint": "DV"},
            "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0},
                           "event_side": "after"},
            "metrics": [{"id": "auc", "kind": "integral"}],
            "population": {"kind": "population", "draws": 10}}"#,
    )
    .unwrap();
    let (result, _) = metrics(ORAL_MODEL, ORAL_EVENTS, request.to_str().unwrap(), &[]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("seed"));
    fs::remove_file(&request).unwrap();
}

#[test]
fn unknown_metric_kinds_and_fields_are_rejected_by_the_schema_types() {
    let request = temporary_path("unknown-kind");
    fs::write(
        &request,
        r#"{"schema_version": "mantra.derived-metric-request/v1alpha1",
            "target": {"endpoint": "DV"},
            "trajectory": {"kind": "continuous_prediction", "window": {"start": 1.0, "end": 24.0}},
            "metrics": [{"id": "x", "kind": "auc_infinity"}]}"#,
    )
    .unwrap();
    let (result, _) = metrics(ORAL_MODEL, ORAL_EVENTS, request.to_str().unwrap(), &[]);
    assert!(!result.status.success());
    fs::remove_file(&request).unwrap();
}

#[test]
fn population_and_parameter_uncertainty_layers_write_summaries_with_denominators() {
    let (result, path) = metrics(
        ORAL_MODEL,
        ORAL_EVENTS,
        "validation/derived_metrics/fixtures/oral_population.derived-metric-request.json",
        &[],
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report = read(&path);
    assert_eq!(report["provenance"]["rng"]["algorithm"], "ChaCha8");
    let summary = &report["population_summaries"][0];
    assert_eq!(summary["requested"], 2000);
    assert_eq!(summary["failed"], 0);
    assert_eq!(summary["quantiles"].as_array().unwrap().len(), 5);

    let (result, path) = metrics(
        "validation/geometric_uncertainty/fixtures/positive_initial.model.json",
        ORAL_EVENTS,
        "validation/derived_metrics/fixtures/oral_parameter_uncertainty.derived-metric-request.json",
        &[
            "--parameter-uncertainty-report",
            "validation/simulation/reports/parameter_uncertainty_source.json",
        ],
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report = read(&path);
    assert_eq!(
        report["provenance"]["parameter_uncertainty"]["parameter_draws"],
        20
    );
    assert_eq!(report["population_summaries"][0]["requested"], 2000);
    let first = &report["results"][0];
    assert!(first["parameter_draw"].is_u64() && first["variability_draw"].is_u64());

    // Without the outer draws the request is refused, not defaulted.
    let (result, _) = metrics(
        "validation/geometric_uncertainty/fixtures/positive_initial.model.json",
        ORAL_EVENTS,
        "validation/derived_metrics/fixtures/oral_parameter_uncertainty.derived-metric-request.json",
        &[],
    );
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("parameter draws"));
}

#[test]
fn a_periodic_regimen_reports_steady_state_evidence_per_realisation() {
    let (result, path) = metrics(
        "fixtures/one_compartment_iv_initial_state.model.json",
        "validation/derived_metrics/fixtures/regimen_scenario.events.json",
        "validation/derived_metrics/fixtures/steady_state_iv_bolus.derived-metric-request.json",
        &[],
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report = read(&path);
    let steady = &report["results"][0]["steady_state"];
    assert_eq!(steady["policy"], "periodic_convergence");
    assert_eq!(steady["converged"], true);
    assert_eq!(steady["criterion"]["state_components"][0], "central");
    let auc = metric(&report, 0, "auc_tau")["value"].as_f64().unwrap();
    assert!((auc - 25.0).abs() < 1e-7, "AUC_tau = dose / CL, got {auc}");

    // The same regimen on an event document that also doses is refused, not merged.
    let (result, _) = metrics(
        "fixtures/one_compartment_iv_initial_state.model.json",
        "fixtures/one_compartment_iv_initial_state.events.json",
        "validation/derived_metrics/fixtures/steady_state_iv_bolus.derived-metric-request.json",
        &[],
    );
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("replaces the scenario's dosing"));
}

#[test]
fn an_ebe_source_is_read_relative_to_the_request_and_bundled_with_the_report() {
    // Issue #255: evaluate the population, point a request at its evaluation by a relative path,
    // and write a run bundle: it verifies, and it holds the request, the report and the artifact
    // the effects were read from.
    let directory = std::env::temp_dir().join(format!("mantra-metrics-ebe-{}", std::process::id()));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    let evaluation = directory.join("evaluation.json");
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["evaluate-population", ORAL_MODEL, ORAL_EVENTS, "--output"])
        .arg(&evaluation)
        .status()
        .unwrap();
    assert!(status.success());
    let request = directory.join("request.json");
    fs::write(
        &request,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.derived-metric-request/v1alpha2",
            "target": {"endpoint": "DV"},
            "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0},
                           "event_side": "after"},
            "population": {"kind": "individual",
                           "source": {"kind": "ebe", "artifact": "evaluation.json",
                                      "subject": "subject-1"}},
            "metrics": [{"id": "auc", "kind": "integral"}]
        }))
        .unwrap(),
    )
    .unwrap();
    let bundle = directory.join("bundle");
    let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["metrics", ORAL_MODEL, ORAL_EVENTS])
        .arg(&request)
        .arg("--bundle")
        .arg(&bundle)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let verified = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .arg("verify-bundle")
        .arg(&bundle)
        .status()
        .unwrap();
    assert!(verified.success());
    let report: Value =
        serde_json::from_slice(&fs::read(bundle.join("derived-metric-report.json")).unwrap())
            .unwrap();
    assert_eq!(report["results"].as_array().unwrap().len(), 1);
    assert_eq!(
        report["provenance"]["individual_effects"]["subject"],
        "subject-1"
    );
    assert_eq!(
        report["provenance"]["individual_effects"]["artifact_kind"],
        "population_evaluation"
    );
    assert!(bundle.join("individual-effects-source.json").exists());
    assert!(bundle.join("derived-metric-request.json").exists());
    fs::remove_dir_all(&directory).unwrap();
}
