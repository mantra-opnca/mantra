//! Issue #100: `mantra outputs` reads declared model outputs at selected records and times; the
//! request is a separate artifact, so it never changes the model hash or event fingerprint, and
//! the fitted-mode context is wired to the exact `evaluate-population` JSON.

use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const MODEL: &str = "fixtures/one_compartment_oral.model.json";
const EVENTS: &str = "fixtures/one_compartment_oral.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temp(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "mantra-outputs-{label}-{}.json",
        std::process::id()
    ))
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn outputs(label: &str, request: Value, extra: &[&str]) -> (Output, PathBuf) {
    let request_path = temp(&format!("{label}-request"));
    fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
    let output = temp(label);
    let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["outputs", MODEL, EVENTS])
        .arg(&request_path)
        .args(extra)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    fs::remove_file(request_path).unwrap();
    (result, output)
}

fn read(path: &PathBuf) -> Value {
    let value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    fs::remove_file(path).unwrap();
    value
}

fn request(context: Value, time: f64) -> Value {
    json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": context,
        "schedule": {"kind": "times", "values": [time], "event_side": "after"},
        "row_quantities": [
            {"id": "eta_cl", "source": {"kind": "random_effect", "effect": "ETA_CL"}},
            {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}],
    })
}

#[test]
fn a_request_change_keeps_model_and_event_identity() {
    let typical = json!({"kind": "typical_for_subject"});
    let (a, pa) = outputs("a", request(typical.clone(), 2.0), &[]);
    let (b, pb) = outputs("b", request(typical, 3.0), &[]);
    assert!(a.status.success() && b.status.success());
    let (a, b) = (read(&pa), read(&pb));
    assert_eq!(a["model_hash"], b["model_hash"]);
    assert_eq!(a["event_fingerprint"], b["event_fingerprint"]);
    assert_ne!(a["request_hash"], b["request_hash"]);
    assert_eq!(a["failed_rows"], 0);
}

#[test]
fn conditional_modes_use_the_evaluate_population_json() {
    let evaluation = temp("evaluation");
    let result = mantra(&[
        "evaluate-population",
        MODEL,
        EVENTS,
        "--output",
        evaluation.to_str().unwrap(),
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let modes = json!({"kind": "conditional_modes", "source": "population_evaluation"});
    let (run, path) = outputs(
        "modes",
        request(modes.clone(), 2.0),
        &["--evaluation", evaluation.to_str().unwrap()],
    );
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let report = read(&path);
    let evaluated: Value = serde_json::from_slice(&fs::read(&evaluation).unwrap()).unwrap();
    let eta_cl_first = report["rows"][0]["values"][0]["value"].as_f64().unwrap();
    assert_eq!(
        eta_cl_first,
        evaluated["subjects"][0]["eta"][0].as_f64().unwrap()
    );
    // Without the evaluation the context is an explicit error, never a recomputation.
    let (missing, missing_path) = outputs("missing", request(modes, 2.0), &[]);
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("conditional_modes"));
    let _ = fs::remove_file(missing_path);
    fs::remove_file(evaluation).unwrap();
}

#[test]
fn an_evaluation_from_another_model_or_scenario_is_refused() {
    let evaluation = temp("stamped");
    let result = mantra(&[
        "evaluate-population",
        MODEL,
        EVENTS,
        "--output",
        evaluation.to_str().unwrap(),
    ]);
    assert!(result.status.success());
    let stamped: Value = serde_json::from_slice(&fs::read(&evaluation).unwrap()).unwrap();
    assert!(stamped["source"]["model_hash"].is_string());
    assert!(stamped["source"]["event_fingerprint"].is_string());
    let modes = json!({"kind": "conditional_modes", "source": "population_evaluation"});
    for (field, needle) in [
        ("model_hash", "different model hash"),
        ("event_fingerprint", "different event fingerprint"),
    ] {
        let mut tampered = stamped.clone();
        tampered["source"][field] = json!("deadbeef");
        let path = temp(&format!("tampered-{field}"));
        fs::write(&path, serde_json::to_vec(&tampered).unwrap()).unwrap();
        let (run, out) = outputs(
            field,
            request(modes.clone(), 2.0),
            &["--evaluation", path.to_str().unwrap()],
        );
        assert!(!run.status.success(), "{field} mismatch must be refused");
        assert!(String::from_utf8_lossy(&run.stderr).contains(needle));
        let _ = fs::remove_file(out);
        fs::remove_file(path).unwrap();
    }
    fs::remove_file(evaluation).unwrap();
}
