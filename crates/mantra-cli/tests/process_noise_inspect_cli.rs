//! Issue #22, SDE slice 1: `inspect-model` shows a component's declared process noise (drivers,
//! interpretation, each diffusion entry by state and driver, what the diffusion reads) and how the
//! plan is scored: by the exact Kalman law, or every code refusing it. A deterministic model shows
//! no `process_noise` key.

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const SDE: &str = "validation/differential_classes/slices/sde/oral_process_noise.model.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn inspect(label: &str, model: &Path) -> Value {
    let output_path = std::env::temp_dir().join(format!(
        "mantra-process-noise-inspect-{label}-{}",
        std::process::id()
    ));
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .arg("inspect-model")
        .arg(model)
        .arg("--output")
        .arg(&output_path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}: {}",
        model.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    let json = serde_json::from_slice(&fs::read(&output_path).unwrap()).unwrap();
    let _ = fs::remove_file(output_path);
    json
}

fn component(report: &Value) -> &Value {
    &report["execution"]["components"][0]
}

#[test]
fn inspect_model_shows_process_noise_and_its_exact_law() {
    let report = inspect("exact", &root().join(SDE));
    assert_eq!(
        component(&report)["process_noise"],
        json!({
            "drivers": ["w"],
            "interpretation": "ito",
            "entries": [{"state": "Central", "driver": "w"}],
            "constant_in_state": true,
            "state_reads": [],
            "reads_time": false,
            "scoring": {"law": "kalman_innovation"},
        })
    );
}

#[test]
fn inspect_model_names_every_code_refusing_the_exact_law() {
    // A diffusion that reads the state: the plan compiles and simulates, and its scoring is
    // refused by a recorded code, which `inspect-model` must show rather than the law's name.
    let mut model: Value = serde_json::from_slice(&fs::read(root().join(SDE)).unwrap()).unwrap();
    model["scientific_model"]["components"][0]["process_noise"]["diffusion"]["Central"]["w"] = json!({
        "op": "multiply",
        "args": [{"op": "individual", "id": "SW_i"}, {"op": "state", "id": "Central"}],
    });
    let path = std::env::temp_dir().join(format!(
        "mantra-process-noise-state-dependent-{}.model.json",
        std::process::id()
    ));
    fs::write(&path, serde_json::to_vec_pretty(&model).unwrap()).unwrap();
    let report = inspect("refused", &path);
    let _ = fs::remove_file(&path);
    let noise = &component(&report)["process_noise"];
    assert_eq!(noise["constant_in_state"], json!(false));
    assert_eq!(noise["state_reads"], json!(["Central"]));
    let codes: Vec<&str> = noise["scoring"]["refused"]
        .as_array()
        .expect("a refused plan lists its codes")
        .iter()
        .map(|reason| reason["code"].as_str().unwrap())
        .collect();
    assert!(
        codes.contains(&"state_dependent_diffusion"),
        "codes: {codes:?}"
    );
    assert!(noise["scoring"].get("law").is_none());
}

#[test]
fn a_deterministic_model_shows_no_process_noise() {
    let report = inspect(
        "deterministic",
        &root().join("fixtures/one_compartment_oral.model.json"),
    );
    assert!(component(&report).get("process_noise").is_none());
}
