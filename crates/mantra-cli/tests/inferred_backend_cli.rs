//! Issue #92: a `mammillary_linear` model past the analytical kernel's three peripherals runs on
//! the matrix-exponential backend, and the CLI says so where a user would look: `inspect-model`
//! names the resolved backend and the notice, every model-and-events command says the notice once
//! on stderr, a run bundle carries it, and solver telemetry counts the exponentials by dimension.
//! A model the analytical kernel executes says nothing new and its bundle is what it was.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

const FIVE: [&str; 2] = [
    "fixtures/mammillary_five_compartment.model.json",
    "fixtures/mammillary_five_compartment.events.json",
];
const THREE: [&str; 2] = [
    "fixtures/mammillary_three_compartment.model.json",
    "fixtures/mammillary_three_compartment.events.json",
];
const NOTICE: &str = "warning: mammillary_linear `PK` executes on the matrix_exponential backend";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "mantra-inferred-backend-{label}-{}",
        std::process::id()
    ))
}

/// Runs `mantra` with `args`, writing its JSON to a scratch file; returns the JSON and stderr.
fn run(label: &str, args: &[&str]) -> (Value, String) {
    let output_path = scratch(label);
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .arg("--output")
        .arg(&output_path)
        .output()
        .unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{args:?}: {stderr}");
    let json = serde_json::from_slice(&fs::read(&output_path).unwrap()).unwrap();
    let _ = fs::remove_file(output_path);
    (json, stderr)
}

#[test]
fn inspect_model_reports_the_resolved_backend_and_the_notice() {
    let (report, _) = run("inspect-five", &["inspect-model", FIVE[0]]);
    let execution = &report["execution"];
    assert_eq!(
        execution["components"][0]["authored_kind"],
        "mammillary_linear"
    );
    assert_eq!(
        execution["components"][0]["resolved_backend"],
        "matrix_exponential"
    );
    let notices = execution["notices"].as_array().unwrap();
    assert_eq!(notices.len(), 1);
    assert_eq!(notices[0]["code"], "inferred_matrix_exponential_backend");
    assert_eq!(notices[0]["component_id"], "PK");
    assert_eq!(notices[0]["peripheral_count"], 4);

    let (report, _) = run("inspect-three", &["inspect-model", THREE[0]]);
    assert_eq!(
        report["execution"]["components"][0]["resolved_backend"],
        "analytical_spectral"
    );
    assert!(report["execution"]["notices"]
        .as_array()
        .unwrap()
        .is_empty());
}

#[test]
fn every_model_and_events_command_says_the_notice_once() {
    for command in [
        "simulate",
        "evaluate-population",
        "diagnostics",
        "information",
        "geometry",
    ] {
        let (_, stderr) = run(&format!("{command}-five"), &[command, FIVE[0], FIVE[1]]);
        assert_eq!(stderr.matches(NOTICE).count(), 1, "{command}: {stderr}");
        let (_, stderr) = run(&format!("{command}-three"), &[command, THREE[0], THREE[1]]);
        assert!(
            !stderr.contains("matrix_exponential backend"),
            "{command}: {stderr}"
        );
    }
}

#[test]
fn a_run_bundle_carries_the_notice_and_verifies() {
    let manifest = |label: &str, files: [&str; 2]| {
        let bundle = scratch(label);
        let _ = fs::remove_dir_all(&bundle);
        let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
            .current_dir(root())
            .args([
                "fit",
                files[0],
                files[1],
                "--max-iterations",
                "2",
                "--bundle",
            ])
            .arg(&bundle)
            .output()
            .unwrap()
            .status;
        assert!(status.success(), "{label}");
        let verified = Command::new(env!("CARGO_BIN_EXE_mantra"))
            .args(["verify-bundle"])
            .arg(&bundle)
            .status()
            .unwrap();
        assert!(verified.success(), "{label}");
        let manifest: Value =
            serde_json::from_slice(&fs::read(bundle.join("manifest.json")).unwrap()).unwrap();
        let _ = fs::remove_dir_all(&bundle);
        manifest
    };
    let five = manifest("bundle-five", FIVE);
    let notices = five["model"]["compilation_notices"].as_array().unwrap();
    assert_eq!(notices.len(), 1);
    assert_eq!(notices[0]["resolved_backend"], "matrix_exponential");
    let three = manifest("bundle-three", THREE);
    assert!(three["model"].get("compilation_notices").is_none());
}

#[test]
fn solver_telemetry_counts_the_exponentials_by_dimension() {
    let telemetry = scratch("telemetry");
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .arg("--solver-telemetry")
        .arg(&telemetry)
        .args(["simulate", FIVE[0], FIVE[1], "--output"])
        .arg(scratch("telemetry-simulation"))
        .output()
        .unwrap();
    assert!(output.status.success());
    let snapshot: Value = serde_json::from_slice(&fs::read(&telemetry).unwrap()).unwrap();
    let rows = snapshot["matrix_exponential_propagations"]
        .as_array()
        .unwrap();
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["kernel"], "mammillary_linear");
    assert_eq!(rows[0]["purpose"], "segment");
    // Five disposition compartments and the augmented inflow column.
    assert_eq!(rows[0]["dimension"], 6);
    // Twelve subjects, each stepping to 27 distinct times after its first dose.
    assert_eq!(rows[0]["exponentials"], 12 * 27);
    let _ = fs::remove_file(telemetry);
}
