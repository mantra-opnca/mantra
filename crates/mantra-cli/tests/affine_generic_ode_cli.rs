//! Issue #139: a `generic_ode` compilation proves affine in its state runs on the matrix-exponential
//! backend, and the CLI says so where a user would look: `inspect-model` names the resolved backend,
//! the proof and the notice, a model-and-events command says the notice on stderr, and
//! `--generic-ode-backend integrator` integrates it instead, without announcing a backend it
//! overrides.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

const AFFINE: [&str; 2] = [
    "fixtures/two_compartment_iv_bolus.model.json",
    "fixtures/two_compartment_iv_bolus.events.json",
];
const NONLINEAR: &str = "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json";
const NOTICE: &str = "warning: generic_ode `PK` executes on the matrix_exponential backend";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Runs `mantra` with `args`, writing its JSON to a scratch file; returns the JSON and stderr.
fn run(label: &str, args: &[&str]) -> (Value, String) {
    let output_path = std::env::temp_dir().join(format!(
        "mantra-affine-generic-ode-{label}-{}",
        std::process::id()
    ));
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
fn inspect_model_reports_the_proof_the_backend_and_the_notice() {
    let (report, _) = run("inspect", &["inspect-model", AFFINE[0]]);
    let component = &report["execution"]["components"][0];
    assert_eq!(component["authored_kind"], "generic_ode");
    assert_eq!(component["resolved_backend"], "matrix_exponential");
    assert_eq!(component["executes_on"], "matrix_exponential");
    assert_eq!(component["affine_in_state"]["affine"], true);
    assert_eq!(component["affine_in_state"]["nonzero_rates"], 4);
    let notices = report["execution"]["notices"].as_array().unwrap();
    assert_eq!(notices.len(), 1);
    assert_eq!(
        notices[0]["code"],
        "proved_affine_matrix_exponential_backend"
    );

    let (report, _) = run(
        "inspect-override",
        &[
            "inspect-model",
            AFFINE[0],
            "--generic-ode-backend",
            "integrator",
        ],
    );
    assert_eq!(
        report["execution"]["components"][0]["executes_on"],
        "integrator"
    );

    let (report, _) = run("inspect-nonlinear", &["inspect-model", NONLINEAR]);
    let component = &report["execution"]["components"][0];
    assert_eq!(component["resolved_backend"], "integrator");
    assert_eq!(component["affine_in_state"]["affine"], false);
    assert_eq!(
        component["affine_in_state"]["reasons"][0]["reason"]["kind"],
        "state_in_denominator"
    );
    assert!(report["execution"]["notices"]
        .as_array()
        .unwrap()
        .is_empty());
}

#[test]
fn simulate_says_the_notice_and_the_override_integrates_without_it() {
    let (automatic, stderr) = run("simulate", &["simulate", AFFINE[0], AFFINE[1]]);
    assert_eq!(stderr.matches(NOTICE).count(), 1, "{stderr}");
    let (integrated, stderr) = run(
        "simulate-override",
        &[
            "simulate",
            AFFINE[0],
            AFFINE[1],
            "--generic-ode-backend",
            "integrator",
        ],
    );
    assert!(!stderr.contains(NOTICE), "{stderr}");
    let predictions = |json: &Value| -> Vec<f64> {
        json.as_array()
            .or_else(|| json["predictions"].as_array())
            .unwrap()
            .iter()
            .map(|p| p["prediction"].as_f64().unwrap())
            .collect()
    };
    let (a, b) = (predictions(&automatic), predictions(&integrated));
    assert_eq!(a.len(), b.len());
    let gap = a.iter().zip(&b).fold(0.0_f64, |m, (x, y)| {
        m.max((x - y).abs() / y.abs().max(1e-12))
    });
    assert!(
        gap > 0.0 && gap < 1e-6,
        "the two backends differ by {gap:e}"
    );

    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["inspect-model", AFFINE[0], "--generic-ode-backend", "bogus"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8(output.stderr)
        .unwrap()
        .contains("--generic-ode-backend must be `auto`, `integrator` or `affine_split`"));
}
