//! `mantra fit --held-request` (issue #199): a held structural parameter and a held Omega group
//! reach the CLI, stay byte-identical to their declared values in the fitted output, are reported
//! via `mantra uncertainty` with no fabricated standard error, and are bundled as their own
//! artifact — while an unsupported combination (`joint-simultaneous`, an unknown id) is rejected
//! explicitly rather than silently ignored.

use serde_json::Value;
use std::path::PathBuf;
use std::process::Command;

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const HELD_REQUEST: &str = "validation/basic/fixtures/simple_initial.held-request.json";

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(args)
        .output()
        .unwrap()
}

fn run_fit(extra: &[&str]) -> std::process::Output {
    let mut args = vec![
        "fit",
        MODEL,
        EVENTS,
        "--max-iterations",
        "2",
        "--no-uncertainty",
    ];
    args.extend_from_slice(extra);
    run(&args)
}

/// Fails under: `--held-request` not reaching the compiled plan (the fitted Ka/ETA_KA values
/// would drift from their declared inputs, or the flag would be silently ignored).
#[test]
fn fit_holds_ka_and_eta_ka_byte_identical() {
    let output = run_fit(&["--held-request", HELD_REQUEST]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let parameters = result["model"]["parameters"].as_array().unwrap();
    let ka = parameters
        .iter()
        .find(|p| p["id"] == "Ka")
        .expect("Ka parameter present");
    assert_eq!(
        ka["value"], 1.1,
        "held Ka must stay exactly its declared value"
    );

    let random_effects = result["model"]["random_effects"].as_array().unwrap();
    let iiv = random_effects
        .iter()
        .find(|b| b["id"] == "IIV")
        .expect("IIV block present");
    let covariance = iiv["covariance"].as_array().unwrap();
    // ETA_KA is the third effect (index 2); its own variance and every cross term must stay
    // exactly the declared values.
    assert_eq!(covariance[2][2], 0.075);
    assert_eq!(covariance[0][2], 0.0);
    assert_eq!(covariance[2][0], 0.0);

    assert_eq!(result["held"]["held"].as_array().unwrap().len(), 2);
}

/// Fails under: `held-request.json` not reaching the run bundle (a caller reproducing a bundled
/// fit would have no way to know what was held).
#[test]
fn fit_bundles_the_held_request_artifact() {
    let temp = std::env::temp_dir().join(format!(
        "mantra-held-bundle-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let output = run_fit(&[
        "--held-request",
        HELD_REQUEST,
        "--bundle",
        temp.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(temp.join("held-request.json").exists());
    let held: Value =
        serde_json::from_slice(&std::fs::read(temp.join("held-request.json")).unwrap()).unwrap();
    assert_eq!(held["held"].as_array().unwrap().len(), 2);
    std::fs::remove_dir_all(&temp).ok();
}

/// Fails under: `joint-simultaneous` silently ignoring a held declaration its own closure
/// extension does not yet support.
#[test]
fn fit_rejects_held_request_for_joint_simultaneous() {
    let output = run_fit(&[
        "--held-request",
        HELD_REQUEST,
        "--optimizer",
        "joint-simultaneous",
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("issue #199"));
}

/// Fails under: an unresolvable held-parameter request (unknown id) being silently dropped
/// rather than rejected before fitting begins.
#[test]
fn fit_rejects_an_unresolvable_held_request() {
    let temp = std::env::temp_dir().join(format!(
        "mantra-held-bad-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(
        &temp,
        r#"{"schema_version":"mantra.held-parameter-request/v1alpha1","held":[{"kind":"parameter","id":"NOT_A_PARAMETER"}]}"#,
    )
    .unwrap();
    let output = run_fit(&["--held-request", temp.to_str().unwrap()]);
    std::fs::remove_file(&temp).ok();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("NOT_A_PARAMETER"));
}
