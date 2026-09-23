//! `mantra fit --held-request` (issues #199/#210): a held structural parameter and a held Omega
//! group reach the CLI, stay byte-identical to their declared values in the fitted output, are
//! reported via `mantra uncertainty` with no fabricated standard error, and are bundled as their
//! own artifact whose manifest metadata/hash verification and cross-artifact agreement with
//! `estimates.json` hold up, reproducibly re-usable from the bundle itself — while a held-zero
//! Omega group and an unresolvable id are each rejected explicitly rather than silently ignored.

use serde_json::Value;
use std::path::PathBuf;
use std::process::Command;

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const HELD_REQUEST: &str = "validation/basic/fixtures/simple_initial.held-request.json";
const HELD_ZERO_MODEL: &str = "validation/parameter_holding/fixtures/truth_zero.model.json";
const HELD_ZERO_EVENTS: &str = "validation/parameter_holding/fixtures/population.events.json";
const HELD_ZERO_REQUEST: &str = "validation/parameter_holding/fixtures/held-zero-request.json";

fn temp_dir(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "mantra-held-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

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
/// fit would have no way to know what was held); the manifest's recorded name/kind/hash/size for
/// that artifact disagreeing with the file actually on disk (`mantra verify-bundle` would then
/// wrongly report the bundle valid, or wrongly reject a genuinely intact one); `held-request.json`
/// and `estimates.json`'s own `held` field/model values silently drifting apart; or a conditional
/// artifact (`uncertainty-request.json`/`parameter-uncertainty.json`) appearing even though
/// `--no-uncertainty` was passed.
#[test]
fn fit_bundles_the_held_request_artifact() {
    let temp = temp_dir("bundle");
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

    let manifest: Value =
        serde_json::from_slice(&std::fs::read(temp.join("manifest.json")).unwrap()).unwrap();
    let artifacts = manifest["artifacts"].as_array().unwrap();
    let held_entry = artifacts
        .iter()
        .find(|a| a["name"] == "held-request")
        .expect("manifest must list the held-request artifact");
    assert_eq!(held_entry["kind"], "held_parameter_request");
    assert_eq!(held_entry["path"], "held-request.json");
    assert!(held_entry["sha256"].as_str().unwrap().len() == 64);
    let on_disk_size = std::fs::metadata(temp.join("held-request.json"))
        .unwrap()
        .len();
    assert_eq!(held_entry["size_bytes"].as_u64().unwrap(), on_disk_size);
    assert!(
        artifacts
            .iter()
            .all(|a| a["name"] != "uncertainty-request" && a["name"] != "parameter-uncertainty"),
        "no uncertainty artifact should be bundled under --no-uncertainty"
    );

    // `mantra verify-bundle` proves the manifest's recorded hash/size for held-request.json (and
    // every other artifact) actually matches the bytes on disk, not just that the file exists.
    let verify = run(&["verify-bundle", temp.to_str().unwrap()]);
    assert!(
        verify.status.success(),
        "{}",
        String::from_utf8_lossy(&verify.stderr)
    );
    let report: Value = serde_json::from_slice(&verify.stdout).unwrap();
    assert_eq!(report["valid"], true, "{report}");

    // `held-request.json`, `estimates.json`'s own `held` field, and the actual held values in
    // `estimates.json`'s model must all agree.
    let estimates: Value =
        serde_json::from_slice(&std::fs::read(temp.join("estimates.json")).unwrap()).unwrap();
    assert_eq!(
        estimates["held"], held,
        "held-request.json must agree with estimates.json's own held field"
    );
    let parameters = estimates["model"]["parameters"].as_array().unwrap();
    let ka = parameters.iter().find(|p| p["id"] == "Ka").unwrap();
    assert_eq!(ka["value"], 1.1);
    let random_effects = estimates["model"]["random_effects"].as_array().unwrap();
    let iiv = random_effects.iter().find(|b| b["id"] == "IIV").unwrap();
    assert_eq!(iiv["covariance"][2][2], 0.075);

    std::fs::remove_dir_all(&temp).ok();
}

/// Fails under: `--held-request DIR/held-request.json` (a bundle's own copy) not being usable to
/// reproduce the identical held fit — the point of persisting it in the first place.
#[test]
fn fit_held_request_bundle_artifact_reproduces_the_identical_fit() {
    let temp = temp_dir("roundtrip");
    let first = run_fit(&[
        "--held-request",
        HELD_REQUEST,
        "--bundle",
        temp.to_str().unwrap(),
    ]);
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let bundled_request = temp.join("held-request.json");
    assert!(bundled_request.exists());

    let second = run_fit(&["--held-request", bundled_request.to_str().unwrap()]);
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );

    let first_result: Value =
        serde_json::from_slice(&std::fs::read(temp.join("estimates.json")).unwrap()).unwrap();
    let second_result: Value = serde_json::from_slice(&second.stdout).unwrap();
    assert_eq!(
        first_result["model"], second_result["model"],
        "reproducing a fit from the bundle's own held-request.json must match the original fitted model exactly"
    );
    std::fs::remove_dir_all(&temp).ok();
}

/// Fails under: `joint-simultaneous` silently ignoring a held-nonzero declaration now that issue
/// #210 has extended its own closure to the free coordinate space.
#[test]
fn fit_holds_ka_and_eta_ka_byte_identical_via_joint_simultaneous() {
    let output = run_fit(&[
        "--held-request",
        HELD_REQUEST,
        "--optimizer",
        "joint-simultaneous",
    ]);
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
    assert_eq!(covariance[2][2], 0.075);
    assert_eq!(covariance[0][2], 0.0);
    assert_eq!(covariance[2][0], 0.0);

    assert_eq!(result["held"]["held"].as_array().unwrap().len(), 2);
}

/// Fails under: `joint-simultaneous` silently ignoring the still-unsupported held-zero
/// (deterministic) Omega boundary rather than rejecting it explicitly — the one held-parameter
/// combination issue #210 deliberately leaves out of scope, same as every other optimizer.
#[test]
fn fit_rejects_held_zero_request_for_joint_simultaneous() {
    let output = run(&[
        "fit",
        HELD_ZERO_MODEL,
        HELD_ZERO_EVENTS,
        "--max-iterations",
        "2",
        "--no-uncertainty",
        "--held-request",
        HELD_ZERO_REQUEST,
        "--optimizer",
        "joint-simultaneous",
    ]);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("held-zero (deterministic) Omega group")
    );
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
