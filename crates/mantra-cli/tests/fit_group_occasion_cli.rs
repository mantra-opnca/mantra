//! `mantra fit-group-occasion` (issue #81 axis 1 item C, phase C-xi): the experimental group +
//! occasion/period trust-region fitter's CLI wiring, including the uncertainty and run-bundle
//! flags mirrored from `fit-group`.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temporary_dir(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "mantra-fit-group-occasion-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&path);
    path
}

const MODEL: &str = "fixtures/one_compartment_iv_bolus_group_iov.model.json";
const EVENTS: &str = "fixtures/one_compartment_iv_bolus_group_iov.events.json";
const IOV_MODEL: &str = "fixtures/one_compartment_oral_iov_formulation.model.json";
const IOV_EVENTS: &str = "fixtures/one_compartment_oral_iov.events.json";
const ETA_ONLY_MODEL: &str = "fixtures/one_compartment_oral.model.json";
const ETA_ONLY_EVENTS: &str = "fixtures/one_compartment_oral.events.json";

/// Fails under: `mantra fit-group-occasion` no longer requires `--acknowledge-no-uncertainty`
/// but the subcommand doesn't actually estimate uncertainty by default the way `fit-group`/
/// `fit-occasion` do — an `estimate_group_occasion_parameter_uncertainty` call that's wired up
/// but never invoked would be indistinguishable from one that is.
#[test]
fn fit_group_occasion_estimates_uncertainty_by_default() {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit-group-occasion",
            MODEL,
            EVENTS,
            "--max-iterations",
            "50",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(
        result["uncertainty"].is_object(),
        "expected an uncertainty report by default: {result}"
    );
    assert_eq!(
        result["uncertainty"]["schema_version"],
        "mantra.group-occasion-parameter-uncertainty-report/v1alpha1"
    );
}

/// Fails under: `--no-uncertainty` is accepted but not actually honored, silently estimating
/// uncertainty anyway (the mirror image of the default-on test above).
#[test]
fn fit_group_occasion_no_uncertainty_skips_the_report() {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit-group-occasion",
            MODEL,
            EVENTS,
            "--max-iterations",
            "50",
            "--no-uncertainty",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(result["uncertainty"].is_null(), "{result}");
}

/// Fails under: `fit-group-occasion` accepts an occasion-only model with no group block, or a
/// group-only model with no occasion block — the combination this subcommand exists specifically
/// for, silently narrowed to one axis, would be indistinguishable from a real check.
#[test]
fn fit_group_occasion_refuses_an_occasion_only_model() {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["fit-group-occasion", IOV_MODEL, IOV_EVENTS])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("group-level random-effect block"),
        "{stderr}"
    );
}

#[test]
fn fit_group_occasion_refuses_an_eta_only_model() {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["fit-group-occasion", ETA_ONLY_MODEL, ETA_ONLY_EVENTS])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("group-level random-effect block"),
        "{stderr}"
    );
}

/// Fails under: the subcommand is wired up but the bundle capture silently drops the group-
/// occasion-specific artifacts (`group-occasion-closures.json`) or the uncertainty artifacts
/// `estimate_group_occasion_parameter_uncertainty` now produces by default — mirroring
/// `fit_occasion_cli.rs`'s own bundle round-trip test.
#[test]
fn fit_group_occasion_runs_end_to_end_and_bundles_every_artifact() {
    let bundle_dir = temporary_dir("bundle");

    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit-group-occasion",
            MODEL,
            EVENTS,
            "--max-iterations",
            "50",
            "--bundle",
        ])
        .arg(&bundle_dir)
        .status()
        .unwrap();
    assert!(status.success());

    assert!(bundle_dir.join("estimates.json").exists());
    assert!(bundle_dir.join("configuration.json").exists());
    assert!(bundle_dir.join("group-occasion-closures.json").exists());
    assert!(bundle_dir.join("uncertainty-request.json").exists());
    assert!(bundle_dir.join("parameter-uncertainty.json").exists());

    let estimates: Value =
        serde_json::from_slice(&fs::read(bundle_dir.join("estimates.json")).unwrap()).unwrap();
    assert!(estimates["converged"].as_bool().unwrap());
    assert!(estimates["uncertainty"].is_object());

    let verify_status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["verify-bundle"])
        .arg(&bundle_dir)
        .status()
        .unwrap();
    assert!(verify_status.success());

    let _ = fs::remove_dir_all(&bundle_dir);
}

/// Fails under: `mantra simulate --with-variability` still rejects a group-bearing occasion-aware
/// model, i.e. the phase C-xiii guard this real fixture used to trip (issue #81 axis 1 item C,
/// phase C-xiv real stochastic-simulation support) has not actually been lifted, or has been lifted
/// only for the Rust-level engine call and not wired through the real CLI binary.
#[test]
fn simulate_with_variability_runs_end_to_end_on_a_group_occasion_model() {
    let report_path = temporary_dir("simulate-report");
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "simulate",
            MODEL,
            EVENTS,
            "--with-variability",
            "--seed",
            "20260927",
            "--output",
        ])
        .arg(&report_path)
        .status()
        .unwrap();
    assert!(status.success());

    let report: Value = serde_json::from_slice(&fs::read(&report_path).unwrap()).unwrap();
    let records = report["records"].as_array().unwrap();
    assert!(!records.is_empty());
    assert!(records
        .iter()
        .any(|r| r["prediction"].as_f64().unwrap_or(0.0) != 0.0));

    let _ = fs::remove_file(&report_path);
}
