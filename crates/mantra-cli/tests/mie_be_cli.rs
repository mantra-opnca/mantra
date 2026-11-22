//! Issue #237: `mantra mie-be` reads the analysis package, the observed study, its fit and
//! uncertainty, the counterfactual template and the request, and writes the report the library
//! computes; what the analysis cannot define is refused by name.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const FIXTURES: &str = "validation/mie_bioequivalence/fixtures";

fn fixture(name: &str) -> String {
    format!("{FIXTURES}/{name}")
}

fn mie_be(request: &str, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "mie-be",
            &fixture("analysis.model.json"),
            &fixture("study_n24_rich.events.json"),
            request,
        ])
        .args(["--fit", &fixture("study_n24_rich.fit.json")])
        .args(["--scenario", &fixture("scenario.events.json")])
        .args(extra)
        .output()
        .unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn the_command_writes_the_committed_fixture_report() {
    let output = mie_be(&fixture("typical.mie-request.json"), &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    let mut report: Value = serde_json::from_slice(&output.stdout).unwrap();
    let mut committed: Value =
        serde_json::from_slice(&fs::read(root().join(fixture("typical.mie-report.json"))).unwrap())
            .unwrap();
    assert_eq!(
        report["schema_version"],
        "mantra.mie-bioequivalence-report/v1alpha1"
    );
    // The thread count is the run's, never the result's.
    report["streams"]["threads"] = Value::Null;
    committed["streams"]["threads"] = Value::Null;
    assert_eq!(report, committed);
    assert_eq!(report["estimand"]["target"], "typical");
    assert_eq!(report["uncertainty"]["provider"], "geometry");
    assert!(report["non_claims"]
        .as_str()
        .unwrap()
        .contains("not observed-sample or NCA"));
}

#[test]
fn a_population_target_without_a_pairing_and_a_foreign_report_are_refused() {
    let dir = std::env::temp_dir().join(format!("mantra-mie-be-cli-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let mut request: Value = serde_json::from_slice(
        &fs::read(root().join(fixture("population_shared.mie-request.json"))).unwrap(),
    )
    .unwrap();
    request.as_object_mut().unwrap().remove("iov_pairing");
    let path = dir.join("unpaired.json");
    fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    let output = mie_be(path.to_str().unwrap(), &[]);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("iov_pairing"),
        "{}",
        stderr(&output)
    );

    // A geometric report of another fit (the fit's own report with its fitted hash changed).
    let fit: Value =
        serde_json::from_slice(&fs::read(root().join(fixture("study_n24_rich.fit.json"))).unwrap())
            .unwrap();
    let mut foreign = fit["uncertainty"].clone();
    foreign["fitted_model_hash"] = Value::String("0".repeat(64));
    let foreign_path = dir.join("foreign.json");
    fs::write(&foreign_path, serde_json::to_vec(&foreign).unwrap()).unwrap();
    let output = mie_be(
        &fixture("typical.mie-request.json"),
        &[
            "--parameter-uncertainty-report",
            foreign_path.to_str().unwrap(),
        ],
    );
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("fitted model hash"),
        "{}",
        stderr(&output)
    );
    fs::remove_dir_all(&dir).unwrap();
}

/// A `mantra sir` report of the fit is read in place of the fit's own report, and a fit that
/// records no uncertainty, given no report, is refused naming both ways to give one.
#[test]
fn a_sir_report_is_read_and_a_fit_with_no_uncertainty_is_refused() {
    let dir = std::env::temp_dir().join(format!("mantra-mie-be-cli-sir-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let sir_request = dir.join("sir.request.json");
    fs::write(
        &sir_request,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.sir-request/v1alpha1",
            "proposal_source": "expected_product_geometry",
            "schedule": [{"candidates": 40, "resamples": 20}]
        }))
        .unwrap(),
    )
    .unwrap();
    let sir_report = dir.join("sir.json");
    let sir = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "sir",
            &fixture("analysis.model.json"),
            &fixture("study_n24_rich.events.json"),
        ])
        .args(["--fit-result", &fixture("study_n24_rich.fit.json")])
        .arg("--request")
        .arg(&sir_request)
        .arg("--output")
        .arg(&sir_report)
        .output()
        .unwrap();
    assert!(sir.status.success(), "{}", stderr(&sir));
    // Twenty resamples of forty candidates qualify nothing; the request accepts that, by name.
    let mut request: Value = serde_json::from_slice(
        &fs::read(root().join(fixture("typical.mie-request.json"))).unwrap(),
    )
    .unwrap();
    request["allow_unqualified_uncertainty"] = Value::Bool(true);
    let request_path = dir.join("unqualified.json");
    fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
    let output = mie_be(
        request_path.to_str().unwrap(),
        &["--sir-report", sir_report.to_str().unwrap()],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["uncertainty"]["provider"], "sir");

    let mut bare: Value =
        serde_json::from_slice(&fs::read(root().join(fixture("study_n24_rich.fit.json"))).unwrap())
            .unwrap();
    bare.as_object_mut().unwrap().remove("uncertainty");
    let bare_path = dir.join("bare.fit.json");
    fs::write(&bare_path, serde_json::to_vec(&bare).unwrap()).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "mie-be",
            &fixture("analysis.model.json"),
            &fixture("study_n24_rich.events.json"),
            &fixture("typical.mie-request.json"),
        ])
        .arg("--fit")
        .arg(&bare_path)
        .args(["--scenario", &fixture("scenario.events.json")])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("records no uncertainty report"),
        "{}",
        stderr(&output)
    );
    fs::remove_dir_all(&dir).unwrap();
}
