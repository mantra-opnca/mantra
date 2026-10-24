//! `mantra screen-covariates` (issue #85): from a `mantra fit` result, the report agrees with the
//! committed fixture's decisions, a bundle the standalone verifier accepts carries the report, the
//! request, the null fit and every candidate's package, and the report in the bundle is the
//! report written by `--output`.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "validation/covariates/fixtures/initial_naive.model.json";
const EVENTS: &str = "validation/covariates/fixtures/population.events.json";
const REQUEST: &str = "fixtures/screening/wt_covariates.covariate-screening-request.json";
const REPORT: &str = "fixtures/screening/wt_covariates.covariate-screening-report.json";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-covariate-screening-cli-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn succeed(args: &[&str]) -> Output {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

#[test]
fn a_screen_from_a_fit_result_writes_its_report_and_a_verified_bundle() {
    let dir = scratch("bundle");
    let s = |p: &Path| p.to_str().unwrap().to_string();
    let fit = dir.join("null-fit.json");
    succeed(&[
        "fit",
        MODEL,
        EVENTS,
        "--optimizer",
        "rtr",
        "--max-iterations",
        "200",
        "--output",
        &s(&fit),
    ]);
    let report = dir.join("report.json");
    let bundle = dir.join("bundle");
    succeed(&[
        "screen-covariates",
        MODEL,
        EVENTS,
        "--fit-result",
        &s(&fit),
        "--request",
        REQUEST,
        "--output",
        &s(&report),
        "--bundle",
        &s(&bundle),
    ]);
    let report = read(&report);
    assert_eq!(
        report["schema_version"],
        "mantra.covariate-screening-report/v1alpha1"
    );
    assert_eq!(report["objective"], "LaplaceContinuous");
    let committed = read(&root().join(REPORT));
    let decisions = |r: &Value| -> Vec<(String, String)> {
        r["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                (
                    c["id"].as_str().unwrap().to_string(),
                    c["gate"]["decision"].as_str().unwrap().to_string(),
                )
            })
            .collect()
    };
    assert_eq!(decisions(&report), decisions(&committed));
    assert_eq!(report["counts"], committed["counts"]);

    let verified: Value =
        serde_json::from_slice(&succeed(&["verify-bundle", &s(&bundle)]).stdout).unwrap();
    assert_eq!(
        verified["errors"].as_array().unwrap().len(),
        0,
        "{verified}"
    );
    assert_eq!(read(&bundle.join("covariate-screening.json")), report);
    let manifest = read(&bundle.join("manifest.json"));
    assert_eq!(manifest["command"], "screen-covariates");
    let kinds: Vec<&str> = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["kind"].as_str().unwrap())
        .collect();
    assert!(kinds.contains(&"covariate_screening_report"));
    assert!(kinds.contains(&"covariate_screening_request"));
    assert!(kinds.contains(&"fit_estimates"));
    assert_eq!(
        kinds
            .iter()
            .filter(|k| **k == "covariate_screening_candidate_model")
            .count(),
        4
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_request_without_a_gate_is_refused_before_anything_is_evaluated() {
    let dir = scratch("refused");
    let request = dir.join("request.json");
    let mut document = read(&root().join(REQUEST));
    document.as_object_mut().unwrap().remove("gate");
    fs::write(&request, serde_json::to_vec(&document).unwrap()).unwrap();
    let output = mantra(&[
        "screen-covariates",
        MODEL,
        EVENTS,
        "--fit-result",
        "does-not-exist.json",
        "--request",
        request.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("gate"), "{stderr}");
    let _ = fs::remove_dir_all(&dir);
}
