//! `mantra qsp` and the QSP calibration result on the command line (issue #329, `docs/qsp.md`).

use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const MODEL: &str = "validation/design_information/fixtures/oral_combined.model.json";
const EVENTS: &str = "validation/design_information/fixtures/oral.events.json";

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-qsp-cli-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A QSP calibration result given to a reader of a marginal fit is refused under its objective's
/// name, never parsed as a fit's estimates and failed for a missing field.
#[test]
fn readers_of_a_marginal_fit_refuse_a_qsp_result_by_its_objective_name() {
    let dir = scratch("readers");
    for objective in [
        mantra_api::fit::deterministic_calibration::DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME,
        mantra_api::fit::deterministic_calibration::WEIGHTED_RESIDUAL_COST_NAME,
    ] {
        let path = dir.join(format!("{objective}.json"));
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "schema_version": mantra_api::fit::deterministic_calibration::QSP_FIT_RESULT_SCHEMA,
                "header": {"objective_name": objective},
            }))
            .unwrap(),
        )
        .unwrap();
        let path = path.to_str().unwrap();
        for args in [
            vec!["uncertainty", MODEL, EVENTS, "--fit-result", path],
            vec!["simulate", MODEL, EVENTS, "--fit", path],
        ] {
            let output = mantra(&args);
            assert!(!output.status.success(), "{args:?}");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains(&format!("is a {objective} calibration result")),
                "{args:?}: {stderr}"
            );
        }
    }
}

const DEMONSTRATOR: &str = "examples/models/qsp-ligand-receptor-signal";

/// `mantra qsp fit` on the demonstrator: a fitted result whose own readers refuse it by name, the
/// same as a written one.
#[test]
fn a_qsp_fit_result_is_written_and_refused_by_marginal_readers() {
    let dir = scratch("fit");
    let out = dir.join("fit.json");
    let output = mantra(&[
        "qsp",
        "fit",
        &format!("{DEMONSTRATOR}/model.json"),
        &format!("{DEMONSTRATOR}/protocol.json"),
        &format!("{DEMONSTRATOR}/measurements.json"),
        &format!("{DEMONSTRATOR}/request.json"),
        "--threads",
        "1",
        "--output",
        out.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(result["outcome"], "fitted");
    let objective =
        mantra_api::fit::deterministic_calibration::DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME;
    assert_eq!(result["header"]["objective_name"], objective);
    assert!(result["total_nll"].is_f64());
    let path = out.to_str().unwrap();
    for args in [
        vec!["uncertainty", MODEL, EVENTS, "--fit-result", path],
        vec!["simulate", MODEL, EVENTS, "--fit", path],
    ] {
        let output = mantra(&args);
        assert!(!output.status.success(), "{args:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(&format!("is a {objective} calibration result")),
            "{args:?}: {stderr}"
        );
    }
}

/// A calibration experiment that fails at the start: the result is written with no total and the
/// failed experiment named, and the command exits with a failure.
#[test]
fn a_failed_experiment_is_written_and_exits_with_a_failure() {
    let dir = scratch("failed");
    let mut protocol: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root().join(DEMONSTRATOR).join("protocol.json")).unwrap(),
    )
    .unwrap();
    for condition in protocol["conditions"].as_array_mut().unwrap() {
        if condition["id"] == "high_ligand_inhibited" {
            condition["values"]["L0"] = serde_json::json!(1e300);
        }
    }
    let protocol_path = dir.join("protocol.json");
    std::fs::write(&protocol_path, serde_json::to_vec(&protocol).unwrap()).unwrap();
    let out = dir.join("fit.json");
    let output = mantra(&[
        "qsp",
        "fit",
        &format!("{DEMONSTRATOR}/model.json"),
        protocol_path.to_str().unwrap(),
        &format!("{DEMONSTRATOR}/measurements.json"),
        &format!("{DEMONSTRATOR}/request.json"),
        "--output",
        out.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("high_inhibited (high_inhibited#a)"),
        "{stderr}"
    );
    let result: serde_json::Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(result["outcome"], "start_not_evaluable");
    assert!(result.get("total_nll").is_none());
    assert_eq!(result["failures"].as_array().unwrap().len(), 2);
}
