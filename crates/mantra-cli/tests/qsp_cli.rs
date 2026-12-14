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
    assert!(result["total"].is_f64());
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
    assert!(result.get("total").is_none());
    assert_eq!(result["failures"].as_array().unwrap().len(), 2);
}

/// `mantra qsp profile` anchored at a `WeightedResidualCost` fit: a slice scored under the cost's
/// own name, its points written with their header, the local rank of `J'WJ`; a Wilks set on a
/// cost with relative weights is refused by name.
#[test]
fn a_qsp_profile_is_written_under_the_objective_name() {
    let dir = scratch("profile");
    let fit = dir.join("fit.json");
    let input = |name: &str| format!("{DEMONSTRATOR}/{name}");
    let fitted = mantra(&[
        "qsp",
        "fit",
        &input("model.json"),
        &input("protocol.json"),
        &input("measurements.json"),
        &input("request-wrc.json"),
        "--threads",
        "1",
        "--output",
        fit.to_str().unwrap(),
    ]);
    assert!(
        fitted.status.success(),
        "{}",
        String::from_utf8_lossy(&fitted.stderr)
    );
    let request = |summaries: serde_json::Value| {
        serde_json::json!({
            "schema_version": "mantra.surface-exploration-request/v1alpha1",
            "anchor": {"kind": "fit_report"},
            "axes": [{"coordinate": "log_KON",
                      "range": {"kind": "chart_offset_from_anchor", "min": -0.2, "max": 0.2}}],
            "nuisance_treatment": {"kind": "held_at_anchor"},
            "evaluands": [{"id": "objective", "kind": "supplied_objective"}],
            "design": {"kind": "tensor_grid", "points_per_axis": 3},
            "summaries": summaries,
        })
    };
    let slice = dir.join("slice.json");
    std::fs::write(
        &slice,
        serde_json::to_vec(&request(serde_json::json!([]))).unwrap(),
    )
    .unwrap();
    let (out, points) = (dir.join("profile.json"), dir.join("points.ndjson"));
    let profile = |exploration: &std::path::Path| {
        mantra(&[
            "qsp",
            "profile",
            &input("model.json"),
            &input("protocol.json"),
            &input("measurements.json"),
            &input("request-wrc.json"),
            exploration.to_str().unwrap(),
            "--fit",
            fit.to_str().unwrap(),
            "--threads",
            "1",
            "--points",
            points.to_str().unwrap(),
            "--output",
            out.to_str().unwrap(),
        ])
    };
    let output = profile(&slice);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    let objective = mantra_api::fit::deterministic_calibration::WEIGHTED_RESIDUAL_COST_NAME;
    assert_eq!(result["objective_name"], objective);
    assert_eq!(result["likelihood_scale"], false);
    assert_eq!(result["anchor"], "fit");
    assert_eq!(
        result["exploration"]["evaluands"][0]["kind"],
        "supplied_objective"
    );
    assert!(result["local_rank"]["operator"]
        .as_str()
        .unwrap()
        .contains("J'WJ"));
    assert_eq!(std::fs::read_to_string(&points).unwrap().lines().count(), 4);

    // `mantra plot slice` draws the result from the exploration it carries, against the points
    // the profile wrote, and names the result as its source.
    let figure = dir.join("figure.json");
    let drawn = mantra(&[
        "plot",
        "slice",
        out.to_str().unwrap(),
        "--points",
        points.to_str().unwrap(),
        "--output",
        figure.to_str().unwrap(),
    ]);
    assert!(
        drawn.status.success(),
        "{}",
        String::from_utf8_lossy(&drawn.stderr)
    );
    let spec: serde_json::Value = serde_json::from_slice(&std::fs::read(&figure).unwrap()).unwrap();
    assert_eq!(spec["analysis"], "exploration_slice");
    let sources = spec["provenance"]["sources"].as_array().unwrap();
    assert!(
        sources.iter().any(|s| s["kind"] == "qsp_profile_result"),
        "{sources:?}"
    );

    let wilks = dir.join("wilks.json");
    std::fs::write(
        &wilks,
        serde_json::to_vec(&request(serde_json::json!([
            {"kind": "profile_confidence_set", "evaluand": "objective", "level": 0.95}
        ])))
        .unwrap(),
    )
    .unwrap();
    let output = profile(&wilks);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(&format!("{objective} is not on a likelihood scale")),
        "{stderr}"
    );
}

/// `mantra qsp simulate --fit`: the trajectories at the estimates with every measured record and
/// its band, drawn by `mantra plot qsp-fit`; a band under relative weights is refused by name.
#[test]
fn a_fitted_view_is_written_and_drawn() {
    let dir = scratch("view");
    let input = |name: &str| format!("{DEMONSTRATOR}/{name}");
    let fit = dir.join("fit.json");
    let fitted = mantra(&[
        "qsp",
        "fit",
        &input("model.json"),
        &input("protocol.json"),
        &input("measurements.json"),
        &input("request.json"),
        "--threads",
        "1",
        "--output",
        fit.to_str().unwrap(),
    ]);
    assert!(fitted.status.success());
    let view = dir.join("view.json");
    let simulate = |request: &str, out: &std::path::Path| {
        mantra(&[
            "qsp",
            "simulate",
            &input("model.json"),
            &input("protocol.json"),
            "--fit",
            fit.to_str().unwrap(),
            "--measurements",
            &input("measurements.json"),
            "--request",
            &input(request),
            "--band-level",
            "0.9",
            "--band-draws",
            "200",
            "--threads",
            "1",
            "--output",
            out.to_str().unwrap(),
        ])
    };
    let output = simulate("request.json", &view);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let written: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&view).unwrap()).unwrap();
    let records = written["fitted"]["records"].as_array().unwrap();
    assert!(records
        .iter()
        .any(|r| r["role"] == "held_out_protocol_prediction"));
    assert!(records
        .iter()
        .all(|r| r["state"] != "observed" || r["band"].is_array()));
    let figure = dir.join("figure.json");
    let drawn = mantra(&[
        "plot",
        "qsp-fit",
        view.to_str().unwrap(),
        "--output",
        figure.to_str().unwrap(),
    ]);
    assert!(
        drawn.status.success(),
        "{}",
        String::from_utf8_lossy(&drawn.stderr)
    );
    let spec: serde_json::Value = serde_json::from_slice(&std::fs::read(&figure).unwrap()).unwrap();
    assert_eq!(spec["analysis"], "qsp_fit");

    // A fit under relative weights states no measurement law, so no band.
    let refitted = mantra(&[
        "qsp",
        "fit",
        &input("model.json"),
        &input("protocol.json"),
        &input("measurements.json"),
        &input("request-wrc.json"),
        "--threads",
        "1",
        "--output",
        fit.to_str().unwrap(),
    ]);
    assert!(refitted.status.success());
    let output = simulate("request-wrc.json", &dir.join("refused.json"));
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("under `relative` weights states none"),
        "{stderr}"
    );
}
