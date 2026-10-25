//! `mantra frem`'s less-travelled arms: a construction that would overwrite a file without
//! `--overwrite`, a request that holds parameters (refused without `--held-output`, written with
//! it), `frem report` with an uncertainty report in place of the fit's own (its standard errors
//! follow that report's covariance), `frem simulate` at the package's own values, and
//! `frem predict` without a fit, its parameter draws taken from `--uncertainty`.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BASE: &str = "fixtures/one_compartment_oral.model.json";
const FREM: &str = "fixtures/frem/one_compartment_oral_frem.model.json";
const EVENTS: &str = "fixtures/frem/one_compartment_oral_frem.events.json";
const REQUEST: &str = "fixtures/frem/one_compartment_oral_frem.construction-request.json";
const REPORT_REQUEST: &str = "fixtures/frem/one_compartment_oral_frem.report-request.json";
const FIT: &str = "fixtures/frem/one_compartment_oral_frem.fit.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-frem-branches-{label}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn json_of(args: &[&str]) -> Value {
    let output = run(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn refusal(args: &[&str]) -> String {
    let output = run(args);
    assert!(
        !output.status.success(),
        "mantra {} succeeded",
        args.join(" ")
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn s(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root().join(path)).unwrap()).unwrap()
}

#[test]
fn a_construction_refuses_to_overwrite_and_writes_a_held_request_only_where_named() {
    let dir = scratch("construct");
    let package = dir.join("frem.model.json");
    std::fs::write(&package, b"{}").unwrap();
    let message = refusal(&[
        "frem",
        "construct",
        BASE,
        EVENTS,
        "--request",
        REQUEST,
        "--package",
        s(&package),
    ]);
    assert!(
        message.contains("exists; pass --overwrite to replace it"),
        "{message}"
    );
    assert_eq!(
        std::fs::read(&package).unwrap(),
        b"{}",
        "the file is untouched"
    );

    let mut holding = read(REQUEST);
    holding["hold_response_covariance"] = json!(true);
    let request = dir.join("holding.request.json");
    std::fs::write(&request, serde_json::to_vec(&holding).unwrap()).unwrap();
    let message = refusal(&[
        "frem",
        "construct",
        BASE,
        EVENTS,
        "--request",
        s(&request),
        "--package",
        s(&package),
        "--overwrite",
    ]);
    assert!(
        message.contains(
            "the request holds parameters; name the held request's path with --held-output"
        ),
        "{message}"
    );

    let held = dir.join("held.json");
    let report = json_of(&[
        "frem",
        "construct",
        BASE,
        EVENTS,
        "--request",
        s(&request),
        "--package",
        s(&package),
        "--held-output",
        s(&held),
        "--overwrite",
    ]);
    assert_eq!(report["held_request"], json!(s(&held)));
    let written: Value = serde_json::from_slice(&std::fs::read(&held).unwrap()).unwrap();
    let targets = written["held"].as_array().unwrap();
    assert_eq!(targets.len(), 1, "{written}");
    assert_eq!(
        targets[0]["effects"],
        json!(["ETA_CL", "ETA_V", "ETA_KA"]),
        "{written}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_report_reads_its_standard_errors_from_the_uncertainty_report_it_is_given() {
    let dir = scratch("report");
    let fit = read(FIT);
    let mut uncertainty = fit["uncertainty"].clone();
    // Four times the covariance: every delta-method standard error doubles.
    for row in uncertainty["coordinate_matrix_summary"]["covariance"]
        .as_array_mut()
        .unwrap()
    {
        for cell in row.as_array_mut().unwrap() {
            *cell = json!(cell.as_f64().unwrap() * 4.0);
        }
    }
    let path = dir.join("uncertainty.json");
    std::fs::write(&path, serde_json::to_vec(&uncertainty).unwrap()).unwrap();
    let base = [
        "frem",
        "report",
        FREM,
        EVENTS,
        "--fit-result",
        FIT,
        "--request",
        REPORT_REQUEST,
    ];
    let own = json_of(&base);
    let mut args = base.to_vec();
    args.extend(["--uncertainty", s(&path)]);
    let scaled = json_of(&args);
    for c in 0..2 {
        let a = own["covariates"][c]["mean"]["standard_error"]
            .as_f64()
            .unwrap();
        let b = scaled["covariates"][c]["mean"]["standard_error"]
            .as_f64()
            .unwrap();
        assert!(a > 0.0);
        assert!((b / a - 2.0).abs() < 1e-9, "covariate {c}: {a} then {b}");
        assert_eq!(
            own["covariates"][c]["mean"]["estimate"],
            scaled["covariates"][c]["mean"]["estimate"]
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_simulation_without_a_fit_runs_at_the_package_s_own_values() {
    let args = |fit: Option<&'static str>| {
        let mut args: Vec<&str> = vec![
            "frem",
            "simulate",
            FREM,
            EVENTS,
            "--experiment",
            "joint",
            "--replicates",
            "2",
            "--seed",
            "7",
        ];
        if let Some(fit) = fit {
            args.extend(["--fit-result", fit]);
        }
        args
    };
    let own = json_of(&args(None));
    let fitted = json_of(&args(Some(FIT)));
    let hash = json_of(&["inspect-model", FREM]);
    assert_eq!(own["simulation"]["model_hash"], hash["semantic_hash"]);
    assert_ne!(
        fitted["simulation"]["model_hash"], hash["semantic_hash"],
        "the fit's values make another model"
    );
}

#[test]
fn a_prediction_without_a_fit_takes_its_parameter_draws_from_the_uncertainty_report() {
    let dir = scratch("predict");
    let request = dir.join("prediction.json");
    std::fs::write(
        &request,
        serde_json::to_vec(&json!({
            "schema_version": "mantra.frem-prediction-request/v1alpha1",
            "mode": "prospective",
            "cutoff": 2.0,
            "times": [24.0],
            "replicates": 4,
            "seed": 3
        }))
        .unwrap(),
    )
    .unwrap();
    let fit = read(FIT);
    let mut uncertainty = fit["uncertainty"].clone();
    let point = uncertainty["fitted_point"]["coordinates"].clone();
    let n = point.as_array().unwrap().len();
    let draw = |index: usize, status: &str| {
        json!({
            "draw": index,
            "status": status,
            "standard_normal": vec![0.0; n],
            "coordinates": point,
            "natural_values": null,
            "objective": null,
            "delta_objective": null,
            "d_ofv": null,
            "error": null
        })
    };
    uncertainty["draws"] = json!([draw(0, "ok"), draw(1, "failed")]);
    let path = dir.join("uncertainty.json");
    std::fs::write(&path, serde_json::to_vec(&uncertainty).unwrap()).unwrap();

    let base = ["frem", "predict", FREM, EVENTS, "--request", s(&request)];
    let alone = json_of(&base);
    assert_eq!(alone["parameter_draws_used"], 0);
    let mut args = base.to_vec();
    args.extend(["--uncertainty", s(&path)]);
    let drawn = json_of(&args);
    assert_eq!(drawn["parameter_draws_used"], 1);
    assert_eq!(drawn["parameter_draws_failed"], 1);
    assert!(
        drawn["parameter_uncertainty"]
            .as_str()
            .unwrap()
            .contains("at each successful uncertainty draw"),
        "{}",
        drawn["parameter_uncertainty"]
    );
    std::fs::remove_dir_all(&dir).ok();
}
