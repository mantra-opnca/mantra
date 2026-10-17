//! Run bundles of the commands that reach a parameter-uncertainty report (`uncertainty`, `sir`,
//! `fit-group` on a single tier and on a group chain): which artifacts a bundle carries, that its
//! status says what its fit and its uncertainty report say, that the artifacts agree with the
//! report written beside them, that `verify-bundle` accepts it, and which option combinations are
//! refused by name. The reports themselves are the subject of the validation studies; these tests
//! pin the command's own contract around them.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const SIMPLE_MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const SIMPLE_EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const SIMPLE_FIT: &str = "validation/basic/reports/simple_population_fit.json";
const GEOMETRIC: &str = "validation/geometric_uncertainty";
const GROUP_MODEL: &str = "fixtures/one_compartment_iv_bolus_group_only.model.json";
const GROUP_EVENTS: &str = "fixtures/one_compartment_iv_bolus_group_iov.events.json";
const CHAIN_MODEL: &str = "validation/r_cli_parity/fixtures/group_chain.model.json";
const CHAIN_EVENTS: &str = "validation/r_cli_parity/fixtures/group_chain.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-bundles-cli-{label}-{}", std::process::id()));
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

fn succeeded(args: &[&str]) -> Output {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn failure_of(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(!output.status.success(), "{args:?} should have failed");
    String::from_utf8(output.stderr).unwrap()
}

fn read_json(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn path_str(path: &Path) -> &str {
    path.to_str().unwrap()
}

/// `(name, path, kind)` of every artifact the manifest lists, in order.
fn artifacts(manifest: &Value) -> Vec<(String, String, String)> {
    manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| {
            (
                a["name"].as_str().unwrap().to_string(),
                a["path"].as_str().unwrap().to_string(),
                a["kind"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

fn names(artifacts: &[(String, String, String)]) -> Vec<&str> {
    artifacts.iter().map(|(name, _, _)| name.as_str()).collect()
}

/// Runs `verify-bundle` and returns how many files it verified; it must report the bundle valid.
fn verified_files(bundle: &Path) -> u64 {
    let output = succeeded(&["verify-bundle", path_str(bundle)]);
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["valid"], true, "{report}");
    assert_eq!(report["errors"], serde_json::json!([]));
    report["verified_files"].as_u64().unwrap()
}

#[test]
fn uncertainty_bundle_holds_the_estimates_the_request_and_the_report_it_verifies() {
    let dir = scratch("uncertainty");
    let bundle = dir.join("bundle");
    let report_path = dir.join("report.json");
    // With --output the report goes to the file and nothing is printed.
    let output = succeeded(&[
        "uncertainty",
        SIMPLE_MODEL,
        SIMPLE_EVENTS,
        "--fit-result",
        SIMPLE_FIT,
        "--bundle",
        path_str(&bundle),
        "--output",
        path_str(&report_path),
    ]);
    assert!(output.stdout.is_empty());
    let manifest = read_json(bundle.join("manifest.json"));
    assert_eq!(manifest["command"], "parameter-uncertainty");
    let listed = artifacts(&manifest);
    assert_eq!(
        listed,
        [
            (
                "estimates",
                "estimates.json",
                "fit_estimates_with_parameter_uncertainty"
            ),
            (
                "uncertainty-request",
                "uncertainty-request.json",
                "parameter_uncertainty_request"
            ),
            (
                "parameter-uncertainty",
                "parameter-uncertainty.json",
                "parameter_uncertainty_report"
            ),
        ]
        .map(|(a, b, c)| (a.to_string(), b.to_string(), c.to_string()))
    );
    // model, events, runtime policy and the three artifacts
    assert_eq!(verified_files(&bundle), 6);

    // The fit's estimates carry the report, and the report is the one written beside the bundle.
    let report = read_json(&report_path);
    assert_eq!(read_json(bundle.join("parameter-uncertainty.json")), report);
    assert_eq!(
        read_json(bundle.join("estimates.json"))["uncertainty"],
        report
    );
    // A qualified report is a success; the counts say how many diagnostics and failed draws.
    assert_eq!(report["qualification"]["qualified"], true);
    assert_eq!(manifest["status"], "success");
    assert_eq!(
        manifest["warnings_count"].as_u64().unwrap() as usize,
        report["diagnostics"].as_array().unwrap().len()
    );
    assert_eq!(manifest["failures_count"], report["counts"]["failed"]);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn uncertainty_bundle_prints_the_manifest_in_place_of_the_report_and_guards_overwrite() {
    let dir = scratch("uncertainty_stdout");
    let bundle = dir.join("bundle");
    let args = [
        "uncertainty",
        SIMPLE_MODEL,
        SIMPLE_EVENTS,
        "--fit-result",
        SIMPLE_FIT,
        "--bundle",
        path_str(&bundle),
    ];
    // Without --output the manifest is what is printed, and the report only travels in the bundle.
    let printed: Value = serde_json::from_slice(&succeeded(&args).stdout).unwrap();
    assert_eq!(printed, read_json(bundle.join("manifest.json")));
    assert!(printed.get("qualification").is_none());

    // A second run does not replace the bundle unless asked to.
    let stderr = failure_of(&args);
    assert!(stderr.contains("already exists"), "{stderr}");
    let mut again = args.to_vec();
    again.push("--overwrite");
    let replaced: Value = serde_json::from_slice(&succeeded(&again).stdout).unwrap();
    assert_eq!(replaced["command"], "parameter-uncertainty");
    assert_eq!(verified_files(&bundle), 6);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn sir_bundle_carries_the_request_the_report_and_the_uncertainty_it_resampled() {
    let dir = scratch("sir");
    // The conventional request at six candidates: the contract around the report, not its study.
    let mut request =
        read_json(root().join("validation/sir/fixtures/conventional.sir-request.json"));
    request["schedule"] = serde_json::json!([{"candidates": 6, "resamples": 3}]);
    let request_path = dir.join("request.json");
    fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
    let bundle = dir.join("bundle");
    let report_path = dir.join("sir.json");
    let uncertainty_path = dir.join("uncertainty.json");
    let model = format!("{GEOMETRIC}/fixtures/positive_initial.model.json");
    let events = format!("{GEOMETRIC}/fixtures/population.events.json");
    let fit = format!("{GEOMETRIC}/reports/positive_fit.json");
    let output = succeeded(&[
        "sir",
        &model,
        &events,
        "--fit-result",
        &fit,
        "--request",
        path_str(&request_path),
        "--bundle",
        path_str(&bundle),
        "--output",
        path_str(&report_path),
        "--uncertainty-output",
        path_str(&uncertainty_path),
    ]);
    assert!(output.stdout.is_empty());

    let manifest = read_json(bundle.join("manifest.json"));
    assert_eq!(manifest["command"], "sir-uncertainty");
    let listed = artifacts(&manifest);
    assert_eq!(
        names(&listed),
        [
            "estimates",
            "sir-request",
            "sir-report",
            "parameter-uncertainty"
        ]
    );
    assert_eq!(
        listed
            .iter()
            .map(|(_, path, _)| path.as_str())
            .collect::<Vec<_>>(),
        [
            "estimates.json",
            "sir-request.json",
            "sir-report.json",
            "parameter-uncertainty.json"
        ]
    );
    assert_eq!(verified_files(&bundle), 7);

    // One resampled uncertainty, said three ways: the report's, the file beside it, the bundle's.
    let report = read_json(&report_path);
    assert_eq!(report["candidate_counts"]["requested"], 6);
    assert_eq!(report["candidate_counts"]["evaluated"], 6);
    assert_eq!(read_json(&uncertainty_path), report["uncertainty"]);
    assert_eq!(
        read_json(bundle.join("parameter-uncertainty.json")),
        report["uncertainty"]
    );
    assert_eq!(read_json(bundle.join("sir-report.json")), report);
    // The bundled request is the one given with its defaults written out: nothing given is changed.
    let bundled = read_json(bundle.join("sir-request.json"));
    for (key, value) in request.as_object().unwrap() {
        assert_eq!(&bundled[key], value, "{key}");
    }
    assert!(bundled.get("regularization").is_some());
    // The bundle's failure count is evaluation failures plus candidates outside the domain.
    let counts = &report["candidate_counts"];
    assert_eq!(
        manifest["failures_count"].as_u64().unwrap(),
        counts["evaluation_failed"].as_u64().unwrap()
            + counts["outside_declared_domain"].as_u64().unwrap()
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn sir_refuses_a_request_that_validates_to_an_error_before_any_resampling() {
    let dir = scratch("sir_invalid");
    let mut request =
        read_json(root().join("validation/sir/fixtures/conventional.sir-request.json"));
    request["schedule"] = serde_json::json!([]);
    let request_path = dir.join("request.json");
    fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
    let bundle = dir.join("bundle");
    let stderr = failure_of(&[
        "sir",
        &format!("{GEOMETRIC}/fixtures/positive_initial.model.json"),
        &format!("{GEOMETRIC}/fixtures/population.events.json"),
        "--fit-result",
        &format!("{GEOMETRIC}/reports/positive_fit.json"),
        "--request",
        path_str(&request_path),
        "--bundle",
        path_str(&bundle),
    ]);
    assert!(stderr.to_lowercase().contains("schedule"), "{stderr}");
    assert!(!bundle.exists(), "a refused request leaves no bundle");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn fit_group_on_a_single_tier_bundles_its_closures_and_uncertainty() {
    let dir = scratch("group_single");
    let bundle = dir.join("bundle");
    let result_path = dir.join("fit.json");
    let output = succeeded(&[
        "fit-group",
        GROUP_MODEL,
        GROUP_EVENTS,
        "--max-iterations",
        "12",
        "--bundle",
        path_str(&bundle),
        "--output",
        path_str(&result_path),
    ]);
    assert!(output.stdout.is_empty());
    let manifest = read_json(bundle.join("manifest.json"));
    assert_eq!(manifest["command"], "fit-group");
    let listed = artifacts(&manifest);
    assert_eq!(
        names(&listed),
        [
            "estimates",
            "configuration",
            "group-closures",
            "uncertainty-request",
            "parameter-uncertainty"
        ]
    );
    assert_eq!(listed[2].2, "group_laplace_closures");
    assert_eq!(listed[3].2, "group_parameter_uncertainty_request");
    assert_eq!(listed[4].2, "group_parameter_uncertainty_report");
    assert_eq!(verified_files(&bundle), 8);

    // The status is what the fit and its uncertainty report say between them.
    let result = read_json(&result_path);
    assert_eq!(read_json(bundle.join("estimates.json")), result);
    assert_eq!(
        read_json(bundle.join("parameter-uncertainty.json")),
        result["uncertainty"]
    );
    let converged = result["converged"].as_bool().unwrap();
    let qualified = result["uncertainty"]["qualification"]["qualified"]
        .as_bool()
        .unwrap();
    assert_eq!(
        manifest["status"],
        if converged && qualified {
            "success"
        } else {
            "partial"
        }
    );
    // The warnings count is the group closures that did not converge.
    let closures = read_json(bundle.join("group-closures.json"));
    let unconverged = closures
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["converged"] == false)
        .count();
    assert_eq!(
        manifest["warnings_count"].as_u64().unwrap() as usize,
        unconverged
    );
    assert_eq!(manifest["failures_count"], 0);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn fit_group_without_uncertainty_bundles_no_uncertainty_artifacts() {
    let dir = scratch("group_no_uncertainty");
    let bundle = dir.join("bundle");
    succeeded(&[
        "fit-group",
        GROUP_MODEL,
        GROUP_EVENTS,
        "--max-iterations",
        "4",
        "--no-uncertainty",
        "--bundle",
        path_str(&bundle),
        "--output",
        path_str(&dir.join("fit.json")),
    ]);
    let manifest = read_json(bundle.join("manifest.json"));
    assert_eq!(
        names(&artifacts(&manifest)),
        ["estimates", "configuration", "group-closures"]
    );
    assert!(read_json(bundle.join("estimates.json"))
        .get("uncertainty")
        .is_none_or(Value::is_null));
    assert_eq!(verified_files(&bundle), 6);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn fit_group_chain_bundles_its_unit_closures_and_uncertainty() {
    let dir = scratch("group_chain");
    let bundle = dir.join("bundle");
    let result_path = dir.join("fit.json");
    succeeded(&[
        "fit-group",
        CHAIN_MODEL,
        CHAIN_EVENTS,
        "--max-iterations",
        "5",
        "--bundle",
        path_str(&bundle),
        "--output",
        path_str(&result_path),
    ]);
    let manifest = read_json(bundle.join("manifest.json"));
    assert_eq!(manifest["command"], "fit-group");
    let listed = artifacts(&manifest);
    assert_eq!(
        names(&listed),
        [
            "estimates",
            "configuration",
            "group-chain-closures",
            "uncertainty-request",
            "parameter-uncertainty"
        ]
    );
    assert_eq!(listed[2].2, "group_chain_laplace_closures");
    assert_eq!(listed[3].2, "group_chain_parameter_uncertainty_request");
    assert_eq!(listed[4].2, "group_chain_parameter_uncertainty_report");
    assert_eq!(verified_files(&bundle), 8);

    let result = read_json(&result_path);
    assert_eq!(
        read_json(bundle.join("parameter-uncertainty.json")),
        result["uncertainty"]
    );
    let converged = result["converged"].as_bool().unwrap();
    let qualified = result["uncertainty"]["qualification"]["qualified"]
        .as_bool()
        .unwrap();
    assert_eq!(
        manifest["status"],
        if converged && qualified {
            "success"
        } else {
            "partial"
        }
    );
    // The chain has one closure per unit, and the warnings count is those that did not converge.
    let closures = read_json(bundle.join("group-chain-closures.json"));
    let unconverged = closures
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["converged"] == false)
        .count();
    assert_eq!(
        manifest["warnings_count"].as_u64().unwrap() as usize,
        unconverged
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn fit_group_refuses_uncertainty_options_that_contradict_no_uncertainty() {
    let dir = scratch("group_contradiction");
    let out = dir.join("fit.json");
    for (model, events) in [(GROUP_MODEL, GROUP_EVENTS), (CHAIN_MODEL, CHAIN_EVENTS)] {
        for option in [["--uncertainty-draws", "3"], ["--uncertainty-d-ofv", ""]] {
            let mut args = vec![
                "fit-group",
                model,
                events,
                "--max-iterations",
                "1",
                "--no-uncertainty",
                "--output",
                path_str(&out),
            ];
            args.push(option[0]);
            if !option[1].is_empty() {
                args.push(option[1]);
            }
            let stderr = failure_of(&args);
            assert!(
                stderr.contains(
                    "--no-uncertainty cannot be combined with uncertainty request, draw, or dOFV options"
                ),
                "{args:?}: {stderr}"
            );
            assert!(!out.exists());
        }
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn fit_group_draws_and_dofv_options_reach_the_uncertainty_request() {
    let dir = scratch("group_draws");
    for (label, model, events) in [
        ("single", GROUP_MODEL, GROUP_EVENTS),
        ("chain", CHAIN_MODEL, CHAIN_EVENTS),
    ] {
        let bundle = dir.join(label);
        succeeded(&[
            "fit-group",
            model,
            events,
            "--max-iterations",
            "3",
            "--uncertainty-draws",
            "7",
            "--uncertainty-d-ofv",
            "--bundle",
            path_str(&bundle),
            "--output",
            path_str(&dir.join(format!("{label}.json"))),
        ]);
        let request = read_json(bundle.join("uncertainty-request.json"));
        assert_eq!(request["draws"]["count"], 7, "{label}");
        assert!(request["d_ofv"].is_object(), "{label}: {request}");
        let report = read_json(bundle.join("parameter-uncertainty.json"));
        assert_eq!(report["counts"]["requested"], 7, "{label}");
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn fit_group_refuses_a_model_with_no_group_level_block() {
    let stderr = failure_of(&["fit-group", SIMPLE_MODEL, SIMPLE_EVENTS]);
    assert!(
        stderr.contains(
            "mantra fit-group requires a compiled plan with a group-level random-effect block; \
             use `mantra fit` for an eta-only model"
        ),
        "{stderr}"
    );
}
