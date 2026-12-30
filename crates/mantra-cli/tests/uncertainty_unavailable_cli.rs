//! A fit whose default uncertainty ends in a named error is kept (issue #323): `mantra fit` exits
//! 0, writes the fit with `uncertainty_unavailable` naming the error, warns on stderr, bundles it
//! as `partial` with the failure counted and the attempted request recorded (a plot that wants
//! the report names why there is none), and its progress ends `run_partial`. The trigger is the basic fixture with both residual scales collapsed to
//! `1e-9`, no iterations, and a request that allows one small ridge: the observed Laplace Hessian
//! the uncertainty reads at that point is indefinite far past it.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-uncertainty-unavailable-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn mantra(args: &[impl AsRef<std::ffi::OsStr>]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn read_json(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// The basic fixture with both residual scales at `1e-9`, written into `dir` with the request
/// [`fit_args`] reads beside it.
fn collapsed_model(dir: &Path) -> PathBuf {
    let mut package = read_json(root().join(MODEL));
    for parameter in package["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["role"] == "residual" {
            parameter["value"] = 1e-9.into();
        }
    }
    let path = dir.join("collapsed.model.json");
    fs::write(&path, serde_json::to_vec_pretty(&package).unwrap()).unwrap();
    fs::write(
        request_beside(path.to_str().unwrap()),
        r#"{"schema_version":"mantra.parameter-uncertainty-request/v1alpha1","regularization":{"initial_relative_ridge":1e-6,"multiplier":10.0,"maximum_attempts":1}}"#,
    )
    .unwrap();
    path
}

fn request_beside(model: &str) -> String {
    model.replace("collapsed.model.json", "one-ridge.json")
}

fn fit_args(model: &str, extra: &[&str]) -> Vec<String> {
    let request = request_beside(model);
    let mut args = vec![
        "fit",
        model,
        EVENTS,
        "--max-iterations",
        "0",
        "--capture-failures",
    ];
    // Without the step, a request for it is refused.
    if !extra.contains(&"--no-uncertainty") {
        args.extend(["--uncertainty-request", &request]);
    }
    args.extend_from_slice(extra);
    args.into_iter().map(str::to_owned).collect()
}

#[test]
fn a_fit_is_kept_with_its_uncertainty_unavailable_and_the_error_named() {
    let dir = scratch("stdout");
    let model = collapsed_model(&dir);
    let model = model.to_str().unwrap();
    let output = mantra(&fit_args(model, &[]));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let fit: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(fit["uncertainty"].is_null());
    let reason = fit["uncertainty_unavailable"].as_str().unwrap();
    assert!(
        reason.starts_with("numerical failure: ") && reason.contains("not positive definite"),
        "{reason}"
    );
    assert!(fit["model"]["parameters"].is_array());
    assert!(
        stderr.contains("parameter uncertainty is unavailable"),
        "{stderr}"
    );
    assert!(stderr.contains(reason), "{stderr}");

    // Without uncertainty the same fit carries no such field, as before.
    let output = mantra(&fit_args(model, &["--no-uncertainty"]));
    assert!(output.status.success());
    let plain: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(plain.get("uncertainty_unavailable").is_none());
    assert_eq!(plain["model"], fit["model"]);
    assert_eq!(plain["objective"], fit["objective"]);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn its_bundle_is_partial_counts_the_failure_and_records_the_request() {
    let dir = scratch("bundle");
    let model = collapsed_model(&dir);
    let bundle = dir.join("bundle");
    let output = mantra(&fit_args(
        model.to_str().unwrap(),
        &["--bundle", bundle.to_str().unwrap()],
    ));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let manifest = read_json(bundle.join("manifest.json"));
    assert_eq!(manifest["status"], "partial");
    let estimates = read_json(bundle.join("estimates.json"));
    // Absent where every subject was scored.
    let subject_failures = estimates["population_evaluation"]["failures"]
        .as_array()
        .map_or(0, Vec::len) as u64;
    assert!(estimates["uncertainty_unavailable"].is_string());
    // One more warning and one more failure than the captured subjects: the uncertainty step.
    assert_eq!(manifest["warnings_count"], subject_failures + 1);
    assert_eq!(manifest["failures_count"], subject_failures + 1);
    let kinds: Vec<&str> = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|artifact| artifact["kind"].as_str().unwrap())
        .collect();
    assert!(
        kinds.contains(&"parameter_uncertainty_request"),
        "{kinds:?}"
    );
    assert!(
        !kinds.contains(&"parameter_uncertainty_report"),
        "{kinds:?}"
    );
    let verified = mantra(&["verify-bundle", bundle.to_str().unwrap()]);
    assert!(verified.status.success());
    // A reader that wants the report names why there is none.
    let forest = mantra(&["plot", "forest", bundle.to_str().unwrap()]);
    assert!(!forest.status.success());
    let stderr = String::from_utf8_lossy(&forest.stderr);
    assert!(
        stderr.contains("has no parameter uncertainty report: numerical failure"),
        "{stderr}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn its_progress_ends_partial_with_the_uncertainty_counted() {
    let dir = scratch("progress");
    let model = collapsed_model(&dir);
    let status = dir.join("status.jsonl");
    let result = dir.join("fit.json");
    let output = mantra(&fit_args(
        model.to_str().unwrap(),
        &[
            "--output",
            result.to_str().unwrap(),
            "--progress",
            "on",
            "--progress-format",
            "jsonl",
            "--progress-file",
            status.to_str().unwrap(),
        ],
    ));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = fs::read_to_string(&status).unwrap();
    let last: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    assert_eq!(last["event"], "run_partial", "{last}");
    assert_eq!(last["counts"]["uncertainty_unavailable"], 1, "{last}");
    let _ = fs::remove_dir_all(&dir);
}
