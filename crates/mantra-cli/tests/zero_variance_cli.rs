//! `--exclude-zero-variance-records` on the command line (issue #312): a refusal by name without
//! it, the declared set listed in the output and in a fit result with it, the set a fit recorded
//! applied by a reader of that fit, and a refusal on a command it does not apply to.

use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const MODEL: &str = "fixtures/one_compartment_lag_proportional.model.json";
const EVENTS: &str = "fixtures/one_compartment_lag_proportional.events.json";
const FLAG: &str = "--exclude-zero-variance-records";

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn stdout_json(output: &Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn evaluate_population_refuses_without_the_flag_and_lists_the_set_with_it() {
    let refused = mantra(&["evaluate-population", MODEL, EVENTS]);
    assert!(!refused.status.success());
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(stderr.contains("zero_residual_variance"), "{stderr}");
    assert!(stderr.contains(FLAG), "{stderr}");

    let report = stdout_json(&mantra(&["evaluate-population", MODEL, EVENTS, FLAG]));
    assert!(report["objective"].as_f64().is_some_and(f64::is_finite));
    let exclusion = &report["zero_variance_exclusion"];
    assert_eq!(exclusion["excluded"].as_array().unwrap().len(), 6);
    assert_eq!(exclusion["record_states"]["excluded"], 6);
}

#[test]
fn a_fit_records_its_set_and_uncertainty_applies_it() {
    let dir = std::env::temp_dir().join(format!("mantra-zero-variance-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fit_path = dir.join("fit.json");
    let fit_path = fit_path.to_str().unwrap();
    let output = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        FLAG,
        "--max-iterations",
        "3",
        "--output",
        fit_path,
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let fit: Value = serde_json::from_slice(&std::fs::read(fit_path).unwrap()).unwrap();
    // The run bundle carries the set beside the unmodified events.
    let bundle_dir = dir.join("bundle");
    let bundled = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        FLAG,
        "--max-iterations",
        "3",
        "--bundle",
        bundle_dir.to_str().unwrap(),
    ]);
    assert!(
        bundled.status.success(),
        "{}",
        String::from_utf8_lossy(&bundled.stderr)
    );
    let recorded: Value = serde_json::from_slice(
        &std::fs::read(bundle_dir.join("zero-variance-exclusion.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(recorded, fit["zero_variance_exclusion"]);
    assert_eq!(
        fit["zero_variance_exclusion"]["excluded"]
            .as_array()
            .unwrap()
            .len(),
        6
    );
    // Without the flag, a reader of the fit evaluates the data the fit did.
    let uncertainty = mantra(&["uncertainty", MODEL, EVENTS, "--fit-result", fit_path]);
    let stderr = String::from_utf8_lossy(&uncertainty.stderr);
    assert!(
        !stderr.contains("zero_residual_variance: subject"),
        "the recorded set was not applied: {stderr}"
    );
    // The control: the same fit result without its recorded set is refused by name.
    let mut stripped = fit.clone();
    stripped
        .as_object_mut()
        .unwrap()
        .remove("zero_variance_exclusion");
    let stripped_path = dir.join("stripped.json");
    std::fs::write(&stripped_path, serde_json::to_vec(&stripped).unwrap()).unwrap();
    let refused = mantra(&[
        "uncertainty",
        MODEL,
        EVENTS,
        "--fit-result",
        stripped_path.to_str().unwrap(),
    ]);
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(
        stderr.contains("zero_residual_variance"),
        "the control was not refused: {stderr}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_command_it_does_not_apply_to_refuses_the_flag() {
    let output = mantra(&["simulate", MODEL, EVENTS, FLAG]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("unexpected argument '--exclude-zero-variance-records'"),
        "{stderr}"
    );
}
