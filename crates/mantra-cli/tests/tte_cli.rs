//! Issue #82, stage 4: the CLI executes a right- and interval-censored survival cohort through the
//! `distribution` likelihood, and a built-in Gaussian endpoint rejects the same records by name
//! instead of skipping them.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const WEIBULL: &str = "validation/tte/fixtures/weibull_ph_right_censored.model.json";
const GAUSSIAN: &str = "validation/tte/fixtures/gaussian_on_survival_data.model.json";
const EVENTS: &str = "validation/tte/fixtures/right_censored.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn run(command: &str, model: &str, output: &PathBuf) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([command, model, EVENTS])
        .arg("--output")
        .arg(output)
        .output()
        .unwrap()
}

fn temporary_path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!("mantra-{label}-{}.json", std::process::id()))
}

fn report(path: &PathBuf) -> Value {
    let value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    fs::remove_file(path).unwrap();
    value
}

#[test]
fn predictions_keep_each_records_censoring_limits() {
    let output = temporary_path("tte-simulate");
    let result = run("simulate", WEIBULL, &output);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let records = report(&output);
    let records = records.as_array().unwrap();
    assert_eq!(records.len(), 8);
    let limits = |i: usize| (records[i]["lloq"].as_f64(), records[i]["uloq"].as_f64());
    // Subject S3 is right-censored at 8, S6 interval-censored on (2, 5); observed records carry none.
    assert_eq!(limits(0), (None, None));
    assert_eq!(limits(3), (None, Some(8.0)));
    assert_eq!(limits(6), (Some(2.0), Some(5.0)));
    for i in [3, 4, 6] {
        assert_eq!(records[i]["record_state"], "censored");
    }
}

#[test]
fn the_laplace_objective_scores_right_and_interval_censored_subjects() {
    let output = temporary_path("tte-objective");
    let result = run("evaluate-population", WEIBULL, &output);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let value = report(&output);
    assert_eq!(value["evaluated_subjects"], 8);
    assert_eq!(value["failed_subjects"], 0);
    assert!(value["objective"].as_f64().unwrap().is_finite());
}

#[test]
fn a_gaussian_endpoint_rejects_the_same_records_by_name() {
    // Skipping a right- or interval-censored record would leave a finite, wrong objective; the
    // built-in Gaussian likelihood must fail and say which likelihood handles it.
    let output = temporary_path("tte-gaussian");
    let result = run("evaluate-population", GAUSSIAN, &output);
    assert!(!result.status.success(), "the Gaussian endpoint must fail");
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("only left (BLQ) censoring") && stderr.contains("`normal`"),
        "{stderr}"
    );
    let _ = fs::remove_file(&output);
}
