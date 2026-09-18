//! `mantra fit --fixed-effect-metric` (issue #190): the opt-in fixed-effect metric block reaches
//! the CLI, is declared in the fit result's metric description, and is rejected rather than
//! silently ignored by an optimizer without a Fisher-type fixed-effect block.

use serde_json::Value;
use std::path::PathBuf;
use std::process::Command;

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

fn run_fit(extra: &[&str]) -> std::process::Output {
    let mut args = vec![
        "fit",
        MODEL,
        EVENTS,
        "--max-iterations",
        "2",
        "--no-uncertainty",
    ];
    args.extend_from_slice(extra);
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(&args)
        .output()
        .unwrap()
}

/// Fails under: the flag not reaching `FitConfig` (the metric string would carry no override).
#[test]
fn fit_declares_a_non_default_fixed_effect_metric() {
    let output = run_fit(&["--fixed-effect-metric", "conditional-gauss-newton"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(result["metric"]
        .as_str()
        .unwrap()
        .contains("conditional_gauss_newton at each subject's accepted-iterate conditional mode"));
}

/// Fails under: `bfgs` silently ignoring a fixed-effect metric it has no block for.
#[test]
fn fit_rejects_a_fixed_effect_metric_for_an_optimizer_without_one() {
    let output = run_fit(&[
        "--optimizer",
        "bfgs",
        "--fixed-effect-metric",
        "conditional-gauss-newton",
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("issue #190"));
}
