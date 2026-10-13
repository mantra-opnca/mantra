//! `mantra fit --latent-coordinates` (issue #282): the coordinates the joint simultaneous step
//! carries the random effects in reach the CLI, a non-default choice is declared in the fit
//! result, and an optimizer that carries no such state rejects it rather than ignoring it.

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

fn optimizer_label(extra: &[&str]) -> String {
    let output = run_fit(extra);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    result["optimizer"].as_str().unwrap().to_owned()
}

/// Fails under: the flag not reaching `FitConfig` (the label would carry no declaration), and
/// under a default fit's label changing.
#[test]
fn fit_declares_non_centered_latent_coordinates_and_only_those() {
    let non_centered = optimizer_label(&[
        "--optimizer",
        "joint-simultaneous",
        "--latent-coordinates",
        "non-centered",
    ]);
    assert!(
        non_centered.contains("[latent_coordinates=non-centered]"),
        "{non_centered}"
    );
    let default = optimizer_label(&["--optimizer", "joint-simultaneous"]);
    assert!(!default.contains("latent_coordinates"), "{default}");
    assert_eq!(
        default,
        optimizer_label(&[
            "--optimizer",
            "joint-simultaneous",
            "--latent-coordinates",
            "centered",
        ])
    );
}

/// Fails under: the default optimizer silently ignoring a state it does not carry.
#[test]
fn fit_rejects_latent_coordinates_for_an_optimizer_that_carries_no_state() {
    for optimizer in ["rtr", "bfgs"] {
        let output = run_fit(&[
            "--optimizer",
            optimizer,
            "--latent-coordinates",
            "non-centered",
        ]);
        assert!(!output.status.success(), "{optimizer}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("issue #282"),
            "{optimizer}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
