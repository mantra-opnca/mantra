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

/// With a covariance cell held (issue #199) the chart has fewer coordinates than Omega has
/// cells, and the two states must still be one problem: both converge, to the same objective
/// and estimates. Fails under: the non-centered state's chain rule through `eta = B(c) w`
/// counting a held cell as a coordinate, or dropping a free one.
#[test]
fn both_states_reach_the_same_fit_with_a_held_covariance_cell() {
    const HOLDING: &str = "validation/parameter_holding/fixtures";
    let fit = |request: &str, latent_coordinates: &str| -> Value {
        let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
            .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
            .args([
                "fit",
                &format!("{HOLDING}/initial_omega_all_free.model.json"),
                &format!("{HOLDING}/population.events.json"),
                "--held-request",
                &format!("{HOLDING}/{request}"),
                "--optimizer",
                "joint-simultaneous",
                "--latent-coordinates",
                latent_coordinates,
                "--max-iterations",
                "100",
                "--no-uncertainty",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{request}, {latent_coordinates}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    };
    for request in ["held-omega-request.json", "held-zero-request.json"] {
        let centered = fit(request, "centered");
        let non_centered = fit(request, "non-centered");
        for (state, result) in [("centered", &centered), ("non-centered", &non_centered)] {
            assert_eq!(result["converged"], true, "{request}, {state}");
        }
        let objective = |result: &Value| result["objective"].as_f64().unwrap();
        assert!(
            (objective(&centered) - objective(&non_centered)).abs() < 1e-5,
            "{request}: {} centered, {} non-centered",
            objective(&centered),
            objective(&non_centered)
        );
        let values = |result: &Value| -> Vec<f64> {
            result["model"]["parameters"]
                .as_array()
                .unwrap()
                .iter()
                .map(|parameter| parameter["value"].as_f64().unwrap())
                .collect()
        };
        for (a, b) in values(&centered).iter().zip(values(&non_centered)) {
            assert!(
                (a - b).abs() <= 1e-4 * a.abs().max(1e-12),
                "{request}: an estimate is {a} centered and {b} non-centered"
            );
        }
    }
}
