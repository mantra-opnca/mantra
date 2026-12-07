//! Issue #207: `mantra aggregate` reads an individual model, events whose arms are aggregate
//! records, a population description and a request, and writes what `mantra-aggregation`
//! computes under its own objective's name; what it cannot define is refused by name.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const FIXTURES: &str = "validation/aggregate_integration/fixtures";

fn fixture(name: &str) -> String {
    format!("{FIXTURES}/{name}")
}

fn aggregate(leaf: &str, request: &str, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "aggregate",
            leaf,
            &fixture("emax.model.json"),
            &fixture("emax_mixed.events.json"),
        ])
        .args([
            "--population",
            &fixture("emax_mixed.population-description.json"),
        ])
        .args(["--request", request])
        .args(extra)
        .output()
        .unwrap()
}

fn report(output: &Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn request_with(change: impl FnOnce(&mut Value), name: &str) -> String {
    let mut request: Value = serde_json::from_slice(
        &fs::read(root().join(fixture("emax.aggregation-request.json"))).unwrap(),
    )
    .unwrap();
    change(&mut request);
    let dir = std::env::temp_dir().join(format!("mantra-aggregate-cli-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    path.to_str().unwrap().to_owned()
}

#[test]
fn check_lists_the_arms_the_individuals_and_the_coordinates() {
    let check = report(&aggregate(
        "check",
        &fixture("emax.aggregation-request.json"),
        &[],
    ));
    assert_eq!(check["schema_version"], "mantra.aggregation-check/v1alpha1");
    assert_eq!(
        check["objective"],
        "AggregateMomentGaussianNestedQuadrature"
    );
    let coordinates: Vec<&str> = check["coordinates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap())
        .collect();
    for name in [
        "E0",
        "EMAX",
        "ED50",
        "THETA_WT",
        "SIGMA",
        "ln_factor(KAPPA_STUDY)",
    ] {
        assert!(coordinates.contains(&name), "{name} in {coordinates:?}");
    }
}

#[test]
fn moments_integrate_above_the_plug_in_and_say_how_many_individuals_they_evaluated() {
    let integrated = report(&aggregate(
        "moments",
        &fixture("emax.aggregation-request.json"),
        &[],
    ));
    let plug_in = report(&aggregate(
        "moments",
        &request_with(
            |request| request["method"] = serde_json::json!({"kind": "plug_in"}),
            "plug_in.json",
        ),
        &[],
    ));
    assert_eq!(
        integrated["schema_version"],
        "mantra.aggregation-moments/v1alpha1"
    );
    let arms = integrated["arms"].as_array().unwrap();
    assert!(!arms.is_empty());
    let mut differs = false;
    for (arm, plain) in arms.iter().zip(plug_in["arms"].as_array().unwrap()) {
        let variance = arm["records"][0]["individual_variance"].as_f64().unwrap();
        let plain_variance = plain["records"][0]["individual_variance"].as_f64().unwrap();
        // The plug-in has the residual variance alone; the integrated one adds the spread of
        // the individual means.
        assert!(
            variance >= plain_variance * (1.0 - 1e-9),
            "{variance} < {plain_variance}"
        );
        differs |= variance > plain_variance * 1.01;
    }
    assert!(differs);
}

#[test]
fn an_evaluation_is_the_same_bytes_at_one_and_four_threads() {
    let one = aggregate(
        "evaluate",
        &fixture("emax.aggregation-request.json"),
        &["--threads", "1"],
    );
    let four = aggregate(
        "evaluate",
        &fixture("emax.aggregation-request.json"),
        &["--threads", "4"],
    );
    let evaluation = report(&one);
    assert_eq!(
        evaluation["objective"],
        "AggregateMomentGaussianNestedQuadrature"
    );
    assert!(evaluation["value"].as_f64().unwrap().is_finite());
    assert_eq!(one.stdout, four.stdout);
}

#[test]
fn a_held_name_that_is_no_coordinate_and_a_one_node_rule_are_refused_by_name() {
    let held = aggregate(
        "fit",
        &request_with(
            |request| request["fit"]["held"] = serde_json::json!(["OMEGA_CL"]),
            "held.json",
        ),
        &[],
    );
    assert!(!held.status.success());
    let message = String::from_utf8_lossy(&held.stderr).into_owned();
    assert!(message.contains("fit.held names 'OMEGA_CL'"), "{message}");
    let one_node = aggregate(
        "evaluate",
        &request_with(
            |request| request["shared_rule"]["order"] = serde_json::json!(1),
            "one_node.json",
        ),
        &[],
    );
    assert!(!one_node.status.success());
    let message = String::from_utf8_lossy(&one_node.stderr).into_owned();
    assert!(message.contains("order"), "{message}");
}

#[test]
fn simulate_draws_every_individual_and_arm_and_repeats_under_its_seed() {
    let first = aggregate(
        "simulate",
        &fixture("emax.aggregation-request.json"),
        &["--replicate", "3"],
    );
    let again = aggregate(
        "simulate",
        &fixture("emax.aggregation-request.json"),
        &["--replicate", "3"],
    );
    let other = aggregate(
        "simulate",
        &fixture("emax.aggregation-request.json"),
        &["--replicate", "4"],
    );
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert_eq!(first.stdout, again.stdout);
    assert_ne!(first.stdout, other.stdout);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn a_fit_converges_and_says_what_it_held() {
    let fit = report(&aggregate(
        "fit",
        &request_with(
            |request| {
                request["fit"]["held"] = serde_json::json!([
                    "ln_factor(ETA_EMAX)",
                    "factor(ETA_ED50,ETA_EMAX)",
                    "ln_factor(ETA_ED50)",
                    // Two studies say almost nothing about the shared variances: left free, the
                    // fit creeps along them to its iteration budget.
                    "ln_factor(KAPPA_ARM)",
                    "ln_factor(KAPPA_STUDY)"
                ])
            },
            "fit.json",
        ),
        &[],
    ));
    assert_eq!(fit["schema_version"], "mantra.aggregation-fit/v1alpha1");
    assert_eq!(fit["converged"], true, "{}", fit["stop"]);
    assert!(fit["value"].as_f64().unwrap() <= fit["start_value"].as_f64().unwrap());
    let held: Vec<&str> = fit["coordinates"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| row["held"] == true)
        .map(|row| row["name"].as_str().unwrap())
        .collect();
    assert_eq!(held.len(), 5);
    for row in fit["coordinates"].as_array().unwrap() {
        assert_eq!(row["standard_error"].is_null(), row["held"] == true);
    }
}
