//! NPAG on the command line (issue #304): `mantra fit --optimizer npag --population-objective
//! discrete-mixing-continuous --support-request` writes a stage result whose bytes are the same at
//! every thread count, a bundle of it is `success` only when every stop was the stage's own, and
//! `mantra simulate --support-distribution` simulates new subjects from the bundle's support, each
//! replicate's points named, the same at every thread count.

use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const RULES: &str = "crates/mantra-cli/tests/fixtures/probe_support.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn json_of(output: &Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn npag(extra: &[&str]) -> Output {
    let mut args = vec![
        "fit",
        MODEL,
        EVENTS,
        "--optimizer",
        "npag",
        "--population-objective",
        "discrete-mixing-continuous",
        "--support-request",
        RULES,
    ];
    args.extend_from_slice(extra);
    mantra(&args)
}

/// A result without what records the run rather than the result: the thread count and wall time.
fn strip(mut value: Value) -> Value {
    fn walk(value: &mut Value) {
        match value {
            Value::Object(map) => {
                map.remove("execution");
                map.remove("wall_seconds");
                if let Some(Value::Object(provenance)) = map.get_mut("provenance") {
                    provenance.remove("threads");
                }
                map.values_mut().for_each(walk);
            }
            Value::Array(items) => items.iter_mut().for_each(walk),
            _ => {}
        }
    }
    walk(&mut value);
    value
}

fn temp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-npag-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn fit_writes_a_support_distribution_that_is_the_same_at_every_thread_count() {
    let one = json_of(&npag(&["--threads", "1"]));
    assert_eq!(one["header"]["objective_name"], "DiscreteMixingContinuous");
    assert_eq!(one["header"]["optimizer"], "npag");
    assert_eq!(one["header"]["converged"], false);
    assert_eq!(one["payload"]["kind"], "support_distribution");
    let result = &one["payload"]["result"];
    assert_eq!(
        result["schema_version"],
        "mantra.support-distribution/v1alpha1"
    );
    // Three cycles were allowed, so the grid stops on its budget, named.
    assert_eq!(result["grid_stop"], "cycle_budget");
    assert_eq!(result["shared_stop"], "held");
    assert!(!result["support"].as_array().unwrap().is_empty());
    let eight = json_of(&npag(&["--threads", "8"]));
    assert_eq!(strip(one), strip(eight));
}

#[test]
fn simulate_draws_new_subjects_from_the_bundles_support() {
    let dir = temp("bundle");
    let manifest = json_of(&npag(&["--bundle", dir.to_str().unwrap()]));
    // A budget stop is not the stage's own convergence: the bundle is partial.
    assert_eq!(manifest["status"], "partial");
    let simulate = |threads: &str| {
        json_of(&mantra(&[
            "simulate",
            MODEL,
            EVENTS,
            "--support-distribution",
            dir.to_str().unwrap(),
            "--replicates",
            "3",
            "--seed",
            "7",
            "--threads",
            threads,
        ]))
    };
    let one = simulate("1");
    assert_eq!(one["schema_version"], "mantra.support-predictive/v1alpha1");
    let points = one["replicate_points"].as_array().unwrap();
    assert_eq!(points.len(), 3);
    let support: Vec<u64> = {
        let stage: Value =
            serde_json::from_slice(&std::fs::read(dir.join("stage-result.json")).unwrap()).unwrap();
        stage["payload"]["result"]["support"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["id"].as_u64().unwrap())
            .collect()
    };
    assert!(points
        .iter()
        .flat_map(|r| r.as_array().unwrap())
        .all(|id| support.contains(&id.as_u64().unwrap())));
    assert_eq!(strip(one.clone()), strip(simulate("8")));
    // As a bundle: the configuration and the simulation as artifacts, the manifest on stdout.
    let out = temp("support-simulation-bundle");
    let _ = std::fs::remove_dir_all(&out);
    let manifest = json_of(&mantra(&[
        "simulate",
        MODEL,
        EVENTS,
        "--support-distribution",
        dir.to_str().unwrap(),
        "--replicates",
        "3",
        "--seed",
        "7",
        "--bundle",
        out.to_str().unwrap(),
    ]));
    assert_eq!(manifest["command"], "simulate-support-distribution");
    let simulated: Value =
        serde_json::from_slice(&std::fs::read(out.join("simulation.json")).unwrap()).unwrap();
    assert_eq!(strip(simulated), strip(one.clone()));
    assert!(out.join("configuration.json").is_file());
    // Another package's bundle is refused by name.
    let other = mantra(&[
        "simulate",
        "validation/basic/fixtures/simple_truth.model.json",
        EVENTS,
        "--support-distribution",
        dir.to_str().unwrap(),
    ]);
    assert!(!other.status.success());
    assert!(String::from_utf8_lossy(&other.stderr).contains("another model"));
}
