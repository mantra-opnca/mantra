//! The iterative two-stage recovery stage on the command line (issue #307).

use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const MODEL: &str = "validation/first_order_gaussian/fixtures/oral_combined.model.json";
const EVENTS: &str = "validation/first_order_gaussian/fixtures/oral.events.json";
const PIPELINE: &str =
    "crates/mantra-cli/tests/fixtures/iterative_two_stage_then_laplace.pipeline.json";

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

fn its_fit(extra: &[&str]) -> Output {
    let mut args = vec![
        "fit",
        MODEL,
        EVENTS,
        "--optimizer",
        "iterative-two-stage",
        "--population-objective",
        "iterative-two-stage-gaussian",
        "--max-iterations",
        "20",
    ];
    args.extend_from_slice(extra);
    mantra(&args)
}

#[test]
fn fit_writes_an_iterative_two_stage_stage_result_with_its_latent_seed() {
    let stage = stdout_json(&its_fit(&[]));
    assert_eq!(stage["schema_version"], "mantra.stage-result/v1alpha1");
    let header = &stage["header"];
    assert_eq!(header["objective_name"], "IterativeTwoStageGaussian");
    assert_eq!(header["optimizer"], "iterative-two-stage");
    assert_eq!(stage["payload"]["kind"], "iterative_two_stage");
    assert_eq!(stage["payload"]["result"]["evaluator"], "LaplaceContinuous");
    let seed = &header["latent_seed"];
    assert_eq!(seed["coordinates"], "prior_whitened");
    assert_eq!(seed["effects"].as_array().unwrap().len(), 3);

    // The seed starts a marginal fit's mode searches.
    let dir = std::env::temp_dir().join(format!("mantra-its-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let seed_path = dir.join("seed.json");
    std::fs::write(&seed_path, serde_json::to_vec(seed).unwrap()).unwrap();
    let fit = stdout_json(&mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--no-uncertainty",
        "--max-iterations",
        "5",
        "--latent-seed",
        seed_path.to_str().unwrap(),
    ]));
    assert!(fit["objective"].as_f64().unwrap().is_finite());
    // A fitter that starts from no modes refuses it by name.
    let refused = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--no-uncertainty",
        "--optimizer",
        "joint-simultaneous",
        "--latent-seed",
        seed_path.to_str().unwrap(),
    ]);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("does not start from"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_stage_refuses_uncertainty_and_the_rules_of_another_stage() {
    let output = its_fit(&["--uncertainty-draws", "10"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("computes no parameter uncertainty"));
    let output = mantra(&[
        "evaluate-population",
        MODEL,
        EVENTS,
        "--population-objective",
        "iterative-two-stage-gaussian",
    ]);
    assert!(
        !output.status.success(),
        "an evaluation has no ITS objective"
    );
}

#[test]
fn fit_pipeline_hands_the_stage_modes_to_the_laplace_stage() {
    let result = stdout_json(&mantra(&[
        "fit-pipeline",
        MODEL,
        EVENTS,
        PIPELINE,
        "--no-uncertainty",
    ]));
    assert_eq!(result["authoritative_stage"], "laplace");
    let laplace = &result["stages"][1];
    assert_eq!(laplace["transfer_in"]["latent_seed"], "seeded");
}
