//! The `FirstOrderGaussianContinuous` objective on the command line (issue #305).

use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const MODEL: &str = "validation/design_information/fixtures/oral_combined.model.json";
const EVENTS: &str = "validation/design_information/fixtures/oral.events.json";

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
fn evaluate_population_reports_the_named_first_order_objective() {
    let report = stdout_json(&mantra(&[
        "evaluate-population",
        MODEL,
        EVENTS,
        "--population-objective",
        "first-order-gaussian-continuous",
    ]));
    assert_eq!(
        report["schema_version"],
        "mantra.first-order-evaluation/v1alpha1"
    );
    let evaluation = &report["evaluation"];
    assert_eq!(
        evaluation["declaration"]["objective_name"],
        "FirstOrderGaussianContinuous"
    );
    assert_eq!(evaluation["declaration"]["model_fisher_variant"], "full");
    let parameters = evaluation["layout"]["parameters"].as_array().unwrap().len();
    assert_eq!(evaluation["score"].as_array().unwrap().len(), parameters);
    assert_eq!(
        evaluation["fisher"]["values"].as_array().unwrap().len(),
        parameters
    );
    assert!(evaluation["value"].as_f64().unwrap().is_finite());

    let block = stdout_json(&mantra(&[
        "evaluate-population",
        MODEL,
        EVENTS,
        "--population-objective",
        "first-order-gaussian-continuous",
        "--first-order-information",
        "block-diagonal",
    ]));
    assert_eq!(
        block["evaluation"]["declaration"]["model_fisher_variant"],
        "block_diagonal"
    );
    assert_eq!(block["evaluation"]["value"], evaluation["value"]);
}

#[test]
fn a_first_order_variant_without_the_first_order_objective_is_refused() {
    let output = mantra(&[
        "evaluate-population",
        MODEL,
        EVENTS,
        "--first-order-information",
        "full",
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--first-order-information applies only"),
        "{stderr}"
    );
}

#[test]
fn a_censored_record_leaves_an_incomplete_evaluation_with_every_subject_counted() {
    let report = stdout_json(&mantra(&[
        "evaluate-population",
        "fixtures/one_compartment_oral.model.json",
        "fixtures/one_compartment_oral.events.json",
        "--population-objective",
        "first-order-gaussian-continuous",
    ]));
    let evaluation = &report["evaluation"];
    assert!(evaluation.get("value").is_none());
    let failures = evaluation["failures"].as_array().unwrap();
    assert!(!failures.is_empty());
    assert_eq!(failures[0]["code"], "unsupported_record");
    assert_eq!(failures[0]["record_state"], "censored");
    let total = evaluation["total_subjects"].as_u64().unwrap() as usize;
    assert_eq!(
        evaluation["subjects"].as_array().unwrap().len() + failures.len(),
        total
    );
}

const ORAL: &str = "validation/first_order_gaussian/fixtures/oral_combined.model.json";
const ORAL_EVENTS: &str = "validation/first_order_gaussian/fixtures/oral.events.json";
const LMM: &str = "validation/first_order_gaussian/fixtures/lmm.model.json";
const LMM_EVENTS: &str = "validation/first_order_gaussian/fixtures/lmm.events.json";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-first-order-cli-{}-{name}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

const FIRST_ORDER_FIT: [&str; 4] = [
    "--optimizer",
    "full-fisher-rao-trust-region",
    "--population-objective",
    "first-order-gaussian-continuous",
];

#[test]
fn fit_writes_a_first_order_stage_result_and_its_bundle() {
    let dir = scratch("fit");
    let mut args = vec!["fit", LMM, LMM_EVENTS, "--max-iterations", "100"];
    args.extend(FIRST_ORDER_FIT);
    let result = stdout_json(&mantra(&args));
    assert_eq!(result["schema_version"], "mantra.stage-result/v1alpha1");
    let header = &result["header"];
    assert_eq!(header["objective_name"], "FirstOrderGaussianContinuous");
    assert_eq!(header["optimizer"], "full-fisher-rao-trust-region");
    assert_eq!(header["converged"], true);
    assert_eq!(header["terminal_reason"], "geometric_gradient");
    assert!(header.get("latent_seed").is_none());
    assert_eq!(result["payload"]["kind"], "first_order_gaussian");
    // No conditional modes, Laplace audit or marginal evaluation is invented; the uncertainty
    // is the law's own (issue #222).
    let text = serde_json::to_string(&result).unwrap();
    for absent in [
        "conditional_hessian_audit",
        "conditional_modes",
        "population_evaluation",
    ] {
        assert!(!text.contains(absent), "{absent}");
    }
    let uncertainty = &result["payload"]["result"]["uncertainty"];
    assert_eq!(
        uncertainty["objective_name"],
        "FirstOrderGaussianContinuous"
    );
    assert_eq!(uncertainty["qualified"], true);

    let bundle = dir.join("bundle");
    let mut args = vec!["fit", LMM, LMM_EVENTS, "--bundle", bundle.to_str().unwrap()];
    args.extend(FIRST_ORDER_FIT);
    assert!(mantra(&args).status.success());
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(bundle.join("manifest.json")).unwrap()).unwrap();
    let kinds: Vec<&str> = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["kind"].as_str().unwrap())
        .collect();
    assert!(kinds.contains(&"fit_stage_result"), "{kinds:?}");
    assert!(!kinds.contains(&"fit_estimates"), "{kinds:?}");
}

#[test]
fn a_first_order_fit_refuses_marginal_uncertainty_options_and_a_marginal_reader_refuses_it() {
    let mut args = vec!["fit", LMM, LMM_EVENTS, "--uncertainty-draws", "10"];
    args.extend(FIRST_ORDER_FIT);
    let output = mantra(&args);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("reports its covariance from the same law's Fisher information"),
        "{stderr}"
    );

    let output = mantra(&[
        "fit",
        LMM,
        LMM_EVENTS,
        "--population-objective",
        "first-order-gaussian-continuous",
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("optimized only by full-fisher-rao-trust-region"),
        "{stderr}"
    );

    let dir = scratch("reader");
    let stage = dir.join("stage.json");
    let mut args = vec!["fit", LMM, LMM_EVENTS, "--output", stage.to_str().unwrap()];
    args.extend(FIRST_ORDER_FIT);
    assert!(mantra(&args).status.success());
    let output = mantra(&[
        "uncertainty",
        LMM,
        LMM_EVENTS,
        "--fit-result",
        stage.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("is a FirstOrderGaussianContinuous stage result"),
        "{stderr}"
    );
}

#[test]
fn fit_pipeline_runs_first_order_then_laplace_and_names_the_authoritative_stage() {
    let dir = scratch("pipeline");
    let bundle = dir.join("bundle");
    let output = mantra(&[
        "fit-pipeline",
        ORAL,
        ORAL_EVENTS,
        "crates/mantra-cli/tests/fixtures/first_order_then_laplace.pipeline.json",
        "--bundle",
        bundle.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value =
        serde_json::from_slice(&std::fs::read(bundle.join("pipeline-result.json")).unwrap())
            .unwrap();
    assert_eq!(
        result["schema_version"],
        "mantra.fit-pipeline-result/v1alpha1"
    );
    assert_eq!(result["authoritative_stage"], "laplace");
    let stages = result["stages"].as_array().unwrap();
    assert_eq!(
        stages[0]["outcome"]["result"]["header"]["objective_name"],
        "FirstOrderGaussianContinuous"
    );
    assert_eq!(
        stages[1]["outcome"]["result"]["header"]["objective_name"],
        "LaplaceContinuous"
    );
    // The marginal uncertainty is the authoritative stage's alone; the first-order stage carries
    // only its own law's (issue #222).
    assert_eq!(
        stages[0]["outcome"]["result"]["payload"]["result"]["uncertainty"]["objective_name"],
        "FirstOrderGaussianContinuous"
    );
    assert!(stages[1]["outcome"]["result"]["payload"]["result"]["uncertainty"].is_object());
    assert_eq!(stages[1]["transfer_in"]["source_stage"], "fo");
    // Asked for none, neither stage has one, and the first-order stage says why (issue #475).
    let none = stdout_json(&mantra(&[
        "fit-pipeline",
        ORAL,
        ORAL_EVENTS,
        "crates/mantra-cli/tests/fixtures/first_order_then_laplace.pipeline.json",
        "--no-uncertainty",
    ]));
    let fit = |stage: usize| &none["stages"][stage]["outcome"]["result"]["payload"]["result"];
    assert!(fit(0).get("uncertainty").is_none());
    assert!(fit(0)["uncertainty_not_requested"].is_string());
    assert!(fit(1)["uncertainty"].is_null());
    assert_eq!(
        fit(1)["model"],
        stages[1]["outcome"]["result"]["payload"]["result"]["model"]
    );
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(bundle.join("manifest.json")).unwrap()).unwrap();
    let kinds: Vec<&str> = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["kind"].as_str().unwrap())
        .collect();
    assert!(kinds.contains(&"fit_pipeline_request") && kinds.contains(&"fit_pipeline_result"));
    assert_eq!(
        kinds.iter().filter(|k| **k == "fit_stage_result").count(),
        2
    );
    // A stage result read as a marginal fit is the Laplace stage's fit; the first-order one is
    // refused by name.
    let laplace = bundle.join("stage-laplace.json");
    let fo = bundle.join("stage-fo.json");
    assert!(mantra(&[
        "uncertainty",
        ORAL,
        ORAL_EVENTS,
        "--fit-result",
        laplace.to_str().unwrap()
    ])
    .status
    .success());
    let refused = mantra(&[
        "uncertainty",
        ORAL,
        ORAL_EVENTS,
        "--fit-result",
        fo.to_str().unwrap(),
    ]);
    assert!(!refused.status.success());
}
