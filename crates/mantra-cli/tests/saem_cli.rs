//! The SAEM reference stage and the Louis information on the command line (issue #54).

use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const MODEL: &str = "validation/first_order_gaussian/fixtures/oral_combined.model.json";
const EVENTS: &str = "validation/first_order_gaussian/fixtures/oral.events.json";
const RULES: &str = "crates/mantra-cli/tests/fixtures/saem_short.json";
const PIPELINE: &str = "crates/mantra-cli/tests/fixtures/saem_then_laplace.pipeline.json";
const LOUIS: &str = "crates/mantra-cli/tests/fixtures/louis_short.json";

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

fn saem_fit(extra: &[&str]) -> Output {
    let mut args = vec![
        "fit",
        MODEL,
        EVENTS,
        "--optimizer",
        "saem",
        "--population-objective",
        "stochastic-approximation-em",
        "--saem-request",
        RULES,
    ];
    args.extend_from_slice(extra);
    mantra(&args)
}

#[test]
fn fit_writes_a_saem_stage_result_that_is_the_same_at_every_thread_count() {
    let output = saem_fit(&["--threads", "1"]);
    let stage = stdout_json(&output);
    assert_eq!(stage["schema_version"], "mantra.stage-result/v1alpha1");
    let header = &stage["header"];
    assert_eq!(header["objective_name"], "StochasticApproximationEm");
    assert_eq!(header["optimizer"], "saem");
    assert_eq!(
        header["population_objective"]["kind"],
        "stochastic_approximation_em"
    );
    assert_eq!(stage["payload"]["kind"], "saem");
    let result = &stage["payload"]["result"];
    assert_eq!(result["evaluator"], "LaplaceContinuous");
    assert_eq!(result["iterations"].as_array().unwrap().len(), 25);
    assert_eq!(result["rules"]["seed"], 54);
    assert!(
        result["stationarity"]["parameters"]
            .as_array()
            .unwrap()
            .len()
            > 3
    );
    assert_eq!(header["latent_seed"]["coordinates"], "prior_whitened");
    // The stage says what its reported value is and is not.
    assert!(header["boundary_diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|line| line
            .as_str()
            .unwrap()
            .contains("applied no stationarity test to LaplaceContinuous")));

    // The thread count is runtime policy: the same stage at four threads, apart from the
    // recorded execution and the wall time.
    let strip = |mut value: Value| {
        value["header"]["cost"]["wall_seconds"] = Value::Null;
        value["header"].as_object_mut().unwrap().remove("execution");
        value["payload"]["result"]
            .as_object_mut()
            .unwrap()
            .remove("execution");
        value
    };
    let four = stdout_json(&saem_fit(&["--threads", "4"]));
    assert_eq!(strip(stage), strip(four));
}

#[test]
fn the_stage_refuses_uncertainty_and_rules_it_does_not_read() {
    let refused = saem_fit(&["--uncertainty-draws", "10"]);
    assert!(!refused.status.success());
    let message = String::from_utf8_lossy(&refused.stderr);
    assert!(
        message.contains("StochasticApproximationEm") && message.contains("#54"),
        "{message}"
    );
    // The rules without the objective, and the objective under another optimizer.
    let refused = mantra(&["fit", MODEL, EVENTS, "--saem-request", RULES]);
    assert!(!refused.status.success());
    let message = String::from_utf8_lossy(&refused.stderr);
    assert!(message.contains("saem rules are read only"), "{message}");
    let refused = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--population-objective",
        "stochastic-approximation-em",
    ]);
    assert!(!refused.status.success());
    let message = String::from_utf8_lossy(&refused.stderr);
    assert!(message.contains("only saem does"), "{message}");
    // A reader of a marginal fit is told what a SAEM stage result is.
    let dir = std::env::temp_dir().join(format!("mantra-saem-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("stage.json");
    let written = saem_fit(&["--output", path.to_str().unwrap()]);
    assert!(
        written.status.success(),
        "{}",
        String::from_utf8_lossy(&written.stderr)
    );
    let refused = mantra(&[
        "uncertainty",
        MODEL,
        EVENTS,
        "--fit-result",
        path.to_str().unwrap(),
    ]);
    assert!(!refused.status.success());
    let message = String::from_utf8_lossy(&refused.stderr);
    assert!(
        message.contains("StochasticApproximationEm stage result"),
        "{message}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn fit_pipeline_runs_a_laplace_stage_from_the_saem_stage() {
    let result = stdout_json(&mantra(&[
        "fit-pipeline",
        MODEL,
        EVENTS,
        PIPELINE,
        "--no-uncertainty",
    ]));
    // The SAEM stage is never authoritative; the marginal stage after it is, and it started its
    // mode searches from the SAEM stage's seed.
    assert_eq!(result["authoritative_stage"], "laplace");
    let stages = result["stages"].as_array().unwrap();
    assert_eq!(stages.len(), 2);
    assert_eq!(stages[1]["transfer_in"]["latent_seed"], "seeded");
}

#[test]
fn information_reports_the_louis_information_with_its_monte_carlo_error() {
    let report = stdout_json(&mantra(&[
        "information",
        MODEL,
        EVENTS,
        "--kind",
        "complete_data_louis",
        "--louis-request",
        LOUIS,
    ]));
    let information = &report["information"];
    assert_eq!(information["kind"], "complete_data_louis");
    let k = information["parameters"].as_array().unwrap().len();
    assert_eq!(information["values"].as_array().unwrap().len(), k);
    assert_eq!(report["standard_error"].as_array().unwrap().len(), k);
    assert_eq!(report["score"].as_array().unwrap().len(), k);
    assert_eq!(report["request"]["draws"], 40);
    assert!(information["expectation"]
        .as_str()
        .unwrap()
        .contains("40 Metropolis-Hastings draws per chain, 2 chains"));
    assert!(!report["centered"].as_array().unwrap().is_empty());
    // The request without the kind is refused.
    let refused = mantra(&["information", MODEL, EVENTS, "--louis-request", LOUIS]);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("--louis-request is read only by"));
}

const IMPORTANCE: &str = "crates/mantra-cli/tests/fixtures/importance_short.json";
const SAEM_THEN_IMPORTANCE: &str =
    "crates/mantra-cli/tests/fixtures/saem_then_importance.pipeline.json";

fn importance_fit(extra: &[&str]) -> Output {
    let mut args = vec![
        "fit",
        MODEL,
        EVENTS,
        "--optimizer",
        "importance-sampling",
        "--population-objective",
        "importance-sampling-continuous",
        "--importance-request",
        IMPORTANCE,
    ];
    args.extend_from_slice(extra);
    mantra(&args)
}

#[test]
fn fit_writes_an_importance_sampling_evaluation_that_is_the_same_at_every_thread_count() {
    let stage = stdout_json(&importance_fit(&["--threads", "1"]));
    assert_eq!(stage["schema_version"], "mantra.stage-result/v1alpha1");
    let header = &stage["header"];
    assert_eq!(header["objective_name"], "ImportanceSamplingContinuous");
    assert_eq!(header["optimizer"], "importance-sampling");
    assert_eq!(header["terminal_reason"], "evaluation_only");
    assert_eq!(header["converged"], false);
    assert!(header["active"].as_array().unwrap().is_empty());
    assert_eq!(stage["payload"]["kind"], "importance_evaluation");
    let result = &stage["payload"]["result"];
    assert_eq!(result["proposal_evaluator"], "LaplaceContinuous");
    assert_eq!(result["draws_per_subject"], 200);
    let (objective, laplace) = (
        result["objective"].as_f64().unwrap(),
        result["laplace_objective"].as_f64().unwrap(),
    );
    // The same integral two ways: within a nat of each other on this well-behaved fixture.
    assert!(
        (objective - laplace).abs() < 1.0,
        "{objective} against {laplace}"
    );
    assert!(result["standard_error"].as_f64().unwrap() > 0.0);
    assert_eq!(
        result["subjects"].as_array().unwrap().len(),
        result["total_subjects"].as_u64().unwrap() as usize
    );
    let strip = |mut value: Value| {
        value["header"]["cost"]["wall_seconds"] = Value::Null;
        value["header"].as_object_mut().unwrap().remove("execution");
        value["payload"]["result"]
            .as_object_mut()
            .unwrap()
            .remove("execution");
        value
    };
    let four = stdout_json(&importance_fit(&["--threads", "4"]));
    assert_eq!(strip(stage), strip(four));
    // The rules without the objective are refused, as is an uncertainty request.
    let refused = mantra(&["fit", MODEL, EVENTS, "--importance-request", IMPORTANCE]);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr)
        .contains("importance_sampling rules are read only"));
    let refused = importance_fit(&["--uncertainty-draws", "10"]);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("ImportanceSamplingContinuous"));
}

#[test]
fn fit_pipeline_evaluates_the_marginal_likelihood_at_the_saem_stage_estimates() {
    let result = stdout_json(&mantra(&[
        "fit-pipeline",
        MODEL,
        EVENTS,
        SAEM_THEN_IMPORTANCE,
        "--no-uncertainty",
    ]));
    let stages = result["stages"].as_array().unwrap();
    assert_eq!(result["ran"], 2);
    // Neither stage is a converged marginal fit: the pipeline names no authoritative fit.
    assert!(result["authoritative_stage"].is_null());
    let text = serde_json::to_string(&stages[1]).unwrap();
    assert!(text.contains("\"importance_evaluation\""), "{text}");
    assert!(text.contains("ImportanceSamplingContinuous"));
}

/// A SAEM stage or an importance-sampling evaluation recorded as a project attempt has no
/// marginal fit estimates: a population search's seed taken from it is refused by name.
#[test]
fn a_search_seed_from_a_saem_or_importance_attempt_is_refused_by_name() {
    let dir = std::env::temp_dir().join(format!("mantra-saem-seed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let project = dir.join("project");
    stdout_json(&mantra(&[
        "project",
        "init",
        project.to_str().unwrap(),
        "--name",
        "saem-seeds",
    ]));
    type Fit = fn(&[&str]) -> Output;
    let cases: [(&str, Fit, &str); 2] = [
        (
            "saem",
            saem_fit,
            "StochasticApproximationEm stage result: a reference stage's point",
        ),
        (
            "importance",
            importance_fit,
            "ImportanceSamplingContinuous evaluation: a Monte Carlo estimate of the marginal likelihood",
        ),
    ];
    for (label, fit, expected) in cases {
        let bundle = dir.join(label);
        stdout_json(&fit(&["--bundle", bundle.to_str().unwrap()]));
        let attempt = stdout_json(&mantra(&[
            "project",
            "record-attempt",
            "--project",
            project.to_str().unwrap(),
            "--bundle",
            bundle.to_str().unwrap(),
        ]));
        let request = serde_json::json!({
            "schema_version": "mantra.global-search-request/v1alpha2",
            "algorithm": {
                "kind": "cma_es", "population": 6, "initial_step": 0.2,
                "initial_mean": "package_start", "restarts": {"kind": "none"},
                "injection": {"seeded": [{
                    "seed": {"provenance": {"kind": "attempt",
                                            "attempt": attempt["attempt_id"],
                                            "sha256": format!("sha256:{}", "0".repeat(64))},
                             "values": []},
                    "generations": [0], "copies": 1}]}
            },
            "coordinates": [{"target": {"kind": "parameter", "id": "CL"}, "range": {"chart_offset": [-1.0, 1.0]}}],
            "held": "package_values",
            "box_policy": {"kind": "reflect"},
            "budget": {"evaluations": 24},
            "seed": 306,
            "stops": {"sigma_tolerance": 1e-6, "flat_window": 4, "flat_resolution": 1e-6,
                      "max_consecutive_refusals": 2}
        });
        let request_path = dir.join(format!("{label}-search.json"));
        std::fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
        let refused = mantra(&[
            "fit",
            MODEL,
            EVENTS,
            "--optimizer",
            "cma-es",
            "--search-request",
            request_path.to_str().unwrap(),
            "--search-project",
            project.to_str().unwrap(),
            "--no-uncertainty",
        ]);
        assert!(!refused.status.success(), "{label}");
        let message = String::from_utf8_lossy(&refused.stderr);
        assert!(
            message.contains(expected) && message.contains("(issue #54)"),
            "{label}: {message}"
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A pipeline's bundle holds one stage result per stage, so it names no single fit: a reader of a
/// fit refuses it rather than picking a stage (issue #339).
#[test]
fn a_pipeline_bundle_names_no_single_fit_and_a_reader_says_so() {
    let dir = std::env::temp_dir().join(format!(
        "mantra-saem-pipeline-bundle-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let bundle = dir.join("bundle");
    stdout_json(&mantra(&[
        "fit-pipeline",
        MODEL,
        EVENTS,
        PIPELINE,
        "--no-uncertainty",
        "--bundle",
        bundle.to_str().unwrap(),
    ]));
    let output = mantra(&["simulate", MODEL, EVENTS, "--fit", bundle.to_str().unwrap()]);
    assert!(!output.status.success());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(
        error.contains(
            "holds 2 fit results (stage-saem.json, stage-laplace.json), so no single fit"
        ),
        "{error}"
    );
    // The decomposition reads the pipeline's result, never one stage picked from the bundle, and
    // a SAEM stage's own bundle by its one stage result.
    let decomposed = stdout_json(&mantra(&[
        "objective-decomposition",
        bundle.to_str().unwrap(),
        "--format",
        "json",
    ]));
    assert_eq!(decomposed["input"]["stage"], "laplace", "{decomposed}");
    let saem_bundle = dir.join("saem-bundle");
    stdout_json(&saem_fit(&["--bundle", saem_bundle.to_str().unwrap()]));
    let decomposed = stdout_json(&mantra(&[
        "objective-decomposition",
        saem_bundle.to_str().unwrap(),
        "--format",
        "json",
    ]));
    assert_eq!(
        decomposed["input"]["objective_name"], "StochasticApproximationEm",
        "{decomposed}"
    );
    // Each stage's own result is read through the one reader: the marginal stage as a fit, the
    // SAEM stage refused under its objective's name.
    let laplace = bundle.join("stage-laplace.json");
    stdout_json(&mantra(&[
        "simulate",
        MODEL,
        EVENTS,
        "--fit",
        laplace.to_str().unwrap(),
    ]));
    let saem = bundle.join("stage-saem.json");
    let output = mantra(&["simulate", MODEL, EVENTS, "--fit", saem.to_str().unwrap()]);
    assert!(!output.status.success());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(
        error.contains("is a StochasticApproximationEm stage result"),
        "{error}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
