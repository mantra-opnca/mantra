//! The posterior samplers on the command line (issue #304): `mantra fit --optimizer nuts|
//! metropolis-gibbs --population-objective bayesian-joint-continuous` writes a stage result whose
//! bytes are the same at every thread count, a bundle records the draws as an artifact under the
//! digest the result names, a pipeline records each posterior stage's draws and hands on only a
//! declared summary, and a run resumes from its checkpoints.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const PRIOR: &str = "crates/mantra-cli/tests/fixtures/probe_population_prior.json";
const RULES: &str = "crates/mantra-cli/tests/fixtures/probe_sampling.json";
const SAMPLERS: [&str; 2] = ["nuts", "metropolis-gibbs"];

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

fn sample(optimizer: &str, extra: &[&str]) -> Output {
    let mut args = vec![
        "fit",
        MODEL,
        EVENTS,
        "--optimizer",
        optimizer,
        "--population-objective",
        "bayesian-joint-continuous",
        "--population-prior",
        PRIOR,
        "--sampling-request",
        RULES,
    ];
    args.extend_from_slice(extra);
    mantra(&args)
}

/// A stage result without what records the run rather than the result: the thread count and the
/// wall time.
fn strip(mut value: Value) -> Value {
    fn walk(value: &mut Value) {
        match value {
            Value::Object(map) => {
                map.remove("execution");
                map.remove("wall_seconds");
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
    let dir = std::env::temp_dir().join(format!(
        "mantra-posterior-cli-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn fit_writes_a_posterior_sample_that_is_the_same_at_every_thread_count() {
    for optimizer in SAMPLERS {
        let one = json_of(&sample(optimizer, &["--threads", "1"]));
        assert_eq!(one["schema_version"], "mantra.stage-result/v1alpha1");
        let header = &one["header"];
        assert_eq!(header["objective_name"], "BayesianJointContinuous");
        assert_eq!(header["optimizer"], optimizer);
        assert_eq!(header["converged"], false);
        assert_eq!(
            header["population_objective"]["kind"],
            "bayesian_joint_continuous"
        );
        assert_eq!(one["payload"]["kind"], "posterior_sample");
        // Without a bundle, the draws stay in the result: two chains of eight.
        let draws = one["payload"]["result"]["draws"].as_array().unwrap();
        assert_eq!(draws.len(), 16);
        let eight = json_of(&sample(optimizer, &["--threads", "8"]));
        assert_eq!(strip(one), strip(eight), "{optimizer}");
    }
}

#[test]
fn a_bundle_records_the_draws_as_an_artifact_under_their_digest() {
    let mut draws_by_threads = Vec::new();
    for threads in ["1", "4"] {
        let dir = temp(&format!("bundle-{threads}"));
        let manifest = json_of(&sample(
            "nuts",
            &["--threads", threads, "--bundle", dir.to_str().unwrap()],
        ));
        let artifact = manifest["artifacts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|a| a["name"] == "posterior-draws")
            .expect("a posterior-draws artifact")
            .clone();
        assert_eq!(artifact["kind"], "posterior_draws");
        assert_eq!(artifact["path"], "posterior-draws.ndjson");
        let stage = read_json(&dir.join("stage-result.json"));
        let result = &stage["payload"]["result"];
        assert!(result.get("draws").is_none(), "the draws moved out");
        assert_eq!(result["draws_artifact"]["sha256"], artifact["sha256"]);
        assert_eq!(result["draws_artifact"]["rows"], 16);
        let text = std::fs::read_to_string(dir.join("posterior-draws.ndjson")).unwrap();
        assert_eq!(text.lines().count(), 17);
        draws_by_threads.push(text);
        let _ = std::fs::remove_dir_all(&dir);
    }
    assert_eq!(draws_by_threads[0], draws_by_threads[1]);
}

/// A posterior stage hands a following stage only the summary its request declares, and its
/// draws go to an artifact named by the stage.
#[test]
fn a_pipeline_records_each_posterior_stage_s_draws_and_hands_on_a_declared_summary() {
    let dir = temp("pipeline");
    std::fs::create_dir_all(&dir).unwrap();
    let prior = read_json(&root().join(PRIOR));
    let request = json!({"schema_version": "mantra.fit-pipeline-request/v1alpha1", "stages": [
        {"id": "posterior", "optimizer": "metropolis-gibbs", "continuation": "allow_finite_seed",
         "config": {"population_objective": {"kind": "bayesian_joint_continuous"},
                    "population_prior": prior,
                    "posterior_sampling": {"seed": 304, "chains": 2, "warmup": 8, "draws": 8,
                                           "output_model": "posterior_median"}}},
        {"id": "laplace", "optimizer": "rtr", "from": "posterior", "config": {"max_iterations": 3}}
    ]});
    let request_path = dir.join("pipeline.json");
    std::fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
    let bundle = dir.join("bundle");
    let manifest = json_of(&mantra(&[
        "fit-pipeline",
        MODEL,
        EVENTS,
        request_path.to_str().unwrap(),
        "--no-uncertainty",
        "--bundle",
        bundle.to_str().unwrap(),
    ]));
    let artifact = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["name"] == "stage-posterior-posterior-draws")
        .expect("the posterior stage's draws")
        .clone();
    let stage = read_json(&bundle.join("stage-posterior.json"));
    let result = &stage["payload"]["result"];
    assert!(result.get("draws").is_none());
    assert_eq!(result["draws_artifact"]["sha256"], artifact["sha256"]);
    assert_eq!(result["output_model"], "posterior_median");
    let pipeline = read_json(&bundle.join("pipeline-result.json"));
    let stages = pipeline["stages"].as_array().unwrap();
    assert_eq!(stages[1]["transfer_in"]["source_stage"], "posterior");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_resumed_sample_is_the_sample_never_interrupted() {
    let dir = temp("resume");
    let plain = json_of(&sample("nuts", &["--threads", "2"]));
    let first = json_of(&sample(
        "nuts",
        &["--resume", dir.to_str().unwrap(), "--checkpoint-every", "3"],
    ));
    // Read back whole at another thread count.
    let again = json_of(&sample(
        "nuts",
        &[
            "--resume",
            dir.to_str().unwrap(),
            "--checkpoint-every",
            "3",
            "--threads",
            "4",
        ],
    ));
    assert_eq!(strip(first), strip(plain.clone()));
    assert_eq!(strip(again), strip(plain));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn what_a_sampler_does_not_read_is_refused_by_name() {
    let no_prior = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--optimizer",
        "nuts",
        "--population-objective",
        "bayesian-joint-continuous",
    ]);
    assert!(!no_prior.status.success());
    assert!(String::from_utf8_lossy(&no_prior.stderr).contains("--population-prior"));
    let uncertainty = sample("nuts", &["--uncertainty-draws", "10"]);
    assert!(!uncertainty.status.success());
    assert!(String::from_utf8_lossy(&uncertainty.stderr).contains("BayesianJointContinuous"));
    let elsewhere = mantra(&["fit", MODEL, EVENTS, "--sampling-request", RULES]);
    assert!(!elsewhere.status.success());
    assert!(String::from_utf8_lossy(&elsewhere.stderr).contains("posterior_sampling rules"));
}
