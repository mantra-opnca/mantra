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

/// A bundle of a sample that retains its effects, and the directory it is in.
fn retained_bundle(name: &str) -> (PathBuf, PathBuf) {
    let dir = temp(name);
    std::fs::create_dir_all(&dir).unwrap();
    let rules = dir.join("rules.json");
    std::fs::write(
        &rules,
        r#"{"seed":304,"chains":2,"warmup":8,"draws":8,"retain_latent":true}"#,
    )
    .unwrap();
    let bundle = dir.join("bundle");
    json_of(&mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--optimizer",
        "nuts",
        "--population-objective",
        "bayesian-joint-continuous",
        "--population-prior",
        PRIOR,
        "--sampling-request",
        rules.to_str().unwrap(),
        "--bundle",
        bundle.to_str().unwrap(),
    ]));
    (dir, bundle)
}

fn predictive(sample: &Path, extra: &[&str]) -> Output {
    let mut args = vec![
        "simulate",
        MODEL,
        EVENTS,
        "--posterior-sample",
        sample.to_str().unwrap(),
        "--seed",
        "7",
    ];
    args.extend_from_slice(extra);
    mantra(&args)
}

/// Fails under: a replicate per draw other than the thinning rule's, draws read past their
/// digest, sampled subjects at fresh effects, or records that move with the thread count.
#[test]
fn simulate_reads_a_posterior_sample_one_replicate_per_selected_draw() {
    let (dir, bundle) = retained_bundle("predictive");
    let draws: Vec<Value> = std::fs::read_to_string(bundle.join("posterior-draws.ndjson"))
        .unwrap()
        .lines()
        .skip(1)
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    for subjects in ["new", "sampled"] {
        let one = json_of(&predictive(
            &bundle,
            &[
                "--posterior-thin",
                "4",
                "--posterior-subjects",
                subjects,
                "--threads",
                "1",
            ],
        ));
        assert_eq!(
            one["schema_version"],
            "mantra.posterior-predictive/v1alpha1"
        );
        assert_eq!(one["source"]["optimizer"], "nuts");
        assert_eq!(one["source"]["request"]["subjects"], subjects);
        assert!(one["source"]["bundle_id"].is_string());
        // Draws 0 and 4 of each of the two chains.
        let picked: Vec<(u64, u64)> = one["replicate_draws"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| (r["chain"].as_u64().unwrap(), r["draw"].as_u64().unwrap()))
            .collect();
        assert_eq!(picked, [(0, 0), (0, 4), (1, 0), (1, 4)]);
        assert_eq!(one["simulation"]["provenance"]["replicates"], 4);
        if subjects == "sampled" {
            let record = &one["simulation"]["records"][0];
            let replicate = record["replicate"].as_u64().unwrap() as usize;
            let (chain, draw) = picked[replicate];
            let row = draws
                .iter()
                .find(|d| d["chain"] == chain && d["draw"] == draw)
                .unwrap();
            let subjects: Vec<Value> =
                std::fs::read_to_string(bundle.join("posterior-draws.ndjson"))
                    .unwrap()
                    .lines()
                    .next()
                    .map(|line| serde_json::from_str::<Value>(line).unwrap())
                    .unwrap()["stream_header"]["subjects"]
                    .as_array()
                    .unwrap()
                    .clone();
            let index = subjects
                .iter()
                .position(|s| *s == record["subject"])
                .unwrap();
            assert_eq!(record["eta"], row["eta"][index]);
        }
        let eight = json_of(&predictive(
            &bundle,
            &[
                "--posterior-thin",
                "4",
                "--posterior-subjects",
                subjects,
                "--threads",
                "8",
            ],
        ));
        // The provenance records the thread count; the records do not move with it.
        assert_eq!(
            one["simulation"]["records"], eight["simulation"]["records"],
            "{subjects}"
        );
        assert_eq!(one["replicate_draws"], eight["replicate_draws"]);
    }
    // The stage result file, its draws read from the artifact beside it, gives the same records.
    let from_file = json_of(&predictive(
        &bundle.join("stage-result.json"),
        &["--posterior-thin", "4"],
    ));
    let from_bundle = json_of(&predictive(&bundle, &["--posterior-thin", "4"]));
    assert_eq!(
        from_file["simulation"]["records"],
        from_bundle["simulation"]["records"]
    );
    // A time grid adds a predicted record at each grid time to each subject, once a replicate;
    // an endpoint named without a grid is refused.
    let gridded = json_of(&predictive(
        &bundle,
        &["--posterior-thin", "4", "--sample-grid", "0:24:12"],
    ));
    assert!(
        gridded["simulation"]["records"].as_array().unwrap().len()
            > from_bundle["simulation"]["records"]
                .as_array()
                .unwrap()
                .len()
    );
    let refused = predictive(&bundle, &["--sample-grid-endpoint", "DV"]);
    assert!(!refused.status.success());
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("names the endpoint of a --sample-grid")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A posterior predictive simulation in a bundle is what `mantra vpc` reads, labelled as one.
#[test]
fn a_posterior_predictive_bundle_is_read_by_a_vpc() {
    let (dir, bundle) = retained_bundle("predictive-vpc");
    let simulated = dir.join("simulated");
    let manifest = json_of(&predictive(
        &bundle,
        &["--bundle", simulated.to_str().unwrap()],
    ));
    assert_eq!(manifest["command"], "simulate-posterior-predictive");
    // An unqualified sample (8 draws per chain) gives a partial bundle.
    assert_eq!(manifest["status"], "partial");
    let request = dir.join("vpc.json");
    std::fs::write(
        &request,
        serde_json::to_vec(&json!({
            "schema_version": "mantra.vpc-request/v1alpha1", "x": {"kind": "time"},
            "binning": {"kind": "distinct_x", "maximum": 20}, "quantiles": [0.05, 0.5, 0.95],
            "quantile_type": "type7", "interval": 0.9, "correction": {"kind": "none"},
            "minimum_records": 5, "design_assumptions": "as recorded",
            "failure_policy": "keep_in_denominator"
        }))
        .unwrap(),
    )
    .unwrap();
    let summary = json_of(&mantra(&[
        "vpc",
        MODEL,
        EVENTS,
        "--simulation",
        simulated.to_str().unwrap(),
        "--request",
        request.to_str().unwrap(),
    ]));
    let notes = summary["notes"].to_string();
    assert!(
        notes.contains("posterior predictive check")
            && notes.contains("an unqualified nuts sample"),
        "{notes}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn what_a_posterior_predictive_simulation_does_not_read_is_refused_by_name() {
    let (dir, bundle) = retained_bundle("predictive-refusals");
    let refused = |output: Output, words: &str| {
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        assert!(stderr.contains(words), "{stderr}");
    };
    refused(
        predictive(&bundle, &["--replicates", "5"]),
        "--replicates is not read",
    );
    refused(
        predictive(&bundle, &["--posterior-subjects", "everyone"]),
        "`new` or `sampled`",
    );
    refused(
        mantra(&["simulate", MODEL, EVENTS, "--posterior-thin", "2"]),
        "read a --posterior-sample",
    );
    // A stage result that is not a posterior sample.
    let fit_bundle = dir.join("rtr");
    json_of(&mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--max-iterations",
        "2",
        "--no-uncertainty",
        "--bundle",
        fit_bundle.to_str().unwrap(),
    ]));
    let other = predictive(&fit_bundle, &[]);
    assert!(!other.status.success());
    // A sample's draws without their recorded digest.
    let tampered = dir.join("tampered");
    std::fs::create_dir_all(&tampered).unwrap();
    std::fs::copy(
        bundle.join("stage-result.json"),
        tampered.join("stage-result.json"),
    )
    .unwrap();
    let text = std::fs::read_to_string(bundle.join("posterior-draws.ndjson")).unwrap();
    std::fs::write(
        tampered.join("posterior-draws.ndjson"),
        text.replacen("\"draw\":1", "\"draw\":2", 1),
    )
    .unwrap();
    refused(
        predictive(&tampered.join("stage-result.json"), &[]),
        "not its draws",
    );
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
