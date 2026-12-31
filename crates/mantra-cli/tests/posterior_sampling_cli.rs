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
    // Another stage's result, a sample whose artifact is gone, and a bundle changed after its run.
    let mut stage = read_json(&bundle.join("stage-result.json"));
    let lone = dir.join("lone");
    std::fs::create_dir_all(&lone).unwrap();
    let lone = lone.join("stage-result.json");
    std::fs::write(&lone, serde_json::to_vec(&stage).unwrap()).unwrap();
    refused(predictive(&lone, &[]), "none is beside it");
    refused(
        mantra(&[
            "simulate",
            MODEL,
            EVENTS,
            "--support-distribution",
            lone.to_str().unwrap(),
        ]),
        "not a support distribution",
    );
    let broken = dir.join("broken");
    std::fs::create_dir_all(&broken).unwrap();
    for entry in std::fs::read_dir(&bundle).unwrap() {
        let entry = entry.unwrap();
        if entry.path().is_file() {
            std::fs::copy(entry.path(), broken.join(entry.file_name())).unwrap();
        }
    }
    stage["edited"] = json!(true);
    std::fs::write(
        broken.join("stage-result.json"),
        serde_json::to_vec(&stage).unwrap(),
    )
    .unwrap();
    refused(predictive(&broken, &[]), "is not a valid run bundle");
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

/// What each coordinate of a posterior result is, in the result's own order.
fn targets_of(result: &Value) -> Vec<mantra_api::model::CoordinateTarget> {
    let sample: mantra_api::fit::PosteriorSampleResult =
        serde_json::from_value(result.clone()).unwrap();
    let coordinates = sample.chart_coordinates().unwrap();
    coordinates.into_iter().map(|c| c.target).collect()
}

/// The figure `plot posterior-trace` writes for `source`, and its one table's columns.
fn trace_figure(source: &Path, extra: &[&str]) -> Value {
    let mut args = vec!["plot", "posterior-trace", source.to_str().unwrap()];
    args.extend_from_slice(extra);
    json_of(&mantra(&args))
}

/// `(chain level, draw number, value)` of every row the figure draws.
fn plotted(figure: &Value) -> Vec<(u64, f64, f64)> {
    let table = &figure["tables"][0];
    let column = |name: &str| {
        table["columns"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == name)
            .unwrap_or_else(|| panic!("no column {name}: {table}"))
            .clone()
    };
    let numbers = |name: &str| -> Vec<f64> {
        find_array(&column(name), "data")
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    };
    let codes: Vec<u64> = find_array(&column("chain"), "codes")
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    codes
        .into_iter()
        .zip(numbers("draw"))
        .zip(numbers("value"))
        .map(|((c, d), v)| (c, d, v))
        .collect()
}

fn find_array(value: &Value, key: &str) -> Vec<Value> {
    match value {
        Value::Object(map) => match map.get(key) {
            Some(Value::Array(items)) => items.clone(),
            _ => map
                .values()
                .map(|v| find_array(v, key))
                .find(|v| !v.is_empty())
                .unwrap_or_default(),
        },
        _ => Vec::new(),
    }
}

/// Issue #487: every retained draw of either sampler at its own value, a line per chain, the
/// run's qualification and the coordinate's own diagnostics on the figure under any transform.
#[test]
fn plot_posterior_trace_draws_each_chain_of_either_sampler() {
    let dir = temp("trace");
    std::fs::create_dir_all(&dir).unwrap();
    for optimizer in SAMPLERS {
        let stage = json_of(&sample(optimizer, &[]));
        let file = dir.join(format!("{optimizer}.json"));
        std::fs::write(&file, serde_json::to_vec(&stage).unwrap()).unwrap();
        let result = &stage["payload"]["result"];
        let targets = targets_of(result);
        for (k, name) in result["parameters"].as_array().unwrap().iter().enumerate() {
            let target = targets[k].as_json();
            let (name, target) = (name.as_str().unwrap(), target.as_str());
            for transform in ["identity", "exp"] {
                let figure =
                    trace_figure(&file, &["--coordinate", target, "--transform", transform]);
                let expected: Vec<(u64, f64, f64)> = result["draws"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| {
                        let x = d["population"][k].as_f64().unwrap();
                        (
                            d["chain"].as_u64().unwrap(),
                            d["draw"].as_u64().unwrap() as f64 + 1.0,
                            if transform == "exp" {
                                mantra_types::math::exp(x)
                            } else {
                                x
                            },
                        )
                    })
                    .collect();
                let drawn = plotted(&figure);
                assert_eq!(drawn.len(), expected.len());
                for (a, b) in drawn.iter().zip(&expected) {
                    // This test's JSON reader rounds a draw's last digit; the command's does not.
                    assert!(
                        (a.0, a.1) == (b.0, b.1)
                            && (a.2 - b.2).abs() <= 1e-15 * b.2.abs().max(1.0) * 4.0,
                        "{optimizer} {name} {transform}: {a:?} against {b:?}"
                    );
                }
                let layer = &figure["layers"][0];
                assert_eq!(figure["layers"].as_array().unwrap().len(), 1);
                assert_eq!(
                    layer["mapping"]["group"], "chain",
                    "a line is never joined across chains"
                );
                let notes = figure["notes"].to_string();
                assert!(notes.contains("diagnostics of "), "{notes}");
                assert_eq!(
                    notes.contains("not its exponential"),
                    transform == "exp",
                    "{notes}"
                );
                assert_eq!(
                    notes.contains("NOT QUALIFIED"),
                    result["qualification"]["qualified"] == false,
                    "{notes}"
                );
            }
        }
    }
    let nuts = dir.join("nuts.json");
    let first = targets_of(&read_json(&nuts)["payload"]["result"])[0].to_string();
    let figure = trace_figure(
        &nuts,
        &[
            "--coordinate",
            &first,
            "--label",
            "Clearance (L/h)",
            "--y-min",
            "-1000",
            "--y-max",
            "-999",
            "--layout",
            "panels",
        ],
    );
    assert_eq!(figure["y"]["label"], "Clearance (L/h)");
    assert_eq!(figure["y"]["limits"], json!([-1000.0, -999.0]));
    assert!(figure["facet"].is_object());
    assert!(figure["notes"]
        .to_string()
        .contains("16 of 16 draws outside"));

    let refused = mantra(&[
        "plot",
        "posterior-trace",
        nuts.to_str().unwrap(),
        "--coordinate",
        "nope",
    ]);
    assert!(!refused.status.success());
    let message = String::from_utf8_lossy(&refused.stderr).to_string();
    assert!(
        message.contains("no coordinate for nope") && message.contains(&first),
        "{message}"
    );

    // A draw changed after the run is not the run's.
    let mut changed = read_json(&nuts);
    changed["payload"]["result"]["draws"][3]["population"][0] = json!(0.125);
    let bad = dir.join("changed.json");
    std::fs::write(&bad, serde_json::to_vec(&changed).unwrap()).unwrap();
    let refused = mantra(&[
        "plot",
        "posterior-trace",
        bad.to_str().unwrap(),
        "--coordinate",
        &first,
    ]);
    assert!(!refused.status.success());
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("digest"),
        "{}",
        String::from_utf8_lossy(&refused.stderr)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A bundle's draws come from its artifact, under the digest the result records.
#[test]
fn plot_posterior_trace_reads_a_bundles_draws_artifact() {
    let (dir, bundle) = retained_bundle("trace-bundle");
    let stage = read_json(&bundle.join("stage-result.json"));
    let name = targets_of(&stage["payload"]["result"])[0].as_json();
    let name = name.as_str();
    let figure = trace_figure(&bundle, &["--coordinate", name]);
    assert_eq!(plotted(&figure).len(), 16);
    assert!(figure["provenance"]["bundle_id"].is_string());

    // Outside a bundle the result finds its artifact beside it, and refuses another's.
    let loose = dir.join("loose");
    std::fs::create_dir_all(&loose).unwrap();
    for file in ["stage-result.json", "posterior-draws.ndjson"] {
        std::fs::copy(bundle.join(file), loose.join(file)).unwrap();
    }
    let file = loose.join("stage-result.json");
    assert_eq!(
        plotted(&trace_figure(&file, &["--coordinate", name])).len(),
        16
    );
    let artifact = loose.join("posterior-draws.ndjson");
    let mut text = std::fs::read_to_string(&artifact).unwrap();
    text.push('\n');
    std::fs::write(&artifact, text).unwrap();
    let refused = mantra(&[
        "plot",
        "posterior-trace",
        file.to_str().unwrap(),
        "--coordinate",
        name,
    ]);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("these are not its draws"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The chapter's example (issue #487): two samplers of one posterior, two chains of 100 retained
/// draws each, clearance from its logarithm on one scale. Every plotted value is a recorded draw.
#[test]
fn two_samplers_of_one_posterior_are_drawn_on_one_scale() {
    for name in ["nuts", "metropolis_gibbs"] {
        let file = root().join(format!(
            "validation/plotting/fixtures/posterior_{name}.json"
        ));
        let figure = trace_figure(
            &file,
            &[
                "--coordinate",
                "CL",
                "--transform",
                "natural",
                "--label",
                "Clearance (L/h)",
                "--y-min",
                "2.5",
                "--y-max",
                "7",
            ],
        );
        let stage = read_json(&file);
        let result = &stage["payload"]["result"];
        let k = targets_of(result)
            .iter()
            .position(|t| t.to_string() == "CL")
            .unwrap();
        let drawn = plotted(&figure);
        let draws = result["draws"].as_array().unwrap();
        assert_eq!((drawn.len(), draws.len()), (200, 200));
        for chain in 0..2 {
            let steps: Vec<f64> = drawn.iter().filter(|d| d.0 == chain).map(|d| d.1).collect();
            assert_eq!(
                steps,
                (1..=100).map(f64::from).collect::<Vec<_>>(),
                "{name} {chain}"
            );
        }
        for (point, draw) in drawn.iter().zip(draws) {
            let value = mantra_types::math::exp(draw["population"][k].as_f64().unwrap());
            assert_eq!(point.0, draw["chain"].as_u64().unwrap());
            assert!(
                (point.2 - value).abs() <= 4e-15 * value,
                "{name}: {point:?} {value}"
            );
        }
        assert_eq!(figure["layers"][0]["mapping"]["group"], "chain");
        assert_eq!(figure["y"]["limits"], json!([2.5, 7.0]));
        assert!(figure["notes"].to_string().contains("NOT QUALIFIED"));
    }
}
