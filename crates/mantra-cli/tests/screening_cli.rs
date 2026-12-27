//! `mantra screen-models` (issue #50): the dry run writes the canonical candidate graph and fits
//! nothing; a run writes the report and a bundle the standalone verifier accepts, with every
//! candidate's package and fit beside it; under `--record-run` every fitted candidate becomes a
//! revision and a fit attempt of the project, the project's own comparison over them is recorded
//! with the verdicts the report embeds, and a decision is recorded from the policy's outcome.

use mantra_api::project::{layout, Store};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const REQUEST: &str = "fixtures/screening/simple_small.screening-request.json";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-screening-cli-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn json(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "{e}: {}",
            String::from_utf8_lossy(&output.stdout)
                .chars()
                .take(400)
                .collect::<String>()
        )
    })
}

/// The committed small request at a cost a test can afford under coverage instrumentation, written
/// beside the test's other files: the axes named kept at their base proposal (the IIV axis always),
/// two held-out folds and ten NPDE replicates.
fn lean_request(dir: &Path, base_only: &[&str]) -> PathBuf {
    let mut request: Value =
        serde_json::from_slice(&fs::read(root().join(REQUEST)).unwrap()).unwrap();
    for axis in base_only.iter().chain(&["iiv"]) {
        request["proposals"][*axis]
            .as_array_mut()
            .unwrap()
            .truncate(1);
    }
    request["predictive"]["held_out"]["folds"] = serde_json::json!(2);
    request["predictive"]["in_sample_npde"]["replicates"] = serde_json::json!(10);
    let path = dir.join("request.json");
    fs::write(&path, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
    path
}

fn s(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

#[test]
fn a_dry_run_writes_the_committed_candidate_graph_and_fits_nothing() {
    let graph = json(&[
        "screen-models",
        MODEL,
        EVENTS,
        "--request",
        REQUEST,
        "--dry-run",
    ]);
    let committed: Value = serde_json::from_slice(
        &fs::read(root().join("fixtures/screening/simple_small.candidate-graph.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(graph, committed);
    assert_eq!(graph["counts"]["unique_compiled"], 8);
    assert_eq!(graph["resource_estimate"]["fits_main"], 8);
}

#[test]
fn a_run_writes_a_verified_bundle_with_every_candidate_beside_the_report() {
    let dir = scratch("bundle");
    let bundle = dir.join("bundle");
    let report = dir.join("report.json");
    let request = lean_request(&dir, &[]);
    let output = mantra(&[
        "screen-models",
        MODEL,
        EVENTS,
        "--request",
        &s(&request),
        "--threads",
        "2",
        "--bundle",
        &s(&bundle),
        "--output",
        &s(&report),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&fs::read(&report).unwrap()).unwrap();
    assert_eq!(report["schema_version"], "mantra.screening-report/v1alpha1");
    assert_eq!(report["maturity"], "research_fixture");
    assert_eq!(report["ledger"].as_array().unwrap().len(), 4);
    let fitted = report["denominators"]["fitted"].as_u64().unwrap();
    assert!(fitted >= 3, "{}", report["denominators"]);
    let verified = json(&["verify-bundle", &s(&bundle)]);
    assert_eq!(
        verified["errors"].as_array().unwrap().len(),
        0,
        "{verified}"
    );
    let screening: Value =
        serde_json::from_slice(&fs::read(bundle.join("screening.json")).unwrap()).unwrap();
    assert_eq!(screening, report);
    let manifest: Value =
        serde_json::from_slice(&fs::read(bundle.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["command"], "screen-models");
    let kinds: Vec<&str> = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["kind"].as_str().unwrap())
        .collect();
    assert!(kinds.contains(&"screening_report"));
    assert!(kinds.contains(&"screening_request"));
    assert!(kinds.contains(&"screening_catalog"));
    assert!(kinds.contains(&"screening_candidate_graph"));
    assert_eq!(
        kinds
            .iter()
            .filter(|k| **k == "screening_candidate_model")
            .count(),
        4
    );
    assert_eq!(
        kinds
            .iter()
            .filter(|k| **k == "screening_candidate_fit")
            .count() as u64,
        fitted
    );
    for record in report["ledger"].as_array().unwrap() {
        for artifact in record["artifacts"].as_array().unwrap() {
            assert!(bundle.join(artifact.as_str().unwrap()).exists());
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

/// Scheduling never reaches a bundle (issue #50): the same screening at one and at two threads
/// writes every file byte for byte, the manifest apart from what names the run and the runtime
/// policy apart from its thread count; and the library entry point gives the CLI's report byte
/// for byte. The small request on its disposition axis alone keeps the runs short.
#[test]
fn a_bundle_is_byte_identical_across_thread_counts_and_the_library_is_the_cli() {
    let dir = scratch("identity");
    let request_path = lean_request(&dir, &["residual"]);
    let request: Value = serde_json::from_slice(&fs::read(&request_path).unwrap()).unwrap();
    let run = |threads: &str, bundle: &Path| {
        let output = mantra(&[
            "screen-models",
            MODEL,
            EVENTS,
            "--request",
            &s(&request_path),
            "--threads",
            threads,
            "--bundle",
            &s(bundle),
        ]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    };
    let (bundle, again) = (dir.join("one"), dir.join("two"));
    run("2", &bundle);
    run("1", &again);
    let files = |root: &Path| -> std::collections::BTreeMap<String, Vec<u8>> {
        let mut out = std::collections::BTreeMap::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path);
                } else {
                    let key = path
                        .strip_prefix(root)
                        .unwrap()
                        .to_string_lossy()
                        .into_owned();
                    out.insert(key, fs::read(&path).unwrap());
                }
            }
        }
        out
    };
    let (first, second) = (files(&bundle), files(&again));
    assert_eq!(
        first.keys().collect::<Vec<_>>(),
        second.keys().collect::<Vec<_>>()
    );
    let mut differing = Vec::new();
    for (name, bytes) in &first {
        if bytes != &second[name] {
            differing.push(name.clone());
        }
    }
    for name in &differing {
        let a: Value = serde_json::from_slice(&first[name]).unwrap();
        let b: Value = serde_json::from_slice(&second[name]).unwrap();
        let mut differences = Vec::new();
        json_differences(&a, &b, String::new(), &mut differences);
        // What names the run (its id, its time and the arguments it was given) and the runtime
        // policy, which records the thread count, with its hash. Nothing else may differ.
        let allowed = |path: &str| {
            matches!(
                path,
                "/bundle_id" | "/created_at" | "/runtime_policy/sha256"
            ) || path.starts_with("/environment/cli_args")
                || path.ends_with("/num_threads")
        };
        let unexplained: Vec<&String> = differences.iter().filter(|p| !allowed(p)).collect();
        assert!(
            unexplained.is_empty(),
            "{name} differs between thread counts at {unexplained:?}"
        );
    }
    assert!(
        !differing
            .iter()
            .any(|n| n == "screening.json" || n.starts_with("candidates")),
        "the report or a candidate artifact moved with the thread count: {differing:?}"
    );

    // The library entry point gives the CLI's report byte for byte.
    let model_bytes = fs::read(root().join(MODEL)).unwrap();
    let events = mantra_api::data::load_event_document(&fs::read(root().join(EVENTS)).unwrap())
        .unwrap()
        .document;
    let population = mantra_api::data::compile_event_document(&events).unwrap();
    let request: mantra_api::screening::ScreeningRequest = serde_json::from_value(request).unwrap();
    // The CLI's default pass is `auto` (issue #476), the library's `direct`.
    let policy = mantra_api::model::RuntimePolicy {
        num_threads: Some(2),
        execution: mantra_api::types::ExecutionPolicy {
            joint_pass: mantra_api::types::JointPassRealization::Auto,
            ..Default::default()
        },
        ..Default::default()
    };
    let screened = mantra_api::screening::screen(
        &model_bytes,
        &events,
        &population,
        &request,
        &policy,
        &mantra_api::screening::Runtime::default(),
    )
    .unwrap();
    // The bundle writes the pretty-printed report with no trailing newline.
    let library = serde_json::to_vec_pretty(&screened.report).unwrap();
    if library != first["screening.json"] {
        let mut differences = Vec::new();
        json_differences(
            &serde_json::from_slice(&library).unwrap(),
            &serde_json::from_slice(&first["screening.json"]).unwrap(),
            String::new(),
            &mut differences,
        );
        differences.truncate(12);
        panic!("the library's report differs from the CLI's at {differences:?}");
    }
    let _ = fs::remove_dir_all(&dir);
}

fn json_differences(a: &Value, b: &Value, path: String, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for key in x.keys().chain(y.keys().filter(|k| !x.contains_key(*k))) {
                match (x.get(key), y.get(key)) {
                    (Some(p), Some(q)) => json_differences(p, q, format!("{path}/{key}"), out),
                    _ => out.push(format!("{path}/{key}")),
                }
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (i, (p, q)) in x.iter().zip(y).enumerate() {
                json_differences(p, q, format!("{path}/{i}"), out);
            }
        }
        _ if a != b => out.push(path),
        _ => {}
    }
}

#[test]
fn under_record_run_the_candidates_comparison_and_decision_enter_the_project() {
    let dir = scratch("record");
    let project = dir.join("project");
    let p = s(&project);
    json(&["project", "init", &p, "--name", "screening"]);
    json(&[
        "project",
        "add-model",
        "--project",
        &p,
        MODEL,
        "--name",
        "base",
    ]);
    json(&[
        "project",
        "add-data",
        "--project",
        &p,
        EVENTS,
        "--name",
        "trial",
    ]);
    let attempt = "screen-models-20261020-120000-00aa";
    let bundle = dir.join("unused-bundle");
    let request = lean_request(&dir, &[]);
    let output = mantra(&[
        "--record-run",
        &p,
        "--attempt",
        attempt,
        "screen-models",
        MODEL,
        EVENTS,
        "--request",
        &s(&request),
        "--threads",
        "2",
        "--bundle",
        &s(&bundle),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !bundle.exists(),
        "under --record-run nothing is written at --bundle"
    );
    let store = Store::open(&project).unwrap();
    let revisions = store.list_ids(layout::REVISIONS_DIR).unwrap();
    assert!(revisions.len() >= 2, "{revisions:?}");
    let attempts = store.list_ids(layout::ATTEMPTS_DIR).unwrap();
    // `screen-<candidate hash>-<date>-<time>-<hex>`: the screening's own date, time and hex.
    let candidate_attempts: Vec<&String> = attempts
        .iter()
        .filter(|a| a.starts_with("screen-") && a.ends_with("-20261020-120000-00aa"))
        .collect();
    assert!(candidate_attempts.len() >= 3, "{attempts:?}");
    let comparisons = store.list_ids(layout::COMPARISONS_DIR).unwrap();
    assert_eq!(comparisons.len(), 1, "{comparisons:?}");
    let comparison = store.comparison(&comparisons[0]).unwrap();
    assert_eq!(
        comparison.counts.compared as usize,
        candidate_attempts.len()
    );
    let run = store.run(&format!("run-{attempt}")).unwrap();
    let screening_entry = run
        .artifacts
        .iter()
        .find(|a| a.kind == "screening_report")
        .unwrap();
    let report: Value =
        serde_json::from_slice(&store.read_object(&screening_entry.digest).unwrap()).unwrap();
    // The embedded body and the project's comparison agree on every verdict and on the counts.
    assert_eq!(
        serde_json::to_value(&comparison.ranking).unwrap(),
        report["comparison"]["ranking"]
    );
    assert_eq!(
        serde_json::to_value(&comparison.uncertainty).unwrap(),
        report["comparison"]["uncertainty"]
    );
    assert_eq!(
        comparison.counts.compared,
        report["comparison"]["counts"]["compared"].as_u64().unwrap()
    );
    let decisions = store.list_ids(layout::DECISIONS_DIR).unwrap();
    assert_eq!(decisions.len(), 1);
    let decision = store.decision(&decisions[0]).unwrap();
    assert_eq!(decision.comparison, comparison.comparison_id);
    assert!(decision
        .criteria
        .iter()
        .any(|c| c == "policy population_screening_policy/v1"));
    assert!(store.verify().unwrap().valid);
    let _ = fs::remove_dir_all(&dir);
}

/// Under `--record-run` an occasion-level candidate (issue #50, catalog v2's `occasion_kappa`)
/// enters the project as a `fit` attempt whose estimates are the occasion-aware fitter's own
/// result, tagged by its structure, and the project's comparison, reading it back from the store, compares it with the
/// subject-level base under one objective.
#[test]
fn under_record_run_an_occasion_level_candidate_enters_the_project_as_an_occasion_fit() {
    let dir = scratch("record-occasion");
    let base = "fixtures/one_compartment_oral.model.json";
    // The lumped-IOV fixture's six multiple-dose subjects three times over.
    let mut events: Value = serde_json::from_slice(
        &fs::read(root().join("fixtures/one_compartment_oral_iov_lumped.events.json")).unwrap(),
    )
    .unwrap();
    let original = events["records"].as_array().unwrap().clone();
    let mut records = Vec::new();
    for copy in 0..3 {
        for r in &original {
            let mut r = r.clone();
            r["subject"] = serde_json::json!(format!("{}-{copy}", r["subject"].as_str().unwrap()));
            r["source_row"] = serde_json::json!(records.len());
            records.push(r);
        }
    }
    events["records"] = serde_json::json!(records);
    let events_path = dir.join("events.json");
    fs::write(&events_path, serde_json::to_vec_pretty(&events).unwrap()).unwrap();
    let document = mantra_api::data::load_event_document(&fs::read(&events_path).unwrap())
        .unwrap()
        .document;
    let model_bytes = fs::read(root().join(base)).unwrap();
    let mut request: Value =
        serde_json::from_slice(&fs::read(root().join(REQUEST)).unwrap()).unwrap();
    request["catalog"] = serde_json::json!({"id": "mantra.screening-catalog/v2", "version": 2});
    request["base"]["model_semantic_hash"] =
        serde_json::json!(mantra_api::model::load_model_package(&model_bytes)
            .unwrap()
            .package
            .semantic_hash()
            .unwrap());
    request["base"]["data_binding"]["event_fingerprint"] =
        serde_json::json!(mantra_api::data::semantic_fingerprint(&document).unwrap());
    request["proposals"] = serde_json::json!({"iov": [
        {"id": "no_iov", "mechanism": "base", "rationale": "no occasion effect in the base",
         "prespecified": true, "construct": {"kind": "base"}, "base_mechanism": "none"},
        {"id": "cl_kappa", "mechanism": "occasion_kappa",
         "rationale": "clearance varies between dosing occasions", "prespecified": true,
         "construct": {"kind": "operations", "operations": [{"kind": "add_occasion_effect",
            "effect": "KAPPA_CL", "block": "IOV", "individual_parameter": "CL_i",
            "rule": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"},
            "variance": 0.04}]}}
    ]});
    request["objective"]["occasion"] = serde_json::json!({
        "inner": "warm_start_with_predictor",
        "logdet_finite_difference_step": 1e-4,
        "uncertainty": {"schema_version": "mantra.occasion-parameter-uncertainty-request/v1alpha1"}
    });
    request["objective"]["fit"]["max_iterations"] = serde_json::json!(15);
    request["predictive"]["held_out"]["folds"] = serde_json::json!(2);
    request["predictive"]["in_sample_npde"]["replicates"] = serde_json::json!(5);
    request["stability"]["multistart"] = Value::Null;
    request["stability"]
        .as_object_mut()
        .unwrap()
        .remove("multistart");
    let request_path = dir.join("request.json");
    fs::write(&request_path, serde_json::to_vec_pretty(&request).unwrap()).unwrap();

    let project = dir.join("project");
    let p = s(&project);
    json(&["project", "init", &p, "--name", "occasion"]);
    json(&[
        "project",
        "add-model",
        "--project",
        &p,
        base,
        "--name",
        "base",
    ]);
    json(&[
        "project",
        "add-data",
        "--project",
        &p,
        &s(&events_path),
        "--name",
        "trial",
    ]);
    let attempt = "screen-models-20261020-130000-00bb";
    let output = mantra(&[
        "--record-run",
        &p,
        "--attempt",
        attempt,
        "screen-models",
        base,
        &s(&events_path),
        "--request",
        &s(&request_path),
        "--bundle",
        &s(&dir.join("unused")),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let store = Store::open(&project).unwrap();
    let analyses: Vec<_> = store
        .list_ids(layout::ANALYSES_DIR)
        .unwrap()
        .into_iter()
        .map(|id| store.analysis(&id).unwrap())
        .collect();
    // Every candidate is a `fit` analysis; the occasion-level one's estimates are an occasion
    // fit by their tag (issue #185).
    assert!(analyses.iter().all(|a| a.command == "fit"), "{analyses:?}");
    let tags: Vec<String> = store
        .list_ids(layout::RUNS_DIR)
        .unwrap()
        .into_iter()
        .filter_map(|id| {
            let run = store.run(&id).unwrap();
            let estimates = run.artifacts.iter().find(|a| a.kind == "fit_estimates")?;
            let value: serde_json::Value =
                serde_json::from_slice(&store.read_object(&estimates.digest).unwrap()).unwrap();
            Some(value["latent_structure"].as_str().unwrap().to_string())
        })
        .collect();
    assert!(tags.iter().any(|t| t == "occasion"), "{tags:?}");
    assert!(tags.iter().any(|t| t == "single_level"), "{tags:?}");
    let comparisons = store.list_ids(layout::COMPARISONS_DIR).unwrap();
    let comparison = store.comparison(&comparisons[0]).unwrap();
    assert_eq!(comparison.counts.compared, 2, "{:?}", comparison.candidates);
    assert!(store.verify().unwrap().valid);
    let _ = fs::remove_dir_all(&dir);
}
