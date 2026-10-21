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
    let output = mantra(&[
        "screen-models",
        MODEL,
        EVENTS,
        "--request",
        REQUEST,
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
    assert_eq!(report["ledger"].as_array().unwrap().len(), 8);
    let fitted = report["denominators"]["fitted"].as_u64().unwrap();
    assert!(fitted >= 6, "{}", report["denominators"]);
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
        8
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
    let output = mantra(&[
        "--record-run",
        &p,
        "--attempt",
        attempt,
        "screen-models",
        MODEL,
        EVENTS,
        "--request",
        REQUEST,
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
    assert!(candidate_attempts.len() >= 6, "{attempts:?}");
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
        .any(|c| c == "policy population_screening_policy/1"));
    assert!(store.verify().unwrap().valid);
    let _ = fs::remove_dir_all(&dir);
}
