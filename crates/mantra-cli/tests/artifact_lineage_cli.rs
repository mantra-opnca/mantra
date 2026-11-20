//! Artifact lineage (issue #339): what a fit is, what its data held and what failed survive the
//! path from a source CSV through binding, fitting, the run bundle and the project, through the
//! binary. Four bundles:
//!
//! - an adaptive Gauss-Hermite fit of a bound CSV holding every observation state;
//! - a SAEM stage, whose result is not a marginal fit;
//! - an occasion-level fit;
//! - a fit in which a subject failed.
//!
//! Each surface must name the same objective, count the same records and failures, and refuse a
//! stage by its own name. The fitted estimates are the same at one and four threads.

use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CSV: &str = "crates/mantra-cli/tests/fixtures/lineage/oral.csv";
const BINDING: &str = "crates/mantra-cli/tests/fixtures/lineage/oral.binding.json";
const ORAL_MODEL: &str = "fixtures/one_compartment_oral.model.json";
const SAEM_MODEL: &str = "validation/first_order_gaussian/fixtures/oral_combined.model.json";
const SAEM_EVENTS: &str = "validation/first_order_gaussian/fixtures/oral.events.json";
const SAEM_RULES: &str = "crates/mantra-cli/tests/fixtures/saem_short.json";
const IOV_MODEL: &str = "fixtures/one_compartment_oral_iov_formulation.model.json";
const IOV_EVENTS: &str = "fixtures/one_compartment_oral_iov.events.json";
const FAILING_MODEL: &str = "validation/error-handling/fixtures/oral_1eta_lognormal.model.json";
const FAILING_EVENTS: &str = "validation/error-handling/fixtures/mixed_population.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-lineage-{label}-{}", std::process::id()));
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
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn succeeds(args: &[&str]) {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn failure(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        !output.status.success(),
        "mantra {} succeeded",
        args.join(" ")
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

/// The count of each record state over every subject's predictions.
fn record_states(evaluation: &Value) -> BTreeMap<String, u64> {
    let mut counts = BTreeMap::new();
    for subject in evaluation["subjects"].as_array().unwrap() {
        for prediction in subject["predictions"].as_array().unwrap() {
            *counts
                .entry(prediction["record_state"].as_str().unwrap().to_string())
                .or_default() += 1;
        }
    }
    counts
}

fn without_thread_count(mut estimates: Value) -> Value {
    fn strip(value: &mut Value) {
        match value {
            Value::Object(map) => {
                map.remove("num_threads");
                map.values_mut().for_each(strip);
            }
            Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    strip(&mut estimates);
    estimates
}

#[test]
fn objective_record_states_failures_and_policy_survive_from_csv_to_project() {
    let dir = scratch("cli");

    // Binding: every source row is one record in one state, none skipped.
    let events = dir.join("events.json");
    let binding_report = dir.join("binding-report.json");
    succeeds(&[
        "bind-data",
        CSV,
        "--binding",
        BINDING,
        "--output",
        &s(&events),
        "--report-output",
        &s(&binding_report),
    ]);
    let report = read(&binding_report);
    assert_eq!(report["status"], "success");
    let bound: BTreeMap<String, u64> =
        serde_json::from_value(report["state_counts"].clone()).unwrap();
    let expected_bound: BTreeMap<String, u64> = [
        ("censored", 11),
        ("dose", 8),
        ("excluded", 1),
        ("missing", 1),
        ("observed", 43),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    assert_eq!(bound, expected_bound);

    // The adaptive Gauss-Hermite fit, at one and four threads.
    let agq = dir.join("agq");
    let agq_four = dir.join("agq-four");
    for (bundle, threads) in [(&agq, "1"), (&agq_four, "4")] {
        json(&[
            "fit",
            ORAL_MODEL,
            &s(&events),
            "--agq-nodes",
            "3",
            "--max-iterations",
            "3",
            "--threads",
            threads,
            "--bundle",
            &s(bundle),
        ]);
    }
    let estimates = read(&agq.join("estimates.json"));
    assert_eq!(
        without_thread_count(estimates.clone()),
        without_thread_count(read(&agq_four.join("estimates.json"))),
        "a thread count changed the fit"
    );
    let evaluation = &estimates["population_evaluation"];
    assert_eq!(
        evaluation["objective_name"],
        "AdaptiveGaussHermiteContinuous"
    );
    assert_eq!(
        estimates["marginal_approximation"]["objective_name"],
        "AdaptiveGaussHermiteContinuous"
    );
    assert_eq!(
        estimates["marginal_approximation"]["nodes_per_dimension"],
        3
    );
    // The one declared name (#343): the uncertainty report's metric states it, with its nodes per
    // subject, and the comparison below states it as is.
    let declared = "AdaptiveGaussHermiteContinuous (3 nodes per dimension";
    let uncertainty = read(&agq.join("parameter-uncertainty.json"));
    assert!(
        uncertainty["provenance"]["metric"]["objective"]
            .as_str()
            .unwrap()
            .starts_with(declared),
        "{}",
        uncertainty["provenance"]["metric"]["objective"]
    );
    // Each observation record keeps its own state; a dose is never a prediction.
    let mut predicted = expected_bound.clone();
    predicted.remove("dose");
    assert_eq!(record_states(evaluation), predicted);
    assert_eq!(evaluation["total_subjects"], 8);
    // The runtime policy the bundle names is the one it holds.
    let manifest = read(&agq.join("manifest.json"));
    let policy_bytes = fs::read(agq.join("runtime-policy.json")).unwrap();
    assert_eq!(manifest["runtime_policy"]["size_bytes"], policy_bytes.len());
    assert_eq!(read(&agq.join("runtime-policy.json"))["num_threads"], 1);

    // A SAEM stage, an occasion-level fit and a fit in which a subject failed.
    let saem = dir.join("saem");
    json(&[
        "fit",
        SAEM_MODEL,
        SAEM_EVENTS,
        "--optimizer",
        "saem",
        "--population-objective",
        "stochastic-approximation-em",
        "--saem-request",
        SAEM_RULES,
        "--bundle",
        &s(&saem),
    ]);
    let stage = read(&saem.join("stage-result.json"));
    assert_eq!(
        stage["header"]["objective_name"],
        "StochasticApproximationEm"
    );
    let occasion = dir.join("occasion");
    json(&[
        "fit",
        IOV_MODEL,
        IOV_EVENTS,
        "--max-iterations",
        "2",
        "--bundle",
        &s(&occasion),
    ]);
    let failing = dir.join("failing");
    json(&[
        "fit",
        FAILING_MODEL,
        FAILING_EVENTS,
        "--max-iterations",
        "3",
        "--capture-failures",
        "--bundle",
        &s(&failing),
    ]);
    let failed = read(&failing.join("estimates.json"));
    assert_eq!(failed["population_evaluation"]["total_subjects"], 3);
    assert_eq!(failed["population_evaluation"]["failed_subjects"], 1);
    let failed_manifest = read(&failing.join("manifest.json"));
    assert_eq!(failed_manifest["status"], "partial");
    assert_eq!(failed_manifest["failures_count"], 1);

    // A stage result is never read as a fit: every reader refuses it under its objective's name,
    // in one wording (#344).
    let refusal = "is a StochasticApproximationEm stage result: a reference stage's point";
    let refused = failure(&["simulate", SAEM_MODEL, SAEM_EVENTS, "--fit", &s(&saem)]);
    assert!(refused.contains(refusal), "{refused}");

    // The project: every bundle recorded as an attempt.
    let project = dir.join("project");
    json(&["project", "init", &s(&project), "--name", "lineage"]);
    let mut attempts = BTreeMap::new();
    for (label, bundle) in [
        ("agq", &agq),
        ("saem", &saem),
        ("occasion", &occasion),
        ("failing", &failing),
    ] {
        let attempt = json(&[
            "project",
            "record-attempt",
            "--project",
            &s(&project),
            "--bundle",
            &s(bundle),
        ]);
        attempts.insert(label, attempt["attempt_id"].as_str().unwrap().to_string());
    }
    let table = json(&["project", "runs", "--project", &s(&project)]);
    let row = |label: &str| -> Value {
        table["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["attempt_id"] == attempts[label].as_str())
            .unwrap()
            .clone()
    };
    assert_eq!(
        row("agq")["result"]["objective_name"],
        "AdaptiveGaussHermiteContinuous"
    );
    assert_eq!(
        row("failing")["result"]["objective_name"],
        "LaplaceContinuous"
    );
    assert_eq!(row("failing")["failures_count"], 1);
    // The run table reads every fit through the one fit-or-stage reader (#344): the occasion fit
    // by its objective, the stage with no result and the reason in the shared wording.
    assert_eq!(
        row("occasion")["result"]["objective_name"],
        "LaplaceContinuous"
    );
    assert!(row("saem")["result"].is_null(), "{}", row("saem"));
    assert!(
        row("saem")["result_note"]
            .as_str()
            .unwrap()
            .contains(refusal),
        "{}",
        row("saem")
    );

    // The comparison carries the record states and the objective's declaration.
    let comparison = json(&[
        "project",
        "compare",
        "--project",
        &s(&project),
        &attempts["agq"],
        &attempts["occasion"],
        &attempts["saem"],
    ]);
    let check = |rule: &str| -> Value {
        comparison["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["rule"] == rule)
            .unwrap()
            .clone()
    };
    assert_eq!(
        check("effective_observations")["reference"],
        "observed 43, censored 11, aggregate 0, excluded 1, missing 1; subjects 8, with observations 8"
    );
    assert_eq!(
        check("objective_declaration")["reference"],
        "AdaptiveGaussHermiteContinuous (3 nodes per dimension)"
    );
    assert_eq!(check("objective_declaration")["holds"], false);
    // The stage stays in the denominator, as indeterminate.
    assert_eq!(comparison["counts"]["candidates"], 3);
    assert_eq!(comparison["counts"]["indeterminate"], 1);
    let saem_standing = comparison["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["attempt_id"] == attempts["saem"].as_str())
        .unwrap()["standing"]
        .clone();
    assert_eq!(saem_standing["kind"], "indeterminate");
    assert!(
        saem_standing["reason"].as_str().unwrap().contains(refusal),
        "{saem_standing}"
    );
    // A project's estimate reader refuses it in the same words, and a prior is never read from a
    // structured fit's bundle (#344).
    let prior = |source: &[&str]| -> String {
        let mut args = vec![
            "prior",
            "from-fit",
            "--model",
            SAEM_MODEL,
            "--transport",
            "chart",
            "--data-overlap",
            "none",
        ];
        args.extend_from_slice(source);
        failure(&args)
    };
    let refused = prior(&["--project", &s(&project), "--attempt", &attempts["saem"]]);
    assert!(
        refused.contains(&format!("attempt {} {refusal}", attempts["saem"])),
        "{refused}"
    );
    let refused = prior(&[&s(&occasion)]);
    assert!(
        refused.contains("is the fit of occasion-level plans; a prior is read from the fit of a single-level plan"),
        "{refused}"
    );

    let _ = fs::remove_dir_all(&dir);
}
