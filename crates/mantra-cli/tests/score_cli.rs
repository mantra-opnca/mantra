//! `mantra score` (issue #422, docs/composite-scores.md) through the binary, on the
//! irt-adas-cog-reduced example's definition: every observed assessment's total recomputed here
//! from the event document, a simulation's totals from the categories each replicate drew, and
//! the expected total present only where the replicate's parameters are the model's. A missing
//! item makes its assessment non-evaluable and is counted; a simulation of another model, a
//! zero enumeration limit and a definition naming no endpoint of the model are refused by name.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const DIR: &str = "examples/models/irt-adas-cog-reduced";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-score-{label}-{}", std::process::id()));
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

fn ok(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn refused(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        !output.status.success(),
        "mantra {} succeeded",
        args.join(" ")
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(root().join(path)).unwrap()).unwrap()
}

/// The definition's total: one point per binary item, ordered categories 1..4 scored 0..3.
fn total(items: &BTreeMap<String, f64>) -> f64 {
    ["ORI", "NAM", "CMD", "PRX"]
        .iter()
        .map(|e| items[*e])
        .sum::<f64>()
        + (items["LNG"] - 1.0)
        + (items["WFD"] - 1.0)
}

fn path(name: &str) -> String {
    format!("{DIR}/{name}")
}

#[test]
fn observed_assessments_are_scored_from_the_recorded_items() {
    let report = ok(&[
        "score",
        &path("model.json"),
        &path("events.json"),
        "--definition",
        &path("score-definition.json"),
    ]);
    assert_eq!(
        report["schema_version"],
        "mantra.composite-score-report/v1alpha1"
    );
    assert_eq!(report["source"], "events");
    assert!(report["expected_unavailable"].is_string());
    let events = read(Path::new(&path("events.json")));
    let mut by: BTreeMap<(String, u64), BTreeMap<String, f64>> = BTreeMap::new();
    for r in events["records"].as_array().unwrap() {
        if r["kind"] == "observation" {
            by.entry((
                r["subject"].as_str().unwrap().into(),
                r["time"].as_f64().unwrap().to_bits(),
            ))
            .or_default()
            .insert(
                r["endpoint"].as_str().unwrap().into(),
                r["value"].as_f64().unwrap(),
            );
        }
    }
    let assessments = report["assessments"].as_array().unwrap();
    assert_eq!(assessments.len(), by.len());
    assert_eq!(report["counts"]["complete"], by.len());
    for a in assessments {
        let key = (
            a["subject"].as_str().unwrap().to_string(),
            a["time"].as_f64().unwrap().to_bits(),
        );
        assert_eq!(a["value"].as_f64().unwrap(), total(&by[&key]), "{key:?}");
        assert!(a.get("expected").is_none());
        assert_eq!(a["items"].as_array().unwrap().len(), 6);
    }
}

#[test]
fn a_simulation_is_scored_from_its_drawn_items_with_the_expected_total() {
    let dir = scratch("simulation");
    let simulation = dir.join("simulation.json");
    let output = mantra(&[
        "simulate",
        &path("model.json"),
        &path("events.json"),
        "--replicates",
        "2",
        "--seed",
        "4224",
        "--output",
        simulation.to_str().unwrap(),
    ]);
    assert!(output.status.success());
    let report = ok(&[
        "score",
        &path("model.json"),
        &path("events.json"),
        "--definition",
        &path("score-definition.json"),
        "--simulation",
        simulation.to_str().unwrap(),
    ]);
    assert_eq!(report["source"], "simulation");
    assert_eq!(report["replicates"], 2);
    assert!(report.get("expected_unavailable").is_none());
    let sim: Value = serde_json::from_slice(&fs::read(&simulation).unwrap()).unwrap();
    let mut by: BTreeMap<(u64, String, u64), BTreeMap<String, f64>> = BTreeMap::new();
    for r in sim["records"].as_array().unwrap() {
        if r["grid"].as_bool() == Some(true) {
            continue;
        }
        by.entry((
            r["replicate"].as_u64().unwrap(),
            r["subject"].as_str().unwrap().into(),
            r["time"].as_f64().unwrap().to_bits(),
        ))
        .or_default()
        .insert(
            r["endpoint"].as_str().unwrap().into(),
            r["simulated_observation"].as_f64().unwrap(),
        );
    }
    let assessments = report["assessments"].as_array().unwrap();
    assert_eq!(assessments.len(), by.len());
    let mut gaps = 0.0;
    for a in assessments {
        let key = (
            a["replicate"].as_u64().unwrap(),
            a["subject"].as_str().unwrap().to_string(),
            a["time"].as_f64().unwrap().to_bits(),
        );
        let value = a["value"].as_f64().unwrap();
        assert_eq!(value, total(&by[&key]), "{key:?}");
        let expected = a["expected"].as_f64().unwrap();
        assert!((0.0..=10.0).contains(&expected));
        gaps += (value - expected).abs();
    }
    // The expected total is an expectation, not a draw.
    assert!(gaps > 0.0);
}

#[test]
fn a_missing_item_is_counted_and_wrong_inputs_are_refused_by_name() {
    let dir = scratch("refusals");
    let mut events = read(Path::new(&path("events.json")));
    for r in events["records"].as_array_mut().unwrap() {
        if r["source_row"] == 0 {
            r.as_object_mut().unwrap().remove("value");
            r["kind"] = json!("missing_observation");
        }
    }
    let edited = dir.join("events.json");
    fs::write(&edited, serde_json::to_vec(&events).unwrap()).unwrap();
    let report = ok(&[
        "score",
        &path("model.json"),
        edited.to_str().unwrap(),
        "--definition",
        &path("score-definition.json"),
    ]);
    assert_eq!(report["counts"]["non_evaluable"], 1);
    let row = report["assessments"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["status"] == "non_evaluable")
        .unwrap();
    assert!(row.get("value").is_none());
    assert_eq!(row["items"][0]["state"], "missing");

    let error = refused(&[
        "score",
        &path("model.json"),
        &path("events.json"),
        "--definition",
        &path("score-definition.json"),
        "--enumeration-limit",
        "0",
    ]);
    assert!(
        error.contains("a positive number of joint outcomes"),
        "{error}"
    );

    let mut definition = read(Path::new(&path("score-definition.json")));
    definition["items"][0]["endpoint"] = json!("NOPE");
    let bad = dir.join("definition.json");
    fs::write(&bad, serde_json::to_vec(&definition).unwrap()).unwrap();
    let error = refused(&[
        "score",
        &path("model.json"),
        &path("events.json"),
        "--definition",
        bad.to_str().unwrap(),
    ]);
    assert!(
        error.contains("score `TOTAL`") && error.contains("NOPE"),
        "{error}"
    );

    let other = dir.join("other.json");
    let output = mantra(&[
        "simulate",
        "fixtures/one_compartment_oral.model.json",
        "fixtures/one_compartment_oral.events.json",
        "--replicates",
        "1",
        "--seed",
        "3",
        "--output",
        other.to_str().unwrap(),
    ]);
    assert!(output.status.success());
    let error = refused(&[
        "score",
        &path("model.json"),
        &path("events.json"),
        "--definition",
        &path("score-definition.json"),
        "--simulation",
        other.to_str().unwrap(),
    ]);
    assert!(
        error.contains("the simulation is of the model with semantic hash"),
        "{error}"
    );
}

/// A simulation whose replicates' parameters are not the model's (a FREM simulation, one with
/// parameter uncertainty, a posterior predictive one) is scored from its drawn items, and its
/// expected totals are withheld with the reason named; a positive enumeration limit is read.
#[test]
fn a_simulation_not_at_the_models_parameters_withholds_its_expected_totals_by_name() {
    let dir = scratch("withheld");
    let simulation = dir.join("simulation.json");
    let output = mantra(&[
        "simulate",
        &path("model.json"),
        &path("events.json"),
        "--replicates",
        "2",
        "--seed",
        "4225",
        "--output",
        simulation.to_str().unwrap(),
    ]);
    assert!(output.status.success());
    let score = |simulation: &str, extra: &[&str]| -> Value {
        let mut args = vec![
            "score",
            DIR_MODEL,
            DIR_EVENTS,
            "--definition",
            DIR_DEFINITION,
            "--simulation",
            simulation,
        ];
        args.extend_from_slice(extra);
        ok(&args)
    };
    let fixed = score(simulation.to_str().unwrap(), &[]);
    assert!(fixed.get("expected_unavailable").is_none());
    let values = |report: &Value| -> Vec<f64> {
        report["assessments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a["value"].as_f64().unwrap())
            .collect()
    };
    // A positive limit is read: the score's total is affine, so its expectation is not
    // enumerated and every expected total is the default budget's.
    let limited = score(simulation.to_str().unwrap(), &["--enumeration-limit", "1"]);
    assert_eq!(limited["assessments"], fixed["assessments"]);

    let report = read(&simulation);
    let frem = json!({
        "schema_version": "mantra.frem-simulation-report/v1alpha1",
        "experiment": "joint",
        "experiment_description": "joint",
        "simulation": report,
    });
    let uncertainty = json!({
        "schema_version": "mantra.simulation-report-with-parameter-uncertainty/v1alpha2",
        "source": {
            "report_schema_version": "mantra.parameter-uncertainty-report/v1alpha1",
            "provider": "geometry",
            "metric_operator": "full_observed_laplace_hessian",
            "draw_construction": "affine",
            "qualified": true,
            "accepted_unqualified": false,
            "source_model_hash": report["model_hash"],
            "fitted_model_hash": report["model_hash"],
        },
        "consumed_draws": [],
        "simulation": report,
    });
    let posterior = json!({
        "schema_version": "mantra.posterior-predictive/v1alpha1",
        "source": {
            "objective": "BayesianJointContinuous",
            "optimizer": "nuts",
            "qualified": true,
            "population_prior_digest": "0",
            "draws_sha256": "0",
            "draws_rows": 2,
            "request": {"subjects": "new", "thin": 1},
        },
        "natural_parameters": [],
        "replicate_draws": [],
        "simulation": report,
    });
    for (name, wrapped, reason) in [
        (
            "frem",
            frem,
            "a FREM simulation: its replicates' effects are drawn with the modelled covariates, \
             which the record laws here do not condition on",
        ),
        (
            "uncertainty",
            uncertainty,
            "a simulation with parameter uncertainty: each replicate's parameters are its own \
             draw, not the model's",
        ),
        (
            "posterior",
            posterior,
            "a posterior predictive simulation: each replicate's parameters are a posterior \
             draw, not the model's",
        ),
    ] {
        let file = dir.join(format!("{name}.json"));
        fs::write(&file, serde_json::to_vec(&wrapped).unwrap()).unwrap();
        let withheld = score(file.to_str().unwrap(), &[]);
        assert_eq!(withheld["expected_unavailable"], reason, "{name}");
        assert_eq!(values(&withheld), values(&fixed), "{name}");
        assert!(
            withheld["assessments"]
                .as_array()
                .unwrap()
                .iter()
                .all(|a| a.get("expected").is_none()),
            "{name}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

const DIR_MODEL: &str = "examples/models/irt-adas-cog-reduced/model.json";
const DIR_EVENTS: &str = "examples/models/irt-adas-cog-reduced/events.json";
const DIR_DEFINITION: &str = "examples/models/irt-adas-cog-reduced/score-definition.json";
