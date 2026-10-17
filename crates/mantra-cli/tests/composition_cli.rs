//! Issue #34 through the command line: `compose` flattens a composition over its child packages,
//! `compose-stage` builds a sequential stage, `compose-rebind-events` renames a dataset's endpoints
//! and compartments to the flattened names, `lower-model` writes an analytical component as the
//! `generic_ode` it solves, and `units` reads a UCUM unit. Each is checked against bytes committed by
//! the composition study, against a second route (the closed form against the integrator), or by
//! the exact refusal it must give.

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const COMPOSITION: &str = "validation/model_composition/fixtures/pkpd_effect_emax.composition.json";
const PK: &str = "pk=validation/model_composition/fixtures/pk_oral_concentration.model.json";
const PD: &str = "pd=validation/model_composition/fixtures/pd_effect_emax.model.json";
const FLATTENED: &str = "validation/model_composition/flattened/pkpd_effect_emax.model.json";
const RECORD: &str = "validation/model_composition/flattened/pkpd_effect_emax.record.json";
const EVENTS: &str = "validation/model_composition/fixtures/pkpd_effect_emax.events.json";
const STAGE_REQUEST: &str = "validation/r_cli_parity/fixtures/simultaneous.stage-request.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-composition-cli-{label}-{}",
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

fn succeeded(args: &[&str]) -> Output {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn stderr_of_failure(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(!output.status.success(), "{args:?} should have failed");
    String::from_utf8(output.stderr).unwrap()
}

fn read_json(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn compose_args<'a>(output: &'a str, extra: &[&'a str]) -> Vec<&'a str> {
    let mut args = vec![
        "compose",
        COMPOSITION,
        "--child",
        PK,
        "--child",
        PD,
        "--output",
        output,
    ];
    args.extend_from_slice(extra);
    args
}

#[test]
fn compose_writes_the_flattened_package_and_record_the_study_committed() {
    let dir = scratch("compose");
    let flattened = dir.join("flat.json");
    let record = dir.join("record.json");
    let args = compose_args(
        flattened.to_str().unwrap(),
        &["--record", record.to_str().unwrap()],
    );
    succeeded(&args);
    // Byte for byte what the composition study committed: a changed flattening rule moves it.
    assert_eq!(
        fs::read(&flattened).unwrap(),
        fs::read(root().join(FLATTENED)).unwrap()
    );
    let written = read_json(&record);
    let committed = read_json(root().join(RECORD));
    assert_eq!(written, committed);
    // The record states what was flattened: the dosed child and both children by namespace.
    assert_eq!(written["dose_owner"], "pk");
    let children = written["children"].as_array().unwrap();
    assert_eq!(children.len(), 2);
    // The flattened package qualifies every endpoint and state by its child's namespace.
    let package = read_json(&flattened);
    let model = &package["scientific_model"];
    let endpoints: Vec<&str> = model["endpoints"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["id"].as_str().unwrap())
        .collect();
    assert_eq!(endpoints, ["pk.CONC", "pd.EFFECT"]);
    assert_eq!(
        model["components"][0]["compartments"],
        json!(["pk.central", "pk.depot", "pd.Ce"])
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn compose_check_accepts_the_committed_package_and_names_a_stale_one() {
    let dir = scratch("compose_check");
    let committed = root().join(FLATTENED);
    let mut args = compose_args(committed.to_str().unwrap(), &["--check"]);
    succeeded(&args);

    // A stale copy: one byte differs, so the check fails by naming the file.
    let stale = dir.join("stale.json");
    let mut bytes = fs::read(&committed).unwrap();
    bytes.push(b' ');
    fs::write(&stale, bytes).unwrap();
    args = compose_args(stale.to_str().unwrap(), &["--check"]);
    let stderr = stderr_of_failure(&args);
    assert!(
        stderr.contains("is not what the composition flattens to; rerun mantra compose"),
        "{stderr}"
    );
    assert!(stderr.contains("stale.json"), "{stderr}");
    // A check writes nothing: the stale file is as it was.
    assert_eq!(fs::read(&stale).unwrap().last(), Some(&b' '));

    // A check against a file that is not there is a read error, not a pass.
    let absent = dir.join("absent.json");
    args = compose_args(absent.to_str().unwrap(), &["--check"]);
    let stderr = stderr_of_failure(&args);
    assert!(stderr.contains("read"), "{stderr}");
    assert!(!absent.exists());
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn compose_refuses_a_malformed_or_repeated_child() {
    let dir = scratch("compose_children");
    let out = dir.join("flat.json");
    let out = out.to_str().unwrap();
    let stderr = stderr_of_failure(&[
        "compose",
        COMPOSITION,
        "--child",
        "pk-without-a-path",
        "--output",
        out,
    ]);
    assert!(
        stderr.contains("--child takes NAMESPACE=PATH, got pk-without-a-path"),
        "{stderr}"
    );

    let stderr = stderr_of_failure(&[
        "compose",
        COMPOSITION,
        "--child",
        PK,
        "--child",
        "pk=validation/model_composition/fixtures/pd_effect_emax.model.json",
        "--output",
        out,
    ]);
    assert!(
        stderr.contains("--child names namespace pk more than once"),
        "{stderr}"
    );

    // A child that is not on disk is named.
    let stderr = stderr_of_failure(&[
        "compose",
        COMPOSITION,
        "--child",
        "pk=missing.json",
        "--output",
        out,
    ]);
    assert!(stderr.contains("read missing.json"), "{stderr}");

    // A composition document that is not one.
    let stderr = stderr_of_failure(&[
        "compose",
        "fixtures/one_compartment_oral.model.json",
        "--child",
        PK,
        "--output",
        out,
    ]);
    assert!(
        stderr.contains("parse fixtures/one_compartment_oral.model.json"),
        "{stderr}"
    );
    assert!(!Path::new(out).exists(), "a refused compose writes nothing");

    // A child set that does not match the hashes the composition pins is refused by the flattener.
    let stderr = stderr_of_failure(&[
        "compose",
        COMPOSITION,
        "--child",
        "pk=validation/model_composition/fixtures/pk_oral_amount.model.json",
        "--child",
        PD,
        "--output",
        out,
    ]);
    assert!(
        stderr.contains("child pk is pinned to semantic hash 2f1f60de"),
        "{stderr}"
    );
    assert!(!Path::new(out).exists());
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn compose_stage_writes_the_flattened_model_and_a_qualified_dataset() {
    let dir = scratch("stage");
    let out_dir = dir.join("stage");
    succeeded(&[
        "compose-stage",
        STAGE_REQUEST,
        "--composition",
        COMPOSITION,
        "--child",
        PK,
        "--child",
        PD,
        "--events",
        EVENTS,
        "--out-dir",
        out_dir.to_str().unwrap(),
    ]);
    // A simultaneous stage holds nothing, so it writes no held-parameter request.
    let mut names: Vec<String> = fs::read_dir(&out_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    names.sort();
    assert_eq!(names, ["events.json", "model.json", "stage.json"]);

    // The stage's model is the flattened composition, and its record says what the stage did.
    assert_eq!(
        read_json(out_dir.join("model.json")),
        read_json(root().join(FLATTENED))
    );
    let stage = read_json(out_dir.join("stage.json"));
    assert_eq!(stage["mode"], "simultaneous");
    assert_eq!(stage["held"], json!([]));
    assert_eq!(stage["doses_removed"], 0);
    assert_eq!(stage["observations_removed"], 0);
    let events = read_json(out_dir.join("events.json"));
    let source = read_json(root().join(EVENTS));
    let endpoints = |document: &Value| -> Vec<Value> {
        document["records"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["endpoint"].clone())
            .collect()
    };
    let bare = endpoints(&source);
    let qualified = endpoints(&events);
    assert_eq!(bare.len(), qualified.len(), "no record is dropped");
    for (before, after) in bare.iter().zip(&qualified) {
        match before.as_str() {
            Some("CONC") => assert_eq!(after, "pk.CONC"),
            Some("EFFECT") => assert_eq!(after, "pd.EFFECT"),
            _ => assert_eq!(before, after),
        }
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn compose_stage_refuses_a_malformed_child_and_an_unreadable_upstream_fit() {
    let dir = scratch("stage_refusals");
    let out_dir = dir.join("stage");
    let out = out_dir.to_str().unwrap();
    let stderr = stderr_of_failure(&[
        "compose-stage",
        STAGE_REQUEST,
        "--composition",
        COMPOSITION,
        "--child",
        "no-equals-sign",
        "--events",
        EVENTS,
        "--out-dir",
        out,
    ]);
    assert!(
        stderr.contains("--child takes NAMESPACE=PATH, got no-equals-sign"),
        "{stderr}"
    );

    let not_a_fit = dir.join("fit.json");
    fs::write(&not_a_fit, b"{\"not\": \"a fit\"}").unwrap();
    let stderr = stderr_of_failure(&[
        "compose-stage",
        STAGE_REQUEST,
        "--composition",
        COMPOSITION,
        "--child",
        PK,
        "--child",
        PD,
        "--events",
        EVENTS,
        "--upstream-fit",
        not_a_fit.to_str().unwrap(),
        "--out-dir",
        out,
    ]);
    assert!(stderr.contains("parse"), "{stderr}");
    assert!(stderr.contains("fit.json"), "{stderr}");
    assert!(!out_dir.exists(), "a refused stage creates no directory");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn rebinding_qualifies_each_bare_name_with_the_one_child_that_declares_it() {
    let dir = scratch("rebind");
    let output = dir.join("rebound.json");
    succeeded(&[
        "compose-rebind-events",
        EVENTS,
        "--model",
        FLATTENED,
        "--output",
        output.to_str().unwrap(),
    ]);
    let rebound = read_json(&output);
    let source = read_json(root().join(EVENTS));
    let before = source["records"].as_array().unwrap();
    let after = rebound["records"].as_array().unwrap();
    assert_eq!(before.len(), after.len());
    for (old, new) in before.iter().zip(after) {
        match old.get("endpoint").and_then(Value::as_str) {
            Some("CONC") => assert_eq!(new["endpoint"], "pk.CONC"),
            Some("EFFECT") => assert_eq!(new["endpoint"], "pd.EFFECT"),
            Some(other) => panic!("fixture endpoint {other} is unexpected"),
            None => assert_eq!(old, new, "a record with no endpoint is left as it is"),
        }
    }
    // Without --output the rebound document is the command's standard output.
    let printed = succeeded(&["compose-rebind-events", EVENTS, "--model", FLATTENED]);
    assert_eq!(
        serde_json::from_slice::<Value>(&printed.stdout).unwrap(),
        rebound
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn rebinding_keeps_a_name_that_is_already_qualified_and_rebinds_reset_compartments() {
    let dir = scratch("rebind_reset");
    let events = dir.join("events.json");
    let document = json!({"records": [
        {"kind": "observation", "endpoint": "pk.CONC", "source_row": 0},
        {"kind": "reset", "compartments": ["depot", "pd.Ce", "central"], "source_row": 1},
    ]});
    fs::write(&events, serde_json::to_vec(&document).unwrap()).unwrap();
    let printed = succeeded(&[
        "compose-rebind-events",
        events.to_str().unwrap(),
        "--model",
        FLATTENED,
    ]);
    let rebound: Value = serde_json::from_slice(&printed.stdout).unwrap();
    assert_eq!(rebound["records"][0]["endpoint"], "pk.CONC");
    assert_eq!(
        rebound["records"][1]["compartments"],
        json!(["pk.depot", "pd.Ce", "pk.central"])
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn rebinding_refuses_a_name_no_child_declares_and_an_observation_naming_no_endpoint() {
    let dir = scratch("rebind_refusals");
    let write = |name: &str, document: Value| -> String {
        let path = dir.join(name);
        fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
        path.to_str().unwrap().to_string()
    };
    let unknown = write(
        "unknown.json",
        json!({"records": [{"kind": "observation", "endpoint": "NOPE", "source_row": 0}]}),
    );
    let stderr = stderr_of_failure(&["compose-rebind-events", &unknown, "--model", FLATTENED]);
    assert!(
        stderr.contains("endpoint NOPE is declared by no child of the composition"),
        "{stderr}"
    );

    let unnamed = write(
        "unnamed.json",
        json!({"records": [{"kind": "observation", "source_row": 7}]}),
    );
    let stderr = stderr_of_failure(&["compose-rebind-events", &unnamed, "--model", FLATTENED]);
    assert!(
        stderr.contains(
            "an observation at source row 7 names no endpoint, and the composition has 2"
        ),
        "{stderr}"
    );

    let compartment = write(
        "compartment.json",
        json!({"records": [{"kind": "reset", "compartments": ["Nowhere"], "source_row": 0}]}),
    );
    let stderr = stderr_of_failure(&["compose-rebind-events", &compartment, "--model", FLATTENED]);
    assert!(
        stderr.contains("compartment Nowhere is declared by no child of the composition"),
        "{stderr}"
    );

    // A bare name two children both declare is not guessed at: the caller must qualify it.
    // Renaming the PD child's one state to `central` gives two children a state of that name.
    let renamed = fs::read_to_string(root().join(FLATTENED))
        .unwrap()
        .replace("\"pd.Ce\"", "\"pd.central\"");
    let ambiguous_model = dir.join("ambiguous.model.json");
    fs::write(&ambiguous_model, renamed).unwrap();
    let ambiguous = write(
        "ambiguous.json",
        json!({"records": [{"kind": "reset", "compartments": ["central"], "source_row": 0}]}),
    );
    let stderr = stderr_of_failure(&[
        "compose-rebind-events",
        &ambiguous,
        "--model",
        ambiguous_model.to_str().unwrap(),
    ]);
    assert!(
        stderr.contains(
            "compartment central is declared by more than one child; write its qualified name"
        ),
        "{stderr}"
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn lowering_an_analytical_model_reproduces_its_closed_form_predictions_on_the_integrator() {
    let dir = scratch("lower");
    let lowered = dir.join("lowered.json");
    let record = dir.join("record.json");
    succeeded(&[
        "lower-model",
        "fixtures/one_compartment_oral.model.json",
        "--output",
        lowered.to_str().unwrap(),
        "--record",
        record.to_str().unwrap(),
    ]);
    let package = read_json(&lowered);
    let component = &package["scientific_model"]["components"][0];
    assert_eq!(component["kind"], "generic_ode");
    assert_eq!(component["compartments"], json!(["central", "depot"]));
    // The record names what was rewritten and which dose shapes both sides accept.
    let rewritten = read_json(&record);
    assert_eq!(rewritten["kind"], "one_compartment_linear");
    assert_eq!(rewritten["concentration_output"], "central_concentration");
    assert_eq!(
        rewritten["accepted_shapes"],
        json!(["extravascular instantaneous"])
    );

    // The second route: the closed form of the original against the ODE integrator on the
    // rewrite. They share no solution algorithm, so agreement is the rewrite being exact.
    let simulate = |model: &str, label: &str| -> Value {
        let out = dir.join(format!("{label}.json"));
        succeeded(&[
            "simulate",
            model,
            "fixtures/one_compartment_oral.events.json",
            "--generic-ode-backend",
            "integrator",
            "--output",
            out.to_str().unwrap(),
        ]);
        read_json(out)
    };
    let closed = simulate("fixtures/one_compartment_oral.model.json", "closed");
    let integrated = simulate(lowered.to_str().unwrap(), "integrated");
    let closed = closed.as_array().unwrap();
    let integrated = integrated.as_array().unwrap();
    assert_eq!(closed.len(), 12);
    assert_eq!(closed.len(), integrated.len());
    for (a, b) in closed.iter().zip(integrated) {
        let (a, b) = (
            a["prediction"].as_f64().unwrap(),
            b["prediction"].as_f64().unwrap(),
        );
        assert!((a - b).abs() <= 1e-6 * a.abs().max(1.0), "{a} vs {b}");
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn lowering_prints_the_package_without_an_output_and_refuses_what_it_cannot_reproduce() {
    let printed = succeeded(&["lower-model", "fixtures/one_compartment_oral.model.json"]);
    let package: Value = serde_json::from_slice(&printed.stdout).unwrap();
    assert_eq!(package["schema_version"], "mantra.model-package/v1alpha5");
    assert_eq!(
        package["scientific_model"]["components"][0]["kind"],
        "generic_ode"
    );

    // A dose split across depots has no route form: refused by name, nothing printed.
    let output = mantra(&[
        "lower-model",
        "fixtures/mammillary_multi_depot_absorption.model.json",
    ]);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains(
            "a mammillary_linear component cannot be written as a generic_ode exactly: a dose \
             split across several depots has no route form"
        ),
        "{stderr}"
    );
}

#[test]
fn units_reports_dimension_scale_and_the_conversion_factor_between_two_units() {
    let report = |args: &[&str]| -> Value {
        let mut full = vec!["units"];
        full.extend_from_slice(args);
        serde_json::from_slice(&succeeded(&full).stdout).unwrap()
    };
    let close = |value: &Value, expected: f64| {
        let value = value.as_f64().unwrap();
        assert!(
            (value - expected).abs() <= 1e-12 * expected.abs(),
            "{value} vs {expected}"
        );
    };

    // mg is a thousandth of the gram, the UCUM base mass, and h is 3600 s.
    let mg = report(&["mg"]);
    assert_eq!(mg["from"]["valid"], true);
    assert_eq!(mg["from"]["dimension"], "M");
    close(&mg["from"]["scale"], 1e-3);
    assert!(mg.get("to").is_none() && mg.get("commensurable").is_none());
    let hour = report(&["h"]);
    assert_eq!(hour["from"]["dimension"], "T");
    close(&hour["from"]["scale"], 3600.0);
    assert_eq!(report(&["1"])["from"]["dimensionless"], true);

    // x [mg] = factor * x [ug], factor 1000; the reverse is a thousandth.
    let both = report(&["mg", "--to", "ug"]);
    assert_eq!(both["commensurable"], true);
    close(&both["factor"], 1000.0);
    close(&report(&["ug", "--to", "mg"])["factor"], 1e-3);
    close(&report(&["h", "--to", "min"])["factor"], 60.0);

    // Different dimensions are compared, not converted.
    let mismatch = report(&["mg", "--to", "h"]);
    assert_eq!(mismatch["commensurable"], false);
    assert_eq!(mismatch["factor"], Value::Null);
}

#[test]
fn units_reports_an_unparseable_unit_as_invalid_without_failing_the_process() {
    let output = succeeded(&["units", "notaunit)", "--to", "h"]);
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["from"]["valid"], false);
    assert_eq!(report["from"]["symbol"], "notaunit)");
    assert!(report["from"]["error"]
        .as_str()
        .unwrap()
        .contains("is not valid UCUM"));
    assert_eq!(report["to"]["valid"], true);
    // No comparison is made when one side is not a unit.
    assert!(report.get("commensurable").is_none());
    assert!(report.get("factor").is_none());
}
