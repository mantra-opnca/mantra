//! Observation–prediction profiles (issue #327): `mantra fit` writes every requested output trace
//! into its bundle, `mantra outputs --fit` evaluates a request at a finished fit without refitting
//! it, and `mantra plot observations --curve-source trace` draws the individual and typical
//! curves from verified traces, refusing every mismatch by name. The record source stays the
//! figure it was, byte for byte.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/observation_profiles/fixtures/sparse.events.json";
const INDIVIDUAL: &str = "validation/observation_profiles/fixtures/sparse_individual.request.json";
const TYPICAL: &str = "validation/observation_profiles/fixtures/sparse_typical.request.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-profiles-{label}-{}", std::process::id()));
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

fn ok(args: &[&str]) -> Vec<u8> {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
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
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

/// A fit of the sparse oral design with an individual and a typical trace in its bundle.
fn fit(dir: &Path) -> PathBuf {
    let bundle = dir.join("fit");
    ok(&[
        "fit",
        MODEL,
        EVENTS,
        "--max-iterations",
        "40",
        "--no-uncertainty",
        "--output-trace-request",
        INDIVIDUAL,
        "--output-trace-request",
        TYPICAL,
        "--bundle",
        &s(&bundle),
    ]);
    bundle
}

#[test]
fn the_record_source_is_the_figure_it_was_and_reads_no_trace_option() {
    let golden = "validation/plotting/fixtures/golden_bundle";
    let diagnostics = read(&root().join(golden).join("diagnostics.json"));
    let subject = diagnostics["subjects"][0]["subject"].as_str().unwrap();
    let dir = scratch("record");
    let written = dir.join("observations.json");
    ok(&[
        "plot",
        "observations",
        golden,
        "--diagnostics",
        golden,
        "--subject",
        subject,
        "--output",
        &s(&written),
    ]);
    let drawn = fs::read(&written).unwrap();
    let committed =
        fs::read(root().join("validation/plotting/figures/observations.figure.json")).unwrap();
    assert_eq!(
        String::from_utf8(drawn).unwrap(),
        String::from_utf8(committed).unwrap(),
        "the default record source draws the committed figure byte for byte"
    );
    for (flag, value) in [
        ("--trace", Some(golden)),
        ("--curve", Some("typical")),
        ("--record-predictions", None),
        ("--mark-sampled-maximum", None),
    ] {
        let mut args = vec![
            "plot",
            "observations",
            golden,
            "--diagnostics",
            golden,
            flag,
        ];
        args.extend(value);
        let error = refused(&args);
        assert!(
            error.contains(&format!("{flag} is read with `--curve-source trace`")),
            "{error}"
        );
    }
    let error = refused(&[
        "plot",
        "observations",
        golden,
        "--subject",
        "a",
        "--subject",
        "b",
    ]);
    assert!(
        error.contains("declare a set of 2 subjects with `--curve-source trace`"),
        "{error}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_fit_writes_each_trace_and_a_profile_reads_them_without_refitting() {
    let dir = scratch("fit");
    let bundle = fit(&dir);
    let manifest = read(&bundle.join("manifest.json"));
    let traces: Vec<&str> = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|a| a["kind"] == "output_trace_report")
        .map(|a| a["path"].as_str().unwrap())
        .collect();
    assert_eq!(traces, ["output-traces.json", "output-traces-2.json"]);
    let individual = read(&bundle.join("output-traces.json"));
    let typical = read(&bundle.join("output-traces-2.json"));
    assert_eq!(individual["provenance"]["context"], "conditional_modes");
    assert_eq!(typical["provenance"]["context"], "typical_for_subject");

    // The same request at the finished fit: the same rows, the fit named, nothing refitted.
    let again = dir.join("again.json");
    ok(&[
        "outputs",
        MODEL,
        EVENTS,
        INDIVIDUAL,
        "--fit",
        &s(&bundle),
        "--threads",
        "3",
        "--output",
        &s(&again),
    ]);
    let again = read(&again);
    assert_eq!(again["rows"], individual["rows"]);
    assert_eq!(again["model_hash"], individual["model_hash"]);
    assert_eq!(
        again["provenance"]["fit"]["bundle_id"],
        manifest["bundle_id"]
    );
    assert_eq!(again["provenance"]["fit"]["objective"], "LaplaceContinuous");
    let error = refused(&[
        "outputs",
        "fixtures/one_compartment_oral.model.json",
        EVENTS,
        INDIVIDUAL,
        "--fit",
        &s(&bundle),
    ]);
    assert!(
        error.contains("its estimates are of another model"),
        "{error}"
    );

    // The trace at each fitted record is the diagnostics report's IPRED (PRED for the typical).
    let diagnostics = read(&bundle.join("diagnostics.json"));
    let mut compared = 0;
    for (trace, key) in [(&individual, "ipred"), (&typical, "pred")] {
        for row in trace["rows"].as_array().unwrap() {
            if row["origin"] != "event" || row["event_kind"] != "observed" {
                continue;
            }
            let record = diagnostics["residuals"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["subject"] == row["subject"] && r["source_row"] == row["source_row"])
                .unwrap();
            let (got, want) = (
                row["values"][0]["value"].as_f64().unwrap(),
                record[key].as_f64().unwrap(),
            );
            assert!(
                (got - want).abs() <= 1e-9 * want.abs(),
                "{key} {want} against the trace's {got}"
            );
            compared += 1;
        }
    }
    assert!(compared >= 40, "{compared}");

    // The profile, from the bundle: both curves under their contexts, never PRED or IPRED.
    let figure = dir.join("profile.json");
    let b = s(&bundle);
    ok(&[
        "plot",
        "observations",
        &b,
        "--diagnostics",
        &b,
        "--curve-source",
        "trace",
        "--trace",
        &b,
        "--subject",
        "simple-01",
        "--subject",
        "simple-02",
        "--record-predictions",
        "--output",
        &s(&figure),
    ]);
    let figure = read(&figure);
    let names: Vec<&str> = figure["layers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l["name"].as_str().unwrap())
        .collect();
    for name in [
        "individual curve (conditional_modes trace)",
        "typical curve (typical_for_subject trace)",
        "IPRED at fitted records (conditional modes)",
        "PRED at fitted records (random effects zero)",
    ] {
        assert!(names.contains(&name), "{names:?}");
    }
    assert_eq!(figure["facet"]["variables"][0]["column"], "subject");
    assert_eq!(figure["provenance"]["objective"], "LaplaceContinuous");
    assert_eq!(
        figure["provenance"]["model_semantic_hash"],
        individual["model_hash"]
    );
    let sources: Vec<&str> = figure["provenance"]["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["kind"].as_str().unwrap())
        .collect();
    assert_eq!(
        sources
            .iter()
            .filter(|k| **k == "run_bundle:output_trace_report")
            .count(),
        2,
        "{sources:?}"
    );

    // Mismatches are named: another fit's diagnostics, a curve with no trace, a subject.
    let golden = "validation/plotting/fixtures/golden_bundle";
    let error = refused(&[
        "plot",
        "observations",
        EVENTS,
        "--diagnostics",
        golden,
        "--curve-source",
        "trace",
        "--trace",
        &b,
        "--subject",
        "simple-01",
    ]);
    assert!(
        error.contains("the diagnostics report is of model"),
        "{error}"
    );
    let typical_only = s(&bundle.join("output-traces-2.json"));
    let error = refused(&[
        "plot",
        "observations",
        EVENTS,
        "--curve-source",
        "trace",
        "--trace",
        &typical_only,
        "--subject",
        "simple-01",
    ]);
    assert!(
        error.contains(
            "the individual curve was requested and no conditional_modes trace was given"
        ),
        "{error}"
    );
    let error = refused(&[
        "plot",
        "observations",
        EVENTS,
        "--curve-source",
        "trace",
        "--trace",
        &typical_only,
        "--curve",
        "typical",
        "--subject",
        "simple-99",
    ]);
    assert!(
        error.contains("subject `simple-99` has no record in the events"),
        "{error}"
    );
    let error = refused(&[
        "plot",
        "observations",
        EVENTS,
        "--curve-source",
        "trace",
        "--trace",
        &typical_only,
        "--curve",
        "typical",
    ]);
    assert!(error.contains("name at least one"), "{error}");
    let _ = fs::remove_dir_all(&dir);
}
