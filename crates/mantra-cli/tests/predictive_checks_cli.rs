//! The predictive checks of issue #87 (`docs/vpc.md`, `docs/nca-check.md`) end to end through the
//! binary: `mantra vpc` on a count, an event-time and a derived-metric endpoint and with a
//! reference correction, `mantra nca-check`, and `mantra plot vpc` / `plot nca-check` on what they
//! write. Each summary's observed side is recomputed here from the event document, and a
//! replicate's statistic from the simulation's records; every refusal is held to its phrase.
//!
//! Requests and the event-time design are written into a temporary directory; the models and the
//! other designs are committed fixtures that `just validation` does not rewrite.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BASIC_MODEL: &str = "validation/basic/fixtures/simple_truth.model.json";
const BASIC_EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const COUNT_MODEL: &str =
    "validation/custom_likelihood/fixtures/one_compartment_poisson.model.json";
const COUNT_EVENTS: &str =
    "validation/custom_likelihood/fixtures/one_compartment_poisson.events.json";
const EVENT_MODEL: &str = "validation/tte/fixtures/weibull_ph_right_censored.model.json";
const ORAL_MODEL: &str = "fixtures/one_compartment_oral.model.json";
const ORAL_EVENTS: &str = "fixtures/one_compartment_oral.events.json";
const FIT: &str = "validation/plotting/fixtures/golden_bundle";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-predictive-checks-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn s(path: &Path) -> String {
    path.display().to_string()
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
    serde_json::from_slice(&output.stdout).unwrap_or(Value::Null)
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

fn write(path: &Path, value: &Value) -> String {
    fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
    s(path)
}

/// `mantra simulate MODEL EVENTS --replicates 10 --seed 87` into `out` (a report, or a bundle
/// where `bundle`).
fn simulate(model: &str, events: &str, out: &Path, bundle: bool, extra: &[&str]) -> String {
    let target = s(out);
    let mut args = vec![
        "simulate",
        model,
        events,
        "--replicates",
        "10",
        "--seed",
        "87",
        if bundle { "--bundle" } else { "--output" },
        &target,
    ];
    args.extend(extra);
    let output = mantra(&args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    target
}

/// The summary of the same check read from the same simulation written as a run bundle: equal to
/// `summary` but for the bundle's id, which its sources name.
fn same_check_from_a_bundle(summary: &Value, bundle: &str, args: &[&str]) {
    let manifest = read(&Path::new(bundle).join("manifest.json"));
    let from_bundle = ok(args);
    assert_eq!(
        from_bundle["sources"]["simulation_bundle"],
        manifest["bundle_id"]
    );
    let mut without = from_bundle.clone();
    without["sources"]
        .as_object_mut()
        .unwrap()
        .remove("simulation_bundle");
    assert_eq!(&without, summary);
}

fn notes(figure: &Value) -> Vec<String> {
    figure["notes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| {
            n.get("text")
                .and_then(Value::as_str)
                .or_else(|| n.as_str())
                .unwrap()
                .to_string()
        })
        .collect()
}

/// Hyndman–Fan type 7, written out.
fn q7(values: &[f64], p: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let h = (v.len() - 1) as f64 * p;
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(v.len() - 1);
    v[lo] + (h - lo as f64) * (v[hi] - v[lo])
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0)
}

/// Each subject's observed values, in record order.
fn observed_by_subject(events: &Value) -> BTreeMap<String, Vec<(f64, f64)>> {
    let mut out: BTreeMap<String, Vec<(f64, f64)>> = BTreeMap::new();
    for r in events["records"].as_array().unwrap() {
        if r["kind"] == "observation" {
            out.entry(r["subject"].as_str().unwrap().to_string())
                .or_default()
                .push((r["time"].as_f64().unwrap(), r["value"].as_f64().unwrap()));
        }
    }
    out
}

fn categorical_request() -> Value {
    json!({
        "schema_version": "mantra.categorical-vpc-request/v1alpha1",
        "x": {"kind": "time"},
        "binning": {"kind": "distinct_x", "maximum": 20},
        "categories": {"kind": "counts", "maximum": 3},
        "quantile_type": "type7",
        "interval": 0.9,
        "minimum_records": 1,
        "design_assumptions": "doses and sampling as recorded",
        "failure_policy": "keep_in_denominator"
    })
}

#[test]
fn a_count_check_reads_its_bins_from_the_records_and_its_proportions_from_the_replicates() {
    let dir = scratch("counts");
    let simulation = simulate(COUNT_MODEL, COUNT_EVENTS, &dir.join("sim"), true, &[]);
    let request = write(&dir.join("request.json"), &categorical_request());
    let out = dir.join("summary.json");
    let output = mantra(&[
        "vpc",
        COUNT_MODEL,
        COUNT_EVENTS,
        "--simulation",
        &simulation,
        "--request",
        &request,
        "--output",
        &s(&out),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
    assert_eq!(
        summary["schema_version"],
        "mantra.categorical-vpc-summary/v1alpha1"
    );
    assert_eq!(summary["categories"], json!(["0", "1", "2", ">= 3"]));
    assert_eq!(summary["replicates"], 10);
    // Read from a bundle: the bundle is named.
    let manifest = read(&Path::new(&simulation).join("manifest.json"));
    assert_eq!(
        summary["sources"]["simulation_bundle"],
        manifest["bundle_id"]
    );
    assert!(summary["notes"]
        .as_array()
        .unwrap()
        .iter()
        .any(|n| n == "fixed-estimate check: every replicate simulates the package's own values"));

    // One subject, so each bin is one record: its observed count is the category of the value,
    // and each replicate's proportion is 0 or 1 by its simulated value's category.
    let events = read(Path::new(COUNT_EVENTS));
    let observed = observed_by_subject(&events);
    let (_, records) = observed.iter().next().unwrap();
    let sim = read(&Path::new(&simulation).join("simulation.json"));
    let category = |v: f64| (v as usize).min(3);
    let bins = summary["strata"][0]["bins"].as_array().unwrap();
    assert_eq!(bins.len(), records.len());
    for (bin, (time, value)) in bins.iter().zip(records) {
        assert_eq!(bin["x"].as_f64().unwrap(), *time);
        let mut counts = [0u64; 4];
        counts[category(*value)] += 1;
        assert_eq!(bin["observed_counts"], json!(counts), "bin at {time}");
        let simulated: Vec<f64> = sim["records"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["time"].as_f64() == Some(*time))
            .map(|r| r["simulated_observation"].as_f64().unwrap())
            .collect();
        assert_eq!(simulated.len(), 10);
        for (k, proportion) in bin["proportions"].as_array().unwrap().iter().enumerate() {
            let per_replicate: Vec<f64> = simulated
                .iter()
                .map(|v| f64::from(u8::from(category(*v) == k)))
                .collect();
            assert!(close(
                proportion["median"].as_f64().unwrap(),
                q7(&per_replicate, 0.5)
            ));
            assert!(close(
                proportion["upper"].as_f64().unwrap(),
                q7(&per_replicate, 0.95)
            ));
            assert_eq!(
                proportion["observed"].as_f64().unwrap(),
                f64::from(u8::from(category(*value) == k))
            );
        }
    }

    // Drawn, and the continuous-only arguments refused.
    let figure = ok(&["plot", "vpc", &s(&out), "--layout", "overlay"]);
    assert_eq!(figure["schema_version"], "mantra.plot-spec/v1alpha2");
    assert_eq!(figure["provenance"]["sources"][0]["kind"], "vpc_summary");
    for flag in ["--points", "--censored-fraction"] {
        let error = refused(&["plot", "vpc", &s(&out), flag]);
        assert!(
            error.contains("draw a continuous VPC; this summary is mantra.categorical-vpc-summary"),
            "{flag}: {error}"
        );
    }
    let error = refused(&["plot", "vpc", &s(&out), "--view", "cmax"]);
    assert!(
        error.contains("--view names a view of a derived-metric check"),
        "{error}"
    );
    // A reference dataset corrects a continuous check only.
    let error = refused(&[
        "vpc",
        COUNT_MODEL,
        COUNT_EVENTS,
        "--simulation",
        &simulation,
        "--request",
        &request,
        "--reference-events",
        COUNT_EVENTS,
    ]);
    assert!(
        error.contains("a reference dataset corrects a continuous VPC only"),
        "{error}"
    );
}

#[test]
fn an_event_time_check_draws_the_kaplan_meier_curve_of_the_records() {
    let dir = scratch("survival");
    // Eight subjects, one IV dose each, six events and two right-censored at the follow-up.
    let times = [
        Some(2.1),
        Some(5.4),
        None,
        Some(3.3),
        Some(1.2),
        None,
        Some(6.0),
        Some(0.8),
    ];
    let mut records = Vec::new();
    for (i, t) in times.iter().enumerate() {
        let subject = format!("S{i}");
        records.push(
            json!({"subject": subject, "time": 0.0, "order": 0, "source_row": 0,
                            "kind": "dose", "administration": "iv", "amount": 1.0}),
        );
        records.push(match t {
            Some(t) => json!({"subject": subject, "time": 0.0, "order": 1, "source_row": 1,
                              "kind": "observation", "value": t}),
            None => json!({"subject": subject, "time": 0.0, "order": 1, "source_row": 1,
                           "kind": "censored_observation", "direction": "right", "uloq": 8.0}),
        });
    }
    let events = write(
        &dir.join("events.json"),
        &json!({"schema_version": "mantra.events/v1alpha5",
                "units": {"time": "h", "amount": "mg", "concentration": "1"},
                "records": records}),
    );
    let simulation = simulate(EVENT_MODEL, &events, &dir.join("sim.json"), false, &[]);
    let request = write(
        &dir.join("request.json"),
        &json!({"schema_version": "mantra.survival-vpc-request/v1alpha1",
                "times": [0.0, 1.0, 2.0, 4.0, 6.0, 8.0], "administrative_censoring": 8.0,
                "quantile_type": "type7", "interval": 0.9,
                "design_assumptions": "every subject followed for 8 h",
                "failure_policy": "keep_in_denominator"}),
    );
    let summary = ok(&[
        "vpc",
        EVENT_MODEL,
        &events,
        "--simulation",
        &simulation,
        "--request",
        &request,
    ]);
    assert_eq!(
        summary["schema_version"],
        "mantra.survival-vpc-summary/v1alpha1"
    );
    let stratum = &summary["strata"][0];
    assert_eq!(stratum["subjects"], 8);
    assert_eq!(stratum["events"], 6);
    assert_eq!(stratum["censored"], 2);
    // The product-limit estimate, written out over the sorted event times.
    let mut events_sorted: Vec<f64> = times.iter().flatten().copied().collect();
    events_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut at_risk = 8.0;
    let mut survival = 1.0;
    let curve = stratum["observed_curve"].as_array().unwrap();
    assert_eq!(curve.len(), events_sorted.len());
    for (point, t) in curve.iter().zip(&events_sorted) {
        survival *= (at_risk - 1.0) / at_risk;
        assert_eq!(point["time"].as_f64().unwrap(), *t);
        assert_eq!(point["at_risk"].as_f64().unwrap(), at_risk);
        assert!(close(point["survival"].as_f64().unwrap(), survival));
        at_risk -= 1.0;
    }
    let bundle = simulate(EVENT_MODEL, &events, &dir.join("sim.bundle"), true, &[]);
    same_check_from_a_bundle(
        &summary,
        &bundle,
        &[
            "vpc",
            EVENT_MODEL,
            &events,
            "--simulation",
            &bundle,
            "--request",
            &request,
        ],
    );
    let out = dir.join("summary.json");
    write(&out, &summary);
    let figure = ok(&["plot", "vpc", &s(&out)]);
    assert_eq!(figure["provenance"]["sources"][0]["kind"], "vpc_summary");
    let error = refused(&["plot", "vpc", &s(&out), "--unit", "h"]);
    assert!(
        error.contains("this summary is mantra.survival-vpc-summary/v1alpha1"),
        "{error}"
    );
    let error = refused(&[
        "vpc",
        EVENT_MODEL,
        &events,
        "--simulation",
        &simulation,
        "--request",
        &request,
        "--reference-events",
        &events,
    ]);
    assert!(
        error.contains("a reference dataset corrects a continuous VPC only"),
        "{error}"
    );
}

#[test]
fn a_derived_metric_check_summarizes_each_subjects_metric_on_both_sides() {
    let dir = scratch("derived");
    let simulation = simulate(BASIC_MODEL, BASIC_EVENTS, &dir.join("sim.json"), false, &[]);
    let request = write(
        &dir.join("request.json"),
        &json!({
            "schema_version": "mantra.derived-metric-vpc-request/v1alpha1",
            "derived": [{"endpoint": "DV", "interpolation": "linear_trapezoid", "metrics": [
                {"id": "cmax", "kind": "maximum"},
                {"id": "above_2", "kind": "condition_at_time", "time": 2.0,
                 "condition": {"comparison": "greater_than_or_equal", "threshold": 2.0}}]}],
            "views": [
                {"kind": "distribution", "name": "cmax", "metric": "cmax", "quantiles": [0.1, 0.5, 0.9]},
                {"kind": "proportion", "name": "above_2", "metric": "above_2"}],
            "quantile_type": "type7", "interval": 0.9,
            "design_assumptions": "visits as recorded", "failure_policy": "keep_in_denominator"
        }),
    );
    let out = dir.join("summary.json");
    let output = mantra(&[
        "vpc",
        BASIC_MODEL,
        BASIC_EVENTS,
        "--simulation",
        &simulation,
        "--request",
        &request,
        "--output",
        &s(&out),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
    assert_eq!(
        summary["schema_version"],
        "mantra.derived-metric-vpc-summary/v1alpha1"
    );
    let events = read(Path::new(BASIC_EVENTS));
    let observed = observed_by_subject(&events);
    assert_eq!(summary["subjects"], observed.len());
    // Observed: each subject's largest value, then its type-7 quantiles over subjects.
    let maxima: Vec<f64> = observed
        .values()
        .map(|v| v.iter().map(|(_, y)| *y).fold(f64::MIN, f64::max))
        .collect();
    let cmax = &summary["views"][0]["strata"][0];
    assert_eq!(cmax["values"], observed.len());
    for q in cmax["quantiles"].as_array().unwrap() {
        let p = q["p"].as_f64().unwrap();
        assert!(
            close(q["observed"].as_f64().unwrap(), q7(&maxima, p)),
            "p {p}"
        );
    }
    // Observed: the share of subjects whose value at 2 h is at least 2.
    let held = observed
        .values()
        .filter(|v| v.iter().any(|(t, y)| *t == 2.0 && *y >= 2.0))
        .count();
    let above = &summary["views"][1]["strata"][0];
    assert_eq!(above["held"], held);
    assert!(close(
        above["proportion"]["observed"].as_f64().unwrap(),
        held as f64 / observed.len() as f64
    ));

    let bundle = simulate(
        BASIC_MODEL,
        BASIC_EVENTS,
        &dir.join("sim.bundle"),
        true,
        &[],
    );
    same_check_from_a_bundle(
        &summary,
        &bundle,
        &[
            "vpc",
            BASIC_MODEL,
            BASIC_EVENTS,
            "--simulation",
            &bundle,
            "--request",
            &request,
        ],
    );

    let figure = ok(&["plot", "vpc", &s(&out), "--view", "above_2"]);
    let first = ok(&["plot", "vpc", &s(&out)]);
    assert_ne!(figure["tables"], first["tables"]);
    assert!(refused(&["plot", "vpc", &s(&out), "--view", "nowhere"]).contains("nowhere"));
    let error = refused(&["plot", "vpc", &s(&out), "--points"]);
    assert!(
        error.contains("this summary is mantra.derived-metric-vpc-summary"),
        "{error}"
    );
    let error = refused(&[
        "vpc",
        BASIC_MODEL,
        BASIC_EVENTS,
        "--simulation",
        &simulation,
        "--request",
        &request,
        "--reference-events",
        BASIC_EVENTS,
    ]);
    assert!(
        error.contains("a reference dataset corrects a continuous VPC only"),
        "{error}"
    );
}

#[test]
fn a_reference_correction_on_its_own_design_is_the_identity_and_censoring_is_drawn() {
    let dir = scratch("continuous");
    let simulation = simulate(BASIC_MODEL, BASIC_EVENTS, &dir.join("sim.json"), false, &[]);
    let base = json!({
        "schema_version": "mantra.vpc-request/v1alpha1", "x": {"kind": "time"},
        "binning": {"kind": "distinct_x", "maximum": 20}, "quantiles": [0.05, 0.5, 0.95],
        "quantile_type": "type7", "interval": 0.9, "correction": {"kind": "none"},
        "minimum_records": 5, "design_assumptions": "as recorded",
        "failure_policy": "keep_in_denominator"
    });
    let mut corrected = base.clone();
    corrected["correction"] = json!({"kind": "reference",
        "reference_description": "the analysis design itself", "variability": true});
    let plain = write(&dir.join("plain.json"), &base);
    let reference = write(&dir.join("reference.json"), &corrected);
    let uncorrected = ok(&[
        "vpc",
        BASIC_MODEL,
        BASIC_EVENTS,
        "--simulation",
        &simulation,
        "--request",
        &plain,
    ]);
    let out = dir.join("rcvpc.json");
    let output = mantra(&[
        "vpc",
        BASIC_MODEL,
        BASIC_EVENTS,
        "--simulation",
        &simulation,
        "--request",
        &reference,
        "--reference-events",
        BASIC_EVENTS,
        "--reference-simulation",
        &simulation,
        "--output",
        &s(&out),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let rcvpc: Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
    assert_eq!(rcvpc["kind"], "rcvpc");
    assert_eq!(uncorrected["kind"], "vpc");
    // Corrected against itself, every observed and simulated percentile is the uncorrected one.
    let a = rcvpc["strata"][0]["bins"].as_array().unwrap();
    let b = uncorrected["strata"][0]["bins"].as_array().unwrap();
    assert_eq!(a.len(), 8);
    for (x, y) in a.iter().zip(b) {
        for side in ["observed", "simulated"] {
            let key = if side == "observed" {
                "value"
            } else {
                "median"
            };
            for (p, q) in x[side]
                .as_array()
                .unwrap()
                .iter()
                .zip(y[side].as_array().unwrap())
            {
                let (p, q) = (p[key].as_f64().unwrap(), q[key].as_f64().unwrap());
                assert!(
                    (p - q).abs() <= 1e-9 * q.abs().max(1.0),
                    "{side}: {p} vs {q}"
                );
            }
        }
    }
    let figure = ok(&[
        "plot",
        "vpc",
        &s(&out),
        "--points",
        "--layout",
        "overlay",
        "--unit",
        "mg/L",
    ]);
    assert!(notes(&figure)
        .iter()
        .any(|n| n == "reference: the analysis design itself; variability corrected"));
    let error = refused(&["plot", "vpc", &s(&out), "--censored-fraction"]);
    assert!(
        error.contains("nothing in the check is censored"),
        "{error}"
    );
    let error = refused(&[
        "vpc",
        BASIC_MODEL,
        BASIC_EVENTS,
        "--simulation",
        &simulation,
        "--request",
        &reference,
        "--reference-simulation",
        &simulation,
    ]);
    assert!(error.contains("give --reference-events too"), "{error}");

    // A record censored below its limit: the fraction per bin, observed against simulated.
    let oral = simulate(ORAL_MODEL, ORAL_EVENTS, &dir.join("oral.json"), false, &[]);
    let mut censored = base.clone();
    censored["binning"] = json!({"kind": "edges", "edges": [0.0, 3.0, 30.0], "closed": "left"});
    censored["quantiles"] = json!([0.5]);
    censored["simulated_lloq"] = json!(0.5);
    censored["minimum_records"] = json!(2);
    let censored = write(&dir.join("censored.json"), &censored);
    let summary = dir.join("censored.summary.json");
    let output = mantra(&[
        "vpc",
        ORAL_MODEL,
        ORAL_EVENTS,
        "--simulation",
        &oral,
        "--request",
        &censored,
        "--output",
        &s(&summary),
    ]);
    assert!(output.status.success());
    let check: Value = serde_json::from_slice(&fs::read(&summary).unwrap()).unwrap();
    // The later bin holds subject-1's three records from 4 h (the 24 h one censored) and
    // subject-2's two (its 24 h record is missing, counted elsewhere).
    let late = &check["strata"][0]["bins"][1];
    assert_eq!(late["records"], 5);
    assert_eq!(late["observed_censored"], 1);
    assert_eq!(late["censored_fraction"]["observed"], 0.2);
    assert_eq!(check["other_states"]["missing"], 1);
    let figure = ok(&["plot", "vpc", &s(&summary), "--censored-fraction"]);
    assert_eq!(figure["title"], "Censored fraction · DV");
}

#[test]
fn an_nca_check_computes_each_profiles_metric_and_each_replicates_statistic() {
    let dir = scratch("nca");
    let simulation = simulate(BASIC_MODEL, BASIC_EVENTS, &dir.join("sim.json"), false, &[]);
    let request = json!({
        "schema_version": "mantra.nca-check-request/v1alpha1", "time": "actual",
        "profiles": {"doses": "first", "end": {"kind": "last_record"}},
        "metrics": [{"metric": "cmax", "provider": "mantra"}, {"metric": "tmax", "provider": "mantra"},
                    {"metric": "auclast", "provider": "mantra"}],
        "integration": "linear_trapezoid",
        "blq": {"predose": "zero", "postdose": "exclude", "terminal": "exclude"},
        "simulated_lloq": 0.01, "iv_bolus_c0": "none",
        "statistics": [{"kind": "quantile", "probability": 0.5}, {"kind": "mean"},
                       {"kind": "geometric_mean"}],
        "quantile_type": "type7", "interval": 0.9, "minimum_profiles": 5,
        "design_assumptions": "one dose as recorded", "failure_policy": "keep_in_denominator"
    });
    let request_path = write(&dir.join("request.json"), &request);
    let out = dir.join("summary.json");
    let output = mantra(&[
        "nca-check",
        BASIC_MODEL,
        BASIC_EVENTS,
        "--simulation",
        &simulation,
        "--request",
        &request_path,
        "--output",
        &s(&out),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
    assert_eq!(
        summary["schema_version"],
        "mantra.nca-check-summary/v1alpha1"
    );
    assert_eq!(summary["endpoint"], "DV");
    assert_eq!(summary["time_unit"], "h");
    assert_eq!(summary["sources"]["simulation_seed"], "87");
    assert_eq!(summary["providers"][0]["provider"], "mantra");
    assert!(summary["notes"]
        .as_array()
        .unwrap()
        .iter()
        .any(|n| n == "fixed-estimate check: every replicate simulates the package's own values"));

    let events = read(Path::new(BASIC_EVENTS));
    let observed = observed_by_subject(&events);
    let cmax = &summary["metrics"][0];
    assert_eq!(cmax["metric"], "cmax");
    assert_eq!(cmax["observed_estimable"], observed.len());
    // Each profile's Cmax and Tmax are its largest observed value and when it was taken.
    let tmax = &summary["metrics"][1];
    for (profile, tprofile) in cmax["profiles"]
        .as_array()
        .unwrap()
        .iter()
        .zip(tmax["profiles"].as_array().unwrap())
    {
        let subject = profile["profile"]
            .as_str()
            .unwrap()
            .split('#')
            .next()
            .unwrap();
        let (t, y) = observed[subject]
            .iter()
            .copied()
            .fold((f64::NAN, f64::MIN), |a, b| if b.1 > a.1 { b } else { a });
        assert_eq!(profile["observed"]["value"].as_f64().unwrap(), y);
        assert_eq!(tprofile["observed"]["value"].as_f64().unwrap(), t);
    }
    let maxima: Vec<f64> = observed
        .values()
        .map(|v| v.iter().map(|(_, y)| *y).fold(f64::MIN, f64::max))
        .collect();
    assert!(close(
        cmax["observed"][0]["value"].as_f64().unwrap(),
        q7(&maxima, 0.5)
    ));
    let mean = maxima.iter().sum::<f64>() / maxima.len() as f64;
    assert!(close(cmax["observed"][1]["value"].as_f64().unwrap(), mean));
    // Replicate 0's median Cmax, from the simulation's own records.
    let sim = read(&dir.join("sim.json"));
    let mut by_subject: BTreeMap<&str, f64> = BTreeMap::new();
    for r in sim["records"].as_array().unwrap() {
        if r["replicate"] == 0 {
            let v = r["simulated_observation"].as_f64().unwrap();
            let e = by_subject
                .entry(r["subject"].as_str().unwrap())
                .or_insert(f64::MIN);
            *e = e.max(v);
        }
    }
    let replicate0: Vec<f64> = by_subject.values().copied().collect();
    assert!(close(
        cmax["simulated"][0]["replicate_values"][0]
            .as_f64()
            .unwrap(),
        q7(&replicate0, 0.5)
    ));

    // Both views, and their arguments.
    let statistics = ok(&["plot", "nca-check", &s(&out), "--statistic", "mean"]);
    assert_eq!(statistics["title"], "NCA check · Mean across profiles · DV");
    let percentile = cmax["simulated"][1]["observed_percentile"]
        .as_f64()
        .unwrap();
    assert!(
        notes(&statistics).iter().any(|n| n
            == &format!(
                "Cmax: observed mean at the {}th percentile of 10 replicates",
                (percentile * 100.0).round()
            )),
        "{:?}",
        notes(&statistics)
    );
    let percentiles = ok(&[
        "plot",
        "nca-check",
        &s(&out),
        "--view",
        "percentiles",
        "--bins",
        "5",
    ]);
    assert_eq!(
        percentiles["title"],
        "NCA check · each profile against its simulations · DV"
    );
    let outside = cmax["profiles"]
        .as_array()
        .unwrap()
        .iter()
        // Outside by the profile's percentile among its own simulations.
        .filter(|p| {
            let q = p["percentile"].as_f64().unwrap();
            !(0.05..=0.95).contains(&q)
        })
        .count();
    assert!(
        notes(&percentiles).iter().any(|n| n.starts_with(&format!(
            "Cmax: {} profiles, {outside} with a percentile outside the central 90% of their simulations",
            observed.len()
        ))),
        "{:?}",
        notes(&percentiles)
    );
    for (args, phrase) in [
        (
            vec!["--view", "percentiles", "--statistic", "mean"],
            "the percentiles view has none",
        ),
        (
            vec!["--view", "percentiles", "--bins", "0"],
            "--bins: at least one",
        ),
        (
            vec!["--statistic", "p99"],
            "the check has no statistic `p99` (it has p50, mean, geometric mean)",
        ),
    ] {
        let path = s(&out);
        let mut full = vec!["plot", "nca-check", path.as_str()];
        full.extend(args);
        let error = refused(&full);
        assert!(error.contains(phrase), "{full:?}: {error}");
    }
    assert!(refused(&["plot", "nca-check", &request_path]).contains("is not an NCA check summary"));

    // Of the fitted model, from its bundle: the fitted estimates are named.
    let fitted = simulate(
        &format!("{FIT}/model/package.json"),
        &format!("{FIT}/events.json"),
        &dir.join("fitted.json"),
        false,
        &["--fit", FIT],
    );
    let check = ok(&[
        "nca-check",
        &format!("{FIT}/model/package.json"),
        &format!("{FIT}/events.json"),
        "--fit",
        FIT,
        "--simulation",
        &fitted,
        "--request",
        &request_path,
    ]);
    assert!(check["notes"]
        .as_array()
        .unwrap()
        .iter()
        .any(|n| n == "fixed-estimate check: every replicate simulates the fitted estimates"));
    let mut broken = request.clone();
    broken.as_object_mut().unwrap().remove("integration");
    let broken = write(&dir.join("broken.json"), &broken);
    let error = refused(&[
        "nca-check",
        BASIC_MODEL,
        BASIC_EVENTS,
        "--simulation",
        &simulation,
        "--request",
        &broken,
    ]);
    assert!(error.contains("integration"), "{error}");
}

#[test]
fn a_check_refuses_a_simulation_it_cannot_read_and_a_request_it_cannot_parse() {
    let dir = scratch("refusals");
    let simulation = simulate(COUNT_MODEL, COUNT_EVENTS, &dir.join("sim.json"), false, &[]);
    let request = write(&dir.join("request.json"), &categorical_request());
    let check = |simulation: &str, request: &str| {
        refused(&[
            "vpc",
            COUNT_MODEL,
            COUNT_EVENTS,
            "--simulation",
            simulation,
            "--request",
            request,
        ])
    };
    // A fit's bundle holds no simulation.
    let error = check(FIT, &request);
    assert!(
        error.contains("holds no simulation (an artifact of kind simulation_report or"),
        "{error}"
    );
    // A directory that is no bundle.
    let empty = dir.join("empty");
    fs::create_dir_all(&empty).unwrap();
    let error = check(&s(&empty), &request);
    assert!(error.contains("empty"), "{error}");
    // A wrapped simulation without its source, and one whose wrapper does not parse.
    let report = read(Path::new(&simulation));
    let unwrapped = write(&dir.join("unwrapped.json"), &json!({"simulation": report}));
    let error = check(&unwrapped, &request);
    assert!(
        error.contains("of a kind a VPC does not read yet"),
        "{error}"
    );
    let wrapped = write(
        &dir.join("wrapped.json"),
        &json!({"simulation": report, "source": {"qualified": "yes"}}),
    );
    let error = check(&wrapped, &request);
    assert!(
        error.contains("as a simulation with parameter uncertainty"),
        "{error}"
    );
    let error = check(&request, &request);
    assert!(error.contains("as a simulation report"), "{error}");
    let error = check("no/such/simulation.json", &request);
    assert!(error.contains("read no/such/simulation.json"), "{error}");

    // Each request kind is parsed by its schema, and a field it lacks named.
    for (schema, what) in [
        (
            "mantra.categorical-vpc-request/v1alpha1",
            "categorical VPC request",
        ),
        (
            "mantra.survival-vpc-request/v1alpha1",
            "Kaplan-Meier VPC request",
        ),
        (
            "mantra.derived-metric-vpc-request/v1alpha1",
            "derived-metric VPC request",
        ),
        ("mantra.vpc-request/v1alpha1", "VPC request"),
    ] {
        let path = write(
            &dir.join("bad.json"),
            &json!({"schema_version": schema, "interval": 0.9}),
        );
        let error = check(&simulation, &path);
        assert!(
            error.contains(&format!("is not a {what} (`schema_version` {schema})")),
            "{schema}: {error}"
        );
    }
}

fn continuous_request(x: &str, correction: Value) -> Value {
    json!({
        "schema_version": "mantra.vpc-request/v1alpha1",
        "x": {"kind": x},
        "binning": {"kind": "distinct_x", "maximum": 40},
        "quantiles": [0.05, 0.5, 0.95],
        "quantile_type": "type7",
        "interval": 0.9,
        "correction": correction,
        "minimum_records": 1,
        "design_assumptions": "dosing and sampling as recorded",
        "failure_policy": "keep_in_denominator"
    })
}

/// Each time's observed values (every subject), the distinct-x bins of a check of `time`.
fn observed_by_time(events: &Value) -> BTreeMap<String, Vec<f64>> {
    let mut out: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for values in observed_by_subject(events).values() {
        for (t, v) in values {
            out.entry(format!("{t}")).or_default().push(*v);
        }
    }
    out
}

/// Issue #393: an uncorrected check reads no population prediction, so it is accepted on an
/// occasion-, group-, mixture- or model-events plan, and its observed percentiles are those of the
/// records themselves; a corrected check of the same plan is refused naming PRED, and a
/// model-events plan refuses what reads the design's dose times.
#[test]
fn an_uncorrected_check_reads_any_latent_structure_and_a_corrected_one_needs_pred() {
    let dir = scratch("structures");
    let none = continuous_request("time", json!({"kind": "none"}));
    let corrected = continuous_request("time", json!({"kind": "prediction", "lower_bound": 0.0}));
    let (none, corrected) = (
        write(&dir.join("none.json"), &none),
        write(&dir.join("corrected.json"), &corrected),
    );
    let cases = [
        (
            "fixtures/one_compartment_oral_bounded_iov.model.json",
            "fixtures/one_compartment_oral_iov.events.json",
            "occasion-level random effects",
        ),
        (
            "fixtures/one_compartment_iv_bolus_group_only.model.json",
            "fixtures/one_compartment_iv_bolus_group_iov.events.json",
            "group-level random effects",
        ),
        (
            "validation/population_mixture/fixtures/two_class_recovery.model.json",
            BASIC_EVENTS,
            "a population mixture",
        ),
        (
            "validation/model_events/fixtures/rescue.model.json",
            "validation/model_events/fixtures/rescue.events.json",
            "`model_events` rules",
        ),
    ];
    for (k, (model, events, phrase)) in cases.into_iter().enumerate() {
        let sim = simulate(model, events, &dir.join(format!("sim{k}.json")), false, &[]);
        let summary = ok(&[
            "vpc",
            model,
            events,
            "--simulation",
            &sim,
            "--request",
            &none,
        ]);
        assert_eq!(summary["kind"], "vpc", "{model}");
        assert_eq!(summary["replicates"], 10, "{model}");
        assert!(summary.get("model_events").is_none(), "{model}");
        let by_time = observed_by_time(&read(Path::new(events)));
        let mut compared = 0;
        for bin in summary["strata"][0]["bins"].as_array().unwrap() {
            let values = &by_time[&format!("{}", bin["x"].as_f64().unwrap())];
            for (q, p) in [0.05, 0.5, 0.95].iter().enumerate() {
                let observed = bin["observed"][q]["value"].as_f64().unwrap();
                assert!(
                    close(observed, q7(values, *p)),
                    "{model}: {observed} {values:?}"
                );
                compared += 1;
            }
        }
        assert!(compared > 0, "{model}");
        let error = refused(&[
            "vpc",
            model,
            events,
            "--simulation",
            &sim,
            "--request",
            &corrected,
        ]);
        assert!(error.contains(phrase), "{model}: {error}");
        assert!(
            error.contains("reads the population prediction (PRED)"),
            "{error}"
        );
        assert!(
            error.contains("An uncorrected check (`correction: none`) reads no PRED"),
            "{error}"
        );
    }
    // The rescue doses are not in the observed design and fall at another time in each replicate.
    let (model, events, _) = cases[3];
    let sim = s(&dir.join("sim3.json"));
    let after_dose = continuous_request("time_after_dose", json!({"kind": "none"}));
    let mut by_dose = continuous_request("time", json!({"kind": "none"}));
    by_dose["select"] = json!({"doses": {"kind": "last"}});
    for (name, request, phrase) in [
        (
            "after_dose",
            after_dose,
            "`x: time_after_dose` reads the dose times",
        ),
        (
            "by_dose",
            by_dose,
            "a selection by dose number (`select.doses`) reads the dose times",
        ),
    ] {
        let path = write(&dir.join(format!("{name}.json")), &request);
        let error = refused(&[
            "vpc",
            model,
            events,
            "--simulation",
            &sim,
            "--request",
            &path,
        ]);
        assert!(error.contains(phrase), "{error}");
        assert!(
            error.contains("`model_events` rules generate doses"),
            "{error}"
        );
    }
}

/// Issue #394: a `mixed_likelihood` of point masses and discrete distributions (a zero-inflated
/// Poisson) is a count: a categorical check reads it, with the observed counts of the records, and
/// an ordinary VPC points to it. A mixture with a continuous component is refused by the categorical
/// check, naming the component, and compared by quantiles with its atom's fraction (issue #405).
#[test]
fn a_discrete_mixture_is_checked_by_its_categories_and_a_continuous_component_is_named() {
    let dir = scratch("mixtures");
    let model = "validation/mixed_likelihoods/fixtures/zero_inflated_poisson.model.json";
    let events = "validation/mixed_likelihoods/fixtures/zero_inflated_poisson.events.json";
    let sim = simulate(model, events, &dir.join("sim.json"), false, &[]);
    let mut request = categorical_request();
    request["categories"] = json!({"kind": "counts", "maximum": 4});
    let request = write(&dir.join("categorical.json"), &request);
    let summary = ok(&[
        "vpc",
        model,
        events,
        "--simulation",
        &sim,
        "--request",
        &request,
    ]);
    assert_eq!(summary["categories"], json!(["0", "1", "2", "3", ">= 4"]));
    let by_time = observed_by_time(&read(Path::new(events)));
    for bin in summary["strata"][0]["bins"].as_array().unwrap() {
        let values = &by_time[&format!("{}", bin["x"].as_f64().unwrap())];
        let mut counts = [0u64; 5];
        for v in values {
            counts[(*v as usize).min(4)] += 1;
        }
        assert_eq!(bin["observed_counts"], json!(counts));
    }
    let continuous = write(
        &dir.join("continuous.json"),
        &continuous_request("time", json!({"kind": "none"})),
    );
    let error = refused(&[
        "vpc",
        model,
        events,
        "--simulation",
        &sim,
        "--request",
        &continuous,
    ]);
    assert!(
        error.contains("(a mixture of point masses and discrete distributions)")
            && error.contains("needs a categorical check"),
        "{error}"
    );
    // A hurdle of a point mass at zero and a lognormal is not a count.
    let mut hurdle = read(Path::new(model));
    hurdle["scientific_model"]["endpoints"][0]["likelihood"]["components"][0] = json!({
        "kind": "distribution", "family": "lognormal",
        "parameters": {"mu": {"prediction": {}}, "sigma": {"constant": {"value": 0.5}}}
    });
    let hurdle = write(&dir.join("hurdle.model.json"), &hurdle);
    let hurdle_sim = simulate(&hurdle, events, &dir.join("hurdle.sim.json"), false, &[]);
    let error = refused(&[
        "vpc",
        &hurdle,
        events,
        "--simulation",
        &hurdle_sim,
        "--request",
        &request,
    ]);
    assert!(
        error.contains("has a mixed_likelihood likelihood with a continuous component (lognormal)"),
        "{error}"
    );
    // Issue #405: the continuous check compares it by quantiles, and each bin gives the fraction
    // of values at the point mass, observed (counted here from the events) and simulated.
    let summary = ok(&[
        "vpc",
        &hurdle,
        events,
        "--simulation",
        &hurdle_sim,
        "--request",
        &continuous,
    ]);
    assert!(
        summary["notes"].as_array().unwrap().iter().any(|n| n
            .as_str()
            .unwrap()
            .contains("a mixture with a continuous component (lognormal)")),
        "{summary}"
    );
    for bin in summary["strata"][0]["bins"].as_array().unwrap() {
        let values = &by_time[&format!("{}", bin["x"].as_f64().unwrap())];
        let zeros = values.iter().filter(|v| **v == 0.0).count() as f64;
        let fractions = bin["atom_fractions"].as_array().unwrap();
        assert_eq!(fractions.len(), 1, "{bin}");
        assert_eq!(fractions[0]["atom"], json!(0.0));
        assert_eq!(
            fractions[0]["observed"].as_f64().unwrap(),
            zeros / values.len() as f64
        );
        let (lo, hi) = (
            fractions[0]["simulated_lower"].as_f64().unwrap(),
            fractions[0]["simulated_upper"].as_f64().unwrap(),
        );
        assert!((0.0..=1.0).contains(&lo) && lo <= hi && hi <= 1.0, "{bin}");
    }
}

/// Issue #395: `--y-scale log10` declares the y scale's transform and changes no value; the
/// renderer leaves a value at or below zero out and says how many per layer, exactly where the
/// summary has one. A proportion (the censored fraction, a categorical check) takes no log axis.
#[test]
fn a_log_y_axis_is_declared_and_what_it_cannot_place_is_counted() {
    let dir = scratch("log-axis");
    let summaries = Path::new("validation/vpc/reports/summaries");
    // An additive error's 5th percentile can fall below zero: one interval's lower bound does here.
    let mut below = read(&summaries.join("vpc.json"));
    below["strata"][0]["bins"][0]["simulated"][0]["lower"] = json!(-0.01);
    write(&dir.join("below.json"), &below);
    let mut placed = Vec::new();
    for name in ["vpc.json", "pcvpc.json", "stratified.json", "below.json"] {
        let path = if name == "below.json" {
            dir.join(name)
        } else {
            root().join(summaries).join(name)
        };
        let summary = s(&path);
        let linear = ok(&["plot", "vpc", &summary, "--points"]);
        let log = ok(&["plot", "vpc", &summary, "--points", "--y-scale", "log10"]);
        assert_eq!(log["y"]["transform"], "log10", "{name}");
        assert_ne!(linear["y"]["transform"], "log10", "{name}");
        assert_eq!(log["tables"], linear["tables"], "{name}");
        assert_eq!(log["notes"], linear["notes"], "{name}");
        // Whether any drawn y value is at or below zero, read from the summary itself.
        let doc = read(&path);
        let mut nonpositive = false;
        for stratum in doc["strata"].as_array().unwrap() {
            for bin in stratum["bins"].as_array().unwrap() {
                for q in bin["simulated"].as_array().unwrap() {
                    for k in ["lower", "median", "upper"] {
                        nonpositive |= q[k].as_f64().is_some_and(|v| v <= 0.0);
                    }
                }
                for q in bin["observed"].as_array().unwrap() {
                    nonpositive |= q["value"].as_f64().is_some_and(|v| v <= 0.0);
                }
            }
            for p in stratum["points"].as_array().unwrap() {
                nonpositive |= p["value"].as_f64().is_some_and(|v| v <= 0.0);
            }
        }
        let figure = write(&dir.join(format!("log.{name}")), &log);
        let svg = dir.join(format!("{name}.svg"));
        ok(&[
            "plot",
            "render",
            &figure,
            "--format",
            "svg",
            "--output",
            &s(&svg),
        ]);
        let drawn = fs::read_to_string(&svg).unwrap();
        assert_eq!(
            drawn.contains("values not on the log10 y scale"),
            nonpositive,
            "{name}"
        );
        placed.push(nonpositive);
    }
    assert_eq!(placed, [false, false, false, true]);
    let plain = s(&summaries.join("vpc.json"));
    let error = refused(&[
        "plot",
        "vpc",
        &plain,
        "--censored-fraction",
        "--y-scale",
        "log10",
    ]);
    assert!(error.contains("takes no log axis"), "{error}");
    let counts = s(&summaries.join("categorical_counts.json"));
    let error = refused(&["plot", "vpc", &counts, "--y-scale", "log10"]);
    assert!(
        error.contains("mantra.categorical-vpc-summary/v1alpha1"),
        "{error}"
    );
}

/// Issue #405: a FREM model is checked against a FREM simulation, which names its experiment. The
/// conditional experiment compares the response records alone; the joint one also checks each
/// drawn covariate as its own variable (each subject's recorded value, counted here from the
/// events, against the replicates' draws), and refuses a stratum on a covariate it draws. A plain
/// simulation of a FREM model is refused by name.
#[test]
fn a_frem_model_is_checked_against_its_simulation_s_experiment() {
    let dir = scratch("frem");
    let model = "fixtures/frem/one_compartment_oral_frem.model.json";
    let events = "fixtures/frem/one_compartment_oral_frem.events.json";
    let request = write(
        &dir.join("continuous.json"),
        &continuous_request("time", json!({"kind": "none"})),
    );
    let mut sims = BTreeMap::new();
    for experiment in ["conditional", "joint"] {
        let out = dir.join(format!("{experiment}.json"));
        ok_status(&[
            "frem",
            "simulate",
            model,
            events,
            "--experiment",
            experiment,
            "--replicates",
            "20",
            "--seed",
            "405",
            "--output",
            &s(&out),
        ]);
        sims.insert(experiment, s(&out));
    }
    let conditional = ok(&[
        "vpc",
        model,
        events,
        "--simulation",
        &sims["conditional"],
        "--request",
        &request,
    ]);
    assert_eq!(
        conditional["frem"]["experiment"],
        json!("conditional_on_recorded_covariates")
    );
    assert!(conditional["frem"].get("continuous").is_none());
    let joint = ok(&[
        "vpc",
        model,
        events,
        "--simulation",
        &sims["joint"],
        "--request",
        &request,
    ]);
    assert_eq!(joint["frem"]["experiment"], json!("joint"));
    // The same draws from `mantra simulate --experiment` are checked alike (issue #512).
    let plain = dir.join("plain.json");
    ok_status(&[
        "simulate",
        model,
        events,
        "--experiment",
        "joint",
        "--replicates",
        "20",
        "--seed",
        "405",
        "--output",
        &s(&plain),
    ]);
    let checked = ok(&[
        "vpc",
        model,
        events,
        "--simulation",
        &s(&plain),
        "--request",
        &request,
    ]);
    assert_eq!(checked["frem"], joint["frem"]);
    assert_eq!(checked["strata"], joint["strata"]);
    let recorded = read(Path::new(events));
    for check in joint["frem"]["continuous"].as_array().unwrap() {
        let covariate = check["covariate"].as_str().unwrap();
        let values: Vec<f64> = recorded["records"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["kind"] == "covariate_value" && r["covariate"] == covariate)
            .filter_map(|r| r["value"].as_f64())
            .collect();
        assert_eq!(check["observed_subjects"], json!(values.len()));
        for q in check["quantiles"].as_array().unwrap() {
            let p = q["probability"].as_f64().unwrap();
            assert!(
                close(q["observed"].as_f64().unwrap(), q7(&values, p)),
                "{covariate} {q}"
            );
            assert!(q["simulated_lower"].as_f64() <= q["simulated_upper"].as_f64());
        }
    }
    let mut stratified = continuous_request("time", json!({"kind": "none"}));
    stratified["stratify"] = json!({"covariate": "WT", "breaks": [70.0], "missing": "stratum"});
    let stratified = write(&dir.join("stratified.json"), &stratified);
    let error = refused(&[
        "vpc",
        model,
        events,
        "--simulation",
        &sims["joint"],
        "--request",
        &stratified,
    ]);
    assert!(
        error.contains("the stratification reads `WT`, which the joint FREM experiment draws"),
        "{error}"
    );
    ok(&[
        "vpc",
        model,
        events,
        "--simulation",
        &sims["conditional"],
        "--request",
        &stratified,
    ]);
    // A plain simulation says nothing of the covariates: the stored one is the response model
    // run as an ordinary plan.
    let plain = dir.join("plain.json");
    let mut wrapped = read(Path::new(&sims["conditional"]));
    fs::write(
        &plain,
        serde_json::to_vec(&wrapped["simulation"].take()).unwrap(),
    )
    .unwrap();
    let error = refused(&[
        "vpc",
        model,
        events,
        "--simulation",
        &s(&plain),
        "--request",
        &request,
    ]);
    assert!(error.contains("reads a FREM simulation"), "{error}");
}

fn ok_status(args: &[&str]) {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The share of each state over a bin's decoded visits, from a `mantra decode` report's records
/// (an independent route to the observed side: the decode command's own population decoding).
fn decoded_shares(report: &Value, edges: &[f64], viterbi: bool) -> Vec<Vec<f64>> {
    let unit = &report["endpoints"][0];
    let states: Vec<&str> = unit["states"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap())
        .collect();
    let mut sums = vec![vec![0.0; states.len()]; edges.len() - 1];
    let mut counts = vec![0usize; edges.len() - 1];
    for subject in unit["subjects"].as_array().unwrap() {
        for record in subject["records"].as_array().unwrap() {
            let t = record["time"].as_f64().unwrap();
            let b = (0..edges.len() - 1)
                .find(|&b| t >= edges[b] && (t < edges[b + 1] || b == edges.len() - 2))
                .unwrap();
            counts[b] += 1;
            if viterbi {
                let at = states
                    .iter()
                    .position(|s| *s == record["viterbi"].as_str().unwrap())
                    .unwrap();
                sums[b][at] += 1.0;
            } else {
                for (s, p) in record["smoothed"].as_array().unwrap().iter().enumerate() {
                    sums[b][s] += p.as_f64().unwrap();
                }
            }
        }
    }
    sums.into_iter()
        .zip(counts)
        .map(|(row, n)| row.into_iter().map(|v| v / n as f64).collect())
        .collect()
}

fn occupancy_request(comparison: &str, decoding: &str, edges: &[f64]) -> Value {
    json!({
        "schema_version": "mantra.state-occupancy-vpc-request/v1alpha1",
        "comparison": comparison,
        "decoding": decoding,
        "x": {"kind": "time"},
        "binning": {"kind": "edges", "edges": edges, "closed": "left"},
        "quantile_type": "type7",
        "interval": 0.9,
        "minimum_visits": 1,
        "design_assumptions": "weekly visits as recorded",
        "failure_policy": "keep_in_denominator"
    })
}

/// Issue #405: a state-occupancy check decodes the observed records as `mantra decode` does, and
/// each replicate either alike (`decoded_replicates`: here every replicate's events are rebuilt
/// from the simulation and decoded by the decode command) or by its drawn path (`drawn_paths`:
/// the drawn states counted here from the simulation); both sides' shares are summed per bin.
#[test]
fn a_state_occupancy_check_decodes_the_records_and_each_replicate_as_declared() {
    let dir = scratch("occupancy");
    let model = "examples/models/hmm-fev1/model.json";
    let events = "examples/models/hmm-fev1/events.json";
    let edges = [0.0, 10.5, 20.5, 31.0];
    let sim = simulate(model, events, &dir.join("sim.json"), false, &[]);
    let simulation = read(Path::new(&sim));
    let observed_report = ok(&["decode", model, events]);
    let recorded = read(Path::new(events));
    let replicate_events = |rep: u64| -> String {
        let mut doc = recorded.clone();
        for r in doc["records"].as_array_mut().unwrap() {
            if r["kind"] != "observation" {
                continue;
            }
            let drawn = simulation["records"]
                .as_array()
                .unwrap()
                .iter()
                .find(|s| {
                    s["replicate"] == json!(rep)
                        && s["subject"] == r["subject"]
                        && s["source_row"] == r["source_row"]
                })
                .unwrap();
            r["value"] = drawn["simulated_observation"].clone();
        }
        write(&dir.join(format!("replicate-{rep}.events.json")), &doc)
    };
    let replicate_shares: Vec<Vec<Vec<f64>>> = (0..10)
        .map(|rep| {
            let path = replicate_events(rep);
            decoded_shares(&ok(&["decode", model, &path]), &edges, false)
        })
        .collect();
    let decoded = write(
        &dir.join("decoded.json"),
        &occupancy_request("decoded_replicates", "smoothed", &edges),
    );
    let summary = ok(&[
        "vpc",
        model,
        events,
        "--simulation",
        &sim,
        "--request",
        &decoded,
    ]);
    assert_eq!(summary["states"], json!(["remission", "exacerbation"]));
    let observed = decoded_shares(&observed_report, &edges, false);
    for (b, bin) in summary["strata"][0]["bins"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        for (s, share) in bin["shares"].as_array().unwrap().iter().enumerate() {
            assert!(
                close(share["decoded"].as_f64().unwrap(), observed[b][s]),
                "{bin}"
            );
            let reps: Vec<f64> = replicate_shares.iter().map(|r| r[b][s]).collect();
            assert!(
                close(share["median"].as_f64().unwrap(), q7(&reps, 0.5)),
                "{bin}"
            );
            assert!(
                close(share["lower"].as_f64().unwrap(), q7(&reps, 0.05)),
                "{bin}"
            );
            assert!(
                close(share["upper"].as_f64().unwrap(), q7(&reps, 0.95)),
                "{bin}"
            );
        }
    }
    // Drawn paths: each replicate's share of its records' drawn states.
    let drawn = write(
        &dir.join("drawn.json"),
        &occupancy_request("drawn_paths", "viterbi", &edges),
    );
    let summary = ok(&[
        "vpc",
        model,
        events,
        "--simulation",
        &sim,
        "--request",
        &drawn,
    ]);
    let observed = decoded_shares(&observed_report, &edges, true);
    let mut drawn_shares = vec![vec![vec![0.0; 2]; 3]; 10];
    let mut drawn_counts = vec![vec![0usize; 3]; 10];
    for r in simulation["records"].as_array().unwrap() {
        let t = r["time"].as_f64().unwrap();
        let Some(b) = (0..3).find(|&b| t >= edges[b] && (t < edges[b + 1] || b == 2)) else {
            continue;
        };
        let rep = r["replicate"].as_u64().unwrap() as usize;
        let s = usize::from(r["hidden_state"] == "exacerbation");
        drawn_shares[rep][b][s] += 1.0;
        drawn_counts[rep][b] += 1;
    }
    for (b, bin) in summary["strata"][0]["bins"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        for (s, share) in bin["shares"].as_array().unwrap().iter().enumerate() {
            assert!(
                close(share["decoded"].as_f64().unwrap(), observed[b][s]),
                "{bin}"
            );
            let reps: Vec<f64> = (0..10)
                .map(|rep| drawn_shares[rep][b][s] / drawn_counts[rep][b] as f64)
                .collect();
            assert!(
                close(share["median"].as_f64().unwrap(), q7(&reps, 0.5)),
                "{bin}"
            );
        }
    }
    assert!(summary["notes"].as_array().unwrap().iter().any(|n| n
        .as_str()
        .unwrap()
        .contains("differ even where the model is right")));
    // A binless request and an unknown chain are refused by name.
    let mut binless = occupancy_request("drawn_paths", "viterbi", &edges);
    binless["binning"] = json!({"kind": "binless", "method": {"kind": "kernel_quantile",
        "bandwidth": {"kind": "silverman"}}, "grid_points": 10});
    let binless = write(&dir.join("binless.json"), &binless);
    let error = refused(&[
        "vpc",
        model,
        events,
        "--simulation",
        &sim,
        "--request",
        &binless,
    ]);
    assert!(
        error.contains("a state-occupancy check bins its visits"),
        "{error}"
    );
    let mut unknown = occupancy_request("drawn_paths", "viterbi", &edges);
    unknown["chain"] = json!("NOPE");
    let unknown = write(&dir.join("unknown.json"), &unknown);
    let error = refused(&[
        "vpc",
        model,
        events,
        "--simulation",
        &sim,
        "--request",
        &unknown,
    ]);
    assert!(
        error.contains("`NOPE` is not a hidden-Markov chain of the model (FEV1)"),
        "{error}"
    );
}

/// Issue #405: a shared chain's visit is its members' records at one time, counted once.
#[test]
fn a_shared_chain_s_visit_is_counted_once() {
    let dir = scratch("occupancy-shared");
    let model = "examples/models/hmm-fev1-pro-bivariate/model.json";
    let events = "examples/models/hmm-fev1-pro-bivariate/events.json";
    let sim = simulate(model, events, &dir.join("sim.json"), false, &[]);
    let request = write(
        &dir.join("request.json"),
        &occupancy_request("drawn_paths", "smoothed", &[0.0, 15.5, 31.0]),
    );
    let summary = ok(&[
        "vpc",
        model,
        events,
        "--simulation",
        &sim,
        "--request",
        &request,
    ]);
    assert_eq!(summary["chain"], json!("copd"));
    assert_eq!(summary["members"], json!(["FEV1", "PRO"]));
    let mut visits = std::collections::BTreeSet::new();
    let mut records = 0usize;
    for r in read(Path::new(events))["records"].as_array().unwrap() {
        if r["kind"] == "observation" {
            records += 1;
            visits.insert((
                r["subject"].as_str().unwrap().to_string(),
                r["time"].as_f64().unwrap().to_bits(),
            ));
        }
    }
    let counted: u64 = summary["strata"][0]["bins"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b["visits"].as_u64().unwrap())
        .sum();
    assert!(records > visits.len());
    assert_eq!(counted as usize, visits.len());
}

const HMM: &str = "examples/models/hmm-fev1";

/// A state-occupancy check of a simulation bundle names the bundle, is drawn as shares of visits
/// with the decoded state as its panels, refuses a reference dataset and a continuous VPC's flags
/// by name, and is no continuous summary to pair with.
#[test]
fn a_state_occupancy_check_of_a_bundle_is_written_drawn_and_refused_where_it_does_not_apply() {
    let dir = scratch("occupancy-bundle");
    let (model, events) = (format!("{HMM}/model.json"), format!("{HMM}/events.json"));
    let request = format!("{HMM}/occupancy-request.json");
    let output = mantra(&[
        "simulate",
        &model,
        &events,
        "--replicates",
        "3",
        "--seed",
        "405",
        "--bundle",
        &s(&dir.join("sim.bundle")),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let bundle = s(&dir.join("sim.bundle"));
    let manifest = read(&dir.join("sim.bundle/manifest.json"));
    let out = dir.join("occupancy.json");
    ok(&[
        "vpc",
        &model,
        &events,
        "--simulation",
        &bundle,
        "--request",
        &request,
        "--output",
        &s(&out),
    ]);
    let summary = read(&out);
    assert_eq!(
        summary["schema_version"],
        "mantra.state-occupancy-vpc-summary/v1alpha1"
    );
    assert_eq!(
        summary["sources"]["simulation_bundle"],
        manifest["bundle_id"]
    );
    assert_eq!(summary["replicates"], 3);
    let error = refused(&[
        "vpc",
        &model,
        &events,
        "--simulation",
        &bundle,
        "--request",
        &request,
        "--reference-events",
        &events,
    ]);
    assert!(
        error.contains("a reference dataset corrects a continuous VPC only"),
        "{error}"
    );

    // Drawn: each decoded share is a row's observed value, the panels the chain's states.
    let figure = ok(&["plot", "vpc", &s(&out), "--layout", "overlay"]);
    assert_eq!(figure["analysis"], "state_occupancy_vpc");
    assert_eq!(
        figure["title"],
        format!(
            "State-occupancy VPC · {}",
            summary["chain"].as_str().unwrap()
        )
    );
    assert_eq!(figure["provenance"]["sources"][0]["kind"], "vpc_summary");
    let mut shares = Vec::new();
    for bin in summary["strata"][0]["bins"].as_array().unwrap() {
        for share in bin["shares"].as_array().unwrap() {
            shares.push(share["decoded"].clone());
        }
    }
    let table = figure["tables"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["id"] == "proportions")
        .unwrap();
    let observed = table["columns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "observed")
        .unwrap();
    assert_eq!(observed["values"]["data"], Value::Array(shares));
    let layer_names: Vec<&str> = figure["layers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l["name"].as_str().unwrap())
        .collect();
    assert_eq!(layer_names[0], "decoded, each replicate");
    assert_eq!(layer_names[2], "decoded from the data");
    for flag in [
        &["--points"][..],
        &["--censored-fraction"],
        &["--unit", "L"],
    ] {
        let mut args = vec!["plot", "vpc", out.to_str().unwrap()];
        args.extend_from_slice(flag);
        let error = refused(&args);
        assert!(
            error.contains(
                "--points, --censored-fraction and --unit draw a continuous VPC; this summary is \
                 mantra.state-occupancy-vpc-summary/v1alpha1"
            ),
            "{flag:?}: {error}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

/// Each subject's largest value among its own simulations, and the median over subjects.
fn comparison_request() -> Value {
    json!({
        "schema_version": "mantra.derived-metric-vpc-request/v1alpha3",
        "derived": [{"endpoint": "DV", "interpolation": "linear_trapezoid", "metrics": [
            {"id": "cmax", "kind": "maximum"}]}],
        "views": [
            {"kind": "distribution", "name": "cmax", "metric": "cmax", "quantiles": [0.5]},
            {"kind": "comparison", "name": "ranks", "metric": "cmax", "minimum_subjects": 1,
             "statistics": [{"kind": "quantile", "probability": 0.5}]}],
        "quantile_type": "type7", "interval": 0.9,
        "design_assumptions": "visits as recorded", "failure_policy": "keep_in_denominator"
    })
}

/// Issue #486: the comparison view through the command, each subject's percentile recomputed here
/// from the simulation file's own records, and its two figures.
#[test]
fn a_comparison_ranks_each_subject_in_its_own_simulations_and_draws_both_figures() {
    let dir = scratch("comparison");
    let simulation = simulate(BASIC_MODEL, BASIC_EVENTS, &dir.join("sim.json"), false, &[]);
    let request = write(&dir.join("request.json"), &comparison_request());
    let summary = ok(&[
        "vpc",
        BASIC_MODEL,
        BASIC_EVENTS,
        "--simulation",
        &simulation,
        "--request",
        &request,
    ]);
    assert_eq!(
        summary["schema_version"],
        "mantra.derived-metric-vpc-summary/v1alpha2"
    );
    let mut maxima: BTreeMap<(String, u64), f64> = BTreeMap::new();
    for r in read(Path::new(&simulation))["records"].as_array().unwrap() {
        if let Some(y) = r["simulated_observation"].as_f64() {
            let key = (
                r["subject"].as_str().unwrap().to_string(),
                r["replicate"].as_u64().unwrap(),
            );
            let m = maxima.entry(key).or_insert(f64::MIN);
            *m = m.max(y);
        }
    }
    let observed = observed_by_subject(&read(Path::new(BASIC_EVENTS)));
    let stratum = &summary["views"][1]["strata"][0];
    let subjects = stratum["subjects"].as_array().unwrap();
    assert_eq!(subjects.len(), observed.len());
    for u in subjects {
        let id = u["subject"].as_str().unwrap();
        let own = observed[id]
            .iter()
            .map(|(_, y)| *y)
            .fold(f64::MIN, f64::max);
        let simulated: Vec<f64> = maxima
            .iter()
            .filter(|((s, _), _)| s == id)
            .map(|(_, m)| *m)
            .collect();
        let below = simulated.iter().filter(|m| **m < own).count() as f64;
        let tied = simulated.iter().filter(|m| **m == own).count() as f64;
        assert!(
            close(
                u["placed"]["percentile"].as_f64().unwrap(),
                (below + tied / 2.0) / simulated.len() as f64
            ),
            "{u}"
        );
    }

    let out = write(&dir.join("summary.json"), &summary);
    let statistics = ok(&["plot", "vpc", &out, "--view", "ranks"]);
    let percentiles = ok(&["plot", "vpc", &out, "--view", "ranks", "--percentiles"]);
    assert_ne!(statistics["title"], percentiles["title"]);
    let error = refused(&["plot", "vpc", &out, "--view", "cmax", "--percentiles"]);
    assert!(
        error.contains("only a comparison view has percentiles"),
        "{error}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// A check of a simulation whose replicates draw their parameters says so in its notes: from a
/// qualified or an unqualified uncertainty report, or a posterior sample (thinned, of the sampled
/// subjects); and a continuous summary is paired only with another continuous summary.
#[test]
fn a_check_names_where_its_replicates_take_their_parameters() {
    let dir = scratch("parameters");
    let (model, events) = (
        format!("{FIT}/model/package.json"),
        format!("{FIT}/events.json"),
    );
    let fitted = simulate(
        &model,
        &events,
        &dir.join("fitted.json"),
        false,
        &["--fit", FIT],
    );
    let report = read(Path::new(&fitted));
    let request = write(
        &dir.join("request.json"),
        &continuous_request("time", json!({"kind": "none"})),
    );
    let check = |simulation: &str| -> Value {
        ok(&[
            "vpc",
            &model,
            &events,
            "--fit",
            FIT,
            "--simulation",
            simulation,
            "--request",
            &request,
        ])
    };
    let label = |summary: &Value| summary["notes"].as_array().unwrap().last().unwrap().clone();
    // The fitted model's replicates wrapped as a simulation with parameter uncertainty, from a
    // qualified report and from an unqualified one.
    let wrapped = |qualified: bool| -> String {
        write(
            &dir.join(format!("uncertain-{qualified}.json")),
            &json!({
                "schema_version": "mantra.simulation-report-with-parameter-uncertainty/v1alpha2",
                "source": {
                    "report_schema_version": "mantra.parameter-uncertainty-report/v1alpha1",
                    "provider": "geometry",
                    "metric_operator": "full_observed_laplace_hessian",
                    "draw_construction": "affine",
                    "qualified": qualified,
                    "accepted_unqualified": !qualified,
                    "source_model_hash": report["model_hash"],
                    "fitted_model_hash": report["model_hash"],
                },
                "consumed_draws": [],
                "simulation": report,
            }),
        )
    };
    let fixed = check(&fitted);
    assert_eq!(
        label(&fixed),
        "fixed-estimate check: every replicate simulates the fitted estimates"
    );
    let summary = check(&wrapped(true));
    assert_eq!(
        label(&summary),
        "with parameter uncertainty: each replicate draws the parameters from a qualified uncertainty report"
    );
    let other = check(&wrapped(false));
    assert_eq!(
        label(&other),
        "with parameter uncertainty from an unqualified uncertainty report, accepted by the simulation"
    );
    // The label is the only difference: the replicates are the same.
    assert_eq!(summary["strata"], fixed["strata"]);
    assert_eq!(other["strata"], fixed["strata"]);

    let posterior = write(
        &dir.join("posterior.json"),
        &json!({
            "schema_version": "mantra.posterior-predictive/v1alpha1",
            "source": {
                "objective": "BayesianJointContinuous",
                "optimizer": "nuts",
                "qualified": true,
                "population_prior_digest": "0",
                "draws_sha256": "0",
                "draws_rows": 30,
                "request": {"subjects": "sampled", "thin": 3},
            },
            "natural_parameters": [],
            "replicate_draws": [],
            "simulation": report,
        }),
    );
    assert_eq!(
        label(&check(&posterior)),
        "posterior predictive check: each replicate simulates one draw of a qualified nuts sample \
         (one in 3 retained draws of each chain), of the sampled subjects at their drawn effects"
    );

    // Issue #486: a comparison of each subject with its own simulations reads every source by the
    // same route, so each is labelled alike and only the label differs.
    let ranks = write(&dir.join("ranks.json"), &comparison_request());
    let compared = |simulation: &str| -> Value {
        ok(&[
            "vpc",
            &model,
            &events,
            "--fit",
            FIT,
            "--simulation",
            simulation,
            "--request",
            &ranks,
        ])
    };
    let of_fixed = compared(&fitted);
    for (simulation, words) in [
        (wrapped(true), "from a qualified uncertainty report"),
        (wrapped(false), "from an unqualified uncertainty report"),
        (posterior.clone(), "posterior predictive check: "),
    ] {
        let of_source = compared(&simulation);
        assert_eq!(of_source["views"], of_fixed["views"]);
        let notes = of_source["notes"].as_array().unwrap();
        assert!(
            notes.iter().any(|n| n.as_str().unwrap().contains(words)),
            "{words}: {notes:?}"
        );
    }

    // A pair is two continuous summaries, and takes no censored fraction.
    let continuous = dir.join("continuous.json");
    write(&continuous, &summary);
    let occupancy = "validation/vpc/reports/summaries/occupancy_decoded_viterbi.json";
    let error = refused(&[
        "plot",
        "vpc",
        &s(&continuous),
        "--against",
        occupancy,
        "--labels",
        "a,b",
    ]);
    assert!(
        error.contains(&format!(
            "{occupancy} is not a continuous VPC summary (a matched pair is drawn for a continuous check)"
        )),
        "{error}"
    );
    let error = refused(&[
        "plot",
        "vpc",
        &s(&continuous),
        "--against",
        &s(&continuous),
        "--labels",
        "a,b",
        "--censored-fraction",
    ]);
    assert!(
        error.contains("--against draws the check's percentiles; it takes no --censored-fraction"),
        "{error}"
    );
    let _ = fs::remove_dir_all(&dir);
}
