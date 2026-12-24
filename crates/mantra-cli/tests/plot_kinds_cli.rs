//! Every `mantra plot` kind the other plot tests leave out, end to end through the binary (issue
//! #87, `docs/plotting.md`): each figure is read back and held to the artifact it was built from
//! (the diagnostics' shrinkage, the simulation's pooled quantiles, a dose ratio of a linear model),
//! the renderer's record to the bytes it wrote, and every refusal to the argument it names.
//!
//! Inputs are the frozen plotting fixtures (`validation/plotting/fixtures`, frozen so that nothing
//! `just validation` rewrites is read here), the basic and canonical fixtures, and artifacts made
//! in a temporary directory.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BUNDLE: &str = "validation/plotting/fixtures/golden_bundle";
const SIMULATION: &str = "validation/plotting/fixtures/oral_simulation_replicates.json";
const FIGURE: &str = "validation/plotting/fixtures/timeline.figure.json";
const STORE: &str = "validation/project/fixtures/store";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-plot-kinds-{label}-{}", std::process::id()));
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

fn table<'a>(figure: &'a Value, id: &str) -> &'a Value {
    figure["tables"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["id"] == id)
        .unwrap_or_else(|| panic!("no table {id} in {}", figure["title"]))
}

fn column<'a>(figure: &'a Value, id: &str, name: &str) -> &'a Value {
    let t = table(figure, id);
    &t["columns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no column {name} in table {id}"))["values"]
}

fn numbers(figure: &Value, id: &str, name: &str) -> Vec<f64> {
    column(figure, id, name)["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap_or(f64::NAN))
        .collect()
}

fn strings(figure: &Value, id: &str, name: &str) -> Vec<String> {
    let values = column(figure, id, name);
    let data = values.get("data").or_else(|| values.get("levels")).unwrap();
    data.as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

/// A figure with no note omits the member.
fn notes(figure: &Value) -> Vec<String> {
    figure["notes"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|n| {
            n.get("text")
                .and_then(Value::as_str)
                .or_else(|| n.as_str())
                .unwrap()
                .to_string()
        })
        .collect()
}

fn sources(figure: &Value) -> Vec<String> {
    figure["provenance"]["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["kind"].as_str().unwrap().to_string())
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

#[test]
fn the_diagnostics_kinds_draw_the_reports_own_numbers() {
    let diagnostics = read(Path::new(&format!("{BUNDLE}/diagnostics.json")));
    let manifest = read(Path::new(&format!("{BUNDLE}/manifest.json")));
    let bundle_id = manifest["bundle_id"].as_str().unwrap();

    // Shrinkage: one bar per effect, its height the report's SD shrinkage in percent.
    let shrinkage = ok(&["plot", "shrinkage", BUNDLE]);
    assert_eq!(shrinkage["analysis"], "eta_shrinkage");
    let expected: Vec<(String, f64)> = diagnostics["eta_shrinkage"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            (
                e["name"].as_str().unwrap().to_string(),
                e["sd_shrinkage_percent"].as_f64().unwrap(),
            )
        })
        .collect();
    let names = strings(&shrinkage, "t0", "x");
    let heights = numbers(&shrinkage, "t0", "y");
    assert_eq!(names.len(), expected.len());
    for ((name, height), (want_name, want)) in names.iter().zip(&heights).zip(&expected) {
        assert_eq!(name, want_name);
        assert!(close(*height, *want), "{name}: {height} against {want}");
    }
    assert_eq!(shrinkage["provenance"]["bundle_id"], bundle_id);
    assert_eq!(sources(&shrinkage), ["run_bundle:population_diagnostics"]);
    assert!(
        notes(&shrinkage)
            .iter()
            .any(|n| n.starts_with("epsilon SD shrinkage")),
        "{:?}",
        notes(&shrinkage)
    );

    // A residual against the population prediction, overlaid.
    let residuals = ok(&[
        "plot",
        "residuals",
        BUNDLE,
        "--kind",
        "cwres",
        "--against",
        "prediction",
        "--layout",
        "overlay",
    ]);
    assert_eq!(residuals["title"], "CWRES vs population prediction");
    assert_eq!(residuals["analysis"], "residuals");

    // The histogram and the QQ of one subject's residuals.
    let histogram = ok(&[
        "plot",
        "residual-histogram",
        BUNDLE,
        "--kind",
        "iwres",
        "--subject",
        "simple-02",
    ]);
    assert_eq!(histogram["title"], "IWRES distribution");
    assert_eq!(histogram["provenance"]["model_id"], diagnostics["model_id"]);
    assert!(notes(&histogram)[0].starts_with("observed records only"));
    let qq = ok(&[
        "plot",
        "residual-qq",
        BUNDLE,
        "--kind",
        "cwres",
        "--subject",
        "simple-01",
    ]);
    assert_eq!(qq["title"], "Normal QQ of CWRES");
    assert_eq!(qq["analysis"], "residual_qq");
    // The golden fit's diagnostics hold no NPDE: a QQ of nothing is refused, not drawn empty.
    assert!(refused(&["plot", "residual-qq", BUNDLE, "--kind", "npde"])
        .contains("a QQ plot of no finite values"));
    for kind in ["residuals", "residual-histogram", "residual-qq"] {
        let error = refused(&["plot", kind, BUNDLE, "--kind", "bogus"]);
        assert!(
            error.contains("unknown residual `bogus`"),
            "{kind}: {error}"
        );
        assert!(error.contains("cwres, npde, iwres"), "{kind}: {error}");
    }
    // A bundle that holds no diagnostics report is refused by the artifact it lacks.
    let error = refused(&[
        "plot",
        "shrinkage",
        "validation/plotting/fixtures/cl_held.bundle",
    ]);
    assert!(
        error.contains("diagnostics") || error.contains("not a valid run bundle"),
        "{error}"
    );
}

#[test]
fn the_random_effect_views_check_their_arguments_and_read_a_declared_covariate() {
    let dir = scratch("effects");
    let diagnostics = dir.join("covariate.diagnostics.json");
    let events = "validation/basic/fixtures/simple_covariate.events.json";
    let output = mantra(&[
        "diagnostics",
        "validation/basic/fixtures/simple_covariate.model.json",
        events,
        "--output",
        &s(&diagnostics),
    ]);
    assert!(output.status.success());
    let report: Value = serde_json::from_slice(&fs::read(&diagnostics).unwrap()).unwrap();
    let d = s(&diagnostics);

    let figure = ok(&[
        "plot",
        "random-effects",
        &d,
        "--view",
        "covariate",
        "--covariate",
        "WT",
        "--events",
        events,
    ]);
    assert_eq!(figure["title"], "eta estimates against WT");
    assert_eq!(figure["analysis"], "random_effect_covariate");
    // The diagnostics report and the event document are both named, and the events fingerprinted.
    assert_eq!(sources(&figure), ["population_diagnostics", "events"]);
    assert!(figure["provenance"]["events_fingerprint"].is_string());
    let subjects = report["subjects"].as_array().unwrap().len();
    assert!(
        notes(&figure)
            .iter()
            .any(|n| n.starts_with(&format!("ETA_CL: n = {subjects};"))),
        "{:?}",
        notes(&figure)
    );
    // Without --events the covariate is looked for in the diagnostics file, which is no event
    // document.
    let error = refused(&[
        "plot",
        "random-effects",
        &d,
        "--view",
        "covariate",
        "--covariate",
        "WT",
    ]);
    assert!(
        error.contains("unsupported events schema version mantra.diagnostics-report"),
        "{error}"
    );
    // A covariate the events do not declare.
    let error = refused(&[
        "plot",
        "random-effects",
        BUNDLE,
        "--view",
        "covariate",
        "--covariate",
        "WT",
    ]);
    assert!(
        error.contains("the events declare no covariate `WT`"),
        "{error}"
    );

    // At most one panel: the rest are counted by name.
    let one = ok(&[
        "plot",
        "random-effects",
        BUNDLE,
        "--standardized",
        "--layout",
        "overlay",
        "--max-panels",
        "1",
    ]);
    assert!(
        notes(&one)
            .iter()
            .any(|n| n == "2 more effects not drawn (at most 1 panels): ETA_V, ETA_KA"),
        "{:?}",
        notes(&one)
    );
    let qq = ok(&["plot", "random-effects", BUNDLE, "--view", "qq"]);
    assert_eq!(qq["analysis"], "random_effect_qq");
    assert_eq!(qq["tables"].as_array().unwrap().len(), 3);

    for (args, phrase) in [
        (vec!["--max-panels", "0"], "--max-panels: at least one"),
        (vec!["--covariate", "WT"], "that view needs one"),
        (
            vec!["--events", events],
            "--events is read by `--view covariate` only",
        ),
        (vec!["--view", "covariate"], "that view needs one"),
    ] {
        let mut full = vec!["plot", "random-effects", BUNDLE];
        full.extend(args);
        let error = refused(&full);
        assert!(error.contains(phrase), "{full:?}: {error}");
    }
}

#[test]
fn the_simulation_kinds_draw_the_replicates_and_their_pooled_quantiles() {
    let report = read(Path::new(SIMULATION));
    let records = report["records"].as_array().unwrap();

    // The envelope's median and band at each time are the type-7 quantiles of every simulated
    // value at that time, pooled over subjects and replicates.
    let envelope = ok(&[
        "plot",
        "envelope",
        SIMULATION,
        "--lower",
        "0.1",
        "--upper",
        "0.9",
        "--minimum",
        "10",
    ]);
    assert_eq!(envelope["title"], "Simulated envelope by time");
    let times = numbers(&envelope, "t1", "x");
    let medians = numbers(&envelope, "t1", "y");
    let lower = numbers(&envelope, "t0", "ymin");
    let upper = numbers(&envelope, "t0", "ymax");
    assert!(!times.is_empty());
    for (i, t) in times.iter().enumerate() {
        let pooled: Vec<f64> = records
            .iter()
            .filter(|r| r["time"].as_f64() == Some(*t))
            .filter_map(|r| r["simulated_observation"].as_f64())
            .collect();
        assert!(pooled.len() >= 10, "time {t}");
        assert!(close(medians[i], q7(&pooled, 0.5)), "median at {t}");
        assert!(close(lower[i], q7(&pooled, 0.1)), "lower at {t}");
        assert!(close(upper[i], q7(&pooled, 0.9)), "upper at {t}");
    }
    let absent = records
        .iter()
        .filter(|r| r["simulated_observation"].is_null())
        .count();
    assert!(
        notes(&envelope)
            .iter()
            .any(|n| n.starts_with(&format!("{absent} records have no simulated value"))),
        "{:?}",
        notes(&envelope)
    );
    let error = refused(&[
        "plot", "envelope", SIMULATION, "--lower", "0.9", "--upper", "0.1",
    ]);
    assert!(
        error.contains("are not probabilities with lower < upper"),
        "{error}"
    );

    // One subject's replicate: its simulated values, in record order.
    let one = ok(&[
        "plot",
        "simulation",
        SIMULATION,
        "--subject",
        "subject-1",
        "--replicate",
        "2",
        "--layout",
        "overlay",
    ]);
    assert_eq!(
        one["title"],
        "Simulated observations (subject subject-1, replicate 2)"
    );
    let all = ok(&["plot", "simulation", SIMULATION, "--replicate", "0"]);
    assert!(notes(&all)
        .iter()
        .any(|n| n == "select a subject and a replicate to draw the prediction"));
    assert_eq!(sources(&all), ["simulation_report"]);

    // The first three subject-replicate trajectories, the rest counted.
    let replicates = records
        .iter()
        .filter(|r| r["subject"] == "subject-2")
        .map(|r| r["replicate"].as_u64().unwrap())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let trajectories = ok(&[
        "plot",
        "trajectories",
        SIMULATION,
        "--subject",
        "subject-2",
        "--limit",
        "3",
    ]);
    assert_eq!(trajectories["analysis"], "simulated_trajectories");
    assert!(
        notes(&trajectories).iter().any(|n| n
            == &format!(
            "3 of {replicates} subject-replicate trajectories drawn (the first in replicate order)"
        )),
        "{:?}",
        notes(&trajectories)
    );

    // A fit's bundle holds no simulation.
    let error = refused(&["plot", "simulation", BUNDLE]);
    assert!(
        error.contains(
            "holds no simulation report (an artifact of kind simulation_report or parameter_uncertainty_simulation_report)"
        ),
        "{error}"
    );
    let error = refused(&[
        "plot",
        "trajectories",
        "fixtures/one_compartment_oral.events.json",
    ]);
    assert!(error.contains("is not a simulation report"), "{error}");
}

#[test]
fn a_simulation_with_parameter_uncertainty_is_drawn_from_its_wrapped_report() {
    // Issue #469: the report `simulate --parameter-uncertainty-report` writes wraps a simulation
    // report; the builders draw that, name the source by its own kind and say so in a note.
    const WRAPPED: &str =
        "validation/simulation/reports/oral_simulation_parameter_uncertainty.json";
    let dir = scratch("uncertainty_simulation");
    let inner = dir.join("inner.json");
    let wrapped = read(&root().join(WRAPPED));
    fs::write(&inner, serde_json::to_vec(&wrapped["simulation"]).unwrap()).unwrap();
    let note = "each replicate simulates its own parameter draw from";
    for kind in ["envelope", "trajectories", "simulation"] {
        let drawn = ok(&["plot", kind, WRAPPED]);
        let plain = ok(&["plot", kind, &s(&inner)]);
        // The same tables as the wrapped simulation report drawn alone.
        assert_eq!(drawn["tables"], plain["tables"], "{kind}");
        assert!(
            notes(&drawn).iter().any(|n| n.starts_with(note)),
            "{kind}: {:?}",
            notes(&drawn)
        );
        assert!(!notes(&plain).iter().any(|n| n.starts_with(note)), "{kind}");
        assert_eq!(
            sources(&drawn),
            ["parameter_uncertainty_simulation_report"],
            "{kind}"
        );
        assert_eq!(sources(&plain), ["simulation_report"], "{kind}");
    }
}

#[test]
fn a_ridgeline_rebases_each_window_and_refuses_a_window_without_a_source() {
    let dir = scratch("ridgeline");
    let grid = dir.join("q12h_grid.json");
    let output = mantra(&[
        "simulate",
        "validation/basic/fixtures/simple_truth.model.json",
        "validation/plotting/fixtures/q12h.events.json",
        "--replicates",
        "5",
        "--seed",
        "87",
        "--sample-grid",
        "0:36:1",
        "--output",
        &s(&grid),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let g = s(&grid);
    let first = format!("first dose={g}");
    let second = format!("second dose={g}");
    let figure = ok(&[
        "plot",
        "ridgeline",
        "--source",
        &first,
        "--source",
        &second,
        "--window",
        "first dose=0:12",
        "--window",
        "second dose=12:24",
        "--values",
        "predictions",
        "--log",
        "--shared-heights",
        "--fill",
        "translucent",
        "--layout",
        "panels",
        "--points",
        "32",
        "--time-unit",
        "h",
        "--unit",
        "mg/L",
    ]);
    assert_eq!(figure["title"], "Simulated distribution over time");
    assert_eq!(figure["analysis"], "time_ridgeline");
    assert_eq!(sources(&figure), ["simulation_report", "simulation_report"]);
    let text = notes(&figure);
    assert!(
        text.iter()
            .any(|n| n.contains("every ridge on one density scale")),
        "{text:?}"
    );
    assert!(
        text.iter().any(|n| n.contains("not on the log scale")),
        "{text:?}"
    );

    for (args, phrase) in [
        (
            vec!["--source", first.as_str(), "--window", "other=0:12"],
            "the window for `other` names no --source",
        ),
        (
            vec!["--source", first.as_str(), "--window", "first dose=5:1"],
            "the window `first dose=5:1` is empty",
        ),
        (
            vec!["--source", first.as_str(), "--window", "first dose=5"],
            "is not LABEL=START:END",
        ),
        (vec!["--source", "first"], "`first` is not LABEL=PATH"),
    ] {
        let mut full = vec!["plot", "ridgeline"];
        full.extend(args);
        let error = refused(&full);
        assert!(error.contains(phrase), "{full:?}: {error}");
    }
}

#[test]
fn an_exposure_forest_puts_a_doubled_dose_at_twice_the_reference() {
    let dir = scratch("exposure");
    let mut events: Value = read(Path::new("fixtures/one_compartment_oral.events.json"));
    for record in events["records"].as_array_mut().unwrap() {
        if record["kind"] == "dose" {
            let amount = record["amount"].as_f64().unwrap();
            record["amount"] = Value::from(2.0 * amount);
        }
    }
    let doubled = dir.join("doubled.events.json");
    fs::write(&doubled, serde_json::to_vec(&events).unwrap()).unwrap();
    let request = "validation/derived_metrics/fixtures/oral_continuous.derived-metric-request.json";
    let base = dir.join("base.metrics.json");
    let double = dir.join("double.metrics.json");
    for (scenario, out) in [
        (
            "fixtures/one_compartment_oral.events.json".to_string(),
            &base,
        ),
        (s(&doubled), &double),
    ] {
        let output = mantra(&[
            "metrics",
            "fixtures/one_compartment_oral.model.json",
            &scenario,
            request,
            "--output",
            &s(out),
        ]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let base_source = format!("base={}", s(&base));
    let double_source = format!("double={}", s(&double));
    let figure = ok(&[
        "plot",
        "exposure-forest",
        "--source",
        &base_source,
        "--source",
        &double_source,
        "--reference",
        "base",
        "--metric",
        "auc_0_24",
        "--metric",
        "cmax",
        "--band",
        "0.8:1.25",
        "--band-label",
        "bioequivalence",
    ]);
    assert_eq!(figure["title"], "Exposure by scenario");
    assert_eq!(
        sources(&figure),
        ["derived_metric_report", "derived_metric_report"]
    );
    assert!(notes(&figure)
        .iter()
        .any(|n| n == "shaded: equivalence band (0.8 to 1.25)" || n.contains("bioequivalence")));
    // The model is linear in the dose: every realisation of the doubled scenario is twice the
    // reference, so the median ratio and both ends of its interval are 2, and the reference's 1.
    for id in ["s0_0", "s1_0"] {
        assert_eq!(strings(&figure, id, "row"), ["base", "double"]);
        for name in ["estimate", "lower", "upper"] {
            let values = numbers(&figure, id, name);
            assert!((values[0] - 1.0).abs() < 1e-12, "{id} {name} {values:?}");
            assert!((values[1] - 2.0).abs() < 1e-9, "{id} {name} {values:?}");
        }
    }
    // Three metrics, a panel each, with half-eyes.
    let panels = ok(&[
        "plot",
        "exposure-forest",
        "--source",
        &base_source,
        "--source",
        &double_source,
        "--reference",
        "base",
        "--metric",
        "auc_0_24",
        "--metric",
        "cmax",
        "--metric",
        "tmax",
        "--half-eye",
        "--layout",
        "panels",
        "--level",
        "0.5",
    ]);
    assert!(panels["tables"].as_array().unwrap().len() >= 3);
    // Without --metric every metric of the reference's request is drawn, and one the reports
    // cannot value is refused by name rather than left out.
    let error = refused(&[
        "plot",
        "exposure-forest",
        "--source",
        &base_source,
        "--reference",
        "base",
    ]);
    assert!(error.contains("`base` has no value of `"), "{error}");

    for (args, phrase) in [
        (vec!["--paired"], "are not from one seed"),
        (vec!["--band", "0.8"], "--band `0.8` is not FROM:TO"),
    ] {
        let mut full = vec![
            "plot",
            "exposure-forest",
            "--source",
            &base_source,
            "--source",
            &double_source,
            "--reference",
            "base",
            "--metric",
            "cmax",
        ];
        full.extend(args);
        let error = refused(&full);
        assert!(error.contains(phrase), "{full:?}: {error}");
    }
    let error = refused(&[
        "plot",
        "exposure-forest",
        "--source",
        "base",
        "--reference",
        "base",
    ]);
    assert!(error.contains("`base` is not LABEL=PATH"), "{error}");
    let error = refused(&[
        "plot",
        "exposure-forest",
        "--source",
        &format!("base={SIMULATION}"),
        "--reference",
        "base",
    ]);
    assert!(error.contains("is not a derived metric report"), "{error}");
}

#[test]
fn the_uncertainty_kinds_list_pairs_and_the_spectrum_and_refuse_a_bad_level() {
    let correlation = ok(&["plot", "correlation", BUNDLE, "--minimum-abs", "0.5"]);
    assert_eq!(correlation["title"], "Correlation of the estimates");
    let r = numbers(&correlation, "pairs", "r");
    assert!(!r.is_empty());
    // Ranked from the highest r down, none below the declared |r|.
    assert!(r.windows(2).all(|w| w[0] >= w[1]), "{r:?}");
    assert!(r.iter().all(|v| v.abs() >= 0.5), "{r:?}");
    let text = notes(&correlation);
    let parameters: usize = text[0].split(' ').next().unwrap().parse().unwrap();
    let pairs = parameters * (parameters - 1) / 2;
    assert!(
        text[0].contains(&format!("{pairs} pairs, each once")),
        "{text:?}"
    );
    assert!(
        text.iter()
            .any(|n| n == &format!("{} pairs with |r| < 0.5 not listed", pairs - r.len())),
        "{text:?}"
    );

    let spectrum = ok(&["plot", "spectrum", BUNDLE]);
    assert_eq!(spectrum["analysis"], "metric_spectrum");
    let manifest = read(Path::new(&format!("{BUNDLE}/manifest.json")));
    let bundle_id = manifest["bundle_id"].as_str().unwrap();
    // The run is named by its bundle.
    assert!(
        notes(&spectrum)
            .iter()
            .any(|n| n.starts_with(&format!("{bundle_id}: 0 of {parameters} directions null"))),
        "{:?}",
        notes(&spectrum)
    );

    let forest = ok(&["plot", "forest", BUNDLE, "--scale", "chart", "--half-eye"]);
    assert!(
        notes(&forest).iter().any(|n| n
            == &format!(
                "{parameters} half-eyes are the normal their interval implies, not a sampled distribution"
            )),
        "{:?}",
        notes(&forest)
    );
    assert!(refused(&["plot", "forest"]).contains("a forest needs at least one"));
    assert!(refused(&["plot", "forest", BUNDLE, "--level", "1.5"])
        .contains("--level 1.5 is not in (0, 1)"));
    // A diagnostics report is neither an uncertainty report nor a geometry report.
    let error = refused(&["plot", "correlation", &format!("{BUNDLE}/diagnostics.json")]);
    assert!(
        error.contains("is not a parameter uncertainty report"),
        "{error}"
    );
    let error = refused(&["plot", "spectrum", &format!("{BUNDLE}/diagnostics.json")]);
    assert!(
        error.contains("is not a parameter uncertainty report"),
        "{error}"
    );
}

#[test]
fn a_comparison_draws_its_spectra_and_one_named_candidate() {
    let spectrum = ok(&[
        "plot",
        "comparison",
        "--project",
        STORE,
        "compared",
        "--view",
        "spectrum",
    ]);
    assert_eq!(spectrum["analysis"], "information_spectrum");
    let text = notes(&spectrum);
    assert!(text.iter().any(|n| n.starts_with("A import-")), "{text:?}");
    assert!(text.iter().any(|n| n.starts_with("B import-")), "{text:?}");
    let error = refused(&[
        "plot",
        "comparison",
        "--project",
        STORE,
        "compared",
        "--view",
        "subjects",
        "--candidate",
        "nope",
    ]);
    // The refusal lists the candidates; the first is then drawn by name.
    let candidate = error
        .split("(candidates: ")
        .nth(1)
        .unwrap()
        .split(&[',', ')'][..])
        .next()
        .unwrap()
        .trim()
        .to_string();
    let named = ok(&[
        "plot",
        "comparison",
        "--project",
        STORE,
        "compared",
        "--view",
        "subjects",
        "--candidate",
        &candidate,
    ]);
    let default = ok(&[
        "plot",
        "comparison",
        "--project",
        STORE,
        "compared",
        "--view",
        "subjects",
    ]);
    assert_eq!(named["tables"], default["tables"]);
    let error = refused(&[
        "plot",
        "comparison",
        "--project",
        STORE,
        "compared",
        "--candidate",
        &candidate,
    ]);
    assert!(
        error.contains("--candidate chooses the subjects view's candidate"),
        "{error}"
    );
}

#[test]
fn a_timeline_reads_an_event_document_or_a_bundles_events() {
    let figure = ok(&[
        "plot",
        "timeline",
        "fixtures/one_compartment_oral.events.json",
        "--subject",
        "subject-2",
    ]);
    assert_eq!(figure["title"], "Event timeline (subject subject-2)");
    assert_eq!(sources(&figure), ["events"]);
    let events = read(Path::new("fixtures/one_compartment_oral.events.json"));
    let times: Vec<f64> = events["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["subject"] == "subject-2")
        .map(|r| r["time"].as_f64().unwrap())
        .collect();
    let mut drawn: Vec<f64> = figure["tables"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|t| numbers(&figure, t["id"].as_str().unwrap(), "x"))
        .collect();
    drawn.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut expected = times.clone();
    expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(drawn, expected);

    let from_bundle = ok(&["plot", "timeline", BUNDLE]);
    assert_eq!(sources(&from_bundle), ["run_bundle:events"]);
    let manifest = read(Path::new(&format!("{BUNDLE}/manifest.json")));
    assert_eq!(
        from_bundle["provenance"]["bundle_id"],
        manifest["bundle_id"]
    );
    assert_eq!(
        from_bundle["provenance"]["model_semantic_hash"],
        manifest["model"]["semantic_hash"]
    );
    let error = refused(&[
        "plot",
        "timeline",
        "validation/plotting/fixtures/theme_light.json",
    ]);
    assert!(error.contains("events"), "{error}");
    let error = refused(&["plot", "timeline", "no/such/events.json"]);
    assert!(error.contains("read no/such/events.json"), "{error}");
}

#[test]
fn render_writes_svg_and_png_under_a_patched_theme_and_records_the_bytes() {
    let dir = scratch("render");
    let svg = dir.join("timeline.svg");
    let record = ok(&[
        "plot",
        "render",
        FIGURE,
        "--format",
        "svg",
        "--output",
        &s(&svg),
        "--theme",
        "dark",
        "--theme-patch",
        "validation/plotting/fixtures/themes/warm_palette.json",
        "--status",
        "draft",
        "--watermark",
        "NOT FOR DOSING",
        "--width",
        "600",
        "--height",
        "400",
    ]);
    let bytes = fs::read(&svg).unwrap();
    assert_eq!(record["schema_version"], "mantra.plot-render/v1alpha1");
    assert_eq!(record["format"], "svg");
    assert_eq!(record["theme_name"], "dark");
    assert_eq!(record["width"], 600.0);
    assert_eq!(record["byte_size"].as_u64().unwrap(), bytes.len() as u64);
    assert_eq!(record["font"], "DejaVu Sans");
    let text = String::from_utf8(bytes).unwrap();
    assert!(text.starts_with("<?xml"));
    assert!(text.contains(r#"width="600" height="400""#));
    let figure = read(Path::new(FIGURE));
    assert!(text.contains(&format!(
        "<title id=\"figure-title\">{}</title>",
        figure["title"].as_str().unwrap()
    )));
    assert!(text.contains("NOT FOR DOSING"));
    // The patch's background replaces the dark theme's.
    assert!(text.contains("#FBF7EF"), "the patch was not applied");

    let png = dir.join("timeline.png");
    let record = ok(&[
        "plot",
        "render",
        FIGURE,
        "--format",
        "png",
        "--output",
        &s(&png),
        "--theme",
        "validation/plotting/fixtures/theme_light.json",
        "--dpi",
        "96",
    ]);
    let bytes = fs::read(&png).unwrap();
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(record["format"], "png");
    assert_eq!(record["byte_size"].as_u64().unwrap(), bytes.len() as u64);

    let out = s(&dir.join("x.svg"));
    let error = refused(&[
        "plot", "render", FIGURE, "--format", "svg", "--output", &out, "--theme", "neon",
    ]);
    assert!(
        error.contains("`neon` is neither a built-in theme"),
        "{error}"
    );
    let error = refused(&[
        "plot",
        "render",
        FIGURE,
        "--format",
        "svg",
        "--output",
        &out,
        "--theme",
        "validation/plotting/fixtures/q12h.events.json",
    ]);
    assert!(error.contains("is not a plot theme"), "{error}");
    let not_json = dir.join("patch.txt");
    fs::write(&not_json, "not json").unwrap();
    let error = refused(&[
        "plot",
        "render",
        FIGURE,
        "--format",
        "svg",
        "--output",
        &out,
        "--theme-patch",
        &s(&not_json),
    ]);
    assert!(error.contains("is not JSON"), "{error}");
    let error = refused(&[
        "plot",
        "render",
        "validation/plotting/fixtures/q12h.events.json",
        "--format",
        "svg",
        "--output",
        &out,
    ]);
    assert!(error.contains("q12h.events.json"), "{error}");
}

#[test]
fn validate_migrate_and_theme_report_a_figure_and_a_built_in_theme() {
    let dir = scratch("validate");
    let current = ok(&["plot", "validate", FIGURE]);
    assert_eq!(current["valid"], true);
    assert_eq!(current["migrated"], false);
    assert_eq!(current["schema_version"], "mantra.plot-spec/v1alpha2");
    assert!(current["digest"].as_str().unwrap().starts_with("sha256:"));

    let legacy = "validation/project/fixtures/plot_spec_event_timeline.v1alpha1.json";
    let migrated = ok(&["plot", "validate", legacy]);
    assert_eq!(migrated["valid"], true);
    assert_eq!(migrated["migrated"], true);
    assert_eq!(migrated["schema_version"], "mantra.plot-spec/v1alpha1");

    // Migrating writes v1alpha2, which then validates as current with the same digest.
    let out = dir.join("migrated.json");
    let output = mantra(&["plot", "migrate", legacy, "--output", &s(&out)]);
    assert!(output.status.success());
    let written: Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
    assert_eq!(written["schema_version"], "mantra.plot-spec/v1alpha2");
    let again = ok(&["plot", "validate", &s(&out)]);
    assert_eq!(again["migrated"], false);
    assert_eq!(again["digest"], migrated["digest"]);

    // An invalid figure is reported, with a failing exit, not an error.
    let mut broken = read(Path::new(FIGURE));
    broken["layers"][0]["table"] = Value::from("no-such-table");
    let bad = dir.join("broken.json");
    fs::write(&bad, serde_json::to_vec(&broken).unwrap()).unwrap();
    let output = mantra(&["plot", "validate", &s(&bad)]);
    assert!(!output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["valid"], false);
    assert!(!report["problems"].as_array().unwrap().is_empty());
    let output = mantra(&[
        "plot",
        "validate",
        "fixtures/one_compartment_oral.events.json",
    ]);
    assert!(!output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["valid"], false);
    assert_eq!(report["schema_version"], "mantra.events/v1alpha5");
    assert!(refused(&["plot", "migrate", &s(&bad)]).contains("broken.json"));

    let theme = ok(&["plot", "theme", "print"]);
    assert_eq!(theme["name"], "print");
    let saved = dir.join("dark.json");
    let output = mantra(&["plot", "theme", "dark", "--output", &s(&saved)]);
    assert!(output.status.success());
    let dark: Value = serde_json::from_slice(&fs::read(&saved).unwrap()).unwrap();
    assert_eq!(dark["name"], "dark");
    assert_ne!(dark["colors"], theme["colors"]);
    let error = refused(&["plot", "theme", "neon"]);
    assert!(
        error.contains("no built-in theme `neon`: one of"),
        "{error}"
    );
}

#[test]
fn a_slice_of_a_geometry_report_needs_its_profile_probes_and_takes_no_point_table() {
    let dir = scratch("geometry-slice");
    let report = dir.join("geometry.json");
    let written = mantra(&[
        "geometry",
        "fixtures/one_compartment_oral.model.json",
        "fixtures/one_compartment_oral.events.json",
        "--output",
        &s(&report),
    ]);
    assert!(written.status.success());
    let none = refused(&["plot", "slice", &s(&report)]);
    assert!(none.contains("holds no profile probes"), "{none}");
    let points = refused(&["plot", "slice", &s(&report), "--points", &s(&report)]);
    assert!(
        points.contains("a geometry report holds its probes"),
        "{points}"
    );
    let _ = fs::remove_dir_all(&dir);
}
