//! Issue #194: the CLI surface of model-triggered events. `mantra model-events` writes the trace,
//! the commands taught events carry the generated events' counts in their results, and every other
//! command refuses a model with rules by name.

use mantra_api::types::math::exp;
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const MODEL: &str = "validation/model_events/fixtures/rescue.model.json";
const EVENTS: &str = "validation/model_events/fixtures/rescue.events.json";
const THRESHOLD: &str = "validation/model_events/fixtures/threshold.model.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temporary_path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!("mantra-{label}-{}.json", std::process::id()))
}

fn run(command: &str, model: &str, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([command, model, EVENTS])
        .args(extra)
        .output()
        .unwrap()
}

fn json_of(label: &str, command: &str, model: &str, extra: &[&str]) -> Value {
    let output = temporary_path(label);
    let mut arguments = extra.to_vec();
    let path = output.to_str().unwrap().to_string();
    arguments.extend(["--output", &path]);
    let result = run(command, model, &arguments);
    assert!(
        result.status.success(),
        "{command}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    fs::remove_file(&output).unwrap();
    value
}

#[test]
fn model_events_writes_the_trace_with_provenance_and_counts() {
    let trace = json_of("trace", "model-events", MODEL, &[]);
    assert_eq!(trace["schema"], "mantra.model-event-trace/v1alpha1");
    assert_eq!(trace["counts"]["emitted"], 1);
    assert_eq!(trace["counts"]["refused"], 0);
    let event = &trace["subjects"][0]["events"][0];
    assert_eq!(event["rule"], "rescue");
    assert_eq!(event["kind"], "dose");
    assert_eq!(event["trigger"]["kind"], "state_start");
    assert_eq!(event["status"], "applied");
    // The event time moves with TRES and ETA_T, and the trace says how.
    assert!(event["time_gradient"]
        .as_array()
        .unwrap()
        .iter()
        .any(|g| g.as_f64() != Some(0.0)));
}

#[test]
fn a_refused_subject_stays_in_the_counts_with_its_reason() {
    // The rescue event at 8 h ties with the observation at 8 h.
    let mut model: Value = serde_json::from_slice(&fs::read(root().join(MODEL)).unwrap()).unwrap();
    model["scientific_model"]["model_events"][0]["events"][0]["delay"] =
        serde_json::json!({"source": "literal", "value": 8.0});
    let path = temporary_path("tied-model");
    fs::write(&path, serde_json::to_vec(&model).unwrap()).unwrap();
    let trace = json_of("tied-trace", "model-events", path.to_str().unwrap(), &[]);
    fs::remove_file(&path).unwrap();
    assert_eq!(trace["counts"]["refused"], 1);
    assert_eq!(trace["counts"]["subjects"], 1);
    let refusal = trace["subjects"][0]["refusal"].as_str().unwrap();
    assert!(refusal.contains("is not declared"), "{refusal}");
}

#[test]
fn evaluate_population_carries_the_counts_and_simulate_each_replicates_events() {
    let evaluation = json_of("evaluation", "evaluate-population", MODEL, &[]);
    assert_eq!(evaluation["model_events"]["counts"]["applied"], 1);
    assert_eq!(
        evaluation["model_events"]["objective_name"],
        "LaplaceContinuous"
    );
    let simulation = json_of(
        "simulation",
        "simulate",
        MODEL,
        &["--seed", "1", "--replicates", "2"],
    );
    // Issue #399: a simulation records each replicate's generated events itself (a typed list by
    // replicate and subject), never counts at the package's values under the same key, and reads
    // back as a simulation report.
    let recorded = simulation["model_events"].as_array().unwrap();
    assert_eq!(
        recorded
            .iter()
            .map(|r| (
                r["replicate"].as_u64().unwrap(),
                r["events"].as_array().unwrap().len()
            ))
            .collect::<Vec<_>>(),
        vec![(0, 1), (1, 1)]
    );
    let _: mantra_api::engine::SimulationReport = serde_json::from_value(simulation).unwrap();
}

/// Issue #512: residuals and information are those of the model with the events its rules give, and
/// both reports count the events.
#[test]
fn diagnostics_and_information_carry_the_generated_events() {
    let report = json_of("diagnostics", "diagnostics", MODEL, &[]);
    assert_eq!(report["model_events"]["counts"]["subjects"], 1, "{report}");
    assert_eq!(report["model_events"]["counts"]["applied"], 1, "{report}");
    // A predicted value is the one `simulate` gives the same record, rescue dose included.
    let simulation = json_of("typical", "simulate", MODEL, &[]);
    let simulated = simulation.as_array().unwrap();
    let mut after = 0;
    for row in report["residuals"].as_array().unwrap() {
        let of = simulated
            .iter()
            .find(|p| p["source_row"] == row["source_row"])
            .unwrap();
        let (pred, value) = (
            row["pred"].as_f64().unwrap(),
            of["prediction"].as_f64().unwrap(),
        );
        assert!((pred - value).abs() < 1e-9 * value.abs(), "{pred} {value}");
        // The dose of 100 mg alone has decayed below this by then.
        after += usize::from(row["time"].as_f64().unwrap() > 6.0);
    }
    assert!(after > 0);
    let information = json_of("information", "information", MODEL, &[]);
    assert_eq!(
        information["model_events"]["counts"]["applied"], 1,
        "{information}"
    );

    // An average over simulated subjects has no value where an event's time moves.
    let refused = run(
        "information",
        MODEL,
        &["--kind", "monte_carlo_expected_fim", "--samples", "2"],
    );
    let error = String::from_utf8_lossy(&refused.stderr);
    assert!(
        !refused.status.success() && error.contains("crosses a record"),
        "{error}"
    );
    assert!(error.contains("population_observed_hessian"), "{error}");
}

/// Issue #512: a subject of a population mixture has a schedule in each class, and every report of
/// the events counts both.
#[test]
fn a_mixture_lists_a_schedule_for_each_class() {
    let mut model: Value = serde_json::from_slice(&fs::read(root().join(MODEL)).unwrap()).unwrap();
    let science = &mut model["scientific_model"];
    for (id, value) in [("TRES_LATE", 9.0), ("TRES_EARLY", 4.5)] {
        science["parameters"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
            "id": id, "value": value, "unit": {"symbol": "h"}, "domain": "positive",
            "role": "structural"}));
    }
    science["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|parameter| parameter["id"] != "TRES");
    science["individual_parameters"][1]["expression"]["args"][0] = serde_json::json!({
        "op": "mixture_condition", "mixture": "GROUP", "equal_to": "LATE",
        "then": {"op": "fixed", "id": "TRES_LATE"},
        "otherwise": {"op": "fixed", "id": "TRES_EARLY"}});
    science["population_mixture"] = serde_json::json!({"id": "GROUP",
        "classes": [{"id": "LATE"}, {"id": "EARLY"}],
        "weights": {"kind": "fixed", "values": [0.5, 0.5]}});
    let path = temporary_path("mixture-model");
    fs::write(&path, serde_json::to_vec(&model).unwrap()).unwrap();
    let path_text = path.to_str().unwrap();
    let trace = json_of("mixture-trace", "model-events", path_text, &[]);
    let times: Vec<(&str, f64)> = trace["subjects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|subject| {
            (
                subject["mixture_class"].as_str().unwrap(),
                subject["events"][0]["time"].as_f64().unwrap(),
            )
        })
        .collect();
    assert_eq!(times, [("LATE", 9.0), ("EARLY", 4.5)]);
    for command in ["evaluate-population", "diagnostics", "classify"] {
        let report = json_of(command, command, path_text, &[]);
        assert_eq!(report["model_events"]["counts"]["subjects"], 2, "{command}");
    }
    let fit = json_of(
        "mixture-fit",
        "fit",
        path_text,
        &[
            "--max-iterations",
            "1",
            "--no-uncertainty",
            "--allow-fewer-subjects-than-omega-coordinates",
        ],
    );
    assert_eq!(fit["model_events"]["counts"]["subjects"], 2);
    fs::remove_file(path).unwrap();
}

/// A reader of the trajectory runs the events the rules generate (issue #512). The dose the rule
/// gives is at 6 h, so the area to 24 h and the amount on either side of it are written out.
#[test]
fn metrics_outputs_and_explore_read_the_generated_events() {
    let (k, end) = (0.3_f64, 24.0);
    let request = |label: &str, value: Value| {
        let path = temporary_path(label);
        fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        path
    };
    let metrics = serde_json::json!({
        "schema_version": "mantra.derived-metric-request/v1alpha2",
        "target": {"endpoint": "DV"},
        "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": end},
            "event_side": "after", "end_event_side": "before"},
        "metrics": [{"id": "auc", "kind": "integral"}],
        "population": {"kind": "typical"},
        "numerics": {"absolute_tolerance": 1e-9, "relative_tolerance": 1e-9,
            "maximum_refinements": 40}
    });
    let path = request("event-metric-request", metrics.clone());
    let report = json_of("event-metrics", "metrics", MODEL, &[path.to_str().unwrap()]);
    fs::remove_file(path).unwrap();
    let area = (10.0 * (1.0 - exp(-k * end)) + 5.0 * (1.0 - exp(-k * (end - 6.0)))) / k;
    let metric = &report["results"][0]["metrics"][0];
    let value = metric["value"].as_f64().unwrap();
    assert!((value - area).abs() < 1e-5 * area, "{value} against {area}");
    assert_eq!(
        metric["certificate"]["discontinuities_considered"],
        serde_json::json!([0.0, 6.0])
    );

    for (side, extra) in [("before", 0.0), ("after", 5.0)] {
        let path = request(
            "event-output-request",
            serde_json::json!({
                "schema_version": "mantra.output-trace-request/v1alpha1",
                "context": {"kind": "typical_for_subject"},
                "schedule": {"kind": "times", "values": [6.0], "event_side": side},
                "row_quantities": [{"id": "A", "source": {"kind": "state", "compartment": "A"}}]
            }),
        );
        let report = json_of("event-outputs", "outputs", MODEL, &[path.to_str().unwrap()]);
        fs::remove_file(path).unwrap();
        let amount = report["rows"][0]["values"][0]["value"].as_f64().unwrap();
        let exact = 10.0 * exp(-k * 6.0) + extra;
        assert!(
            (amount - exact).abs() < 1e-5 * exact,
            "{side}: {amount} against {exact}"
        );
    }

    // A point of the surface is the evaluation of the package with that value written in.
    let path = request(
        "event-explore-request",
        serde_json::json!({
            "schema_version": "mantra.surface-exploration-request/v1alpha2",
            "anchor": {"kind": "model"},
            "axes": [{"target": {"kind": "parameter", "id": "K"},
                "range": {"chart_offset": [-0.3, 0.3]}}],
            "nuisance_treatment": {"kind": "held_at_anchor"},
            "evaluands": [{"id": "nll", "kind": "laplace_continuous_observed_nll"}],
            "design": {"kind": "tensor_grid", "points_per_axis": 2},
            "summaries": []
        }),
    );
    let bundle = std::env::temp_dir().join(format!("mantra-event-explore-{}", std::process::id()));
    let arguments = ["--bundle", bundle.to_str().unwrap()];
    let report = json_of(
        "event-explore",
        "explore",
        MODEL,
        &[&[path.to_str().unwrap()], &arguments[..]].concat(),
    );
    fs::remove_file(path).unwrap();
    assert_eq!(report["denominators"]["failed"], 0, "{report}");
    let points: Vec<f64> = fs::read_to_string(bundle.join("points.ndjson"))
        .unwrap()
        .lines()
        .skip(1)
        .map(|line| {
            serde_json::from_str::<Value>(line).unwrap()["value"]
                .as_f64()
                .unwrap()
        })
        .collect();
    fs::remove_dir_all(&bundle).unwrap();
    assert_eq!(points.len(), 2);
    for (offset, point) in [-0.3_f64, 0.3].into_iter().zip(points) {
        let mut package: Value =
            serde_json::from_slice(&fs::read(root().join(MODEL)).unwrap()).unwrap();
        package["scientific_model"]["parameters"][0]["value"] = serde_json::json!(k * exp(offset));
        let moved = request("event-explore-model", package);
        let there = json_of(
            "event-explore-evaluation",
            "evaluate-population",
            moved.to_str().unwrap(),
            &[],
        );
        fs::remove_file(moved).unwrap();
        let objective = there["objective"].as_f64().unwrap();
        assert!(
            (point - objective).abs() < 1e-8 * objective.abs(),
            "{point} {objective}"
        );
    }

    // The sensitivity of the area to `K`, by the metric's own differences.
    let path = request(
        "event-sensitivity-request",
        serde_json::json!({
            "schema_version": "mantra.local-sensitivity-request/v1alpha1",
            "anchor": {"kind": "model"},
            "parameters": ["K"],
            "target": {"kind": "derived_metrics", "request": metrics,
                "finite_difference_step": 1e-2},
            "definition": {"kind": "absolute"},
            "chart": "natural"
        }),
    );
    let report = json_of(
        "event-sensitivity",
        "explore-sensitivity",
        MODEL,
        &[path.to_str().unwrap()],
    );
    fs::remove_file(path).unwrap();
    let slope = |dose: f64, span: f64| {
        dose * (span * exp(-k * span) / k - (1.0 - exp(-k * span)) / (k * k))
    };
    let exact = slope(10.0, end) + slope(5.0, end - 6.0);
    let slope = report["metric_rows"][0]["sensitivities"][0]
        .as_f64()
        .unwrap();
    assert!(
        (slope - exact).abs() < 1e-3 * exact.abs(),
        "{slope} against {exact}"
    );
}

#[test]
fn a_command_not_taught_events_refuses_by_name() {
    let result = run("geometry", MODEL, &[]);
    assert!(!result.status.success());
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(
        error.contains("does not support a model with `model_events`") && error.contains("#194"),
        "{error}"
    );
}

/// Issue #326: a fit of a threshold trigger runs, and its result says how far each crossing at
/// the estimates and modes is from the tangency band.
/// Four subjects of the threshold fixture's own predictions, a few percent apart: data it fits.
fn threshold_events(label: &str) -> PathBuf {
    let events = temporary_path(label);
    let mut records = Vec::new();
    for subject in 1..=4 {
        records.push(
            serde_json::json!({"subject": subject.to_string(), "time": 0.0,
            "order": 0, "source_row": records.len(), "kind": "dose", "administration": "iv",
            "amount": 100.0}),
        );
        // The fixture's own predictions at its values (a 60 mg dose each time `A` falls to 20),
        // a few percent apart by subject: data the model fits.
        let predicted = [
            74.0818, 54.8812, 30.1194, 66.1196, 26.8822, 43.718, 71.0976, 63.4561,
        ];
        for (time, prediction) in [1.0, 2.0, 4.0, 6.0, 9.0, 12.0, 15.0, 20.0]
            .into_iter()
            .zip(predicted)
        {
            let value: f64 = prediction * (1.0 + 0.03 * (f64::from(subject) - 2.5));
            records.push(
                serde_json::json!({"subject": subject.to_string(), "time": time,
                "order": 1, "source_row": records.len(), "kind": "observation",
                "value": value}),
            );
        }
    }
    fs::write(
        &events,
        serde_json::json!({"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": records})
        .to_string(),
    )
    .unwrap();
    events
}

#[test]
fn a_fit_of_a_threshold_trigger_records_its_transversality() {
    let events = threshold_events("threshold-events");
    let output = temporary_path("threshold-fit");
    let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["fit", THRESHOLD])
        .arg(&events)
        .args(["--max-iterations", "2", "--no-uncertainty", "--output"])
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let fitted: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    let summary = &fitted["model_events"];
    assert!(
        summary["min_transversality"].as_f64().unwrap() > 1e-6,
        "{summary}"
    );
    let _ = fs::remove_file(events);
    let _ = fs::remove_file(output);
}

/// Issue #326: `fit-pipeline` is taught model-triggered events, and every optimizer reaches the
/// fitter on a model with rules (the one-subject fixture is too small to estimate Omega, which is
/// what refuses here, by its own name).
#[test]
fn the_pipeline_and_every_optimizer_reach_the_fitter_with_rules() {
    for optimizer in ["lbfgs", "bfgs", "natural-gradient"] {
        let result = run(
            "fit",
            MODEL,
            &["--optimizer", optimizer, "--no-uncertainty"],
        );
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(
            !error.contains("not verified with model-triggered events")
                && error.contains("fewer subjects than Omega has free parameters"),
            "{optimizer}: {error}"
        );
    }
    let request = temporary_path("events-pipeline");
    fs::write(
        &request,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.fit-pipeline-request/v1alpha1",
            "stages": [{"id": "laplace", "optimizer": "rtr"}]
        }))
        .unwrap(),
    )
    .unwrap();
    let result = run("fit-pipeline", MODEL, &[request.to_str().unwrap()]);
    fs::remove_file(&request).unwrap();
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(
        !error.contains("does not support a model with `model_events`"),
        "{error}"
    );
}

/// Issue #326: what a simulation's guards read and the draws it is given are checked by name.
#[test]
fn simulate_checks_guard_reads_and_supplied_draws_by_name() {
    let bad = run(
        "simulate",
        MODEL,
        &["--guard-reads", "observed", "--seed", "1"],
    );
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(stderr.contains("`prediction` or `measured`"), "{stderr}");

    let draws = temporary_path("draws");
    fs::write(
        &draws,
        serde_json::json!({
            "schema": "mantra.simulation-draws/v1alpha1",
            "subjects": [{"subject": "1",
                          "random_effects": {"ETA_K": 0.1, "ETA_T": -0.1},
                          "residuals": [{"time": 3.0, "endpoint": "DV",
                                         "kind": "measured", "value": 4.0}]}]
        })
        .to_string(),
    )
    .unwrap();
    let path = draws.to_str().unwrap();
    let replicated = run(
        "simulate",
        MODEL,
        &["--supplied-draws", path, "--replicates", "2"],
    );
    assert!(!replicated.status.success());
    let stderr = String::from_utf8_lossy(&replicated.stderr);
    assert!(stderr.contains("one realization"), "{stderr}");

    // One replicate: the supplied random effects are used and the measured draw replaces the
    // record's at 3 h; the report records the subject's generated events.
    let report = json_of("drawn", "simulate", MODEL, &["--supplied-draws", path]);
    let records = report["records"].as_array().unwrap();
    assert!(records
        .iter()
        .all(|r| r["eta"] == serde_json::json!([0.1, -0.1])));
    let at_three = records.iter().find(|r| r["time"] == 3.0).unwrap();
    assert_eq!(at_three["simulated_observation"], 4.0);
    assert_eq!(report["model_events"][0]["subject"], "1");
    let _ = fs::remove_file(draws);
}

/// Issue #326, decision gate 6: a first-order fit's event summary says where its decisions are
/// made, and the conditional law's names the subjects whose decisions differ between their modes
/// and eta = 0 (here a list, possibly empty). `--guard-margin` is checked by name.
#[test]
fn first_order_fits_say_where_their_decisions_are_made() {
    let events = threshold_events("first-order-events");
    for (objective, conditional) in [
        ("first-order-gaussian-continuous", false),
        ("first-order-conditional-gaussian-continuous", true),
    ] {
        let output = temporary_path(objective);
        let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
            .current_dir(root())
            .args(["fit", THRESHOLD])
            .arg(&events)
            .args([
                "--population-objective",
                objective,
                "--optimizer",
                "full-fisher-rao-trust-region",
                "--max-iterations",
                "2",
                "--no-uncertainty",
                "--output",
            ])
            .arg(&output)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{objective}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let fitted: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
        let summary = &fitted["model_events"];
        let decisions = summary["decisions"].as_str().unwrap_or_default();
        if conditional {
            assert!(decisions.contains("decision_differences"), "{summary}");
            assert!(summary["decision_differences"].is_array(), "{summary}");
            assert_eq!(
                summary["random_effects"],
                "the conditional modes the result lists"
            );
        } else {
            assert!(decisions.contains("eta = 0"), "{summary}");
            assert!(summary.get("decision_differences").is_none(), "{summary}");
        }
        let _ = fs::remove_file(output);
    }
    for margin in ["0", "0.5"] {
        let refused = Command::new(env!("CARGO_BIN_EXE_mantra"))
            .current_dir(root())
            .args(["model-events", THRESHOLD])
            .arg(&events)
            .args(["--guard-margin", margin])
            .output()
            .unwrap();
        assert!(!refused.status.success());
        let stderr = String::from_utf8_lossy(&refused.stderr);
        assert!(
            stderr.contains("--guard-margin must be positive and below 1e-2"),
            "{stderr}"
        );
    }
    let _ = fs::remove_file(events);
}
