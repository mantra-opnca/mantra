//! Event processes of a `time_to_event` endpoint from the command line (issue #401), on the
//! models and events of `validation/tte_processes`: each is scored, simulated, checked and drawn,
//! a delayed entry asks for its law everywhere, and follow-up ends at a terminal event.

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-event-process-{label}-{}",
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

fn fixture(arm: &str, what: &str) -> String {
    format!("validation/tte_processes/fixtures/{arm}.{what}.json")
}

/// The first `subjects` subjects of an arm's events.
fn first_subjects(arm: &str, subjects: usize, dir: &Path) -> String {
    let mut events: Value =
        serde_json::from_slice(&fs::read(root().join(fixture(arm, "events"))).unwrap()).unwrap();
    let last = format!("S{subjects:04}");
    events["records"]
        .as_array_mut()
        .unwrap()
        .retain(|r| r["subject"].as_str().unwrap() <= last.as_str());
    let path = dir.join(format!("{arm}.events.json"));
    fs::write(&path, serde_json::to_vec(&events).unwrap()).unwrap();
    s(&path)
}

/// Simulates `arm` for a few subjects and checks it, giving the events, the simulation and the
/// summary.
fn checked(arm: &str, law: &[&str], dir: &Path) -> (String, Value, Value) {
    let events = first_subjects(arm, 12, dir);
    let model = fixture(arm, "model");
    let simulation = s(&dir.join("simulation.json"));
    let mut args = vec![
        "simulate",
        &model,
        &events,
        "--replicates",
        "3",
        "--seed",
        "401",
        "--output",
        &simulation,
    ];
    args.extend(law);
    ok(&args);
    let request = fixture(arm, "vpc-request");
    let summary = ok(&[
        "vpc",
        &model,
        &events,
        "--simulation",
        &simulation,
        "--request",
        &request,
    ]);
    let saved = dir.join("summary.json");
    fs::write(&saved, serde_json::to_vec(&summary).unwrap()).unwrap();
    let figure = ok(&["plot", "vpc", &s(&saved)]);
    assert_eq!(figure["title"], "Event-process VPC · EVENT", "{arm}");
    let simulation = serde_json::from_slice(&fs::read(&simulation).unwrap()).unwrap();
    (events, simulation, summary)
}

#[test]
fn a_delayed_entry_is_read_only_under_a_declared_law() {
    let dir = scratch("entry");
    let model = fixture("entrant", "model");
    let events = first_subjects("entrant", 12, &dir);
    let out = s(&dir.join("unread.json"));
    let request = fixture("entrant", "vpc-request");
    for args in [
        vec!["simulate", &model, &events, "--seed", "1", "--output", &out],
        vec!["evaluate-population", &model, &events, "--output", &out],
        vec!["diagnostics", &model, &events, "--output", &out],
        vec!["fit", &model, &events, "--output", &out],
    ] {
        let error = refused(&args);
        assert!(error.contains("entrant_population"), "{args:?}: {error}");
        assert!(error.contains("origin_population"), "{args:?}: {error}");
    }
    // The two laws are two objectives: a subject of the origin population is divided by the
    // probability of having survived to its entry, which lowers its negative log-likelihood.
    let nll = |law: &str| {
        let report = ok(&[
            "evaluate-population",
            &model,
            &events,
            "--entry-law",
            law,
            "--agq-nodes",
            "7",
        ]);
        // Under the origin law `objective` stays the scored part, under its own name.
        assert_eq!(report["objective_name"], "AdaptiveGaussHermiteContinuous");
        let entry = &report["entry_law"];
        assert_eq!(entry["law"], law);
        if law == "entrant_population" {
            return report["objective"].as_f64().unwrap();
        }
        assert_eq!(
            entry["objective"],
            "survival_selected(AdaptiveGaussHermiteContinuous)"
        );
        entry["selection"]["value"].as_f64().unwrap()
    };
    assert!(nll("origin_population") < nll("entrant_population"));

    let (_, simulation, summary) = checked("entrant", &["--entry-law", "entrant_population"], &dir);
    assert_eq!(
        simulation["provenance"]["event_processes"]["entry_law"],
        "entrant_population"
    );
    assert_eq!(summary["estimator"], "kaplan_meier");
    assert_eq!(
        summary["simulated_under"]["entry_law"],
        "entrant_population"
    );
    // A law no subject needs is refused, as an undeclared one is.
    let model = fixture("causes", "model");
    let events = first_subjects("causes", 12, &dir);
    let error = refused(&[
        "simulate",
        &model,
        &events,
        "--seed",
        "1",
        "--entry-law",
        "entrant_population",
        "--output",
        &out,
    ]);
    assert!(error.contains("entry"), "{error}");
    // One event time per subject does not describe the process: the older check names the newer.
    let survival = dir.join("survival.json");
    fs::write(
        &survival,
        serde_json::to_vec(&json!({
            "schema_version": "mantra.survival-vpc-request/v1alpha1",
            "times": [1.0], "administrative_censoring": 20.0,
            "quantile_type": "type7", "interval": 0.9,
            "design_assumptions": "as observed", "failure_policy": "refuse"}))
        .unwrap(),
    )
    .unwrap();
    let model = fixture("entrant", "model");
    let events = first_subjects("entrant", 12, &dir);
    let simulation = s(&dir.join("simulation.json"));
    let error = refused(&[
        "vpc",
        &model,
        &events,
        "--simulation",
        &simulation,
        "--request",
        &s(&survival),
    ]);
    assert!(
        error.contains("mantra.event-process-vpc-request/v1alpha1"),
        "{error}"
    );
    assert!(Path::new(&root().join(request)).exists());
}

#[test]
fn recurrent_assessed_and_competing_events_are_simulated_checked_and_drawn() {
    for (arm, quantity) in [
        ("recurrent_total", "mean_cumulative_count"),
        ("recurrent_gap", "mean_cumulative_count"),
        ("assessed", "event_free_by_assessment"),
        ("causes", "cumulative_incidence"),
    ] {
        let dir = scratch(arm);
        let (_, simulation, summary) = checked(arm, &[], &dir);
        assert_eq!(summary["quantity"], quantity, "{arm}");
        assert_eq!(summary["replicates"], 3, "{arm}");
        let records = simulation["records"].as_array().unwrap();
        // An assessed event is known to lie between two assessments: interval-censored.
        let events: Vec<&Value> = records
            .iter()
            .filter(|r| {
                r["record_state"] == "observed" || (arm == "assessed" && r["uloq"].is_number())
            })
            .collect();
        assert!(!events.is_empty(), "{arm}");
        let named = events.iter().all(|r| r["cause"].is_string());
        assert_eq!(named, arm == "causes", "{arm}");
        let most = (0..3)
            .map(|rep| {
                events
                    .iter()
                    .filter(|r| r["replicate"] == rep && r["subject"] == events[0]["subject"])
                    .count()
            })
            .max()
            .unwrap();
        assert!(arm.starts_with("recurrent") || most <= 1, "{arm}: {most}");
    }
}

#[test]
fn follow_up_ends_at_the_drawn_terminal_event_and_keeps_what_it_cuts() {
    let dir = scratch("terminal");
    let model = "examples/models/joint-pk-tte-alectinib/model.json";
    let events = "examples/models/joint-pk-tte-alectinib/events.json";
    let simulate = |name: &str, extra: &[&str]| -> (String, Value) {
        let out = s(&dir.join(name));
        let mut args = vec![
            "simulate",
            model,
            events,
            "--replicates",
            "3",
            "--seed",
            "401",
            "--output",
            &out,
        ];
        args.extend(extra);
        ok(&args);
        let report = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
        (out, report)
    };
    let (_, whole) = simulate("whole.json", &[]);
    let (_, ended) = simulate("ended.json", &["--follow-up-ends-at", "PFS"]);
    let (whole_records, ended_records) = (
        whole["records"].as_array().unwrap(),
        ended["records"].as_array().unwrap(),
    );
    // No record is dropped and no draw moves: those after the event are excluded, the rest equal.
    let excluded = ended_records
        .iter()
        .filter(|r| r["record_state"] == "excluded")
        .count();
    assert!(excluded > 0);
    assert_eq!(whole_records.len(), ended_records.len());
    let kept = ended_records
        .iter()
        .zip(whole_records)
        .filter(|(e, w)| e["record_state"] != "excluded" && e == w)
        .count();
    assert_eq!(kept + excluded, whole_records.len());
    assert_eq!(
        ended["provenance"]["event_processes"]["follow_up_ends_at"],
        "PFS"
    );
    let error = refused(&[
        "simulate",
        model,
        events,
        "--seed",
        "1",
        "--follow-up-ends-at",
        "CONC",
        "--output",
        &s(&dir.join("unread.json")),
    ]);
    assert!(
        error.contains("not a time_to_event endpoint of one terminal event"),
        "{error}"
    );
}
