//! `mantra inspect-occasions` resolves an occasion-level rule against a bound event document
//! (issue #52), end to end from the checked-in long-form CSV.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn temporary_directory(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "mantra-{label}-{}-{}",
        std::process::id(),
        std::thread::current().name().unwrap_or("test")
    ));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap()
}

fn bind_iov_events(directory: &Path) -> PathBuf {
    let events = directory.join("events.json");
    let output = run(&[
        "bind-data",
        "../../fixtures/one_compartment_oral_iov.csv",
        "--binding",
        "../../fixtures/one_compartment_oral_iov.binding.json",
        "--output",
        events.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{output:?}");
    // The checked-in event fixture is exactly what binding produces.
    let bound: Value = serde_json::from_slice(&fs::read(&events).unwrap()).unwrap();
    let fixture: Value = serde_json::from_slice(
        &fs::read("../../fixtures/one_compartment_oral_iov.events.json").unwrap(),
    )
    .unwrap();
    assert_eq!(bound, fixture);
    events
}

fn inspect(model: &Path, events: &Path) -> Value {
    let output = run(&[
        "inspect-occasions",
        model.to_str().unwrap(),
        events.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{output:?}");
    serde_json::from_slice(&output.stdout).unwrap()
}

fn record_groups(report: &Value) -> Vec<Vec<u64>> {
    report["subjects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|subject| {
            subject["record_group"]
                .as_array()
                .unwrap()
                .iter()
                .map(|group| group.as_u64().unwrap())
                .collect()
        })
        .collect()
}

#[test]
fn formulation_pooled_and_period_change_rules_resolve_from_bound_csv() {
    let directory = temporary_directory("inspect-occasions");
    let events = bind_iov_events(&directory);
    let pooled_model =
        PathBuf::from("../../fixtures/one_compartment_oral_iov_formulation.model.json");
    let pooled = inspect(&pooled_model, &events);
    assert_eq!(
        pooled["schema_version"],
        "mantra.occasion-schedule/v1alpha1"
    );
    // Subject 1 alternates tablet, solution, tablet: three occasions, two pooled groups. Its trough
    // at t = 168 is ordered before the solution dose and stays with the first tablet occasion.
    assert_eq!(
        record_groups(&pooled)[0],
        [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0]
    );
    assert_eq!(pooled["subjects"][0]["groups"][0]["label"], "tablet");
    assert_eq!(
        pooled["subjects"][0]["groups"][0]["occasions"],
        serde_json::json!([0, 2])
    );
    // Subject 3 received two tablet doses: one group, and its missing observation is not
    // counted as included.
    assert_eq!(pooled["subjects"][2]["groups"].as_array().unwrap().len(), 1);
    assert_eq!(pooled["summary"]["total_groups"], 5);
    assert_eq!(pooled["subjects"][0]["unconsumed_series"]["period"], 3);

    // The same data under an independent period-change rule: every PERIOD change is a fresh draw.
    let mut period: Value = serde_json::from_slice(&fs::read(&pooled_model).unwrap()).unwrap();
    period["scientific_model"]["random_effects"][1]["level"]["occasion"] = serde_json::json!({
        "trigger": {"kind": "series_change", "series": "period"},
        "sharing": {"mode": "independent"},
        "before_first_boundary": "reject"
    });
    let period_model = directory.join("period.model.json");
    fs::write(&period_model, serde_json::to_vec(&period).unwrap()).unwrap();
    let independent = inspect(&period_model, &events);
    assert_eq!(
        record_groups(&independent)[0],
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
    );
    assert_eq!(independent["summary"]["total_groups"], 8);
    // Subject 2's third period has a dose but no later observation.
    assert_eq!(
        independent["subjects"][1]["groups"][2]["informativeness"],
        "structurally_non_informative"
    );
    assert!(independent["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|warning| warning["code"] == "structurally_non_informative_groups"));

    // A rule reading an undeclared series is rejected against the event declarations.
    period["scientific_model"]["random_effects"][1]["level"]["occasion"]["trigger"]["series"] =
        "visit".into();
    fs::write(&period_model, serde_json::to_vec(&period).unwrap()).unwrap();
    let output = run(&[
        "inspect-occasions",
        period_model.to_str().unwrap(),
        events.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("does not declare"));
}
