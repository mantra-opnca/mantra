//! Issue #49: subject allocation's declared behaviour. The relaxed weights, the exact allocation and
//! the joint search against an independent oracle are `validation/design_allocation`.

use mantra_data::{compile_event_document, CanonicalEventDocument};
use mantra_design::sampling::*;
use mantra_model::{ModelPackage, RuntimePolicy};
use serde_json::{json, Value};
use std::path::PathBuf;

fn load() -> (ModelPackage, CanonicalEventDocument) {
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/design_sampling/fixtures");
    let model = std::fs::read_to_string(fixtures.join("oral.model.json")).unwrap();
    let events = std::fs::read_to_string(fixtures.join("oral.events.json")).unwrap();
    (
        serde_json::from_str(&model).unwrap(),
        serde_json::from_str(&events).unwrap(),
    )
}

/// Two groups of twelve template subjects with the same fixed schedule (2, 6, 12 h): every allocation
/// of N gives the same information, so the exact allocations are all tied.
fn two_identical_groups(allocation: Value) -> Value {
    let subjects = |range: std::ops::Range<usize>| -> Vec<String> {
        range.map(|i| format!("subject-{i}")).collect()
    };
    let samples = |prefix: &str| {
        json!([
        {"id": format!("{prefix}1"), "time": 2.0, "role": "fixed"},
        {"id": format!("{prefix}2"), "time": 6.0, "role": "fixed"},
        {"id": format!("{prefix}3"), "time": 12.0, "role": "fixed"}])
    };
    json!({
        "schema_version": EXPERIMENTAL_DESIGN_REQUEST_SCHEMA,
        "information": {"operator": {"kind": "individual_expected_fim_at_eta_zero", "step": 1e-6},
                        "local_point": {"coordinates": [
                            {"target": {"kind": "parameter", "id": "CL"}, "natural_value": 4.0},
                            {"target": {"kind": "parameter", "id": "V"}, "natural_value": 20.0},
                            {"target": {"kind": "parameter", "id": "Ka"}, "natural_value": 1.2}]}},
        "design": {"horizon": {"start": 0.0, "end": 24.0},
                   "groups": [
                       {"id": "a", "subjects": subjects(1..13), "samples": samples("a"), "subject_cost": 1.0},
                       {"id": "b", "subjects": subjects(13..25), "samples": samples("b"), "subject_cost": 2.0, "min_size": 2}],
                   "allocation": allocation},
        "search": {"starts": 2, "seed": 3, "max_iterations": 50, "gradient_tolerance": 1e-8,
                   "start_spread": 1.0, "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": false}},
    })
}

fn run(request: Value) -> Result<ExperimentalDesignReport, String> {
    let (package, template) = load();
    let req: ExperimentalDesignRequest =
        serde_json::from_value(request).map_err(|e| e.to_string())?;
    run_experimental_design(&package, &template, &req, &RuntimePolicy::default())
        .map_err(|e| e.to_string())
}

#[test]
fn equal_allocations_are_reported_as_ties_and_the_floor_holds() {
    let report = run(two_identical_groups(json!({"total_subjects": 20}))).unwrap();
    let allocation = report.allocation.as_ref().unwrap();
    let exhaustive = allocation.exhaustive.as_ref().unwrap();
    // b >= 2: a from 0 to 18, nineteen allocations, all tied.
    assert_eq!(exhaustive.count, 19);
    assert_eq!(exhaustive.ties.len(), 19, "{:?}", exhaustive.ties);
    assert!(allocation.selected.sizes[1] >= 2);
    assert_eq!(allocation.selected.sizes.iter().sum::<usize>(), 20);
    let events = report.selected_events.unwrap();
    let subjects: std::collections::BTreeSet<_> = events
        .document
        .records
        .iter()
        .map(|r| r.subject.0.clone())
        .collect();
    assert_eq!(subjects.len(), 20);
    compile_event_document(&events.document).unwrap();
}

#[test]
fn a_budget_prunes_the_allocations() {
    let mut request = two_identical_groups(json!({"total_subjects": 20}));
    // cost = n_a + 2 n_b <= 26 with n_a + n_b = 20 leaves n_b <= 6.
    request["design"]["budget"] = json!({"total": 26.0});
    let report = run(request).unwrap();
    let allocation = report.allocation.as_ref().unwrap();
    let sizes = &allocation.selected.sizes;
    assert!(sizes[0] + 2 * sizes[1] <= 26, "{sizes:?}");
    let exhaustive = allocation.exhaustive.as_ref().unwrap();
    assert!(exhaustive.ties.iter().all(|s| s[0] + 2 * s[1] <= 26));
    assert_eq!(
        exhaustive.ties.len(),
        5,
        "b from 2 to 6: {:?}",
        exhaustive.ties
    );
}

#[test]
fn an_allocation_must_be_able_to_meet_its_floors() {
    let error = run(two_identical_groups(json!({"total_subjects": 2}))).unwrap_err();
    assert!(
        error.contains("must exceed the sum of the groups' min_size"),
        "{error}"
    );
}
