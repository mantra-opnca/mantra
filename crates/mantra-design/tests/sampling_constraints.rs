//! Issue #49: the design space's constraints, adversarially. Every refusal is the edit alone (the
//! base request runs); every emitted exact design compiles as a canonical event document; the open
//! constraints are open (a design on a window edge, at exactly the minimum spacing or on a dose time
//! without a declared order is infeasible); optional samples, count limits, budgets and the clinical
//! grid are discrete decisions the report names. The constrained optima against an independent
//! oracle are `validation/design_constraints`.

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

fn subjects() -> Vec<String> {
    (1..=24).map(|i| format!("subject-{i}")).collect()
}

/// The #45 oral template (24 subjects at 2, 6, 12 h), eta-zero FIM, D-criterion.
fn base() -> Value {
    json!({
        "schema_version": EXPERIMENTAL_DESIGN_REQUEST_SCHEMA,
        "information": {"operator": {"kind": "individual_expected_fim_at_eta_zero", "step": 1e-6},
                        "local_point": {"coordinates": [
                            {"target": {"kind": "parameter", "id": "CL"}, "natural_value": 4.0},
                            {"target": {"kind": "parameter", "id": "V"}, "natural_value": 20.0},
                            {"target": {"kind": "parameter", "id": "Ka"}, "natural_value": 1.2}]}},
        "design": {"horizon": {"start": 0.0, "end": 24.0},
                   "groups": [{"id": "all", "subjects": subjects(), "samples": [
                       {"id": "s1", "time": 2.0}, {"id": "s2", "time": 6.0}, {"id": "s3", "time": 12.0}]}]},
        "search": {"starts": 3, "seed": 7, "max_iterations": 60, "gradient_tolerance": 1e-6,
                   "start_spread": 1.0, "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": false}},
    })
}

fn run_value(request: Value) -> Result<ExperimentalDesignReport, String> {
    run_with(request, &load().1)
}

fn run_with(
    request: Value,
    template: &CanonicalEventDocument,
) -> Result<ExperimentalDesignReport, String> {
    let req: ExperimentalDesignRequest =
        serde_json::from_value(request).map_err(|e| e.to_string())?;
    run_experimental_design(&load().0, template, &req, &RuntimePolicy::default())
        .map_err(|e| e.to_string())
}

fn refused(edit: impl FnOnce(&mut Value), expected: &str) {
    let mut request = base();
    edit(&mut request);
    let error = run_value(request).expect_err(expected);
    assert!(error.contains(expected), "expected {expected:?} in {error}");
}

fn evaluate_only(designs: Value) -> Value {
    let mut request = base();
    request["search"]["mode"] = json!({"kind": "evaluate_only", "designs": designs});
    request
}

fn design(id: &str, times: Value) -> Value {
    json!({"id": id, "groups": [{"group": "all", "times": times}]})
}

#[test]
fn the_base_request_runs_so_each_refusal_is_the_edit_alone() {
    let report = run_value(base()).unwrap();
    assert!(report.selected.unwrap().value.is_some());
}

#[test]
fn the_design_space_is_checked_before_anything_is_computed() {
    refused(
        |r| r["schema_version"] = json!("mantra.experimental-design-request/v1alpha1"),
        "schema_version must be",
    );
    refused(
        |r| r["search"]["starts"] = json!(0),
        "search settings must be positive",
    );
    refused(
        |r| r["design"]["horizon"] = json!({"start": 5.0, "end": 1.0}),
        "is not a finite interval",
    );
    refused(
        |r| r["design"]["groups"][0]["samples"][1]["id"] = json!("s1"),
        "is empty or repeated",
    );
    refused(
        |r| r["design"]["groups"][0]["samples"][0]["windows"] = json!([[1.0, 3.0], [2.5, 4.0]]),
        "windows overlap",
    );
    refused(
        |r| {
            r["design"]["groups"][0]["samples"][0]["role"] = json!("fixed");
            r["design"]["groups"][0]["samples"][0]["windows"] = json!([[1.0, 3.0]]);
        },
        "is fixed and has windows",
    );
    refused(
        |r| r["design"]["groups"][0]["samples"][2]["time"] = json!(30.0),
        "is not inside the horizon",
    );
    refused(
        |r| r["design"]["groups"][0]["subjects"] = json!(["subject-1"]),
        "template subject subject-10 is in no group",
    );
    refused(
        |r| {
            r["design"]["groups"][0]["subjects"] = json!(subjects()[..12]);
            r["design"]["groups"].as_array_mut().unwrap().push(json!({"id": "b", "subjects": subjects()[11..],
            "samples": [{"id": "t1", "time": 2.0}, {"id": "t2", "time": 6.0}, {"id": "t3", "time": 12.0}]}));
        },
        "is in more than one group",
    );
    refused(
        |r| {
            r["design"]["groups"][0]["samples"]
                .as_array_mut()
                .unwrap()
                .pop();
        },
        "is not a sample of group all",
    );
    refused(
        |r| r["design"]["groups"][0]["samples"][2]["time"] = json!(13.0),
        "is not a sample of group all",
    );
    refused(
        |r| r["design"]["tie_orders"] = json!({"nope": 1}),
        "tie_orders names an unknown sample",
    );
    refused(
        |r| r["design"]["allocation"] = json!({"total_subjects": 24}),
        "an allocation needs at least two groups",
    );
}

/// The constraints are open: a design on a window edge, at exactly the minimum spacing, or outside
/// the horizon is infeasible, reported by name, never evaluated as though it were not.
#[test]
fn an_open_constraint_is_infeasible_on_its_boundary() {
    let mut request = evaluate_only(json!([
        design("on_window_edge", json!({"s1": 1.0, "s2": 6.0, "s3": 12.0})),
        design(
            "at_minimum_spacing",
            json!({"s1": 2.0, "s2": 4.0, "s3": 12.0})
        ),
        design("just_inside", json!({"s1": 1.0001, "s2": 6.0, "s3": 12.0})),
        design("out_of_order", json!({"s1": 7.0, "s2": 6.0, "s3": 12.0})),
    ]));
    request["design"]["groups"][0]["samples"][0]["windows"] = json!([[1.0, 3.0]]);
    request["design"]["min_spacing"] = json!(2.0);
    let report = run_value(request).unwrap();
    let status: Vec<_> = report
        .evaluated
        .iter()
        .map(|e| (e.design.id.as_str(), e.status, e.message.clone()))
        .collect();
    assert_eq!(status[0].1, EvaluationStatus::Infeasible, "{status:?}");
    assert!(status[0]
        .2
        .as_ref()
        .unwrap()
        .contains("in none of its windows"));
    assert_eq!(status[1].1, EvaluationStatus::Infeasible);
    assert!(status[1]
        .2
        .as_ref()
        .unwrap()
        .contains("not more than 2 apart"));
    assert_eq!(status[2].1, EvaluationStatus::Evaluable);
    assert_eq!(status[3].1, EvaluationStatus::Infeasible);
}

/// A sample that lands on a dose's time is infeasible unless the request orders the two records.
#[test]
fn a_sample_on_a_dose_time_needs_a_declared_order() {
    let mut request = evaluate_only(json!([design(
        "on_the_dose",
        json!({"s1": 0.0, "s2": 6.0, "s3": 12.0})
    )]));
    request["design"]["horizon"]["start"] = json!(-1.0);
    let report = run_value(request.clone()).unwrap();
    let e = &report.evaluated[0];
    assert_eq!(e.status, EvaluationStatus::Infeasible);
    assert!(
        e.message.as_ref().unwrap().contains("declare tie_orders"),
        "{:?}",
        e.message
    );
    request["design"]["tie_orders"] = json!({"s1": 1});
    let report = run_value(request).unwrap();
    // Ordered, the design is feasible (a sample at the dose time predicts zero, so its information may
    // still be singular: that is evaluability, not feasibility).
    assert_ne!(
        report.evaluated[0].status,
        EvaluationStatus::Infeasible,
        "{:?}",
        report.evaluated[0].message
    );
}

/// A fixed sample stays: a design that moves it is refused.
#[test]
fn a_fixed_sample_cannot_move() {
    let mut request = evaluate_only(json!([design(
        "moved",
        json!({"s1": 3.0, "s2": 6.0, "s3": 12.0})
    )]));
    request["design"]["groups"][0]["samples"][0]["role"] = json!("fixed");
    let error = run_value(request).unwrap_err();
    assert!(error.contains("fixed sample s1 is at 3"), "{error}");
    // and the search keeps it where it is
    let mut request = base();
    request["design"]["groups"][0]["samples"][0]["role"] = json!("fixed");
    let report = run_value(request).unwrap();
    assert_eq!(report.selected.unwrap().design.groups[0].times["s1"], 2.0);
}

/// An optional sample is a discrete choice: every branch is searched and named, the selected design
/// that leaves it out lists the record it removed, and the document still compiles. Count limits and a
/// budget prune branches by name.
#[test]
fn optional_samples_count_limits_and_budgets_are_discrete_choices() {
    let mut request = base();
    // Two samples inform CL and V with Ka known (the principal block), so both branches are evaluable.
    request["parameters"] = json!({"treatment": {"treatment": "principal_block", "interest": [{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}]}});
    request["design"]["groups"][0]["samples"][2]["role"] = json!("optional");
    request["design"]["groups"][0]["samples"][2]["cost"] = json!(1.0);
    let report = run_value(request.clone()).unwrap();
    let search = report.search.as_ref().unwrap();
    assert_eq!(search.branches.len(), 2);
    assert_eq!(
        search.selected_branch, "all",
        "a third sample never loses information"
    );
    // A budget the third sample does not fit: the reduced branch wins, the record is listed removed.
    request["design"]["budget"] = json!({"total": 24.0 * 0.5});
    let report = run_value(request.clone()).unwrap();
    assert_eq!(report.search.as_ref().unwrap().selected_branch, "-s3");
    let events = report.selected_events.as_ref().unwrap();
    assert_eq!(events.removed.len(), 24);
    assert!(events.removed.iter().all(|r| r.sample == "s3"));
    compile_event_document(&events.document).unwrap();
    assert_eq!(
        report.baseline.status,
        EvaluationStatus::Infeasible,
        "the baseline takes the optional sample over budget"
    );
    // A count limit of exactly two samples leaves one branch.
    request["design"]["budget"] = Value::Null;
    request["design"]["groups"][0]["sample_count"] = json!({"min": 2, "max": 2});
    let report = run_value(request).unwrap();
    assert_eq!(report.search.unwrap().branches.len(), 1);
}

/// A sample with disjoint windows is searched in each, as branches; the selected time is inside one
/// of them.
#[test]
fn disjoint_windows_are_branches() {
    let mut request = base();
    request["design"]["groups"][0]["samples"][2]["windows"] = json!([[8.0, 10.0], [11.0, 16.0]]);
    let report = run_value(request).unwrap();
    let search = report.search.as_ref().unwrap();
    assert_eq!(search.branches.len(), 2);
    let t = report.selected.unwrap().design.groups[0].times["s3"];
    assert!((8.0 < t && t < 10.0) || (11.0 < t && t < 16.0), "{t}");
}

/// With a clinical grid, the exact design's times are grid points: a discrete search around the
/// continuous optimum, re-evaluated, never rounded silently.
#[test]
fn a_clinical_grid_is_a_discrete_search() {
    let mut request = base();
    request["design"]["grid"] =
        json!({"times": [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0], "neighbours": 1});
    let report = run_value(request).unwrap();
    let grid = report.grid.as_ref().unwrap();
    let selected = &report.selected.as_ref().unwrap().design.groups[0].times;
    assert!(
        selected
            .values()
            .all(|t| [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0].contains(t)),
        "{selected:?}"
    );
    assert!(grid.selected_value.unwrap() >= grid.nearest_value.unwrap());
    assert!(grid.continuous_value.unwrap() >= grid.selected_value.unwrap());
}

/// An exact design whose sizes differ from the template is materialized with cloned subjects and the
/// lineage of every record.
#[test]
fn a_resized_group_is_materialized_with_lineage() {
    let mut request = base();
    request["design"]["groups"][0]["size"] = json!(30);
    let report = run_value(request).unwrap();
    let events = report.selected_events.unwrap();
    let subjects: std::collections::BTreeSet<_> = events
        .document
        .records
        .iter()
        .map(|r| r.subject.0.clone())
        .collect();
    assert_eq!(subjects.len(), 30);
    assert_eq!(events.lineage.len(), events.document.records.len());
    assert!(events
        .lineage
        .iter()
        .all(|l| l.template_subject.starts_with("subject-")));
    compile_event_document(&events.document).unwrap();
}
