//! Issue #49: the design space's refusals (the request's groups, samples, windows, costs, budget and
//! grid) and a named design's feasibility, each naming what it refuses, on one template subject.

use mantra_data::CanonicalEventDocument;
use mantra_design::sampling::*;
use mantra_model::{ModelPackage, RuntimePolicy};
use serde_json::{json, Value};
use std::path::PathBuf;

fn load() -> (ModelPackage, CanonicalEventDocument) {
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/design_criteria/fixtures");
    let model = std::fs::read_to_string(fixtures.join("oral_combined.model.json")).unwrap();
    let events = std::fs::read_to_string(fixtures.join("oral_four.events.json")).unwrap();
    (
        serde_json::from_str(&model).unwrap(),
        serde_json::from_str(&events).unwrap(),
    )
}

/// The eta-zero FIM of 24 subjects at 0.5, 2, 6 and 12 h; evaluate-only with the named designs.
fn base(designs: Value) -> Value {
    json!({
        "schema_version": EXPERIMENTAL_DESIGN_REQUEST_SCHEMA,
        "information": {"operator": {"kind": "individual_expected_fim_at_eta_zero", "step": 1e-6},
                        "local_point": {"coordinates": [
                            {"target": {"kind": "parameter", "id": "CL"}, "natural_value": 4.0},
                            {"target": {"kind": "parameter", "id": "V"}, "natural_value": 20.0},
                            {"target": {"kind": "parameter", "id": "Ka"}, "natural_value": 1.2}]}},
        "design": {"horizon": {"start": 0.0, "end": 24.0},
                   "groups": [{"id": "g", "subjects": ["subject-1"], "size": 24, "samples": [
                       {"id": "s1", "time": 0.5}, {"id": "s2", "time": 2.0},
                       {"id": "s3", "time": 6.0}, {"id": "s4", "time": 12.0}]}]},
        "search": {"mode": {"kind": "evaluate_only", "designs": designs}, "starts": 1, "seed": 1,
                   "max_iterations": 1, "gradient_tolerance": 1e-6, "start_spread": 1.0,
                   "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": false}},
    })
}

fn run_typed(request: &ExperimentalDesignRequest) -> Result<ExperimentalDesignReport, String> {
    let (package, template) = load();
    run_experimental_design(&package, &template, request, &RuntimePolicy::default())
        .map_err(|e| e.to_string())
}

fn run(request: Value) -> Result<ExperimentalDesignReport, String> {
    run_typed(&serde_json::from_value(request).map_err(|e| e.to_string())?)
}

fn refused(edit: impl FnOnce(&mut Value), expected: &str) {
    let mut request = base(json!([]));
    edit(&mut request);
    let error = run(request).expect_err(expected);
    assert!(error.contains(expected), "expected {expected:?} in {error}");
}

fn times(s1: f64, s2: f64, s3: f64, s4: f64) -> Value {
    json!({"s1": s1, "s2": s2, "s3": s3, "s4": s4})
}

#[test]
fn the_base_request_evaluates_its_baseline() {
    let report = run(base(json!([]))).unwrap();
    assert_eq!(report.baseline.status, EvaluationStatus::Evaluable);
    assert_eq!(
        report.information.expectation,
        "continuous observation model at eta = 0"
    );
}

/// A design for counts does not call its observation model continuous (issue #57).
#[test]
fn a_count_designs_information_is_not_called_continuous() {
    let (package, template) = load();
    let mut package = serde_json::to_value(&package).unwrap();
    let model = &mut package["scientific_model"];
    model["endpoints"][0]["likelihood"] = json!({"kind": "poisson"});
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["role"] != "residual");
    let package: ModelPackage = serde_json::from_value(package).unwrap();
    // A count's Fisher weight has no closed-form derivative in the time; the exact rule refuses it.
    let mut request = base(json!([]));
    request["information"]["time_derivative"] =
        json!({"method": "central_difference", "step_fraction": 1e-4});
    let request: ExperimentalDesignRequest = serde_json::from_value(request).unwrap();
    let report =
        run_experimental_design(&package, &template, &request, &RuntimePolicy::default()).unwrap();
    assert_eq!(
        report.baseline.status,
        EvaluationStatus::Evaluable,
        "{:?}",
        report.baseline.message
    );
    assert_eq!(
        report.information.expectation,
        "declared observation model at eta = 0"
    );
    assert!(report
        .information
        .random_effect_treatment
        .contains("can overstate the marginal information"));
}

#[test]
fn the_design_spaces_groups_samples_and_constraints_are_refused_by_name() {
    refused(
        |r| r["design"]["min_spacing"] = json!(-1.0),
        "design: min_spacing must be finite and nonnegative",
    );
    refused(
        |r| r["design"]["groups"] = json!([]),
        "design: at least one group is required",
    );
    refused(
        |r| r["design"]["groups"][0]["id"] = json!(" "),
        "design: group id \" \" is empty or repeated",
    );
    refused(
        |r| r["design"]["groups"][0]["subjects"] = json!([]),
        "design: group g needs subjects and samples",
    );
    refused(
        |r| r["design"]["groups"][0]["min_spacing"] = json!(-0.5),
        "design: group g: min_spacing must be nonnegative",
    );
    refused(
        |r| r["design"]["groups"][0]["samples"][0]["cost"] = json!(-1.0),
        "design: sample s1: time and cost must be finite, cost nonnegative",
    );
    refused(
        |r| r["design"]["groups"][0]["samples"][1]["windows"] = json!([[3.0, 1.0]]),
        "design: sample s2: window (3.0, 1.0) is not a finite interval",
    );
    refused(
        |r| r["design"]["groups"][0]["samples"][1]["time"] = json!(0.5),
        "design: group g: samples s1 and s2 of one endpoint share a baseline time",
    );
    refused(
        |r| r["design"]["groups"][0]["subjects"] = json!(["subject-1", "nobody"]),
        "design: group g: template has no subject nobody",
    );
    refused(
        |r| {
            r["design"]["groups"][0]["samples"]
                .as_array_mut()
                .unwrap()
                .push(json!({"id": "s5", "time": 20.0}))
        },
        "design: subject subject-1 has no observation at sample s5's time 20",
    );
    refused(
        |r| r["design"]["groups"][0]["sample_count"] = json!({"min": 3, "max": 2}),
        "design: group g: sample_count limits are empty",
    );
    refused(
        |r| r["design"]["groups"][0]["size"] = json!(0),
        "design: group g has size 0",
    );
    refused(
        |r| r["design"]["groups"][0]["subject_cost"] = json!(-2.0),
        "design: group g: subject_cost must be nonnegative",
    );
    refused(
        |r| r["design"]["budget"] = json!({"total": 0.0}),
        "design: budget total must be positive and finite",
    );
    refused(
        |r| r["design"]["grid"] = json!({"times": [1.0, 3.0, 2.0]}),
        "design: grid times must be finite and strictly ascending",
    );
    refused(
        |r| r["design"]["grid"] = json!({"times": []}),
        "design: grid times must be finite and strictly ascending",
    );
}

/// A named design must name every group and only the space's groups and samples, and give every
/// sample that is not optional a time.
#[test]
fn a_named_design_that_does_not_fit_the_space_is_refused_by_name() {
    let refuse = |designs: Value, expected: &str| {
        let error = run(base(designs)).expect_err(expected);
        assert!(error.contains(expected), "expected {expected:?} in {error}");
    };
    refuse(
        json!([{"id": "elsewhere", "groups": [{"group": "x", "times": {}}]}]),
        "design elsewhere: has no group g",
    );
    refuse(
        json!([{"id": "extra", "groups": [{"group": "g", "times": {"s9": 1.0}}]}]),
        "design extra: group g has no sample s9",
    );
    refuse(
        json!([{"id": "short", "groups": [{"group": "g", "times": {"s1": 1.0, "s3": 6.0, "s4": 12.0}}]}]),
        "design short: sample s2 is not optional and has no time",
    );
    refuse(
        json!([{"id": "two", "groups": [
            {"group": "g", "times": times(0.5, 2.0, 6.0, 12.0)},
            {"group": "x", "times": {}}]}]),
        "design two: names a group the design space does not have",
    );
}

/// A design that names the space but breaks one of its constraints is evaluated as infeasible and
/// says which constraint, never scored; an optional sample left out is feasible and scored without
/// it.
#[test]
fn an_infeasible_named_design_is_reported_with_the_constraint_it_breaks() {
    let mut r = base(json!([
        {"id": "late", "groups": [{"group": "g", "times": times(0.5, 2.0, 6.0, 30.0)}]},
        {"id": "empty", "groups": [{"group": "g", "times": times(0.5, 2.0, 6.0, 12.0), "size": 0}]},
        {"id": "drop", "groups": [{"group": "g", "times": {"s1": 0.5, "s2": 2.0, "s3": 6.0}}]},
        {"id": "moved", "groups": [{"group": "g", "times": times(0.5, 2.0, 6.0, 12.0)}]}]));
    r["design"]["groups"][0]["samples"][3]["role"] = json!("optional");
    r["design"]["groups"][0]["samples"][0]["role"] = json!("fixed");
    let mut req: ExperimentalDesignRequest = serde_json::from_value(r).unwrap();
    // A fixed sample moved by one ulp passes the named design's tolerance and fails the exact check.
    let SearchMode::EvaluateOnly { designs } = &mut req.search.mode else {
        unreachable!()
    };
    designs[3].groups[0]
        .times
        .insert("s1".into(), f64::from_bits(0.5_f64.to_bits() + 1));
    let report = run_typed(&req).unwrap();
    let evaluated = &report.evaluated;
    let message = |i: usize| evaluated[i].message.clone().unwrap_or_default();
    assert_eq!(evaluated[0].status, EvaluationStatus::Infeasible);
    assert!(
        message(0).contains("infeasible design: sample s4 at 30 is outside the horizon (0, 24)"),
        "{}",
        message(0)
    );
    assert_eq!(evaluated[1].status, EvaluationStatus::Infeasible);
    assert!(message(1).contains("group g has size 0"), "{}", message(1));
    assert_eq!(evaluated[3].status, EvaluationStatus::Infeasible);
    assert!(
        message(3).contains("fixed sample s1 moved to 0.5000000000000001"),
        "{}",
        message(3)
    );
    // Leaving the optional sample out loses information: a smaller D, and the design says so.
    assert_eq!(evaluated[2].status, EvaluationStatus::Evaluable);
    assert!(!evaluated[2].design.groups[0].times.contains_key("s4"));
    assert!(evaluated[2].value.unwrap() < report.baseline.value.unwrap());
}

/// A non-finite time cannot be written in JSON; on the typed request it is infeasible by name.
#[test]
fn a_non_finite_named_time_is_infeasible_by_name() {
    let mut req: ExperimentalDesignRequest = serde_json::from_value(base(json!([
        {"id": "nan", "groups": [{"group": "g", "times": times(0.5, 2.0, 6.0, 12.0)}]}])))
    .unwrap();
    let SearchMode::EvaluateOnly { designs } = &mut req.search.mode else {
        unreachable!()
    };
    designs[0].groups[0].times.insert("s3".into(), f64::NAN);
    let report = run_typed(&req).unwrap();
    let message = report.evaluated[0].message.clone().unwrap();
    assert!(message.contains("sample s3 has time NaN"), "{message}");
}

/// The simulation-estimation settings are checked before any replicate is simulated.
#[test]
fn malformed_simulation_estimation_settings_are_refused_by_name() {
    let with = |spec: Value| {
        let mut r = base(json!([]));
        r["simulation_estimation"] = spec;
        run(r).expect_err("refused")
    };
    let spec = |replicates: usize, multiplier: f64, level: f64| {
        json!({"replicates": replicates, "seed": 3, "start_multiplier": multiplier,
               "max_iterations": 5, "level": level})
    };
    let error = with(spec(0, 1.2, 0.95));
    assert!(
        error.contains(
            "simulation_estimation needs replicates >= 1 and a positive finite start_multiplier"
        ),
        "{error}"
    );
    let error = with(spec(2, 0.0, 0.95));
    assert!(
        error.contains("positive finite start_multiplier"),
        "{error}"
    );
    let error = with(spec(2, 1.2, 0.8));
    assert!(
        error.contains("simulation_estimation.level must be 0.90, 0.95 or 0.99"),
        "{error}"
    );
    let mut timed = spec(2, 1.2, 0.95);
    timed["timing"] = json!({"half_width": -0.5});
    let error = with(timed);
    assert!(
        error.contains("a timing perturbation's half_width must be finite and nonnegative"),
        "{error}"
    );
}
