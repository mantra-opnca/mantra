//! A surface-exploration request is refused before any work, each refusal naming what is wrong:
//! the schema, the axes, a derived-metric evaluand's own contract, a design the evaluand is not
//! defined on, a design's own bounds, and summaries that name an unknown evaluand or a design
//! they do not apply to. Each case is one edit of a committed request that validates.

use mantra_explore::ExplorationRequest;
use serde_json::{json, Value};

fn fixture(name: &str) -> Value {
    let path = format!(
        "{}/../../validation/explore/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap()
}

fn parse(value: Value) -> ExplorationRequest {
    serde_json::from_value(value).unwrap()
}

fn refusal(value: Value) -> String {
    parse(value).validate().expect_err("the request is refused")
}

/// The committed request edited by `edit`, refused with a message containing `expected`.
fn assert_refused(name: &str, edit: impl Fn(&mut Value), expected: &str) {
    let base = fixture(name);
    parse(base.clone())
        .validate()
        .unwrap_or_else(|e| panic!("{name} validates as committed: {e}"));
    let mut edited = base;
    edit(&mut edited);
    let message = refusal(edited);
    assert!(message.contains(expected), "{name}: {message}");
}

#[test]
fn the_schema_and_the_axes_are_checked_first() {
    assert_refused(
        "cl_held.request.json",
        |r| r["schema_version"] = json!("mantra.surface-exploration-request/v0"),
        "unsupported schema_version \"mantra.surface-exploration-request/v0\"",
    );
    assert_refused(
        "cl_held.request.json",
        |r| r["axes"] = json!([]),
        "this design supports 1..=2 axes, got 0",
    );
    assert_refused(
        "cl_held.request.json",
        |r| r["axes"][0]["range"] = json!({"chart_offset": [0.3, -0.3]}),
        "axis CL: range must be finite with min < max",
    );
}

#[test]
fn a_derived_metric_evaluand_is_held_to_its_own_contract() {
    let name = "evaluand_auc.request.json";
    assert_refused(
        name,
        |r| r["evaluands"][0]["metric"] = json!("observed_laplace_hessian"),
        "derived_metric takes no `metric` (use `derived_metric`)",
    );
    assert_refused(
        name,
        |r| {
            r["evaluands"][0]["derived_metric"]["request"]["population"] =
                json!({"kind": "population", "draws": 10})
        },
        "a derived_metric evaluand needs population = typical",
    );
    assert_refused(
        name,
        |r| r["evaluands"][0]["derived_metric"]["metric"] = json!("cmax"),
        "derived_metric names metric \"cmax\", which is not in its request",
    );
    // Defined by the negative log likelihood: the radial audit and the gradient activity.
    assert_refused(
        name,
        |r| {
            r["axes"] = json!([{"target": {"kind": "parameter", "id": "CL"}}]);
            r["design"] = fixture("radial_observed_chart.request.json")["design"].clone();
        },
        "fisher_radial audits the negative log likelihood surface",
    );
    assert_refused(
        name,
        |r| r["summaries"] = json!([{"kind": "gradient_activity", "evaluand": "auc_simple_01"}]),
        "defined for the negative log likelihood evaluand only",
    );
}

#[test]
fn each_design_is_held_to_its_own_bounds() {
    assert_refused(
        "cl_held.request.json",
        |r| r["design"]["points_per_axis"] = json!(1),
        "points_per_axis must be at least 2",
    );
    assert_refused(
        "cl_held.request.json",
        |r| r["design"]["max_candidates"] = json!(10),
        "tensor grid of 13^1 points exceeds max_candidates = 10",
    );
    assert_refused(
        "sobol_indices.request.json",
        |r| r["design"]["log2_points"] = json!(0),
        "saltelli_sobol needs 1 <= log2_points <= 24 and replicates >= 1",
    );
    assert_refused(
        "radial_observed_chart.request.json",
        |r| {
            r["nuisance_treatment"] = json!({"kind": "materialized_point", "values": []});
        },
        "does not support materialized_point",
    );
    assert_refused(
        "radial_observed_chart.request.json",
        |r| {
            r["design"]["curve"] =
                json!({"kind": "geodesic", "steps_per_interval": 0, "metric_step": 1e-3})
        },
        "geodesic needs steps_per_interval >= 1 and a positive metric_step",
    );
}

#[test]
fn a_summary_names_a_declared_evaluand_and_a_design_it_applies_to() {
    assert_refused(
        "cl_profile.request.json",
        |r| r["summaries"][0]["evaluand"] = json!("auc"),
        "summary names unknown evaluand \"auc\"",
    );
    assert_refused(
        "cl_profile.request.json",
        |r| r["summaries"][0]["level"] = json!(1.5),
        "confidence level must lie in (0, 1)",
    );
    assert_refused(
        "radial_observed_chart.request.json",
        |r| {
            r["summaries"] = json!([{
                "kind": "profile_confidence_set", "evaluand": "population_nll", "level": 0.95
            }])
        },
        "profile_confidence_set needs a box design",
    );
    assert_refused(
        "radial_observed_chart.request.json",
        |r| {
            r["summaries"] =
                json!([{"kind": "projections", "evaluand": "population_nll", "bins": 4}])
        },
        "projections need a box design, not fisher_radial",
    );
    assert_refused(
        "sobol_indices.request.json",
        |r| r["summaries"][0]["bootstrap"] = json!({"resamples": 10, "seed": 1, "level": 0.9}),
        "bootstrap needs 100 <= resamples <= 100000 and a level in (0, 1)",
    );
}

/// A bound written with the first version's chart sides opens as the same bound its typed form is;
/// a side left out is open.
#[test]
fn a_bound_with_the_first_versions_sides_is_its_chart_range() {
    use mantra_explore::ChartBound;
    let bound = |value: Value| serde_json::from_value::<ChartBound>(value).unwrap();
    let target = json!({"kind": "parameter", "id": "V"});
    let both = bound(json!({"coordinate": target, "min": 1.0, "max": 3.0}));
    assert_eq!(
        both,
        bound(json!({"target": target, "range": {"chart": [1.0, 3.0]}}))
    );
    let open = bound(json!({"coordinate": target, "max": 3.0}));
    assert_eq!(
        open,
        bound(json!({"target": target, "range": {"chart": [null, 3.0]}}))
    );
    assert_ne!(both, open);
}

/// A caller's own objective brings no metric, and a metric that jumps has no surface of values.
#[test]
fn an_evaluand_without_a_metric_or_a_smooth_value_is_refused_where_one_is_read() {
    let supplied = json!({"id": "cost", "kind": "supplied_objective",
        "supplied": {"name": "Cost", "likelihood_scale": false}});
    assert_refused(
        "cl_held.request.json",
        |r| {
            r["evaluands"][0] = supplied.clone();
            r["evaluands"][0]["metric"] = json!("observed_laplace_hessian");
        },
        "a supplied_objective evaluand takes no `metric` or `derived_metric`",
    );
    assert_refused(
        "radial_observed_chart.request.json",
        |r| {
            r["evaluands"][0] = supplied.clone();
            r["summaries"] = json!([]);
        },
        "the supplied objective Cost has none here",
    );
    assert_refused(
        "evaluand_auc.request.json",
        |r| {
            r["evaluands"][0]["derived_metric"]["request"]["metrics"][0] = json!({"id": "auc",
                "kind": "crossing_count", "threshold": 1.0, "direction": "either"});
        },
        "derived_metric \"auc\" is not a real-valued metric",
    );
}
