//! The listing of a fit's coordinates (issue #507): each by the declared thing it moves, on both
//! scales, with the limits a request resolves to by the fitter's own resolver.

use mantra_fit::coordinate_listing::{model_coordinates, LimitsOf};
use mantra_fit::{global_search::GlobalSearchRequest, ConventionalTrustRegion};
use mantra_model::{ExecutableModelPlan, ModelPackage};
use mantra_types::math::{exp, ln};
use serde_json::{json, Value};

/// The oral model with its declared ids replaced, so that nothing can be read from their spelling.
fn plan(rename: &[(&str, &str)], edit: impl Fn(&mut Value)) -> ExecutableModelPlan {
    let mut text = include_str!("../../../fixtures/one_compartment_oral.model.json").to_string();
    for (from, to) in rename {
        text = text.replace(&format!("\"{from}\""), &format!("\"{to}\""));
    }
    let mut document: Value = serde_json::from_str(&text).unwrap();
    edit(&mut document);
    let package: ModelPackage = serde_json::from_value(document).unwrap();
    package.compile().unwrap()
}

fn listed(plan: &ExecutableModelPlan, limits: LimitsOf<'_>) -> Value {
    serde_json::to_value(model_coordinates(plan, limits).unwrap()).unwrap()
}

fn row<'a>(listing: &'a Value, target: &Value) -> &'a Value {
    listing["coordinates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["target"] == *target)
        .unwrap_or_else(|| panic!("no {target} in {listing}"))
}

fn near(value: &Value, expected: f64) {
    let value = value.as_f64().unwrap();
    assert!(
        (value - expected).abs() <= 1e-12 * expected.abs().max(1.0),
        "{value} {expected}"
    );
}

#[test]
fn a_coordinate_is_listed_by_what_it_moves_whatever_it_is_called() {
    let plain = plan(&[], |_| ());
    let misleading = plan(
        &[("CL", "log_CL"), ("V", "omega_V"), ("ETA_CL", "CL")],
        |_| (),
    );
    let (plain, misleading) = (
        listed(&plain, LimitsOf::Nothing),
        listed(&misleading, LimitsOf::Nothing),
    );
    let numbers = |listing: &Value| {
        listing["coordinates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let mut row = row.clone();
                row.as_object_mut().unwrap().remove("target");
                row
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(numbers(&plain), numbers(&misleading));
    let clearance = row(&misleading, &json!({"kind": "parameter", "id": "log_CL"}));
    assert_eq!(clearance["scale"], "log scale");
    near(&clearance["natural_start"], 4.0);
    near(&clearance["chart_start"], ln(4.0));
    assert_eq!(clearance["unit"], 1.0);
    assert!(clearance.get("limits").is_none());
}

#[test]
fn a_box_is_shown_on_both_scales_low_side_first() {
    // A parameter below its bound falls as its coordinate rises: the natural limits swap ends.
    let plan = plan(&[], |document| {
        document["scientific_model"]["parameters"][1]["domain"] =
            json!({"less_than": {"upper": 100.0}});
    });
    let request: ConventionalTrustRegion = serde_json::from_value(json!({"bounds": [
        {"target": {"kind": "parameter", "id": "CL"}, "range": {"natural": [1.0, 3.0]}},
        {"target": {"kind": "parameter", "id": "V"}, "range": {"natural": [10.0, null]}},
    ]}))
    .unwrap();
    let listing = listed(&plan, LimitsOf::TrustRegion(&request));
    assert_eq!(listing["limits_of"], "conventional_trust_region");
    let clearance = &row(&listing, &json!({"kind": "parameter", "id": "CL"}))["limits"];
    near(&clearance["chart"][0], 0.0);
    near(&clearance["chart"][1], ln(3.0));
    near(&clearance["natural"][1], 3.0);
    assert_eq!(clearance["start_inside"], false, "4 is above 3");
    let volume = &row(&listing, &json!({"kind": "parameter", "id": "V"}))["limits"];
    near(&volume["natural"][0], 10.0);
    assert!(volume["natural"][1].is_null());
    assert!(
        volume["chart"][0].is_null(),
        "the low side in V is the high side on its chart"
    );
    near(&volume["chart"][1], ln(90.0));
    assert_eq!(volume["start_inside"], true);
}

#[test]
fn a_search_s_box_is_listed_and_what_a_fit_refuses_is_refused() {
    let plan = plan(&[], |_| ());
    let search = |target: Value, range: Value| -> GlobalSearchRequest {
        serde_json::from_value(json!({
            "schema_version": "mantra.global-search-request/v1alpha2",
            "algorithm": {"kind": "multistart", "starts": 4, "include_package_start": true,
                          "same_optimum_radius": 0.05},
            "coordinates": [{"target": target, "range": range}],
            "held": "package_values", "box_policy": {"kind": "reflect"},
            "budget": {"evaluations": 5}, "seed": 1,
            "polish": {"optimizer": "rtr", "representatives": 2, "alternative_optimum_tolerance": 0.01},
        }))
        .unwrap()
    };
    let named = json!({"kind": "parameter", "id": "CL"});
    let request = search(named.clone(), json!({"chart_offset": [-1.0, 2.0]}));
    let listing = listed(&plan, LimitsOf::Search(&request));
    assert_eq!(listing["limits_of"], "global_search");
    let limits = &row(&listing, &named)["limits"];
    near(&limits["natural"][0], 4.0 * exp(-1.0));
    near(&limits["natural"][1], 4.0 * exp(2.0));

    let unknown = search(
        json!({"kind": "parameter", "id": "CLEARANCE"}),
        json!({"natural": [1, 2]}),
    );
    let refused = model_coordinates(&plan, LimitsOf::Search(&unknown)).unwrap_err();
    assert!(refused.to_string().contains("CLEARANCE"), "{refused}");
    let label = search(json!("log_CL"), json!({"chart": [0, 2]}));
    let refused = model_coordinates(&plan, LimitsOf::Search(&label))
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains(r#"{"kind":"parameter","id":"CL"}"#),
        "{refused}"
    );
}

#[test]
fn what_no_fit_estimates_is_listed_with_why_and_a_missing_unit_is_said() {
    let plan = plan(&[], |document| {
        document["scientific_model"]["parameters"][2]["domain"] = json!("real");
    });
    let request = serde_json::from_value(json!({
        "schema_version": mantra_model::held::HELD_PARAMETER_REQUEST_SCHEMA,
        "held": [{"kind": "parameter", "id": "CL"}],
    }))
    .unwrap();
    let held = mantra_model::held::resolve_held_parameters(&plan.model, &request).unwrap();
    let held = plan.with_held_parameters(&held).unwrap();
    let listing = model_coordinates(&held, LimitsOf::Nothing).unwrap();
    assert_eq!(listing.not_estimated.len(), 1);
    assert_eq!(listing.not_estimated[0].parameter, "CL");
    assert!(listing.not_estimated[0].reason.contains("held"));
    let text = listing.text();
    assert!(
        text.contains("Ka: natural scale, starts at 1.2; has no unit of its own"),
        "{text}"
    );
    assert!(text.contains("not estimated: CL"), "{text}");
}
