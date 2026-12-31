//! Why a surface bank refuses group effects (issue #367, `docs/postre.md` section 5), measured: the
//! likelihood term of two subjects who share a site effect is not a sum of one function of each
//! subject's location, so no pair of subject surfaces holds it. Without the shared effect the same
//! two subjects' terms do add up, which is the control.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::group_occasion_population::{
    evaluate_population_group_aware, GroupOccasionPopulationSettings,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
use serde_json::json;

/// The subject effects' variance, and the site effect's.
const IIV: f64 = 0.04;
const SITE: f64 = 0.09;

/// One subject a site or two, with each subject's shift of log clearance as a covariate.
fn plan() -> ExecutableModelPlan {
    let effect = |id: &str| json!({"op": "random_effect", "id": id});
    let exponent = json!({"op": "add", "args": [
        {"op": "covariate", "id": "SHIFT"}, effect("ETA_CL"), effect("KAPPA_SITE")]});
    let parameter = |id: &str, value: f64, unit: &str, domain: &str, role: &str| json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role});
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "group-terms",
            "parameters": [parameter("CL", 4.0, "L/h", "positive", "structural"),
                           parameter("V", 20.0, "L", "positive", "structural"),
                           parameter("SIGMA_ADD", 0.3, "mg/L", "nonnegative", "residual")],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[IIV]]},
                {"id": "IOG", "effects": ["KAPPA_SITE"], "covariance": [[SITE]],
                 "level": {"group": {"covariate": "SITE"}}}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression":
                    {"op": "multiply", "args": [{"op": "fixed", "id": "CL"},
                                                {"op": "exp", "arg": exponent}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                            "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// Two subjects at the given shifts, at one site or at a site each.
fn population(shifts: [f64; 2], sites: [&str; 2]) -> SegmentedPopulation {
    let mut records = Vec::new();
    for (i, (shift, site)) in shifts.into_iter().zip(sites).enumerate() {
        let subject = format!("s{i}");
        let mut push = |mut record: serde_json::Value| {
            record["subject"] = json!(subject);
            record["order"] = json!(null);
            record["source_row"] = json!(records.len());
            records.push(record);
        };
        push(json!({"time": 0.0, "kind": "covariate_value", "covariate": "SITE", "value": site}));
        push(json!({"time": 0.0, "kind": "covariate_value", "covariate": "SHIFT", "value": shift}));
        push(json!({"time": 0.0, "kind": "dose", "administration": "iv", "amount": 100.0}));
        for time in [1.0, 4.0, 8.0] {
            let clearance = [4.4, 5.6][i];
            let value = 5.0 * math::exp(-clearance / 20.0 * time);
            push(json!({"time": time, "kind": "observation", "value": value}));
        }
    }
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [
            {"id": "SITE", "value": {"type": "categorical", "levels": ["A", "B"]},
             "missingness": {"policy": "forbidden"}},
            {"id": "SHIFT", "value": {"type": "numeric", "unit": "1", "lower": -5.0, "upper": 5.0},
             "missingness": {"policy": "forbidden"}}],
        "records": records,
    });
    let document = load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    compile_event_document(&document).unwrap()
}

/// The population's Laplace term, its groups' summed.
fn term(plan: &ExecutableModelPlan, shifts: [f64; 2], sites: [&str; 2]) -> f64 {
    let policy = RuntimePolicy::default();
    let settings = GroupOccasionPopulationSettings {
        tolerance: 1e-10,
        max_iterations: 200,
        generic_ode_solver: policy.generic_ode_solver,
        capture_failures: false,
    };
    let evaluation =
        evaluate_population_group_aware(plan, &population(shifts, sites), &settings, None, None)
            .unwrap();
    evaluation
        .groups
        .iter()
        .map(|group| {
            assert!(group.converged, "{shifts:?} {sites:?}");
            group.laplace_nll
        })
        .sum()
}

/// `f(h, h) - f(h, 0) - f(0, h) + f(0, 0)`: zero for any sum of one function of each location.
fn interaction(plan: &ExecutableModelPlan, step: f64, sites: [&str; 2]) -> f64 {
    let at = |first: f64, second: f64| term(plan, [first, second], sites);
    at(step, step) - at(step, 0.0) - at(0.0, step) + at(0.0, 0.0)
}

#[test]
fn a_shared_effect_leaves_no_term_a_subject() {
    let plan = plan();
    for step in [0.25, 0.5] {
        let shared = interaction(&plan, step, ["A", "A"]);
        let apart = interaction(&plan, step, ["A", "B"]);
        // Exact data on log clearance would give each member the variance IIV + SITE and the pair
        // the covariance SITE, whose cross term this is. The data here are close to exact.
        let total = IIV + SITE;
        let exact = -SITE / (total * total - SITE * SITE) * step * step;
        println!(
            "step {step}: one site {shared:.4} (exact data {exact:.4}), two sites {apart:.2e}"
        );
        assert!(apart.abs() < 1e-8, "the control does not add up: {apart}");
        assert!(
            shared < 0.5 * exact,
            "one site: {shared}, exact data {exact}"
        );
    }
}
