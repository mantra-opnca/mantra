//! Issue #317: the derivatives a processed value carries, at every order the Laplace objective
//! reads, against finite differences of the order below.
//!
//! The model is one-compartment oral absorption written as a `generic_ode`, so the peak and both
//! threshold crossings are interior instants that move with the random effects (clearance and
//! absorption rate). A value's derivatives are wrong under any plausible shortcut: the envelope
//! theorem alone (no motion of the instant: wrong second order), a crossing time held fixed (a
//! duration with no derivative), or a quadrature read at the wrong edge.
//!
//! The [`Variant::Lagged`] model fixes the absorption rate and lets the model supply each dose's
//! lag, `LAG exp(ETA_LAG)`; the window is the 12 h after the second dose's administration, so both
//! its edges move with the lag while the first dose's tail inside it does not: every value moves
//! with the lag, and a window whose edges stood still would give the wrong derivatives.
#![allow(clippy::needless_range_loop)]

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GenericOdeTolerances,
    GradingPolicy,
};
use serde_json::{json, Value};

const METRICS: &[(&str, &str)] = &[
    ("CMAX", r#"{"kind": "maximum"}"#),
    ("TMAX", r#"{"kind": "time_of_maximum", "tie": "first"}"#),
    ("AUC", r#"{"kind": "integral"}"#),
    ("CAVG", r#"{"kind": "time_weighted_average"}"#),
    ("CVAL", r#"{"kind": "value_at_time", "time": 6.0}"#),
    (
        "TABOVE",
        r#"{"kind": "duration_above", "threshold": 4.0, "boundary": "strict"}"#,
    ),
    (
        "TRISE",
        r#"{"kind": "first_crossing", "threshold": 4.0, "direction": "rising"}"#,
    ),
    (
        "TFALL",
        r#"{"kind": "last_crossing", "threshold": 4.0, "direction": "falling"}"#,
    ),
    ("EXCESS", r#"{"kind": "excess_integral", "threshold": 4.0}"#),
    (
        "SLOPE",
        r#"{"kind": "slope_at_time", "time": 3.0, "side": "after"}"#,
    ),
    (
        "DROP",
        r#"{"kind": "change_from_reference_at_time", "time": 8.0, "direction": "decrease",
                 "reference": {"kind": "trajectory_value", "time": 2.5}}"#,
    ),
];

fn unit(id: &str) -> &'static str {
    match id {
        "CMAX" | "CAVG" | "CVAL" | "DROP" => "mg/L",
        "TMAX" | "TABOVE" | "TRISE" | "TFALL" => "h",
        "AUC" | "EXCESS" => "mg.h/L",
        "SLOPE" => "mg/L/h",
        _ => unreachable!(),
    }
}

/// The two models every derivative is checked on.
#[derive(Debug, Clone, Copy)]
enum Variant {
    /// Absorption-rate effect, the first dose interval on its records.
    Interval,
    /// A model-supplied lag, the window cut at the second dose's administration.
    Lagged,
}

const VARIANTS: [Variant; 2] = [Variant::Interval, Variant::Lagged];

fn model(variant: Variant) -> ExecutableModelPlan {
    let window = match variant {
        Variant::Interval => json!({"kind": "anchor_interval",
            "anchor": {"kind": "dose", "basis": "record"},
            "select": "first", "start_side": "after", "end_side": "before"}),
        Variant::Lagged => json!({"kind": "anchored",
            "anchor": {"kind": "dose", "basis": "administration"},
            "select": {"index": 2}, "start_offset": 0.0, "end_offset": 12.0,
            "start_side": "after", "end_side": "before"}),
    };
    let processed: Vec<Value> = METRICS
        .iter()
        .map(|(id, metric)| {
            json!({
                "id": id,
                "source": {"expression": {"op": "divide", "numerator": {"op": "state", "id": "central"},
                                          "denominator": {"op": "fixed", "id": "V"}},
                           "unit": {"symbol": "mg/L"}, "estimand": "continuous_prediction"},
                "metric": serde_json::from_str::<Value>(metric).unwrap(),
                "window": window,
                "availability": {"kind": "after_window", "before": {"kind": "refused"}},
                "unit": {"symbol": unit(id)}
            })
        })
        .collect();
    let mut parameters = vec![
        json!({"id": "CL", "value": 2.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"}),
        json!({"id": "V", "value": 10.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}),
        json!({"id": "KA", "value": 1.0, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"}),
        json!({"id": "LAG", "value": 0.5, "unit": {"symbol": "h"}, "domain": "positive", "role": "structural"}),
    ];
    let mut outputs = Vec::new();
    let mut endpoints = Vec::new();
    for (id, _) in METRICS {
        parameters.push(
            json!({"id": format!("SIGMA_{id}"), "value": 0.1, "unit": {"symbol": unit(id)},
                               "domain": "positive", "role": "residual"}),
        );
        outputs.push(
            json!({"id": format!("OUT_{id}"), "unit": {"symbol": unit(id)},
                            "expression": {"op": "processed", "id": id}}),
        );
        endpoints.push(json!({"id": id, "component": "pk", "prediction": {"output": {"id": format!("OUT_{id}")}},
                              "likelihood": {"kind": "additive_normal", "sigma_add": format!("SIGMA_{id}")}}));
    }
    let rate = |p: &str, e: &str| {
        json!({"op": "multiply", "args": [{"op": "fixed", "id": p},
                                          {"op": "exp", "arg": {"op": "random_effect", "id": e}}]})
    };
    let (second_effect, ka, lag) = match variant {
        Variant::Interval => ("ETA_KA", rate("KA", "ETA_KA"), None),
        Variant::Lagged => (
            "ETA_LAG",
            json!({"op": "fixed", "id": "KA"}),
            Some(rate("LAG", "ETA_LAG")),
        ),
    };
    let mut individual = vec![
        json!({"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": rate("CL", "ETA_CL")}),
        json!({"id": "KA_i", "unit": {"symbol": "1/h"}, "expression": ka}),
    ];
    let mut route = json!({"kind": "direct", "compartment": "depot"});
    if let Some(lag) = lag {
        individual.push(json!({"id": "LAG_i", "unit": {"symbol": "h"}, "expression": lag}));
        route["dose_values"] = json!({"lag": {"source": "individual", "id": "LAG_i"}});
    }
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "processed-oral",
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", second_effect],
                                "covariance": [[0.09, 0.0], [0.0, 0.04]]}],
            "individual_parameters": individual,
            "components": [{"kind": "generic_ode", "id": "pk", "compartments": ["depot", "central"],
                "derivatives": [
                    {"op": "negate", "arg": {"op": "multiply", "args": [{"op": "individual", "id": "KA_i"}, {"op": "state", "id": "depot"}]}},
                    {"op": "subtract",
                     "left": {"op": "multiply", "args": [{"op": "individual", "id": "KA_i"}, {"op": "state", "id": "depot"}]},
                     "right": {"op": "multiply", "args": [{"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                                                             "denominator": {"op": "fixed", "id": "V"}},
                                                            {"op": "state", "id": "central"}]}}
                ],
                "dosing": {"mode": "routes", "extravascular": route},
                "state_units": {"depot": {"symbol": "mg"}, "central": {"symbol": "mg"}}}],
            "endpoints": endpoints,
            "interface": {"outputs": outputs},
            "processed_values": processed
        }
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subject(variant: Variant) -> SubjectEvents {
    // Read once every window has closed.
    let read = match variant {
        Variant::Interval => 24.0,
        Variant::Lagged => 40.0,
    };
    let mut records = vec![
        json!({"time": 0.0, "kind": "dose", "administration": "extravascular", "amount": 100.0}),
        json!({"time": 12.0, "kind": "dose", "administration": "extravascular", "amount": 100.0}),
    ];
    for (id, _) in METRICS {
        records.push(json!({"time": read, "kind": "observation", "value": 1.0, "endpoint": id}));
    }
    let records: Vec<Value> = records
        .into_iter()
        .enumerate()
        .map(|(row, mut r)| {
            r["subject"] = json!("1");
            r["source_row"] = json!(row);
            r
        })
        .collect();
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records
    }))
    .unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn policy() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        tolerances: GenericOdeTolerances {
            rtol: 1e-12,
            atol: 1e-14,
            ..GenericOdeTolerances::default()
        },
        ..GenericOdeSolverPolicy::default()
    }
}

const ETA: [f64; 2] = [0.15, -0.1];

fn shifted(k: usize, h: f64) -> Vec<f64> {
    let mut eta = ETA.to_vec();
    eta[k] += h;
    eta
}

fn values(plan: &(ExecutableModelPlan, SubjectEvents), eta: &[f64]) -> Vec<f64> {
    let (plan, subject) = plan;
    simulate_subject(plan, subject, eta, policy())
        .unwrap()
        .iter()
        .map(|p| p.prediction)
        .collect()
}

fn gradients(plan: &(ExecutableModelPlan, SubjectEvents), eta: &[f64]) -> Vec<Vec<f64>> {
    let (plan, subject) = plan;
    simulate_subject_with_sensitivities(plan, subject, eta, policy())
        .unwrap()
        .into_iter()
        .map(|row| row.eta_derivatives)
        .collect()
}

fn hessians(
    plan: &(ExecutableModelPlan, SubjectEvents),
    eta: &[f64],
) -> Vec<(Vec<f64>, Vec<Vec<f64>>)> {
    let (plan, subject) = plan;
    simulate_subject_with_second_order_sensitivities(plan, subject, eta, policy())
        .unwrap()
        .into_iter()
        .map(|row| (row.eta_gradient, row.eta_hessian))
        .collect()
}

#[track_caller]
fn close(what: &str, got: f64, want: f64, scale: f64, tolerance: f64) {
    assert!(
        (got - want).abs() <= tolerance * scale.max(1e-3),
        "{what}: {got} against {want}"
    );
}

/// A fourth-order central difference.
fn difference(f: impl Fn(f64) -> f64, h: f64) -> f64 {
    (f(-2.0 * h) - 8.0 * f(-h) + 8.0 * f(h) - f(2.0 * h)) / (12.0 * h)
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn first_order_carriers_are_the_slopes_of_the_values() {
    for variant in VARIANTS {
        first_order(variant);
    }
}

fn first_order(variant: Variant) {
    let plan = (model(variant), subject(variant));
    let exact = gradients(&plan, &ETA);
    let base = values(&plan, &ETA);
    for k in 0..2 {
        let h = 1e-3;
        let fd: Vec<f64> = (0..METRICS.len())
            .map(|m| difference(|s| values(&plan, &shifted(k, s))[m], h))
            .collect();
        for (m, (id, _)) in METRICS.iter().enumerate() {
            close(
                &format!("{variant:?} {id} d/deta{k}"),
                exact[m][k],
                fd[m],
                base[m].abs(),
                1e-7,
            );
        }
    }
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn second_order_carriers_are_the_slopes_of_the_first() {
    for variant in VARIANTS {
        second_order(variant);
    }
}

fn second_order(variant: Variant) {
    let plan = (model(variant), subject(variant));
    let exact = hessians(&plan, &ETA);
    let first = gradients(&plan, &ETA);
    for (m, (id, _)) in METRICS.iter().enumerate() {
        for k in 0..2 {
            // The second-order solve's gradient is the first-order one.
            close(
                &format!("{variant:?} {id} gradient {k}"),
                exact[m].0[k],
                first[m][k],
                first[m][k].abs(),
                1e-7,
            );
        }
    }
    for k in 0..2 {
        let h = 1e-3;
        for (m, (id, _)) in METRICS.iter().enumerate() {
            for j in 0..2 {
                let fd = difference(|s| gradients(&plan, &shifted(k, s))[m][j], h);
                close(
                    &format!("{variant:?} {id} d2/deta{j}deta{k}"),
                    exact[m].1[j][k],
                    fd,
                    first[m][j].abs().max(exact[m].1[j][k].abs()),
                    1e-6,
                );
            }
        }
    }
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn third_order_carriers_are_the_slopes_of_the_second() {
    for variant in VARIANTS {
        third_order(variant);
    }
}

fn third_order(variant: Variant) {
    let plan = (model(variant), subject(variant));
    let e = plan.0.fixed_parameter_ids.len();
    let higher = simulate_subject_with_joint_higher_order_sensitivities(
        &plan.0,
        &plan.1,
        &ETA,
        GradingPolicy::Dense,
        policy(),
    )
    .unwrap();
    let second = hessians(&plan, &ETA);
    let h = 1e-3;
    for (m, (id, _)) in METRICS.iter().enumerate() {
        // The higher-order solve's Hessian in the effects is the second-order one.
        for j in 0..2 {
            for k in 0..2 {
                close(
                    &format!("{variant:?} {id} hessian {j}{k}"),
                    higher[m].dual.d2[e + j][e + k],
                    second[m].1[j][k],
                    second[m].1[j][k].abs().max(1.0),
                    1e-6,
                );
            }
        }
        for i in 0..2 {
            let fd = difference(|s| hessians(&plan, &shifted(i, s))[m].1[0][1], h);
            let d3 = higher[m].dual.d3[[e, e + 1, e + i]];
            close(
                &format!("{variant:?} {id} d3 01{i}"),
                d3,
                fd,
                fd.abs().max(1.0),
                1e-5,
            );
        }
    }
    // The fourth order, which the Laplace closure's curvature reads, against the third.
    let joint = |eta: Vec<f64>| {
        simulate_subject_with_joint_higher_order_sensitivities(
            &plan.0,
            &plan.1,
            &eta,
            GradingPolicy::Dense,
            policy(),
        )
        .unwrap()
    };
    for i in 0..2 {
        let fd: Vec<f64> = (0..METRICS.len())
            .map(|m| difference(|s| joint(shifted(i, s))[m].dual.d3[[e, e, e + 1]], h))
            .collect();
        for (m, (id, _)) in METRICS.iter().enumerate() {
            let d4 = higher[m].dual.d4[[e, e, e + 1, e + i]];
            close(
                &format!("{variant:?} {id} d4 001{i}"),
                d4,
                fd[m],
                fd[m].abs().max(1.0),
                1e-4,
            );
        }
    }
}

/// Cheap and in every check: each order's solve gives the same derivatives the order below gives,
/// at the default tolerances.
#[test]
fn every_order_carries_the_same_lower_derivatives() {
    for variant in VARIANTS {
        same_lower_derivatives(variant);
    }
}

fn same_lower_derivatives(variant: Variant) {
    let plan = model(variant);
    let subject = subject(variant);
    let default = GenericOdeSolverPolicy::default();
    let first: Vec<Vec<f64>> = simulate_subject_with_sensitivities(&plan, &subject, &ETA, default)
        .unwrap()
        .into_iter()
        .map(|row| row.eta_derivatives)
        .collect();
    let second =
        simulate_subject_with_second_order_sensitivities(&plan, &subject, &ETA, default).unwrap();
    for (m, (id, _)) in METRICS.iter().enumerate() {
        for k in 0..2 {
            close(
                &format!("{variant:?} {id} gradient {k}"),
                second[m].eta_gradient[k],
                first[m][k],
                first[m][k].abs(),
                1e-5,
            );
        }
    }
}
