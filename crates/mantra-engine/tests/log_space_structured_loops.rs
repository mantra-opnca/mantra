//! Issue #357 on the structured loops: the occasion, group and group-occasion passes take the
//! log-space rerun where a Poisson record's rate is below `f64`'s range, held to the closed form
//! of a one-compartment IV bolus with two doses.
//!
//! `CL_i = CL exp(s)`, `s` the sum of the random effects in force (subject, occasion, group).
//! Doses of `D` at 0 and 12 h open occasions 0 and 1; the records are at 8 h (occasion 0) and
//! 20 h (occasion 1). With `k_o = CL exp(s_o) / V`, `L_0 = ln(D / V) - 8 k_0` and
//! `L_1 = ln(D / V) + ln(1 + exp(-12 k_0)) - 8 k_1`, and a record's term is
//! `exp(L) - y L + ln y!`. The derivatives over the latent coordinates are the closed form's
//! partials in `s_0` and `s_1`, taken by central differences of the closed form (which is exact
//! in `L`).

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::occasion_execution::{
    occasion_aware_joint_observation_term_and_period,
    occasion_aware_with_group_joint_observation_term, simulate_subject_occasion_aware,
};
use mantra_engine::occasions::build_subject_schedule;
use mantra_engine::{
    conditional_nll_with_group, observation_nll_with_group_joint_gradient_hessian,
    simulate_subject_with_group,
};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math::{exp, ln};
use serde_json::{json, Value};

const CL: f64 = 2.0;
const V: f64 = 10.0;
const DOSE: f64 = 50.0;
const COUNTS: [f64; 2] = [3.0, 1.0];

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

/// `effects` summed into `CL_i`'s exponent, each with its block.
fn plan(effects: &[(&str, Value)]) -> ExecutableModelPlan {
    compiled(package(effects))
}

/// The same model on the matrix exponential (issue #454): `Central` eliminated at `CL_i / V`,
/// its amount observed, so a dose of `DOSE / V` ([`subject_dosed`]) gives the same rates.
fn matrix_exponential_plan(effects: &[(&str, Value)]) -> ExecutableModelPlan {
    let mut package = package(effects);
    let model = &mut package["scientific_model"];
    model["individual_parameters"].as_array_mut().unwrap().push(
        json!({"id": "K_i", "unit": {"symbol": "1/h"}, "expression": {"op": "divide",
            "numerator": {"op": "individual", "id": "CL_i"},
            "denominator": {"op": "individual", "id": "V_i"}}}),
    );
    model["components"][0] = json!({"kind": "matrix_exponential", "id": "PK",
        "compartments": ["Central"], "transfers": [],
        "eliminations": [{"compartment": "Central", "rate": "K_i"}],
        "dose_compartment": "Central"});
    model["endpoints"][0]["prediction"] = json!({"compartment": {"id": "Central"}});
    compiled(package)
}

fn package(effects: &[(&str, Value)]) -> Value {
    let blocks: Vec<Value> = effects
        .iter()
        .map(|(id, level)| {
            let mut block =
                json!({"id": format!("B_{id}"), "effects": [id], "covariance": [[0.04]]});
            if !level.is_null() {
                block["level"] = level.clone();
            }
            block
        })
        .collect();
    let exponent = effects.iter().fold(None, |sum: Option<Value>, (id, _)| {
        let effect = json!({"op": "random_effect", "id": id});
        Some(match sum {
            None => effect,
            Some(sum) => json!({"op": "add", "args": [sum, effect]}),
        })
    });
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "issue-357-structured",
            "parameters": [
                {"id": "CL", "value": CL, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}
            ],
            "random_effects": blocks,
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": exponent}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                "likelihood": {"kind": "poisson"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn compiled(package: Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn occasion_level() -> Value {
    json!({"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
        "before_first_boundary": "own_occasion"}})
}

fn group_level() -> Value {
    json!({"group": {"covariate": "SITE"}})
}

fn record(time: f64, order: i64, row: usize, rest: Value) -> Value {
    let mut record = json!({"subject": "s", "time": time, "order": order, "source_row": row});
    for (key, value) in rest.as_object().unwrap() {
        record[key] = value.clone();
    }
    record
}

fn subject() -> SubjectEvents {
    subject_dosed(DOSE)
}

fn subject_dosed(dose: f64) -> SubjectEvents {
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "SITE", "value": {"type": "categorical", "levels": ["S0", "S1"]},
                        "missingness": {"policy": "forbidden"}}],
        "records": [
            record(0.0, 0, 0, json!({"kind": "covariate_value", "covariate": "SITE", "value": "S0"})),
            record(0.0, 1, 1, json!({"kind": "dose", "administration": "iv", "amount": dose})),
            record(8.0, 0, 2, json!({"kind": "observation", "value": COUNTS[0]})),
            record(12.0, 0, 3, json!({"kind": "dose", "administration": "iv", "amount": dose})),
            record(20.0, 0, 4, json!({"kind": "observation", "value": COUNTS[1]})),
        ]
    });
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&events.document)
        .unwrap()
        .subjects
        .remove(0)
}

/// The records' total term at `(s_0, s_1)`.
fn closed(s0: f64, s1: f64) -> f64 {
    let (k0, k1) = (CL * exp(s0) / V, CL * exp(s1) / V);
    let logs = [
        ln(DOSE / V) - 8.0 * k0,
        ln(DOSE / V) + ln(1.0 + exp(-12.0 * k0)) - 8.0 * k1,
    ];
    logs.iter()
        .zip(COUNTS)
        .map(|(&l, y)| exp(l) - y * l + mantra_reference::likelihood::reference_ln_gamma(y + 1.0))
        .sum()
}

/// The closed form's value, gradient and Hessian in `(s_0, s_1)`.
fn partials(s0: f64, s1: f64) -> (f64, [f64; 2], [[f64; 2]; 2]) {
    let (h1, h2) = (1e-5, 1e-3);
    let f = closed(s0, s1);
    let g = [
        (closed(s0 + h1, s1) - closed(s0 - h1, s1)) / (2.0 * h1),
        (closed(s0, s1 + h1) - closed(s0, s1 - h1)) / (2.0 * h1),
    ];
    let h00 = (closed(s0 + h2, s1) - 2.0 * f + closed(s0 - h2, s1)) / (h2 * h2);
    let h11 = (closed(s0, s1 + h2) - 2.0 * f + closed(s0, s1 - h2)) / (h2 * h2);
    let h01 = (closed(s0 + h2, s1 + h2) - closed(s0 + h2, s1 - h2) - closed(s0 - h2, s1 + h2)
        + closed(s0 - h2, s1 - h2))
        / (4.0 * h2 * h2);
    (f, g, [[h00, h01], [h01, h11]])
}

fn close(got: f64, want: f64, tolerance: f64, what: &str) {
    assert!(
        got.is_finite() && (got - want).abs() <= tolerance * want.abs().max(1.0),
        "{what}: got {got}, closed form {want}"
    );
}

/// A joint observation term over `[fixed_log; coordinates]` against the closed form, where each
/// latent coordinate (the trailing `weights.len()`) moves `s_0` and `s_1` by its weights.
fn joint_is_the_closed_form(
    (value, gradient, hessian): (f64, Vec<f64>, Vec<Vec<f64>>),
    s: (f64, f64),
    weights: &[[f64; 2]],
    what: &str,
) {
    let (f, g, h) = partials(s.0, s.1);
    close(value, f, 1e-9, &format!("{what}: value"));
    let start = gradient.len() - weights.len();
    for (a, wa) in weights.iter().enumerate() {
        let want = wa[0] * g[0] + wa[1] * g[1];
        close(
            gradient[start + a],
            want,
            1e-7,
            &format!("{what}: gradient {a}"),
        );
        for (b, wb) in weights.iter().enumerate() {
            let mut want = 0.0;
            for i in 0..2 {
                for j in 0..2 {
                    want += wa[i] * wb[j] * h[i][j];
                }
            }
            close(
                hessian[start + a][start + b],
                want,
                1e-5,
                &format!("{what}: hessian {a} {b}"),
            );
        }
    }
}

/// `s_1` at which the occasion-1 record's rate is near `1e-400`.
fn underflowing() -> f64 {
    ln(921.0 / (8.0 * CL / V))
}

#[test]
fn the_occasion_pass_scores_a_prediction_below_the_range() {
    let effects = [("ETA", Value::Null), ("KAPPA", occasion_level())];
    occasion_pass_is_the_closed_form(plan(&effects), subject(), "occasion");
    occasion_pass_is_the_closed_form(
        matrix_exponential_plan(&effects),
        subject_dosed(DOSE / V),
        "occasion, matrix exponential",
    );
}

fn occasion_pass_is_the_closed_form(plan: ExecutableModelPlan, subject: SubjectEvents, what: &str) {
    let rule = plan
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("test")
        .unwrap();
    let schedule = build_subject_schedule(rule, &subject).unwrap();
    assert_eq!(schedule.group_count(), 2);
    let latent = [0.1, -0.2, underflowing() - 0.1];
    let predictions =
        simulate_subject_occasion_aware(&plan, &subject, &schedule, &latent, solver()).unwrap();
    assert_eq!(predictions.last().unwrap().prediction, 0.0);
    let term = occasion_aware_joint_observation_term_and_period(
        &plan,
        &subject,
        &schedule,
        None,
        &latent,
        solver(),
    )
    .unwrap();
    joint_is_the_closed_form(
        term,
        (latent[0] + latent[1], latent[0] + latent[2]),
        &[[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]],
        what,
    );
}

#[test]
fn the_group_pass_scores_a_prediction_below_the_range() {
    let effects = [("ETA", Value::Null), ("SITE_EFFECT", group_level())];
    group_pass_is_the_closed_form(plan(&effects), subject());
    group_pass_is_the_closed_form(matrix_exponential_plan(&effects), subject_dosed(DOSE / V));
}

fn group_pass_is_the_closed_form(plan: ExecutableModelPlan, subject: SubjectEvents) {
    let (eta, group) = (0.1, underflowing() - 0.1);
    let predictions =
        simulate_subject_with_group(&plan, &subject, &[eta], &[group], solver()).unwrap();
    assert!(predictions.iter().any(|p| p.prediction == 0.0));
    let s = eta + group;
    let term = observation_nll_with_group_joint_gradient_hessian(
        &plan,
        &subject,
        &[eta],
        &[group],
        solver(),
    )
    .unwrap();
    joint_is_the_closed_form(term, (s, s), &[[1.0, 1.0], [1.0, 1.0]], "group");
    // The value pass: the joint rerun's value, the member's prior added.
    let value = conditional_nll_with_group(&plan, &subject, &[eta], &[group], solver()).unwrap();
    let prior = 0.5 * eta * eta / 0.04 + 0.5 * ln(2.0 * std::f64::consts::PI * 0.04);
    close(value, closed(s, s) + prior, 1e-9, "group value pass");
}

#[test]
fn the_group_occasion_pass_scores_a_prediction_below_the_range() {
    let plan = plan(&[
        ("ETA", Value::Null),
        ("KAPPA", occasion_level()),
        ("SITE_EFFECT", group_level()),
    ]);
    let subject = subject();
    let rule = plan
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("test")
        .unwrap();
    let schedule = build_subject_schedule(rule, &subject).unwrap();
    let latent = [0.1, -0.2, underflowing() - 0.4];
    let group = [0.3];
    let term = occasion_aware_with_group_joint_observation_term(
        &plan,
        &subject,
        &schedule,
        None,
        &latent,
        &group,
        solver(),
    )
    .unwrap();
    joint_is_the_closed_form(
        term,
        (
            latent[0] + latent[1] + group[0],
            latent[0] + latent[2] + group[0],
        ),
        &[[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        "group-occasion",
    );
}
