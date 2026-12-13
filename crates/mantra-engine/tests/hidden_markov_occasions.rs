//! Issue #82, stage 7c: a hidden-Markov chain runs through the occasion-aware (IOV) paths. The
//! chain crosses occasion switches, so its likelihood couples records of different occasions; the
//! dense occasion-aware carrier is exact, and the arrow-structured block-eliminated path, which
//! assumes occasion blocks couple only through eta, rejects it explicitly.

#![allow(clippy::needless_range_loop)]

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::block_elimination::{
    evaluate_subject_occasion_aware_block_elimination, BlockSearchDirection,
};
use mantra_engine::occasion_execution::{
    conditional_nll_occasion_aware_directional_third_order_contraction,
    conditional_nll_occasion_aware_joint_gradient_hessian, simulate_subject_occasion_aware,
};
use mantra_engine::occasions::{build_subject_schedule, SubjectOccasionSchedule};
use mantra_engine::{observation_nll_for_plan, PredictionRecordState};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};

#[path = "support/hidden_markov_scenarios.rs"]
mod support;
use support::{Emission, Oracle};

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

/// The unit a fixture parameter must carry for its individual parameter's declared unit to check
/// dimensionally (issue #71); everything else in these fixtures is a plain number.
fn param_unit(id: &str) -> &'static str {
    match id {
        "CL" => "L/h",
        "V" => "L",
        "K12" => "1/h",
        _ => "1",
    }
}

fn param(id: &str, value: f64, role: &str, domain: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": param_unit(id)}, "domain": domain, "role": role})
}

fn residual(id: &str) -> Value {
    json!({"residual": {"id": id}})
}

fn constant(value: f64) -> Value {
    json!({"constant": {"value": value}})
}

const SHIFT: f64 = 2.0;
const PI: f64 = -0.4;
const T_CB: f64 = -1.1;
const T_BC: f64 = -0.7;

fn oracle() -> Oracle {
    Oracle {
        gap_log1p: vec![],
        times: vec![],
        initial_logits: vec![0.0, PI],
        transition_logits: vec![vec![0.0, T_CB], vec![T_BC, 0.0]],
        emissions: vec![
            Emission::PoissonIdentity { shift: 0.0 },
            Emission::PoissonIdentity { shift: SHIFT },
        ],
    }
}

fn hidden_likelihood() -> Value {
    let emission = |shift: Value| {
        json!({"kind": "distribution", "family": "poisson",
            "parameters": {"lambda": {"shifted": {"link": "identity", "shift": shift}}}})
    };
    json!({"kind": "hidden_markov_likelihood",
        "states": [{"id": "calm", "emission": emission(constant(0.0))},
                   {"id": "burst", "emission": emission(residual("SHIFT"))}],
        "initial": [{"state": "calm"}, {"state": "burst", "logit": residual("PI")}],
        "transitions": [
            {"from": "calm", "to": [{"state": "calm"}, {"state": "burst", "logit": residual("T_CB")}]},
            {"from": "burst", "to": [{"state": "calm", "logit": residual("T_BC")}, {"state": "burst"}]}]})
}

fn document(generic_ode: bool) -> Value {
    let clearance = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "CL"},
        {"op": "exp", "arg": {"op": "add", "args": [
            {"op": "random_effect", "id": "ETA_CL"},
            {"op": "random_effect", "id": "KAPPA_CL"}]}}]});
    let (component, prediction) = if generic_ode {
        (
            json!({"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                     "denominator": {"op": "individual", "id": "V_i"}},
                    {"op": "state", "id": "Central"}]}}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}}),
            json!({"compartment": {"id": "Central"}}),
        )
    } else {
        (
            json!({"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                   "clearance": "CL_i", "volume": "V_i"}),
            json!("central_concentration"),
        )
    };
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "hmm-occasion",
            "parameters": [
                param("CL", 4.0, "structural", "positive"),
                param("V", 20.0, "structural", "positive"),
                param("SHIFT", SHIFT, "residual", "real"),
                param("PI", PI, "residual", "real"),
                param("T_CB", T_CB, "residual", "real"),
                param("T_BC", T_BC, "residual", "real")],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
                 "level": {"occasion": {
                     "trigger": {"kind": "dose"},
                     "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"}}}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": clearance},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}],
            "components": [component],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": prediction,
                           "likelihood": hidden_likelihood()}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

fn dose(row: usize, time: f64) -> EventRecord {
    record(
        row,
        time,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )
}

/// Two dosing occasions; the chain runs across the switch, with a missing record inside.
fn subject() -> SubjectEvents {
    let observed = |row, time, value: f64| record(row, time, EventKind::Observation { value });
    compile_events(&[
        dose(0, 0.0),
        observed(1, 1.0, 4.0),
        observed(2, 2.0, 3.0),
        record(3, 3.0, EventKind::MissingObservation),
        observed(4, 4.0, 2.0),
        dose(5, 6.0),
        observed(6, 7.0, 6.0),
        observed(7, 8.0, 5.0),
        observed(8, 10.0, 3.0),
    ])
    .unwrap()
    .subjects
    .remove(0)
}

fn schedule(model: &ExecutableModelPlan, subject: &SubjectEvents) -> SubjectOccasionSchedule {
    build_subject_schedule(
        model
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        subject,
    )
    .unwrap()
}

const LATENT: [f64; 3] = [0.15, -0.2, 0.3];

fn joint(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    conditional_nll_occasion_aware_joint_gradient_hessian(plan, subject, schedule, latent, solver())
        .unwrap()
}

#[test]
fn the_occasion_aware_data_term_is_the_all_paths_marginal_across_the_switch() {
    for generic_ode in [false, true] {
        let plan = compile(&document(generic_ode));
        let subject = subject();
        let schedule = schedule(&plan, &subject);
        let predictions =
            simulate_subject_occasion_aware(&plan, &subject, &schedule, &LATENT, solver()).unwrap();
        let scored: Vec<_> = predictions
            .iter()
            .filter(|p| p.record_state == PredictionRecordState::Observed)
            .collect();
        let mu: Vec<f64> = scored.iter().map(|p| p.prediction).collect();
        let y: Vec<f64> = scored.iter().map(|p| p.observation.unwrap()).collect();
        assert_eq!(y.len(), 6, "the missing record is not scored");
        let expected = oracle().nll(&mu, &y);
        let production = observation_nll_for_plan(&predictions, &plan).unwrap();
        assert!(
            (production - expected).abs() < 1e-10 * (1.0 + expected.abs()),
            "generic_ode {generic_ode}: {production} vs {expected}"
        );
    }
}

#[test]
fn the_occasion_joint_derivatives_and_third_order_contraction_match_finite_differences() {
    let plan = compile(&document(false));
    let subject = subject();
    let schedule = schedule(&plan, &subject);
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    let n_latent = LATENT.len();
    let coordinates = |plan: &ExecutableModelPlan| {
        let mut x = plan.fixed_log_coordinates();
        x.extend(plan.residual_log_coordinates());
        x.extend(LATENT);
        x
    };
    let at = |x: &[f64]| {
        let moved = plan
            .with_fixed_log_coordinates(&x[..p])
            .unwrap()
            .with_residual_log_coordinates(&x[p..p + r])
            .unwrap();
        joint(&moved, &subject, &schedule, &x[p + r..])
    };
    let x = coordinates(&plan);
    let (_, gradient, hessian) = at(&x);
    let n = x.len();
    let h = 1e-5;
    for i in 0..n {
        let bump = |s: f64| {
            let mut y = x.clone();
            y[i] += s * h;
            at(&y).0
        };
        let fd = (bump(1.0) - bump(-1.0)) / (2.0 * h);
        assert!(
            (fd - gradient[i]).abs() < 5e-6 * (1.0 + fd.abs()),
            "gradient[{i}] fd {fd} ad {}",
            gradient[i]
        );
    }
    let h = 1e-4;
    for i in 0..n {
        for j in 0..=i {
            let bump = |si: f64, sj: f64| {
                let mut y = x.clone();
                y[i] += si * h;
                y[j] += sj * h;
                at(&y).0
            };
            let fd = (bump(1.0, 1.0) - bump(1.0, -1.0) - bump(-1.0, 1.0) + bump(-1.0, -1.0))
                / (4.0 * h * h);
            assert!(
                (fd - hessian[i][j]).abs() < 5e-4 * (1.0 + fd.abs()),
                "hessian[{i}][{j}] fd {fd} ad {}",
                hessian[i][j]
            );
        }
    }
    let fixed_residual_direction: Vec<f64> = (0..p + r).map(|i| 0.4 - 0.13 * i as f64).collect();
    let latent_direction = [0.2, -0.1, 0.35];
    let contraction = conditional_nll_occasion_aware_directional_third_order_contraction(
        &plan,
        &subject,
        &schedule,
        &LATENT,
        &fixed_residual_direction,
        &latent_direction,
    )
    .unwrap();
    let hessian_at = |t: f64| {
        let mut y = x.clone();
        for k in 0..p + r {
            y[k] += t * fixed_residual_direction[k];
        }
        for k in 0..n_latent {
            y[p + r + k] += t * latent_direction[k];
        }
        at(&y).2
    };
    let step = 1e-4;
    let (plus, minus) = (hessian_at(step), hessian_at(-step));
    for k in 0..n_latent {
        for l in 0..n_latent {
            let a = p + r + k;
            let b = p + r + l;
            let fd = (plus[a][b] - minus[a][b]) / (2.0 * step);
            assert!(
                (contraction[k][l] - fd).abs() <= 1e-5 * (1.0 + fd.abs()),
                "contraction[{k}][{l}] = {} vs finite difference {fd}",
                contraction[k][l]
            );
        }
    }
}

#[test]
fn the_arrow_structured_block_elimination_path_rejects_a_hidden_chain() {
    let plan = compile(&document(false));
    let subject = subject();
    let schedule = schedule(&plan, &subject);
    let error = evaluate_subject_occasion_aware_block_elimination(
        &plan,
        &subject,
        &schedule,
        None,
        BlockSearchDirection::TruncatedHessian,
        1e-8,
        20,
        solver(),
    )
    .expect_err("a hidden chain couples occasion blocks");
    assert!(
        error.to_string().contains("couples every pair of records"),
        "{error}"
    );
}
