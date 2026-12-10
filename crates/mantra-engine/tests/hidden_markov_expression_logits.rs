//! Issue #385: a hidden chain's initial and transition logits as expressions over population
//! parameters, individual parameters (and so random effects) and time-invariant covariates.
//!
//! The value is checked against the all-paths oracle, which takes the subject's logits computed by
//! hand from the parameter values and shares no code with the forward recursion or with the
//! lowering to a constant state. Every derivative path (eta, joint, orders three and four,
//! directional, the adjoint, the eta-theta cross) is checked against finite differences of the
//! production objective, the simulator against the logit it draws from, and each refusal by name.

#![allow(clippy::needless_range_loop)]

#[path = "support/hidden_markov_scenarios.rs"]
mod support;

use mantra_data::{
    compile_event_document, CanonicalEventDocument, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::covariates::{bind_series_backed_covariates, bind_subject_covariates};
use mantra_engine::simulate::{simulate_subject_stochastic, SimulationConfig};
use mantra_engine::{
    conditional_nll, conditional_nll_adjoint_gradient, conditional_nll_directional_derivative,
    conditional_nll_eta_theta_fixed_cross_directional, conditional_nll_gradient,
    conditional_nll_gradient_hessian, conditional_nll_joint_gradient,
    conditional_nll_joint_gradient_hessian, conditional_nll_joint_higher_order_derivatives,
    observation_nll_for_plan, simulate_subject, PredictionRecordState,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverPolicy,
    GradingPolicy,
};
use mantra_types::math;
use serde_json::{json, Value};
use support::{Emission, Oracle};

const TQA: f64 = 1.5;
const BETA: f64 = 0.7;
const PI_ACTIVE: f64 = -0.5;
const T_AQ: f64 = -0.8;
const DELTA: f64 = 1.0;
const OMEGA_T: f64 = 0.25;
const ETA: [f64; 4] = [0.15, -0.10, 0.20, 0.3];
const COUNTS: [f64; 5] = [2.0, 0.0, 3.0, 5.0, 4.0];
const TIMES: [f64; 5] = [1.0, 2.0, 4.0, 8.0, 12.0];

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

/// The checkpointed adjoint integrates; the lowered model is affine and would otherwise take the
/// matrix exponential.
fn integrator() -> GenericOdeSolverPolicy {
    let mut policy = GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    };
    // Tight, so the adjoint and the forward sensitivities agree to the integrator's error.
    policy.tolerances.rtol = 1e-10;
    policy.tolerances.atol = 1e-12;
    policy
}

fn poisson(shift: Value) -> Value {
    json!({"kind": "distribution", "family": "poisson",
        "parameters": {"lambda": {"shifted": {"link": "log", "shift": shift}}}})
}

/// `logit(quiet -> active) = -TQA + BETA * TRT + ETA_T`: a population intercept, a covariate
/// effect and a random effect, none of them a residual coordinate.
fn transition_logit() -> Value {
    json!({"op": "add", "args": [
        {"op": "negate", "arg": {"op": "fixed", "id": "TQA"}},
        {"op": "multiply", "args": [{"op": "fixed", "id": "BETA"},
            {"op": "covariate", "id": "TRT"}]},
        {"op": "random_effect", "id": "ETA_T"}]})
}

fn document(logit: Value) -> Value {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/custom_likelihood/fixtures/one_compartment_negative_binomial.model.json"
    ))
    .unwrap();
    let science = &mut document["scientific_model"];
    let parameters = science["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["role"] != "residual");
    for (id, value) in [("DELTA", DELTA), ("PI_ACTIVE", PI_ACTIVE), ("T_AQ", T_AQ)] {
        parameters.push(json!({"id": id, "value": value, "unit": {"symbol": "1"},
            "domain": "real", "role": "residual"}));
    }
    for (id, value) in [("TQA", TQA), ("BETA", BETA)] {
        parameters.push(json!({"id": id, "value": value, "unit": {"symbol": "1"},
            "domain": "positive", "role": "structural"}));
    }
    // ETA_T joins the one subject block, uncorrelated with the PK effects.
    let block = &mut science["random_effects"][0];
    block["effects"]
        .as_array_mut()
        .unwrap()
        .push(json!("ETA_T"));
    for row in block["covariance"].as_array_mut().unwrap() {
        row.as_array_mut().unwrap().push(json!(0.0));
    }
    block["covariance"]
        .as_array_mut()
        .unwrap()
        .push(json!([0.0, 0.0, 0.0, OMEGA_T]));
    science["endpoints"][0]["likelihood"] = json!({
        "kind": "hidden_markov_likelihood",
        "states": [
            {"id": "quiet", "emission": poisson(json!({"constant": {"value": 0.0}}))},
            {"id": "active", "emission": poisson(json!({"residual": {"id": "DELTA"}}))}],
        "initial": [{"state": "quiet"},
            {"state": "active", "logit": {"residual": {"id": "PI_ACTIVE"}}}],
        "transitions": [
            {"from": "quiet", "to": [{"state": "quiet"},
                {"state": "active", "logit": {"expression": logit}}]},
            {"from": "active", "to": [{"state": "quiet", "logit": {"residual": {"id": "T_AQ"}}},
                {"state": "active"}]}]});
    document
}

fn compile(document: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    load_model_package(&serde_json::to_vec(document).unwrap())?
        .package
        .compile()
}

fn plan() -> ExecutableModelPlan {
    compile(&document(transition_logit())).unwrap()
}

/// One subject with treatment `trt` and the observed counts; `extra` are appended records.
fn population(trt: f64, extra: Vec<Value>, series: bool) -> SegmentedPopulation {
    let mut records = vec![
        json!({"subject": "s1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
            "administration": "extravascular", "amount": 100.0}),
        if series {
            json!({"subject": "s1", "time": 0.0, "order": 1, "source_row": 1,
                "kind": "series_event", "series": "TRT", "value": trt})
        } else {
            json!({"subject": "s1", "time": 0.0, "order": null, "source_row": 1,
                "kind": "covariate_value", "covariate": "TRT", "value": trt})
        },
    ];
    for (i, (time, count)) in TIMES.iter().zip(COUNTS).enumerate() {
        records.push(json!({"subject": "s1", "time": time, "order": null,
            "source_row": i + 2, "kind": "observation", "value": count}));
    }
    records.extend(extra);
    let declaration = json!({"id": "TRT", "value": {"type": "numeric", "unit": "1"},
        "missingness": {"policy": "forbidden"}});
    let mut document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "1"},
        "records": records
    });
    // A series declaration lets the covariate change within the subject.
    document[if series { "series" } else { "covariates" }] = json!([declaration]);
    let document: CanonicalEventDocument = serde_json::from_value(document).unwrap();
    compile_event_document(&document).unwrap()
}

fn subject(trt: f64) -> SubjectEvents {
    population(trt, Vec::new(), false).subjects.remove(0)
}

fn bound(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> ExecutableModelPlan {
    bind_subject_covariates(plan, subject)
        .unwrap()
        .unwrap_or_else(|| plan.clone())
}

fn oracle(trt: f64, eta_t: f64) -> Oracle {
    Oracle {
        gap_log1p: vec![],
        times: vec![],
        initial_logits: vec![0.0, PI_ACTIVE],
        transition_logits: vec![vec![0.0, -TQA + BETA * trt + eta_t], vec![T_AQ, 0.0]],
        emissions: vec![
            Emission::Poisson { shift: 0.0 },
            Emission::Poisson { shift: DELTA },
        ],
    }
}

fn observation_nll(plan: &ExecutableModelPlan, subject: &SubjectEvents, eta: &[f64]) -> f64 {
    observation_nll_for_plan(
        &simulate_subject(plan, subject, eta, solver()).unwrap(),
        plan,
    )
    .unwrap()
}

#[test]
fn the_value_is_the_all_paths_oracle_at_the_subjects_own_logit() {
    let plan = plan();
    for trt in [0.0, 1.0] {
        let subject = subject(trt);
        let plan = bound(&plan, &subject);
        for eta_t in [-0.4, 0.0, 0.3] {
            let eta = [ETA[0], ETA[1], ETA[2], eta_t];
            let predicted: Vec<f64> = simulate_subject(&plan, &subject, &eta, solver())
                .unwrap()
                .iter()
                .filter(|p| p.record_state == PredictionRecordState::Observed)
                .map(|p| p.prediction)
                .collect();
            let expected = oracle(trt, eta_t).nll(&predicted, &COUNTS);
            let observed = observation_nll(&plan, &subject, &eta);
            assert!(
                (observed - expected).abs() < 1e-10 * (1.0 + expected.abs()),
                "trt {trt} eta_t {eta_t}: {observed} vs oracle {expected}"
            );
        }
    }
    // The logit moves the objective: treatment and the random effect are read, not ignored.
    let (subject0, subject1) = (subject(0.0), subject(1.0));
    let at = |s: &SubjectEvents| conditional_nll(&bound(&plan, s), s, &ETA, solver()).unwrap();
    assert!((at(&subject0) - at(&subject1)).abs() > 1e-3);
}

/// The plan at joint coordinate `x = [fixed_log; residual; eta]`, and its eta.
fn at(plan: &ExecutableModelPlan, x: &[f64]) -> (ExecutableModelPlan, Vec<f64>) {
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    let moved = plan
        .with_fixed_log_coordinates(&x[..p])
        .unwrap()
        .with_residual_log_coordinates(&x[p..p + r])
        .unwrap();
    (moved, x[p + r..].to_vec())
}

fn base_point(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut x: Vec<f64> = plan
        .fixed_parameter_values()
        .iter()
        .map(|(_, v)| math::ln(*v))
        .collect();
    // Every residual here is a `real` logit or shift, on the identity chart.
    x.extend(plan.residual_parameter_values().iter().map(|(_, v)| *v));
    x.extend(ETA);
    x
}

fn objective(plan: &ExecutableModelPlan, subject: &SubjectEvents, x: &[f64]) -> f64 {
    let (moved, eta) = at(plan, x);
    conditional_nll(&moved, subject, &eta, solver()).unwrap()
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() < tolerance * (1.0 + a.abs().max(b.abs()))
}

#[test]
fn the_joint_and_eta_derivatives_match_finite_differences() {
    let subject = subject(1.0);
    let plan = bound(&plan(), &subject);
    let x = base_point(&plan);
    let n = x.len();
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    let (value, gradient, hessian) =
        conditional_nll_joint_gradient_hessian(&plan, &subject, &ETA, solver()).unwrap();
    assert!(close(value, objective(&plan, &subject, &x), 1e-12));
    let shifted = |i: usize, hi: f64, j: usize, hj: f64| {
        let mut y = x.clone();
        y[i] += hi;
        y[j] += hj;
        objective(&plan, &subject, &y)
    };
    let h = 1e-5;
    for i in 0..n {
        let fd = (shifted(i, h, i, 0.0) - shifted(i, -h, i, 0.0)) / (2.0 * h);
        assert!(
            close(fd, gradient[i], 2e-6),
            "gradient[{i}] fd {fd} ad {}",
            gradient[i]
        );
    }
    // The logit's own coordinates are not dead: the fixed TQA and BETA and the random effect
    // ETA_T all move the objective through it.
    let index = |id: &str| {
        plan.fixed_parameter_ids
            .iter()
            .position(|f| f.0 == id)
            .unwrap()
    };
    for i in [index("TQA"), index("BETA"), n - 1] {
        assert!(
            gradient[i].abs() > 1e-3,
            "coordinate {i} has gradient {}",
            gradient[i]
        );
    }
    let (_, first_order) = conditional_nll_joint_gradient(&plan, &subject, &ETA, solver()).unwrap();
    for i in 0..n {
        assert!(
            close(first_order[i], gradient[i], 1e-10),
            "first-order joint [{i}]"
        );
    }
    let h = 1e-4;
    for i in 0..n {
        for j in 0..=i {
            let fd = (shifted(i, h, j, h) - shifted(i, h, j, -h) - shifted(i, -h, j, h)
                + shifted(i, -h, j, -h))
                / (4.0 * h * h);
            assert!(
                close(fd, hessian[i][j], 2e-4),
                "hessian[{i}][{j}] fd {fd} ad {}",
                hessian[i][j]
            );
        }
    }
    // The eta-only paths are the joint eta block.
    let (_, eta_gradient, eta_hessian) =
        conditional_nll_gradient_hessian(&plan, &subject, &ETA, solver()).unwrap();
    let (_, eta_first) = conditional_nll_gradient(&plan, &subject, &ETA, solver()).unwrap();
    for a in 0..ETA.len() {
        assert!(
            close(eta_gradient[a], gradient[p + r + a], 1e-10),
            "eta gradient [{a}]"
        );
        assert!(
            close(eta_first[a], gradient[p + r + a], 1e-10),
            "eta first-order [{a}]"
        );
        for b in 0..ETA.len() {
            assert!(
                close(eta_hessian[a][b], hessian[p + r + a][p + r + b], 1e-9),
                "eta hessian [{a}][{b}]"
            );
        }
    }
}

#[test]
fn the_directional_and_cross_paths_match_the_joint_derivatives() {
    let subject = subject(1.0);
    let plan = bound(&plan(), &subject);
    let n = base_point(&plan).len();
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    let q = ETA.len();
    let (_, gradient, hessian) =
        conditional_nll_joint_gradient_hessian(&plan, &subject, &ETA, integrator()).unwrap();
    let directions: Vec<Vec<f64>> = (0..3)
        .map(|d| {
            (0..n)
                .map(|i| math::sin(1.0 + (d * n + i) as f64))
                .collect()
        })
        .collect();
    let directional =
        conditional_nll_directional_derivative(&plan, &subject, &ETA, &directions, integrator())
            .unwrap();
    // The directional and cross passes integrate; they are compared with the joint derivatives
    // on the integrator.
    for (d, direction) in directions.iter().enumerate() {
        let expected: f64 = direction.iter().zip(&gradient).map(|(v, g)| v * g).sum();
        assert!(
            close(directional[d], expected, 1e-6),
            "directional [{d}] {} vs {expected}",
            directional[d]
        );
    }
    let theta: Vec<f64> = (0..p).map(|i| math::cos(i as f64)).collect();
    let cross = conditional_nll_eta_theta_fixed_cross_directional(
        &plan,
        &subject,
        &ETA,
        &theta,
        integrator(),
    )
    .unwrap();
    for k in 0..q {
        let expected: f64 = (0..p).map(|i| hessian[p + r + k][i] * theta[i]).sum();
        assert!(
            close(cross[k], expected, 1e-6),
            "cross [{k}] {} vs {expected}",
            cross[k]
        );
    }
}

/// The checkpointed adjoint evaluates a compartment, not an output port, so it is checked on an
/// authored `generic_ode` whose chain has an expression logit over a fixed effect and the
/// clearance's random effect.
#[test]
fn the_adjoint_gradient_is_the_joint_gradient() {
    use support::occasion;
    let mut document = occasion::document(true);
    let science = &mut document["scientific_model"];
    science["random_effects"]
        .as_array_mut()
        .unwrap()
        .truncate(1);
    science["individual_parameters"][0]["expression"] = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]});
    science["parameters"]
        .as_array_mut()
        .unwrap()
        .push(occasion::param("TCB", 1.1, "structural", "positive"));
    science["endpoints"][0]["likelihood"]["transitions"][0]["to"][1]["logit"] = json!({
        "expression": {"op": "add", "args": [
            {"op": "negate", "arg": {"op": "fixed", "id": "TCB"}},
            {"op": "multiply", "args": [{"op": "constant", "value": 2.0},
                {"op": "random_effect", "id": "ETA_CL"}]}]}});
    let plan = occasion::compile_plan(&document);
    let subject = occasion::subject();
    let eta = [0.2];
    let (_, gradient, _) =
        conditional_nll_joint_gradient_hessian(&plan, &subject, &eta, integrator()).unwrap();
    let adjoint = conditional_nll_adjoint_gradient(&plan, &subject, &eta, integrator()).unwrap();
    assert_eq!(adjoint.len(), gradient.len());
    let tcb = plan
        .fixed_parameter_ids
        .iter()
        .position(|f| f.0 == "TCB")
        .unwrap();
    assert!(gradient[tcb].abs() > 1e-3, "TCB gradient {}", gradient[tcb]);
    for i in 0..gradient.len() {
        assert!(
            // The tolerance `hidden_markov_paths.rs` holds the residual-logit chain to: the
            // checkpointed adjoint agrees with the forward sensitivities to the integrator's error.
            close(adjoint[i], gradient[i], 1e-5),
            "adjoint [{i}] {} vs {}",
            adjoint[i],
            gradient[i]
        );
    }
}

#[test]
fn orders_three_and_four_match_finite_differences_of_the_next_lower_order() {
    let subject = subject(1.0);
    let plan = bound(&plan(), &subject);
    let x = base_point(&plan);
    let n = x.len();
    let dual_at = |y: &[f64]| {
        let (moved, eta) = at(&plan, y);
        conditional_nll_joint_higher_order_derivatives(
            &moved,
            &subject,
            &eta,
            GradingPolicy::Dense,
            solver(),
        )
        .unwrap()
    };
    let base = dual_at(&x);
    let (h3, h4) = (1e-5, 2e-3);
    for l in 0..n {
        let bump = |step: f64| {
            let mut y = x.clone();
            y[l] += step;
            dual_at(&y)
        };
        let (plus, minus) = (bump(h3), bump(-h3));
        let (p1, m1, p2, m2) = (bump(h4), bump(-h4), bump(2.0 * h4), bump(-2.0 * h4));
        for i in 0..n {
            for j in 0..n {
                let fd = (plus.d2[i][j] - minus.d2[i][j]) / (2.0 * h3);
                assert!(
                    close(fd, base.d3[[i, j, l]], 1e-5),
                    "d3[{i},{j},{l}] fd {fd} ad {}",
                    base.d3[[i, j, l]]
                );
                for k in 0..n {
                    let fd = (8.0 * (p1.d3[[i, j, k]] - m1.d3[[i, j, k]])
                        - (p2.d3[[i, j, k]] - m2.d3[[i, j, k]]))
                        / (12.0 * h4);
                    assert!(
                        close(fd, base.d4[[i, j, k, l]], 1e-4),
                        "d4[{i},{j},{k},{l}] fd {fd} ad {}",
                        base.d4[[i, j, k, l]]
                    );
                }
            }
        }
    }
}

#[test]
fn the_simulator_draws_the_first_transition_from_the_subjects_own_logit() {
    // A start in `quiet` (initial logit of `active` at -30): the share of replicates whose second
    // record is in `active` is the quiet -> active probability at the subject's logit, here with
    // the random effects at zero.
    let mut document = document(transition_logit());
    document["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|p| p["id"] == "PI_ACTIVE")
        .unwrap()["value"] = json!(-30.0);
    let plan = compile(&document).unwrap();
    let config = SimulationConfig {
        seed: 385,
        with_random_effects: false,
        ..SimulationConfig::default()
    };
    let draws = 4000;
    for trt in [0.0, 1.0] {
        let subject = subject(trt);
        let plan = bound(&plan, &subject);
        let logit = -TQA + BETA * trt;
        let expected = math::exp(logit) / (1.0 + math::exp(logit));
        let mut active = 0usize;
        for replicate in 0..draws {
            let records = simulate_subject_stochastic(&plan, &subject, replicate, &config).unwrap();
            let states: Vec<&str> = records
                .iter()
                .filter_map(|r| r.hidden_state.as_ref().map(|s| s.0.as_str()))
                .collect();
            assert_eq!(states[0], "quiet");
            if states[1] == "active" {
                active += 1;
            }
        }
        let share = active as f64 / draws as f64;
        let se = (expected * (1.0 - expected) / draws as f64).sqrt();
        assert!(
            (share - expected).abs() < 4.0 * se,
            "trt {trt}: share {share} vs {expected} (se {se})"
        );
    }
}

#[test]
fn decoding_reads_the_subjects_own_logit() {
    let subject = subject(1.0);
    let plan = bound(&plan(), &subject);
    let decoded =
        mantra_engine::hidden_markov_decoding::decode_subject(&plan, &subject, &ETA, solver(), 385)
            .unwrap();
    let (_, decoding) = &decoded[0];
    let forward = observation_nll(&plan, &subject, &ETA);
    assert!(
        close(decoding.negative_log_likelihood, forward, 1e-10),
        "decoding {} vs forward {forward}",
        decoding.negative_log_likelihood
    );
}

fn refusal(logit: Value) -> String {
    compile(&document(logit)).unwrap_err().to_string()
}

#[test]
fn a_logit_reading_what_has_no_subject_level_value_is_refused_by_name() {
    for (leaf, op) in [
        (json!({"op": "prediction"}), "prediction"),
        (json!({"op": "observation"}), "observation"),
        (json!({"op": "time", "unit": {"symbol": "h"}}), "time"),
        (json!({"op": "state", "id": "central"}), "state"),
    ] {
        let message = refusal(json!({"op": "add", "args": [transition_logit(), leaf]}));
        assert!(
            message.contains(&format!("reads `{op}`")),
            "{op}: {message}"
        );
        assert!(message.contains("issue #385"), "{message}");
    }
    // A residual-role parameter is a logit coordinate of its own, written `residual`.
    let message = refusal(json!({"op": "add", "args": [transition_logit(),
        {"op": "fixed", "id": "T_AQ"}]}));
    assert!(
        message.contains("residual-role parameter T_AQ"),
        "{message}"
    );
}

#[test]
fn a_covariate_that_changes_within_the_subject_is_refused_by_name() {
    let changed = population(
        0.0,
        vec![
            json!({"subject": "s1", "time": 6.0, "order": 0, "source_row": 20,
            "kind": "series_event", "series": "TRT", "value": 1.0}),
        ],
        true,
    );
    let message = bind_series_backed_covariates(plan(), &changed.declarations)
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("changes within the subject") && message.contains("issue #385"),
        "{message}"
    );
}

#[test]
fn an_occasion_level_effect_in_a_logit_is_refused_by_name() {
    let mut document = document(json!({"op": "add", "args": [transition_logit(),
        {"op": "random_effect", "id": "KAPPA_T"}]}));
    document["scientific_model"]["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(
            json!({"id": "IOV_T", "effects": ["KAPPA_T"], "covariance": [[0.1]],
            "level": {"occasion": {"trigger": {"kind": "dose"},
                "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}}}),
        );
    let message = compile(&document).unwrap_err().to_string();
    // The likelihood-expression rule refuses it before the chain is lowered.
    assert!(
        message.contains("KAPPA_T") && message.contains("occasion-level random effect"),
        "{message}"
    );
}

/// The arm-split example writes a categorical treatment on a transition logit as one endpoint per
/// arm, each with its own copy of the chain, the shared parameters tied by `same` relations. With
/// an expression logit it is one endpoint whose logit reads the treatment: the two are the same
/// model, so each subject's conditional NLL and the population objective agree at matched values.
#[test]
fn the_arm_split_chains_are_one_chain_with_a_covariate_logit() {
    let read = |name: &str| -> Value {
        serde_json::from_slice(
            &std::fs::read(format!(
                "{}/../../examples/models/hmm-fev1-arm-split/{name}",
                env!("CARGO_MANIFEST_DIR")
            ))
            .unwrap(),
        )
        .unwrap()
    };
    let split_document = read("model.json");
    let split_events = read("events.json");
    let value_of = |id: &str| {
        split_document["scientific_model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == id)
            .unwrap()["value"]
            .as_f64()
            .unwrap()
    };
    let mut document = split_document.clone();
    let science = &mut document["scientific_model"];
    science
        .as_object_mut()
        .unwrap()
        .remove("parameter_relations");
    science["endpoints"].as_array_mut().unwrap().truncate(1);
    let parameters = science["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| {
        let id = p["id"].as_str().unwrap();
        !id.ends_with("_TRT") && id != "T_RE_PBO"
    });
    parameters.push(json!({"id": "T_RE0", "value": value_of("T_RE_PBO"),
        "unit": {"symbol": "1"}, "domain": "real", "role": "structural"}));
    parameters.push(
        json!({"id": "D_TRT", "value": value_of("T_RE_TRT") - value_of("T_RE_PBO"),
        "unit": {"symbol": "1"}, "domain": "real", "role": "structural"}),
    );
    science["endpoints"][0]["likelihood"]["transitions"][0]["to"][1]["logit"] = json!({
        "expression": {"op": "add", "args": [{"op": "fixed", "id": "T_RE0"},
            {"op": "multiply", "args": [{"op": "fixed", "id": "D_TRT"},
                {"op": "covariate", "id": "TRT"}]}]}});
    let covariate_plan = compile(&document).unwrap();
    let split_plan = compile(&split_document).unwrap();

    let mut records: Vec<Value> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for record in split_events["records"].as_array().unwrap() {
        let subject = record["subject"].as_str().unwrap().to_string();
        if seen.insert(subject.clone()) {
            records.push(json!({"subject": subject, "time": 0.0, "order": null,
                "source_row": 100_000 + seen.len(), "kind": "covariate_value", "covariate": "TRT",
                "value": if record["endpoint"] == "FEV1_TRT" { 1.0 } else { 0.0 }}));
        }
        let mut moved = record.clone();
        moved["endpoint"] = json!("FEV1_PBO");
        records.push(moved);
    }
    let mut events = split_events.clone();
    events["records"] = json!(records);
    events["schema_version"] = json!("mantra.events/v1alpha5");
    events["covariates"] = json!([{"id": "TRT", "value": {"type": "numeric", "unit": "1"},
        "missingness": {"policy": "forbidden"}}]);
    let covariate_population =
        compile_event_document(&serde_json::from_value(events).unwrap()).unwrap();
    let split_population =
        compile_event_document(&serde_json::from_value(split_events).unwrap()).unwrap();

    for (split, covariate) in split_population
        .subjects
        .iter()
        .zip(&covariate_population.subjects)
    {
        assert_eq!(split.subject, covariate.subject);
        let bound = bound(&covariate_plan, covariate);
        for eta in [[0.0], [0.1], [-0.2]] {
            let a = conditional_nll(&split_plan, split, &eta, solver()).unwrap();
            let b = conditional_nll(&bound, covariate, &eta, solver()).unwrap();
            assert!(close(a, b, 1e-12), "{}: {a} vs {b}", split.subject.0);
        }
    }
    let policy = mantra_model::RuntimePolicy::default();
    let objective = |plan: &ExecutableModelPlan, population: &SegmentedPopulation| {
        mantra_engine::evaluate_population(plan, population, &policy)
            .unwrap()
            .objective_value()
            .unwrap()
    };
    let a = objective(&split_plan, &split_population);
    let b = objective(&covariate_plan, &covariate_population);
    assert!(close(a, b, 1e-9), "population objective {a} vs {b}");
}
