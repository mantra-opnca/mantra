//! Issue #82, stage 7c: the production per-subject objective of a `hidden_markov_likelihood` is the
//! forward-algorithm marginal over state paths, with exact eta derivatives.
//!
//! The oracle enumerates every state path in natural scale (`support::Oracle`); the derivatives are
//! checked against finite differences of the production value.

#![allow(clippy::needless_range_loop)]

#[path = "support/hidden_markov_scenarios.rs"]
mod support;

use mantra_data::SubjectEvents;
use mantra_engine::{
    conditional_nll, conditional_nll_gradient, conditional_nll_gradient_hessian,
    observation_nll_for_plan, simulate_subject,
};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use support::*;

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

const ETAS: [[f64; 3]; 3] = [[0.15, -0.10, 0.20], [0.0, 0.0, 0.0], [-0.3, 0.25, -0.1]];

/// Observed predictions and counts, in record order: what the chain scores.
fn scored(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let predictions = simulate_subject(plan, subject, eta, solver()).unwrap();
    let mut mu = Vec::new();
    let mut y = Vec::new();
    for p in predictions {
        if p.record_state == mantra_engine::PredictionRecordState::Observed {
            mu.push(p.prediction);
            y.push(p.observation.unwrap());
        }
    }
    (mu, y)
}

fn data_term(plan: &ExecutableModelPlan, subject: &SubjectEvents, eta: &[f64]) -> f64 {
    let predictions = simulate_subject(plan, subject, eta, solver()).unwrap();
    observation_nll_for_plan(&predictions, plan).unwrap()
}

#[test]
fn the_data_term_is_the_all_paths_marginal_in_every_record_state_pattern() {
    let patterns: Vec<Vec<(&'static str, f64)>> = vec![
        observed(&[2.0, 0.0, 3.0, 5.0, 4.0, 1.0]),
        // Missing and excluded records are skipped: the chain takes no step across them.
        vec![
            ("observation", 2.0),
            ("missing_observation", 0.0),
            ("observation", 3.0),
            ("excluded_observation", 9.0),
            ("observation", 0.0),
            ("observation", 4.0),
        ],
        vec![("missing_observation", 0.0), ("observation", 1.0)],
    ];
    for scenario in scenarios() {
        for pattern in &patterns {
            let subject = subject(pattern);
            for eta in ETAS {
                let (mu, y) = scored(&scenario.plan, &subject, &eta);
                let oracle = scenario.oracle.nll(&mu, &y);
                let production = data_term(&scenario.plan, &subject, &eta);
                assert!(
                    (production - oracle).abs() < 1e-12 * (1.0 + oracle.abs()),
                    "{} {pattern:?} eta {eta:?}: production {production} oracle {oracle}",
                    scenario.name
                );
            }
        }
    }
}

#[test]
fn the_objective_adds_exactly_the_eta_prior_to_the_data_term() {
    // The eta prior does not depend on the likelihood: a plain Poisson plan shows it.
    let plain = plan_from(vec![], serde_json::json!({"kind": "poisson"}));
    let subject = subject(&observed(&[2.0, 0.0, 3.0, 5.0]));
    for scenario in scenarios() {
        for eta in ETAS {
            let hmm = conditional_nll(&scenario.plan, &subject, &eta, solver()).unwrap()
                - data_term(&scenario.plan, &subject, &eta);
            let prior = conditional_nll(&plain, &subject, &eta, solver()).unwrap()
                - data_term(&plain, &subject, &eta);
            assert!(
                (hmm - prior).abs() < 1e-12,
                "{}: {hmm} vs {prior}",
                scenario.name
            );
        }
    }
}

#[test]
fn eta_gradient_and_hessian_match_finite_differences_of_the_objective() {
    let subject = subject(&[
        ("observation", 2.0),
        ("observation", 0.0),
        ("missing_observation", 0.0),
        ("observation", 3.0),
        ("observation", 5.0),
        ("observation", 4.0),
    ]);
    for scenario in scenarios() {
        let plan = &scenario.plan;
        let f = |eta: &[f64]| conditional_nll(plan, &subject, eta, solver()).unwrap();
        for base in ETAS {
            let (value, gradient, hessian) =
                conditional_nll_gradient_hessian(plan, &subject, &base, solver()).unwrap();
            assert!((value - f(&base)).abs() < 1e-12 * (1.0 + value.abs()));
            let (v1, g1) = conditional_nll_gradient(plan, &subject, &base, solver()).unwrap();
            assert!((v1 - value).abs() < 1e-12 * (1.0 + value.abs()));
            for i in 0..3 {
                assert!(
                    (g1[i] - gradient[i]).abs() < 1e-11 * (1.0 + gradient[i].abs()),
                    "first-order gradient {i}: {} vs {}",
                    g1[i],
                    gradient[i]
                );
            }
            let at = |i: usize, j: usize, hi: f64, hj: f64| {
                let mut eta = base;
                eta[i] += hi;
                eta[j] += hj;
                f(&eta)
            };
            let h = 1e-5;
            for i in 0..3 {
                let fd = (at(i, i, h, 0.0) - at(i, i, -h, 0.0)) / (2.0 * h);
                assert!(
                    (fd - gradient[i]).abs() < 1e-6 * (1.0 + fd.abs()),
                    "{} gradient[{i}] fd {fd} ad {}",
                    scenario.name,
                    gradient[i]
                );
            }
            let h = 1e-4;
            for i in 0..3 {
                for j in 0..3 {
                    let fd = (at(i, j, h, h) - at(i, j, h, -h) - at(i, j, -h, h)
                        + at(i, j, -h, -h))
                        / (4.0 * h * h);
                    assert!(
                        (fd - hessian[i][j]).abs() < 1e-4 * (1.0 + fd.abs()),
                        "{} hessian[{i}][{j}] fd {fd} ad {}",
                        scenario.name,
                        hessian[i][j]
                    );
                }
            }
        }
    }
}

/// Issue #82, stage 8e: `two_state`'s emissions are `poisson`, which gained a CDF in stage 8c, so a
/// censored record on this chain is no longer a blanket "no censored branch" rejection -- it is
/// scored through the same per-state emission machinery `hidden_markov_censoring.rs` exercises.
/// This fixture's `lloq = 0.5` is not an integer, though (`subject`'s `censored_observation` helper
/// hardcodes it), and `poisson`'s CDF is exact only at an integer threshold (the grammar has no
/// `floor`); that domain check is what still fails this record.
#[test]
fn a_censored_record_fails_on_the_integer_threshold_check() {
    let subject = subject(&[
        ("observation", 2.0),
        ("censored_observation", 0.0),
        ("observation", 3.0),
    ]);
    let scenario = two_state();
    let error = conditional_nll(&scenario.plan, &subject, &ETAS[0], solver())
        .expect_err("a non-integer censoring threshold on a discrete emission is a record error");
    assert!(
        error
            .to_string()
            .contains("log expression received a non-positive value"),
        "{error}"
    );
}

#[test]
fn the_oracle_can_tell_the_wrong_chains_apart() {
    // The agreement above is only evidence if a wrong chain would have failed it.
    let scenario = two_state();
    let subject = subject(&observed(&[2.0, 0.0, 3.0, 5.0, 4.0, 1.0]));
    let (mu, y) = scored(&scenario.plan, &subject, &ETAS[0]);
    let production = data_term(&scenario.plan, &subject, &ETAS[0]);
    let mut transposed = scenario.oracle.clone();
    transposed.transition_logits = vec![vec![0.0, T_AQ], vec![T_QA, 0.0]];
    assert!((transposed.nll(&mu, &y) - production).abs() > 1e-3);
    let mut wrong_initial = scenario.oracle.clone();
    wrong_initial.initial_logits = vec![PI_ACTIVE, 0.0];
    assert!((wrong_initial.nll(&mu, &y) - production).abs() > 1e-3);
}
