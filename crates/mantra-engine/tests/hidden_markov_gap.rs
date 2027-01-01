//! Issue #82, stage 7g: gap-dependent transitions. A transition logit can carry terms
//! `coefficient * g(dt)`, `dt` the time from the previous *scored* record, so a chain observed at
//! uneven times (a missing week included) moves by how long it had to move.

#![allow(clippy::needless_range_loop)]

#[path = "support/hidden_markov_scenarios.rs"]
mod support;

use mantra_data::SubjectEvents;
use mantra_engine::hidden_markov_decoding::decode_subject;
use mantra_engine::simulate::{simulate_subject_stochastic, SimulationConfig};
use mantra_engine::{
    conditional_nll, conditional_nll_joint_gradient_hessian, observation_nll_for_plan,
    simulate_subject, PredictionRecordState,
};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use support::*;

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

const ETA: [f64; 3] = [0.15, -0.10, 0.20];

fn pattern() -> Vec<(&'static str, f64)> {
    vec![
        ("observation", 2.0),
        ("observation", 0.0),
        ("missing_observation", 0.0),
        ("observation", 3.0),
        ("observation", 5.0),
        ("observation", 4.0),
        ("observation", 1.0),
    ]
}

/// The oracle at this subject's scored records and their times.
fn oracle_for(
    scenario: &Scenario,
    subject: &SubjectEvents,
    eta: &[f64],
) -> (Oracle, Vec<f64>, Vec<f64>) {
    let mut mu = Vec::new();
    let mut y = Vec::new();
    let mut times = Vec::new();
    for p in simulate_subject(&scenario.plan, subject, eta, solver()).unwrap() {
        if p.record_state == PredictionRecordState::Observed {
            mu.push(p.prediction);
            y.push(p.observation.unwrap());
            times.push(p.time);
        }
    }
    let mut oracle = scenario.oracle.clone();
    oracle.times = times;
    (oracle, mu, y)
}

#[test]
fn the_objective_matches_the_all_paths_oracle_with_gaps_that_span_a_missing_record() {
    let scenario = two_state_gap();
    let subject = subject(&pattern());
    for eta in [ETA, [0.0; 3], [-0.3, 0.25, -0.1]] {
        let (oracle, mu, y) = oracle_for(&scenario, &subject, &eta);
        let predictions = simulate_subject(&scenario.plan, &subject, &eta, solver()).unwrap();
        let production = observation_nll_for_plan(&predictions, &scenario.plan).unwrap();
        let expected = oracle.nll(&mu, &y);
        assert!(
            (production - expected).abs() < 1e-12 * (1.0 + expected.abs()),
            "{production} vs {expected}"
        );
    }
}

#[test]
fn the_gap_terms_change_the_likelihood_and_the_missing_record_gap_is_the_scored_gap() {
    let scenario = two_state_gap();
    let subject = subject(&pattern());
    let (mut oracle, mu, y) = oracle_for(&scenario, &subject, &ETA);
    let with_gap = oracle.nll(&mu, &y);
    oracle.gap_log1p = vec![];
    let without = oracle.nll(&mu, &y);
    assert!(
        (with_gap - without).abs() > 1e-2,
        "gap terms must matter: {with_gap} vs {without}"
    );
    // Scoring the chain with the gap since the *missing* record's neighbour (a step per slot) would
    // read dt = 1 instead of 2 for the record after the missing one.
    let (mut shifted, mu, y) = oracle_for(&scenario, &subject, &ETA);
    let index = shifted
        .times
        .iter()
        .position(|t| (*t - 4.0).abs() < 1e-12)
        .unwrap();
    shifted.times[index - 1] = 2.0 + 1.0; // pretend the previous scored record was at t = 3 (the missing slot)
    assert!(
        (shifted.nll(&mu, &y) - with_gap).abs() > 1e-4,
        "the gap must be read from the previous scored record"
    );
}

fn moved(
    plan: &ExecutableModelPlan,
    x: &[f64],
    p: usize,
    r: usize,
) -> (ExecutableModelPlan, Vec<f64>) {
    (
        plan.with_fixed_log_coordinates(&x[..p])
            .unwrap()
            .with_residual_log_coordinates(&x[p..p + r])
            .unwrap(),
        x[p + r..].to_vec(),
    )
}

#[test]
fn joint_derivatives_including_the_gap_coefficients_match_finite_differences() {
    let scenario = two_state_gap();
    let plan = &scenario.plan;
    let subject = subject(&pattern());
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    assert_eq!(r, 6, "DELTA, PI_ACTIVE, T_QA, G_QA, T_AQ, G_AQ");
    let mut x = plan.fixed_log_coordinates();
    x.extend(plan.residual_log_coordinates());
    x.extend(ETA);
    let n = x.len();
    let joint = |v: &[f64]| {
        let (m, e) = moved(plan, v, p, r);
        conditional_nll_joint_gradient_hessian(&m, &subject, &e, solver()).unwrap()
    };
    let (_, g, h) = joint(&x);
    let value = |v: &[f64]| {
        let (m, e) = moved(plan, v, p, r);
        conditional_nll(&m, &subject, &e, solver()).unwrap()
    };
    for i in 0..n {
        let bump = |s: f64| {
            let mut v = x.clone();
            v[i] += s * 1e-5;
            value(&v)
        };
        let fd = (bump(1.0) - bump(-1.0)) / 2e-5;
        assert!(
            (fd - g[i]).abs() < 5e-6 * (1.0 + fd.abs()),
            "gradient[{i}] fd {fd} ad {}",
            g[i]
        );
    }
    for i in 0..n {
        for j in 0..=i {
            let at = |si: f64, sj: f64| {
                let mut v = x.clone();
                v[i] += si * 1e-4;
                v[j] += sj * 1e-4;
                value(&v)
            };
            let fd = (at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0)) / 4e-8;
            assert!(
                (fd - h[i][j]).abs() < 5e-4 * (1.0 + fd.abs()),
                "hessian[{i}][{j}]"
            );
        }
    }
}

#[test]
fn decoding_with_gap_dependent_transitions_matches_enumeration() {
    let scenario = two_state_gap();
    let subject = subject(&pattern());
    let (oracle, mu, y) = oracle_for(&scenario, &subject, &ETA);
    let obs: Vec<Obs> = y.iter().map(|v| Obs::Value(*v)).collect();
    let d = &decode_subject(&scenario.plan, &subject, &ETA, solver(), 3).unwrap()[0].1;
    let t = mu.len();
    for i in 0..t {
        let want = oracle.state_distribution(&mu, &obs, t, t, i);
        let filtered = oracle.state_distribution(&mu, &obs, i + 1, i + 1, i);
        for s in 0..2 {
            assert!(
                (d.records[i].smoothed[s] - want[s]).abs() < 1e-10,
                "smoothed[{i}][{s}]"
            );
            assert!(
                (d.records[i].filtered[s] - filtered[s]).abs() < 1e-10,
                "filtered[{i}][{s}]"
            );
        }
    }
    let (path, _) = oracle.viterbi(&mu, &obs);
    let got: Vec<usize> = d
        .records
        .iter()
        .map(|r| usize::from(r.viterbi.0 == "active"))
        .collect();
    assert_eq!(got, path);
}

fn config(seed: u64, replicates: usize) -> SimulationConfig {
    SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed,
        replicates,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: solver(),
    }
}

fn with_counts(template: &SubjectEvents, counts: &[f64]) -> SubjectEvents {
    let mut next = counts.iter();
    let mut subject = template.clone();
    for event in &mut subject.events {
        if let mantra_data::EventKind::Observation { value } = &mut event.event {
            *value = *next.next().unwrap();
        }
    }
    subject
}

#[test]
fn the_sampler_uses_the_gap_and_agrees_with_the_likelihood() {
    let scenario = two_state_gap();
    let template = subject(&pattern());
    let n = 3000;
    let worst = |scorer: &ExecutableModelPlan| {
        let p = scorer.fixed_parameter_ids.len();
        let r = scorer.residual_parameter_count();
        let (mut sum, mut sq) = (vec![0.0; r], vec![0.0; r]);
        for replicate in 0..n {
            let records =
                simulate_subject_stochastic(&scenario.plan, &template, replicate, &config(5, n))
                    .unwrap();
            let counts: Vec<f64> = records
                .iter()
                .filter_map(|x| x.simulated_observation)
                .collect();
            let (_, g, _) = conditional_nll_joint_gradient_hessian(
                scorer,
                &with_counts(&template, &counts),
                &records[0].eta,
                solver(),
            )
            .unwrap();
            for a in 0..r {
                sum[a] += g[p + a];
                sq[a] += g[p + a] * g[p + a];
            }
        }
        let nn = n as f64;
        (0..r)
            .map(|a| ((sum[a] / nn) / ((sq[a] / nn - (sum[a] / nn).powi(2)) / nn).sqrt()).abs())
            .fold(0.0, f64::max)
    };
    let matched = worst(&scenario.plan);
    assert!(
        matched < 4.5,
        "sampler and scorer agree: worst |z| {matched}"
    );
    // Scoring with the gap coefficient off by 0.6 is not the sampler's model.
    let mut coords = scenario.plan.residual_log_coordinates();
    coords[3] += 0.6;
    let mismatched = worst(
        &scenario
            .plan
            .with_residual_log_coordinates(&coords)
            .unwrap(),
    );
    assert!(mismatched > 8.0, "negative control: worst |z| {mismatched}");
}
