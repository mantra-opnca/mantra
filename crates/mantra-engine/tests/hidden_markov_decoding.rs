//! Issue #82, stage 7g: state decoding (predicted, filtered, smoothed probabilities and the Viterbi
//! path) equals brute-force enumeration of every state path, and the forward pseudo-residuals are
//! `N(0, 1)` under the sampling model and are not under a wrong one.

#![allow(clippy::needless_range_loop)]

#[path = "support/hidden_markov_scenarios.rs"]
mod support;

use mantra_engine::hidden_markov_decoding::decode_subject;
use mantra_engine::simulate::{simulate_subject_stochastic, SimulationConfig};
use mantra_engine::{simulate_subject, PredictionRecordState};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use support::*;

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn oracle_records(
    plan: &ExecutableModelPlan,
    subject: &mantra_data::SubjectEvents,
    eta: &[f64],
) -> (Vec<f64>, Vec<Obs>) {
    let mut mu = Vec::new();
    let mut obs = Vec::new();
    for p in simulate_subject(plan, subject, eta, solver()).unwrap() {
        match p.record_state {
            PredictionRecordState::Observed => {
                mu.push(p.prediction);
                obs.push(Obs::Value(p.observation.unwrap()));
            }
            PredictionRecordState::Censored => {
                mu.push(p.prediction);
                let l = p.censoring();
                obs.push(match (l.lloq, l.uloq) {
                    (Some(a), None) => Obs::Left(a),
                    (None, Some(b)) => Obs::Right(b),
                    (Some(a), Some(b)) => Obs::Interval(a, b),
                    _ => unreachable!(),
                });
            }
            _ => {}
        }
    }
    (mu, obs)
}

#[test]
fn decoding_matches_brute_force_enumeration_including_censored_and_missing_records() {
    let cases: Vec<(Scenario, Vec<(&'static str, f64)>)> = vec![
        (
            biomarker(),
            vec![
                ("observation", 4.9),
                ("left_censored", 4.4),
                ("observation", 7.2),
                ("right_censored", 8.0),
                ("missing_observation", 0.0),
                ("observation", 5.1),
            ],
        ),
        (two_state(), observed(&[2.0, 0.0, 3.0, 5.0, 4.0])),
        (
            three_state_mixed(),
            vec![
                ("observation", 2.0),
                ("missing_observation", 0.0),
                ("observation", 0.0),
                ("observation", 4.0),
            ],
        ),
    ];
    for (scenario, pattern) in cases {
        let subject = subject(&pattern);
        let eta = [0.15, -0.1, 0.2];
        let (mu, obs) = oracle_records(&scenario.plan, &subject, &eta);
        let decoded = decode_subject(&scenario.plan, &subject, &eta, solver(), 1).unwrap();
        assert_eq!(decoded.len(), 1);
        let d = &decoded[0].1;
        let t = mu.len();
        assert_eq!(
            d.records.len(),
            t,
            "{}: one decoded record per scored record",
            scenario.name
        );
        for i in 0..t {
            let want_smoothed = scenario.oracle.state_distribution(&mu, &obs, t, t, i);
            let want_filtered = scenario
                .oracle
                .state_distribution(&mu, &obs, i + 1, i + 1, i);
            let want_predicted = scenario.oracle.state_distribution(&mu, &obs, i + 1, i, i);
            for s in 0..want_smoothed.len() {
                assert!(
                    (d.records[i].smoothed[s] - want_smoothed[s]).abs() < 1e-10,
                    "{} smoothed[{i}][{s}]",
                    scenario.name
                );
                assert!(
                    (d.records[i].filtered[s] - want_filtered[s]).abs() < 1e-10,
                    "{} filtered[{i}][{s}]",
                    scenario.name
                );
                assert!(
                    (d.records[i].predicted[s] - want_predicted[s]).abs() < 1e-10,
                    "{} predicted[{i}][{s}]",
                    scenario.name
                );
            }
        }
        let (path, log_probability) = scenario.oracle.viterbi(&mu, &obs);
        let got: Vec<usize> = d
            .records
            .iter()
            .map(|r| {
                let ids = ["quiet", "active", "burst", "low", "high"];
                let names: Vec<&str> = if scenario.name == "biomarker" {
                    vec!["low", "high"]
                } else {
                    ids[..scenario.oracle.states()].to_vec()
                };
                names.iter().position(|n| *n == r.viterbi.0).unwrap()
            })
            .collect();
        assert_eq!(got, path, "{} Viterbi path", scenario.name);
        assert!((d.viterbi_log_probability - log_probability).abs() < 1e-10);
        let nll = scenario.oracle.nll_obs(&mu, &obs);
        assert!((d.negative_log_likelihood - nll).abs() < 1e-10 * (1.0 + nll.abs()));
        let occupancy: f64 = d.expected_occupancy.iter().sum();
        assert!((occupancy - t as f64).abs() < 1e-10);
    }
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

fn with_values(
    template: &mantra_data::SubjectEvents,
    records: &[mantra_engine::simulate::SimulatedRecord],
) -> mantra_data::SubjectEvents {
    let mut subject = template.clone();
    for event in &mut subject.events {
        if let Some(sim) = records.iter().find(|r| r.source_row == event.source_row) {
            if let mantra_data::EventKind::Observation { value } = &mut event.event {
                *value = sim.simulated_observation.unwrap();
            }
        }
    }
    subject
}

/// Pseudo-residuals of data simulated from `sampler`, decoded under `scorer`: (mean, sd, KS distance).
fn residual_statistics(
    sampler: &ExecutableModelPlan,
    scorer: &ExecutableModelPlan,
    n: usize,
) -> (f64, f64, f64) {
    let template = subject(&observed(&[1.0; 8]));
    let mut z = Vec::new();
    for replicate in 0..n {
        let records =
            simulate_subject_stochastic(sampler, &template, replicate, &config(17, n)).unwrap();
        let subject = with_values(&template, &records);
        let d = &decode_subject(scorer, &subject, &records[0].eta, solver(), 7).unwrap()[0].1;
        z.extend(d.records.iter().map(|r| r.pseudo_residual.unwrap()));
    }
    let m = z.len() as f64;
    let mean = z.iter().sum::<f64>() / m;
    let sd = (z.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (m - 1.0)).sqrt();
    let mut sorted = z.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // Normal CDF by the reference implementation.
    let ks = sorted
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let f = mantra_reference::likelihood::reference_normal_cdf(*v);
            (f - i as f64 / m)
                .abs()
                .max((f - (i as f64 + 1.0) / m).abs())
        })
        .fold(0.0, f64::max);
    (mean, sd, ks)
}

fn shifted_plan(base: &Scenario, id: &str, delta: f64) -> ExecutableModelPlan {
    let mut values = base.plan.residual_log_coordinates();
    let names: Vec<String> = base
        .plan
        .residual_parameter_values()
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    let i = names.iter().position(|n| n == id).unwrap();
    values[i] += delta;
    base.plan.with_residual_log_coordinates(&values).unwrap()
}

#[test]
fn forward_pseudo_residuals_are_standard_normal_under_the_model_and_not_under_a_wrong_one() {
    for (scenario, wrong_id, delta) in [(biomarker(), "SHIFT", 1.5), (two_state(), "DELTA", 1.5)] {
        let (mean, sd, ks) = residual_statistics(&scenario.plan, &scenario.plan, 700);
        eprintln!(
            "{} matched: mean {mean:.3} sd {sd:.3} ks {ks:.3}",
            scenario.name
        );
        assert!(
            mean.abs() < 0.08 && (sd - 1.0).abs() < 0.08 && ks < 0.04,
            "{}: mean {mean} sd {sd} ks {ks}",
            scenario.name
        );
        let wrong = shifted_plan(&scenario, wrong_id, delta);
        let (m2, s2, k2) = residual_statistics(&scenario.plan, &wrong, 700);
        eprintln!(
            "{} wrong: mean {m2:.3} sd {s2:.3} ks {k2:.3}",
            scenario.name
        );
        assert!(
            k2 > 0.1,
            "{}: the wrong-emission control must fail (ks {k2})",
            scenario.name
        );
    }
}
