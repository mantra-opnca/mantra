//! Issue #82, stage 7g: a censored record steps a hidden-Markov chain with each state's own censored
//! mass (`ln F_k(lloq)`, `ln(1 - F_k(uloq))`), through every derivative path and the simulator.
//!
//! The oracle enumerates every state path in natural scale with the reference normal CDF. The controls
//! show the censored branch matters: scoring the limit as an observation, or dropping the record (no
//! step), gives a different likelihood.

#![allow(clippy::needless_range_loop)]

use mantra_types::math;
#[path = "support/hidden_markov_scenarios.rs"]
mod support;

use mantra_data::{EventKind, SubjectEvents};
use mantra_engine::simulate::{simulate_subject_stochastic, SimulationConfig};
use mantra_engine::{
    conditional_nll, conditional_nll_gradient_hessian, conditional_nll_joint_gradient_hessian,
    conditional_nll_joint_third_order_derivatives, observation_nll_for_plan, simulate_subject,
    PredictionRecordState,
};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy};
use support::*;

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

const ETA: [f64; 3] = [0.15, -0.10, 0.20];

fn pattern() -> Vec<(&'static str, f64)> {
    vec![
        ("observation", 4.9),
        ("left_censored", 4.4),
        ("observation", 7.2),
        ("right_censored", 8.0),
        ("missing_observation", 0.0),
        ("observation", 5.1),
        ("left_censored", 6.0),
    ]
}

fn oracle_records(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> (Vec<f64>, Vec<Obs>) {
    let predictions = simulate_subject(plan, subject, eta, solver()).unwrap();
    let mut mu = Vec::new();
    let mut obs = Vec::new();
    for p in predictions {
        match p.record_state {
            PredictionRecordState::Observed => {
                mu.push(p.prediction);
                obs.push(Obs::Value(p.observation.unwrap()));
            }
            PredictionRecordState::Censored => {
                mu.push(p.prediction);
                let limits = p.censoring();
                obs.push(match (limits.lloq, limits.uloq) {
                    (Some(l), None) => Obs::Left(l),
                    (None, Some(u)) => Obs::Right(u),
                    (Some(l), Some(u)) => Obs::Interval(l, u),
                    _ => unreachable!(),
                });
            }
            _ => {}
        }
    }
    (mu, obs)
}

fn data_term(plan: &ExecutableModelPlan, subject: &SubjectEvents, eta: &[f64]) -> f64 {
    let predictions = simulate_subject(plan, subject, eta, solver()).unwrap();
    observation_nll_for_plan(&predictions, plan).unwrap()
}

#[test]
fn a_censored_record_scores_the_state_conditional_cdf_mass_against_the_oracle() {
    let scenario = biomarker();
    let subject = subject(&pattern());
    for eta in [ETA, [0.0, 0.0, 0.0], [-0.3, 0.25, -0.1]] {
        let (mu, obs) = oracle_records(&scenario.plan, &subject, &eta);
        assert_eq!(obs.len(), 6, "the missing record takes no step");
        let oracle = scenario.oracle.nll_obs(&mu, &obs);
        let production = data_term(&scenario.plan, &subject, &eta);
        assert!(
            (production - oracle).abs() < 1e-12 * (1.0 + oracle.abs()),
            "eta {eta:?}: production {production} oracle {oracle}"
        );
    }
}

#[test]
fn the_censored_branch_and_the_step_are_not_optional() {
    let scenario = biomarker();
    let plan = &scenario.plan;
    let censored = subject(&pattern());
    let production = data_term(plan, &censored, &ETA);
    // The limit scored as if it were an observed value.
    let as_observed = subject(&[
        ("observation", 4.9),
        ("observation", 4.4),
        ("observation", 7.2),
        ("observation", 8.0),
        ("missing_observation", 0.0),
        ("observation", 5.1),
        ("observation", 6.0),
    ]);
    assert!((data_term(plan, &as_observed, &ETA) - production).abs() > 1.0);
    // The censored records dropped altogether: no emission and no chain step.
    let dropped = subject(&[
        ("observation", 4.9),
        ("missing_observation", 0.0),
        ("observation", 7.2),
        ("missing_observation", 0.0),
        ("missing_observation", 0.0),
        ("observation", 5.1),
        ("missing_observation", 0.0),
    ]);
    assert!((data_term(plan, &dropped, &ETA) - production).abs() > 0.1);
}

fn coordinates(plan: &ExecutableModelPlan) -> (Vec<f64>, usize, usize) {
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    let mut x = plan.fixed_log_coordinates();
    x.extend(plan.residual_log_coordinates());
    x.extend(ETA);
    (x, p, r)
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
fn censored_derivatives_are_exact_through_the_joint_and_third_order_paths() {
    let scenario = biomarker();
    let plan = &scenario.plan;
    let subject = subject(&pattern());
    let f = |eta: &[f64]| conditional_nll(plan, &subject, eta, solver()).unwrap();
    let (_, g, h) = conditional_nll_gradient_hessian(plan, &subject, &ETA, solver()).unwrap();
    for i in 0..3 {
        let bump = |s: f64| {
            let mut e = ETA;
            e[i] += s * 1e-5;
            f(&e)
        };
        let fd = (bump(1.0) - bump(-1.0)) / 2e-5;
        assert!(
            (fd - g[i]).abs() < 1e-6 * (1.0 + fd.abs()),
            "eta gradient {i}"
        );
        let bump2 = |s: f64| {
            let mut e = ETA;
            e[i] += s * 1e-4;
            f(&e)
        };
        let fd2 = (bump2(1.0) - 2.0 * f(&ETA) + bump2(-1.0)) / 1e-8;
        assert!(
            (fd2 - h[i][i]).abs() < 1e-3 * (1.0 + fd2.abs()),
            "eta hessian {i}"
        );
    }
    let (x, p, r) = coordinates(plan);
    let n = x.len();
    let joint = |v: &[f64]| {
        let (m, e) = moved(plan, v, p, r);
        conditional_nll_joint_gradient_hessian(&m, &subject, &e, solver()).unwrap()
    };
    let value = |v: &[f64]| joint(v).0;
    let (_, gj, hj) = joint(&x);
    for i in 0..n {
        let bump = |s: f64| {
            let mut v = x.clone();
            v[i] += s * 1e-5;
            value(&v)
        };
        let fd = (bump(1.0) - bump(-1.0)) / 2e-5;
        assert!(
            (fd - gj[i]).abs() < 5e-6 * (1.0 + fd.abs()),
            "joint gradient {i}: {fd} vs {}",
            gj[i]
        );
    }
    // Third order against finite differences of the AD Hessian.
    let (m, e) = moved(plan, &x, p, r);
    let third = conditional_nll_joint_third_order_derivatives(
        &m,
        &subject,
        &e,
        GradingPolicy::Dense,
        solver(),
    )
    .unwrap();
    for l in 0..n {
        let bump = |s: f64| {
            let mut v = x.clone();
            v[l] += s * 1e-5;
            joint(&v).2
        };
        let (a, b) = (bump(1.0), bump(-1.0));
        for i in 0..n {
            for j in 0..n {
                let fd = (a[i][j] - b[i][j]) / 2e-5;
                assert!(
                    (fd - third.d3[[i, j, l]]).abs() < 1e-4 * (1.0 + fd.abs()),
                    "d3[{i},{j},{l}]"
                );
            }
        }
    }
    assert!(hj.iter().flatten().all(|v| v.is_finite()));
}

/// Issue #82, stage 8e: a state's emission is compiled through the same `resolve_likelihood` path
/// as a standalone `distribution` endpoint, so a family gaining a CDF (`poisson`, stage 8c) is
/// usable as a censored emission automatically -- no hidden-Markov-specific code needed. This
/// scenario's emissions were `poisson`, deliberately chosen as "a discrete emission without a CDF"
/// when this test was written (stage 7g); now that `poisson` has one, the record is scored, not
/// rejected. Every library family now has a CDF (issue #67 closed `skew_normal`, `beta_binomial`,
/// `shifted_binomial` and `ordered_logistic`); the one remaining rejection, a finite support wider
/// than the unrolling limit, is checked once at the family level, not per consumer kind:
/// `censoring_direction.rs`'s `a_family_without_a_cdf_rejects_every_direction_by_name`.
#[test]
fn a_discrete_emission_with_a_cdf_scores_a_censored_record() {
    let scenario = two_state();
    let subject = subject(&[
        ("observation", 2.0),
        ("left_censored", 1.0),
        ("observation", 3.0),
    ]);
    let predictions = simulate_subject(&scenario.plan, &subject, &[0.0; 3], solver()).unwrap();
    let value = observation_nll_for_plan(&predictions, &scenario.plan)
        .expect("poisson emissions now have a CDF, so this scores rather than rejects");
    assert!(value.is_finite(), "expected a finite nll, got {value}");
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

/// The subject with each simulated record put back as an observation or a left-censoring limit.
fn with_simulated(
    template: &SubjectEvents,
    records: &[mantra_engine::simulate::SimulatedRecord],
) -> SubjectEvents {
    let mut subject = template.clone();
    for event in &mut subject.events {
        let Some(sim) = records.iter().find(|r| r.source_row == event.source_row) else {
            continue;
        };
        match (&event.event, sim.record_state) {
            (
                EventKind::Observation { .. } | EventKind::CensoredObservation { .. },
                PredictionRecordState::Observed,
            ) => {
                event.event = EventKind::Observation {
                    value: sim.simulated_observation.unwrap(),
                };
            }
            (
                EventKind::Observation { .. } | EventKind::CensoredObservation { .. },
                PredictionRecordState::Censored,
            ) => {
                event.event = EventKind::left_censored(sim.lloq.unwrap());
            }
            _ => {}
        }
    }
    subject
}

fn softmax(l: &[f64]) -> Vec<f64> {
    let z: f64 = l.iter().map(|x| math::exp(*x)).sum();
    l.iter().map(|x| math::exp(*x) / z).collect()
}

#[test]
fn simulated_censoring_follows_the_state_mixture_and_the_chain_still_steps() {
    let scenario = biomarker();
    // One record: P(y < lloq) = sum_k pi_k Phi((lloq - mu_k) / sigma) at the drawn eta.
    let template = subject(&[("left_censored", 5.0), ("observation", 5.0)]);
    let n = 4000;
    let mut censored = 0usize;
    let mut expected = 0.0;
    let initial = softmax(&scenario.oracle.initial_logits);
    let mut steps = 0usize;
    for replicate in 0..n {
        let records =
            simulate_subject_stochastic(&scenario.plan, &template, replicate, &config(11, n))
                .unwrap();
        let first = records.iter().find(|r| r.source_row == 1).unwrap();
        censored += usize::from(first.record_state == PredictionRecordState::Censored);
        assert!(
            first.hidden_state.is_some(),
            "a censored record still has an emitting state"
        );
        steps += records.iter().filter(|r| r.hidden_state.is_some()).count();
        let p: f64 = (0..2)
            .map(|k| {
                let shift = if k == 1 { SHIFT_HIGH } else { 0.0 };
                initial[k]
                    * math::exp(
                        mantra_reference::distributions::reference_log_cdf(
                            mantra_model::DistributionFamily::Normal,
                            5.0,
                            &[first.prediction + shift, SIGMA],
                        )
                        .unwrap()
                        .unwrap(),
                    )
            })
            .sum();
        expected += p;
    }
    assert_eq!(steps, 2 * n, "both records step the chain");
    let (observed, expected) = (censored as f64, expected);
    let z = (observed - expected) / (expected * (1.0 - expected / n as f64)).sqrt();
    assert!(
        z.abs() < 4.0,
        "censored count {observed} vs expected {expected}: z {z}"
    );
}

#[test]
fn the_sampler_with_censoring_agrees_with_the_likelihood() {
    let scenario = biomarker();
    let template = subject(&[
        ("observation", 5.0),
        ("left_censored", 5.5),
        ("observation", 5.0),
        ("left_censored", 5.5),
        ("observation", 5.0),
        ("observation", 5.0),
    ]);
    let n = 3000;
    let worst = |sampler: &ExecutableModelPlan, scorer: &ExecutableModelPlan| {
        let p = scorer.fixed_parameter_ids.len();
        let r = scorer.residual_parameter_count();
        let (mut sum, mut sq) = (vec![0.0; r], vec![0.0; r]);
        let mut censored = 0usize;
        for replicate in 0..n {
            let records =
                simulate_subject_stochastic(sampler, &template, replicate, &config(29, n)).unwrap();
            censored += records
                .iter()
                .filter(|x| x.record_state == PredictionRecordState::Censored)
                .count();
            let subject = with_simulated(&template, &records);
            let (_, g, _) =
                conditional_nll_joint_gradient_hessian(scorer, &subject, &records[0].eta, solver())
                    .unwrap();
            for a in 0..r {
                sum[a] += g[p + a];
                sq[a] += g[p + a] * g[p + a];
            }
        }
        assert!(
            censored > n / 20,
            "the design must actually produce censored records"
        );
        let nn = n as f64;
        (0..r)
            .map(|a| ((sum[a] / nn) / ((sq[a] / nn - (sum[a] / nn).powi(2)) / nn).sqrt()).abs())
            .fold(0.0, f64::max)
    };
    let matched = worst(&scenario.plan, &scenario.plan);
    assert!(matched < 4.5, "matched worst |z| {matched}");
    // The same chain scored with a different noise scale is not the sampler's model.
    let mut coords = scenario.plan.residual_log_coordinates();
    coords[1] += 0.4;
    let perturbed = scenario
        .plan
        .with_residual_log_coordinates(&coords)
        .unwrap();
    let mismatched = worst(&scenario.plan, &perturbed);
    assert!(mismatched > 8.0, "negative control: worst |z| {mismatched}");
}
