//! Issue #82, stage 7e: a hidden-Markov chain is simulated by drawing the latent path and then each
//! record's emission from the state reached, and the sampler agrees with the likelihood it scores.
//!
//! Evidence: the drawn states follow the declared initial and transition probabilities, each state
//! emits from its own distribution, and the score of the objective with respect to the chain's
//! residual coordinates has mean zero over simulated data. A scoring model whose transition logits
//! differ from the sampler's is decisively rejected.

#![allow(clippy::needless_range_loop)]

use mantra_types::math;
#[path = "support/hidden_markov_scenarios.rs"]
mod support;

use mantra_data::{EventKind, SubjectEvents};
use mantra_engine::simulate::{simulate_subject_stochastic, SimulationConfig};
use mantra_engine::{conditional_nll_joint_gradient_hessian, PredictionRecordState};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use support::*;

const REPLICATES: usize = 3000;

fn config() -> SimulationConfig {
    SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed: 20_260_921,
        replicates: REPLICATES,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: GenericOdeSolverPolicy::default(),
    }
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let z: f64 = logits.iter().map(|l| math::exp(*l)).sum();
    logits.iter().map(|l| math::exp(*l) / z).collect()
}

/// `z` of an observed frequency `count / total` against probability `p`.
fn z_score(count: usize, total: usize, p: f64) -> f64 {
    let n = total as f64;
    (count as f64 - n * p) / (n * p * (1.0 - p)).sqrt()
}

#[test]
fn drawn_states_follow_the_declared_initial_and_transition_probabilities() {
    let scenario = two_state();
    let template = subject(&observed(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]));
    let config = config();
    let initial = softmax(&scenario.oracle.initial_logits);
    let rows: Vec<Vec<f64>> = scenario
        .oracle
        .transition_logits
        .iter()
        .map(|row| softmax(row))
        .collect();
    let index = |name: &str| usize::from(name == "active");
    let mut first = [0usize; 2];
    let mut moves = [[0usize; 2]; 2];
    for replicate in 0..REPLICATES {
        let records =
            simulate_subject_stochastic(&scenario.plan, &template, replicate, &config).unwrap();
        let states: Vec<usize> = records
            .iter()
            .filter(|r| r.hidden_state.is_some())
            .map(|r| index(&r.hidden_state.as_ref().unwrap().0))
            .collect();
        assert_eq!(states.len(), 6, "every scored record carries its state");
        first[states[0]] += 1;
        for pair in states.windows(2) {
            moves[pair[0]][pair[1]] += 1;
        }
    }
    for k in 0..2 {
        let z = z_score(first[k], REPLICATES, initial[k]);
        assert!(z.abs() < 4.0, "initial state {k}: z {z}");
        let total: usize = moves[k].iter().sum();
        for j in 0..2 {
            let z = z_score(moves[k][j], total, rows[k][j]);
            assert!(z.abs() < 4.0, "transition {k}->{j}: z {z}");
        }
    }
}

#[test]
fn each_state_emits_from_its_own_distribution() {
    let scenario = two_state();
    let template = subject(&observed(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]));
    let config = config();
    let mut sums = [0.0_f64; 2];
    let mut mean_rate = [0.0_f64; 2];
    let mut counts = [0usize; 2];
    for replicate in 0..REPLICATES {
        for record in
            simulate_subject_stochastic(&scenario.plan, &template, replicate, &config).unwrap()
        {
            let Some(state) = &record.hidden_state else {
                continue;
            };
            let k = usize::from(state.0 == "active");
            let shift = if k == 1 { DELTA } else { 0.0 };
            sums[k] += record.simulated_observation.unwrap();
            mean_rate[k] += math::exp(record.prediction + shift);
            counts[k] += 1;
        }
    }
    for k in 0..2 {
        let observed = sums[k] / counts[k] as f64;
        let expected = mean_rate[k] / counts[k] as f64;
        assert!(
            (observed - expected).abs() < 0.03 * expected,
            "state {k}: mean count {observed} vs mean Poisson rate {expected}"
        );
    }
    assert!(counts[0] > 1000 && counts[1] > 1000, "{counts:?}");
}

#[test]
fn missing_and_excluded_template_records_take_no_step_and_a_censored_template_still_simulates() {
    let scenario = two_state();
    let template = subject(&[
        ("observation", 1.0),
        ("missing_observation", 0.0),
        ("excluded_observation", 3.0),
        ("observation", 1.0),
    ]);
    let records = simulate_subject_stochastic(&scenario.plan, &template, 0, &config()).unwrap();
    let states: Vec<bool> = records.iter().map(|r| r.hidden_state.is_some()).collect();
    assert_eq!(states, [true, false, false, true]);
    assert!(records
        .iter()
        .filter(|r| r.hidden_state.is_none())
        .all(|r| r.simulated_observation.is_none()
            && matches!(
                r.record_state,
                PredictionRecordState::Missing | PredictionRecordState::Excluded
            )));
    // Issue #82, stage 8e: `two_state`'s `poisson` emissions gained a CDF in stage 8c, so a
    // censored template record is no longer a blanket "no chain branch" rejection -- and
    // simulation itself never evaluates that CDF at the template's own `lloq` in the first place
    // (unlike scoring): it draws the latent state and a fresh emission for every stepped record
    // exactly as it does for an `observation` template row, so a non-integer `lloq` (the
    // `censored_observation` helper's hardcoded `0.5`, which *would* fail `poisson`'s own
    // integer-threshold check if actually scored, per `hidden_markov_censoring.rs`) does not matter
    // here at all.
    let censored = subject(&[("observation", 1.0), ("censored_observation", 0.0)]);
    let records = simulate_subject_stochastic(&scenario.plan, &censored, 0, &config())
        .expect("simulation draws a fresh emission and never scores the template's own lloq");
    assert_eq!(records.len(), 2);
    assert!(records.iter().all(|r| r.simulated_observation.is_some()));
}

/// The subject with the simulated counts in place of the template's observations.
fn with_counts(template: &SubjectEvents, counts: &[f64]) -> SubjectEvents {
    let mut next = counts.iter();
    let mut subject = template.clone();
    for event in &mut subject.events {
        if let EventKind::Observation { value } = &mut event.event {
            *value = *next.next().expect("one simulated count per observation");
        }
    }
    subject
}

fn residual_score(plan: &ExecutableModelPlan, subject: &SubjectEvents, eta: &[f64]) -> Vec<f64> {
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    let (_, gradient, _) = conditional_nll_joint_gradient_hessian(
        plan,
        subject,
        eta,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    gradient[p..p + r].to_vec()
}

/// Mean and standard error of the score over simulated data, and the largest `|z|`.
fn worst_z(sampler: &ExecutableModelPlan, scorer: &ExecutableModelPlan) -> f64 {
    let template = subject(&observed(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]));
    let config = config();
    let r = scorer.residual_parameter_count();
    let (mut sum, mut square) = (vec![0.0; r], vec![0.0; r]);
    for replicate in 0..REPLICATES {
        let records = simulate_subject_stochastic(sampler, &template, replicate, &config).unwrap();
        let counts: Vec<f64> = records
            .iter()
            .filter_map(|x| x.simulated_observation)
            .collect();
        let eta = records[0].eta.clone();
        let score = residual_score(scorer, &with_counts(&template, &counts), &eta);
        for a in 0..r {
            sum[a] += score[a];
            square[a] += score[a] * score[a];
        }
    }
    let n = REPLICATES as f64;
    (0..r)
        .map(|a| {
            let mean = sum[a] / n;
            let se = ((square[a] / n - mean * mean) / n).sqrt();
            (mean / se).abs()
        })
        .fold(0.0, f64::max)
}

#[test]
fn the_sampler_agrees_with_the_likelihood_and_a_mismatched_scorer_is_rejected() {
    let scenario = two_state();
    let matched = worst_z(&scenario.plan, &scenario.plan);
    eprintln!("matched worst |z| {matched}");
    assert!(
        matched < 4.5,
        "sampler and scorer agree: worst |z| {matched}"
    );
    // The same chain scored with a different transition logit is not the sampler's model.
    let perturbed = plan_from_two_state_with(T_QA + 0.8);
    let mismatched = worst_z(&scenario.plan, &perturbed);
    eprintln!("mismatched worst |z| {mismatched}");
    assert!(mismatched > 8.0, "negative control: worst |z| {mismatched}");
}

fn plan_from_two_state_with(t_qa: f64) -> ExecutableModelPlan {
    let base = two_state();
    let mut values = base.plan.residual_parameter_values();
    for (id, value) in &mut values {
        if id == "T_QA" {
            *value = t_qa;
        }
    }
    let coordinates: Vec<f64> = values.iter().map(|(_, v)| *v).collect();
    base.plan
        .with_residual_log_coordinates(&coordinates)
        .unwrap()
}
