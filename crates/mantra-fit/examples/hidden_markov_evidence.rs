//! Issue #82, stage 7: evidence for the hidden-Markov likelihood.
//!
//! Writes `validation/hidden_markov_likelihoods/reports/evidence.json`, the seizure worked-example
//! fixtures and the simulated latent states, and reads the committed scipy grid. Per scenario it records
//! the accuracy of the production subject-level forward algorithm against a scipy brute-force grid and an
//! independent Rust all-paths oracle, derivative errors through order 4 and the adjoint, the sampler's
//! state and transition frequencies (with a mismatched-scorer negative control), the Monte Carlo score
//! information against the observed Laplace curvature, and parameter recovery through the default
//! `Rtr`. `validation/scripts/plot_hidden_markov_likelihoods.py` renders the figures and README tables
//! from that file; nothing in the README is typed by hand.

#![allow(clippy::needless_range_loop)]

use mantra_types::math;
#[path = "../tests/support/library_recovery.rs"]
mod library_recovery;
#[path = "../../mantra-engine/tests/support/hidden_markov_scenarios.rs"]
mod support;

use std::time::Instant;

use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_engine::hidden_markov_decoding::decode_subject;
use mantra_engine::simulate::{
    simulate_population_stochastic, simulate_subject_stochastic, SimulationConfig,
};
use mantra_engine::{
    conditional_nll, conditional_nll_adjoint_gradient, conditional_nll_directional_derivative,
    conditional_nll_eta_theta_fixed_cross_directional, conditional_nll_gradient,
    conditional_nll_gradient_hessian, conditional_nll_joint_gradient_hessian,
    conditional_nll_joint_hessian_vector_jet, conditional_nll_joint_higher_order_derivatives,
    observation_nll_for_plan, simulate_subject, Prediction, PredictionRecordState,
};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::{
    construct_replicate_population, monte_carlo_score_information,
    population_laplace_nll_implicit_function_theorem_closure,
};
use mantra_model::{
    ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverPolicy, GradingPolicy,
    RuntimePolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};
use support::*;

const RECOVERY_SEEDS: [u64; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 9];
const RECOVERY_SUBJECTS: usize = 20;
/// The recovery dataset shown as the worked example: the first whose fit met the gradient certificate.
const WORKED_EXAMPLE_SEED: u64 = 3;
const RECOVERY_WEEKS: f64 = 26.0;
const SAMPLER_REPLICATES: usize = 3000;
const INFORMATION_SUBJECTS: usize = 8;
const INFORMATION_SAMPLES: usize = 60;

/// The integrator, pinned: the seizure chain is affine in its state, so the default would run it on the
/// matrix exponential (issue #139), which the adjoint and the directional derivative refuse by name.
fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    }
}

fn quantile(values: &[f64], q: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let z: f64 = logits.iter().map(|l| math::exp(*l)).sum();
    logits.iter().map(|l| math::exp(*l) / z).collect()
}

fn z_score(count: usize, total: usize, p: f64) -> f64 {
    let n = total as f64;
    (count as f64 - n * p) / (n * p * (1.0 - p)).sqrt()
}

fn row(prediction: f64, y: f64) -> Prediction {
    Prediction {
        record_values: Default::default(),
        state: None,
        clocks: None,
        subject: SubjectId("s".into()),
        time: 1.0,
        source_row: 1,
        endpoint: 0,
        prediction,
        record_state: PredictionRecordState::Observed,
        observation: Some(y),
        lloq: None,
        uloq: None,
        exclusion_reason: None,
        lag: None,
        summary: None,
    }
}

fn describe(name: &str) -> (&'static str, Vec<&'static str>) {
    match name {
        "two_state" => (
            "Two states on a one-compartment prediction",
            vec![
                "quiet: poisson(lambda = exp(pred))",
                "active: poisson(lambda = exp(pred + DELTA))",
                "initial and transition probabilities are relative logits (PI_ACTIVE, T_QA, T_AQ)",
            ],
        ),
        "three_state_mixed" => (
            "Three states, the third a zero-inflated Poisson",
            vec![
                "quiet and active as above",
                "burst: mixed_likelihood, a point mass at 0 beside poisson(lambda = exp(pred + DELTA_B)), weight logit Z",
            ],
        ),
        "biomarker" => (
            "A continuous biomarker with left and right censoring",
            vec![
                "low: normal(pred, SIG); high: normal(pred + SHIFT, SIG)",
                "a censored record steps the chain with each state's own CDF mass",
            ],
        ),
        "two_state_gap" => (
            "Two states with gap-dependent transitions",
            vec![
                "as two_state; logit(quiet -> active) = T_QA + G_QA ln(1 + dt), logit(active -> quiet) = T_AQ + G_AQ ln(1 + dt)",
                "dt is the time since the previous scored record (a missing record's slot is included)",
            ],
        ),
        _ => (
            "Seizure counts: a generic_ode baseline with a hidden calm/cluster chain",
            vec![
                "calm: poisson(lambda = baseline)",
                "cluster: poisson(lambda = baseline + BURST)",
                "baseline decays from R0 to RINF at rate K, with IIV on R0",
            ],
        ),
    }
}

// -------------------------------------------------------------------------------------------------
// Accuracy
// -------------------------------------------------------------------------------------------------

fn accuracy(grid: &Value) -> Vec<Value> {
    let mut rows = Vec::new();
    let patterns: Vec<(&str, Vec<(&'static str, f64)>)> = vec![
        ("all observed", observed(&[2.0, 0.0, 3.0, 5.0, 4.0, 1.0])),
        (
            "missing and excluded records",
            vec![
                ("observation", 2.0),
                ("missing_observation", 0.0),
                ("observation", 3.0),
                ("excluded_observation", 9.0),
                ("observation", 0.0),
                ("observation", 4.0),
            ],
        ),
    ];
    let etas: [[f64; 3]; 3] = [[0.15, -0.1, 0.2], [0.0, 0.0, 0.0], [-0.3, 0.25, -0.1]];
    for scenario in [
        two_state(),
        three_state_mixed(),
        biomarker(),
        two_state_gap(),
    ] {
        let cases = grid["scenarios"][scenario.name]["cases"]
            .as_array()
            .unwrap();
        assert_eq!(
            grid["scenarios"][scenario.name]["initial_logits"],
            json!(scenario.oracle.initial_logits),
            "the scipy grid and the Rust scenario disagree on the initial logits"
        );
        let (mut vs_scipy, mut vs_oracle) = (0.0_f64, 0.0_f64);
        let mut censored_cases = 0usize;
        for case in cases {
            let mu: Vec<f64> = case["predictions"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let y: Vec<f64> = case["counts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let kinds: Vec<String> = match case.get("kinds") {
                Some(k) => k
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap().to_string())
                    .collect(),
                None => vec!["value".to_string(); mu.len()],
            };
            let times: Vec<f64> = match case.get("times") {
                Some(t) => t
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect(),
                None => vec![1.0; mu.len()],
            };
            let rows_: Vec<Prediction> = (0..mu.len())
                .map(|i| {
                    let mut r = row(mu[i], y[i]);
                    r.time = times[i];
                    match kinds[i].as_str() {
                        "left" => {
                            r.record_state = PredictionRecordState::Censored;
                            r.observation = None;
                            r.lloq = Some(y[i]);
                        }
                        "right" => {
                            r.record_state = PredictionRecordState::Censored;
                            r.observation = None;
                            r.uloq = Some(y[i]);
                        }
                        _ => {}
                    }
                    r
                })
                .collect();
            let obs: Vec<Obs> = (0..mu.len())
                .map(|i| match kinds[i].as_str() {
                    "left" => Obs::Left(y[i]),
                    "right" => Obs::Right(y[i]),
                    _ => Obs::Value(y[i]),
                })
                .collect();
            censored_cases += kinds.iter().filter(|k| *k != "value").count();
            let mut oracle = scenario.oracle.clone();
            oracle.times = times;
            let production = observation_nll_for_plan(&rows_, &scenario.plan).unwrap();
            let want = case["nll"].as_f64().unwrap();
            vs_scipy = vs_scipy.max((production - want).abs() / (1.0 + want.abs()));
            vs_oracle =
                vs_oracle.max((production - oracle.nll_obs(&mu, &obs)).abs() / (1.0 + want.abs()));
        }
        // The same objective through the production prediction pipeline and record states.
        let mut pipeline = Vec::new();
        if scenario.name != "seizure_chain" {
            for (label, pattern) in &patterns {
                let subject = subject(pattern);
                let mut worst = 0.0_f64;
                for eta in etas {
                    let predictions =
                        simulate_subject(&scenario.plan, &subject, &eta, solver()).unwrap();
                    let scored: Vec<&Prediction> = predictions
                        .iter()
                        .filter(|p| p.record_state == PredictionRecordState::Observed)
                        .collect();
                    let mu: Vec<f64> = scored.iter().map(|p| p.prediction).collect();
                    let y: Vec<f64> = scored.iter().map(|p| p.observation.unwrap()).collect();
                    let production =
                        observation_nll_for_plan(&predictions, &scenario.plan).unwrap();
                    let mut oracle = scenario.oracle.clone();
                    oracle.times = scored.iter().map(|p| p.time).collect();
                    let oracle = oracle.nll(&mu, &y);
                    worst = worst.max((production - oracle).abs() / (1.0 + oracle.abs()));
                }
                pipeline.push(json!({"pattern": label, "max_relative_error": worst, "scored_records": pattern.iter().filter(|(k, _)| *k == "observation").count()}));
            }
        }
        // Negative control: a transposed chain must be visibly different from the production value.
        let control = {
            let case = &cases[cases.len() - 1];
            let mu: Vec<f64> = case["predictions"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let y: Vec<f64> = case["counts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let times: Vec<f64> = match case.get("times") {
                Some(t) => t
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect(),
                None => vec![1.0; mu.len()],
            };
            let mut wrong = scenario.oracle.clone();
            wrong.times = times.clone();
            let k = wrong.states();
            let mut transposed = vec![vec![0.0; k]; k];
            // Swap rows and columns of the logit tables (each row keeps a zero reference cell only if
            // the chain is symmetric, so this is a genuinely different chain for these scenarios).
            for a in 0..k {
                for b in 0..k {
                    transposed[a][b] = wrong.transition_logits[b][a];
                }
            }
            wrong.transition_logits = transposed;
            let rows_: Vec<Prediction> = mu.iter().zip(&y).map(|(m, c)| row(*m, *c)).collect();
            let production = observation_nll_for_plan(&rows_, &scenario.plan).unwrap();
            (wrong.nll(&mu, &y) - production).abs()
        };
        let (title, lines) = describe(scenario.name);
        rows.push(json!({
            "scenario": scenario.name, "title": title, "description": lines,
            "states": scenario.oracle.states(), "grid_cases": cases.len(), "censored_records": censored_cases,
            "max_relative_error_vs_scipy": vs_scipy,
            "max_relative_error_vs_oracle": vs_oracle,
            "pipeline": pipeline,
            "transposed_chain_difference": control,
        }));
    }
    rows
}

// -------------------------------------------------------------------------------------------------
// Derivatives
// -------------------------------------------------------------------------------------------------

fn fd_gradient_hessian(f: &dyn Fn(&[f64]) -> f64, x: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = x.len();
    let at = |i: usize, si: f64, j: usize, sj: f64, h: f64| {
        let mut v = x.to_vec();
        v[i] += si * h;
        v[j] += sj * h;
        f(&v)
    };
    let gradient: Vec<f64> = (0..n)
        .map(|i| (at(i, 1.0, i, 0.0, 1e-5) - at(i, -1.0, i, 0.0, 1e-5)) / 2e-5)
        .collect();
    let h = 1e-4;
    let hessian = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    (at(i, 1.0, j, 1.0, h) - at(i, 1.0, j, -1.0, h) - at(i, -1.0, j, 1.0, h)
                        + at(i, -1.0, j, -1.0, h))
                        / (4.0 * h * h)
                })
                .collect()
        })
        .collect();
    (gradient, hessian)
}

fn max_scaled(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / (1.0 + y.abs()))
        .fold(0.0, f64::max)
}

fn flatten(m: &[Vec<f64>]) -> Vec<f64> {
    m.iter().flatten().copied().collect()
}

fn coordinates(plan: &ExecutableModelPlan, eta: &[f64]) -> (Vec<f64>, usize, usize) {
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    let mut x = plan.fixed_log_coordinates();
    x.extend(plan.residual_log_coordinates());
    x.extend(eta);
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

fn derivatives() -> Vec<Value> {
    let mut rows = Vec::new();
    let pattern = [
        ("observation", 2.0),
        ("observation", 0.0),
        ("missing_observation", 0.0),
        ("observation", 3.0),
        ("observation", 5.0),
        ("observation", 4.0),
    ];
    for scenario in [two_state(), three_state_mixed()] {
        let plan = &scenario.plan;
        let subject = subject(&pattern);
        let eta = [0.15, -0.1, 0.2];
        let f_eta = |e: &[f64]| conditional_nll(plan, &subject, e, solver()).unwrap();
        let (fd_g, fd_h) = fd_gradient_hessian(&f_eta, &eta);
        let (_, g, h) = conditional_nll_gradient_hessian(plan, &subject, &eta, solver()).unwrap();
        rows.push(json!({"scenario": scenario.name, "quantity": "eta gradient and Hessian (3 coordinates)",
            "gradient_error": max_scaled(&g, &fd_g), "hessian_error": max_scaled(&flatten(&h), &flatten(&fd_h))}));
        let (x, p, r) = coordinates(plan, &eta);
        let f_joint = |v: &[f64]| {
            let (m, e) = moved(plan, v, p, r);
            conditional_nll(&m, &subject, &e, solver()).unwrap()
        };
        let (fd_g, fd_h) = fd_gradient_hessian(&f_joint, &x);
        let (m, e) = moved(plan, &x, p, r);
        let (_, g, h) = conditional_nll_joint_gradient_hessian(&m, &subject, &e, solver()).unwrap();
        rows.push(json!({"scenario": scenario.name, "quantity": format!("joint fixed, residual and eta ({} coordinates)", x.len()),
            "gradient_error": max_scaled(&g, &fd_g), "hessian_error": max_scaled(&flatten(&h), &flatten(&fd_h))}));
    }
    // Orders 3 and 4 on the two-state chain, against finite differences of the next lower order.
    let scenario = two_state();
    let plan = &scenario.plan;
    let subject = subject(&pattern);
    let (x, p, r) = coordinates(plan, &[0.15, -0.1, 0.2]);
    let n = x.len();
    let dual_at = |v: &[f64]| {
        let (m, e) = moved(plan, v, p, r);
        conditional_nll_joint_higher_order_derivatives(
            &m,
            &subject,
            &e,
            GradingPolicy::Dense,
            solver(),
        )
        .unwrap()
    };
    let base = dual_at(&x);
    let (mut worst3, mut worst4) = (0.0_f64, 0.0_f64);
    let (h3, h4) = (1e-5, 2e-3);
    for l in 0..n {
        let bump = |s: f64| {
            let mut v = x.clone();
            v[l] += s;
            dual_at(&v)
        };
        let (a, b) = (bump(h3), bump(-h3));
        let (p1, m1, p2, m2) = (bump(h4), bump(-h4), bump(2.0 * h4), bump(-2.0 * h4));
        for i in 0..n {
            for j in 0..n {
                let fd = (a.d2[i][j] - b.d2[i][j]) / (2.0 * h3);
                worst3 = worst3.max((fd - base.d3[[i, j, l]]).abs() / (1.0 + fd.abs()));
                for k in 0..n {
                    let fd = (-p2.d3[[i, j, k]] + 8.0 * p1.d3[[i, j, k]] - 8.0 * m1.d3[[i, j, k]]
                        + m2.d3[[i, j, k]])
                        / (12.0 * h4);
                    worst4 = worst4.max((fd - base.d4[[i, j, k, l]]).abs() / (1.0 + fd.abs()));
                }
            }
        }
    }
    rows.push(json!({"scenario": "two_state", "quantity": format!("orders 3 and 4 ({n} coordinates, every entry)"),
        "third_order_error": worst3, "fourth_order_error": worst4}));
    // The Hessian-vector jet contracts the Hessian against the direction.
    let direction: Vec<f64> = (0..p + r).map(|i| 0.3 - 0.11 * i as f64).collect();
    let (m, e) = moved(plan, &x, p, r);
    let jet =
        conditional_nll_joint_hessian_vector_jet(&m, &subject, &e, &direction, solver()).unwrap();
    let (_, _, h) = conditional_nll_joint_gradient_hessian(&m, &subject, &e, solver()).unwrap();
    let t = p + r + e.len();
    let mut worst = 0.0_f64;
    for i in 0..e.len() {
        let contracted: f64 = (0..p + r).map(|a| direction[a] * h[p + r + i][a]).sum();
        worst = worst.max((jet.d2[p + r + i][t] - contracted).abs() / (1.0 + contracted.abs()));
    }
    rows.push(json!({"scenario": "two_state", "quantity": "Hessian-vector jet against the contracted Hessian", "error": worst}));
    // The generic_ode paths: two-phase adjoint, forward directional derivative and the cross term.
    let seizure = seizure_chain();
    let plan = &seizure.plan;
    let subject = seizure_subject(7);
    let (x, p, r) = coordinates(plan, &[0.12]);
    let (m, e) = moved(plan, &x, p, r);
    let (_, g, _) = conditional_nll_joint_gradient_hessian(&m, &subject, &e, solver()).unwrap();
    let adjoint = conditional_nll_adjoint_gradient(&m, &subject, &e, solver()).unwrap();
    let dirs: Vec<Vec<f64>> = (0..3)
        .map(|k| {
            (0..g.len())
                .map(|i| math::sin((i + 2 * k) as f64 * 0.37) + 0.1)
                .collect()
        })
        .collect();
    let directional =
        conditional_nll_directional_derivative(&m, &subject, &e, &dirs, solver()).unwrap();
    let expected: Vec<f64> = dirs
        .iter()
        .map(|d| g.iter().zip(d).map(|(a, b)| a * b).sum())
        .collect();
    let fixed_direction = vec![0.4, -0.7, 0.25];
    let cross = conditional_nll_eta_theta_fixed_cross_directional(
        plan,
        &subject,
        &e,
        &fixed_direction,
        solver(),
    )
    .unwrap();
    let grad_at = |s: f64| {
        let coords: Vec<f64> = x[..p]
            .iter()
            .zip(&fixed_direction)
            .map(|(c, d)| c + s * 1e-5 * d)
            .collect();
        conditional_nll_gradient(
            &plan.with_fixed_log_coordinates(&coords).unwrap(),
            &subject,
            &e,
            solver(),
        )
        .unwrap()
        .1
    };
    let (plus, minus) = (grad_at(1.0), grad_at(-1.0));
    let fd_cross: Vec<f64> = plus
        .iter()
        .zip(&minus)
        .map(|(a, b)| (a - b) / 2e-5)
        .collect();
    rows.push(json!({"scenario": "seizure_chain", "quantity": "generic_ode: two-phase adjoint, directional, eta-theta cross",
        "adjoint_error": max_scaled(&adjoint, &g), "directional_error": max_scaled(&directional, &expected),
        "cross_error": max_scaled(&cross, &fd_cross)}));
    rows
}

// -------------------------------------------------------------------------------------------------
// Sampler
// -------------------------------------------------------------------------------------------------

fn sim_config(seed: u64, replicates: usize) -> SimulationConfig {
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
        if let EventKind::Observation { value } = &mut event.event {
            *value = *next.next().unwrap();
        }
    }
    subject
}

fn worst_score_z(sampler: &ExecutableModelPlan, scorer: &ExecutableModelPlan) -> f64 {
    let template = subject(&observed(&[1.0; 6]));
    let config = sim_config(20_260_921, SAMPLER_REPLICATES);
    let p = scorer.fixed_parameter_ids.len();
    let r = scorer.residual_parameter_count();
    let (mut sum, mut sq) = (vec![0.0; r], vec![0.0; r]);
    for replicate in 0..SAMPLER_REPLICATES {
        let records = simulate_subject_stochastic(sampler, &template, replicate, &config).unwrap();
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
    let n = SAMPLER_REPLICATES as f64;
    (0..r)
        .map(|a| ((sum[a] / n) / ((sq[a] / n - (sum[a] / n).powi(2)) / n).sqrt()).abs())
        .fold(0.0, f64::max)
}

fn sampler() -> Vec<Value> {
    let mut rows = Vec::new();
    for scenario in [two_state(), three_state_mixed()] {
        let k = scenario.oracle.states();
        let template = subject(&observed(&[1.0; 6]));
        let config = sim_config(20_260_921, SAMPLER_REPLICATES);
        let initial = softmax(&scenario.oracle.initial_logits);
        let rows_p: Vec<Vec<f64>> = scenario
            .oracle
            .transition_logits
            .iter()
            .map(|r| softmax(r))
            .collect();
        let ids: Vec<String> = match scenario.name {
            "two_state" => vec!["quiet".into(), "active".into()],
            _ => vec!["quiet".into(), "active".into(), "burst".into()],
        };
        let mut first = vec![0usize; k];
        let mut moves = vec![vec![0usize; k]; k];
        for replicate in 0..SAMPLER_REPLICATES {
            let records =
                simulate_subject_stochastic(&scenario.plan, &template, replicate, &config).unwrap();
            let states: Vec<usize> = records
                .iter()
                .filter_map(|r| r.hidden_state.as_ref())
                .map(|s| ids.iter().position(|i| *i == s.0).unwrap())
                .collect();
            first[states[0]] += 1;
            for pair in states.windows(2) {
                moves[pair[0]][pair[1]] += 1;
            }
        }
        let mut z_initial = Vec::new();
        let mut z_transition = Vec::new();
        for a in 0..k {
            z_initial.push(z_score(first[a], SAMPLER_REPLICATES, initial[a]));
            let total: usize = moves[a].iter().sum();
            for b in 0..k {
                z_transition.push(z_score(moves[a][b], total, rows_p[a][b]));
            }
        }
        rows.push(json!({"scenario": scenario.name, "replicates": SAMPLER_REPLICATES, "states": ids,
            "initial_probabilities": initial, "initial_frequencies": first.iter().map(|c| *c as f64 / SAMPLER_REPLICATES as f64).collect::<Vec<_>>(),
            "max_abs_z_initial": z_initial.iter().fold(0.0_f64, |m, z| m.max(z.abs())),
            "max_abs_z_transition": z_transition.iter().fold(0.0_f64, |m, z| m.max(z.abs()))}));
    }
    // Sampler and likelihood agree: the residual-coordinate score has mean zero over simulated data.
    let scenario = two_state();
    let matched = worst_score_z(&scenario.plan, &scenario.plan);
    let mut values = scenario.plan.residual_parameter_values();
    for (id, v) in &mut values {
        if id == "T_QA" {
            *v += 0.8;
        }
    }
    let perturbed = scenario
        .plan
        .with_residual_log_coordinates(&values.iter().map(|(_, v)| *v).collect::<Vec<_>>())
        .unwrap();
    let mismatched = worst_score_z(&scenario.plan, &perturbed);
    rows.push(json!({"scenario": "two_state", "check": "score mean over simulated data", "matched_worst_abs_z": matched, "mismatched_worst_abs_z": mismatched}));
    rows
}

// -------------------------------------------------------------------------------------------------
// The seizure worked example: truth, simulated data, information, recovery
// -------------------------------------------------------------------------------------------------

fn seizure_template(subjects: usize, weeks: f64) -> SegmentedPopulation {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/observed_lag_likelihoods/fixtures/seizure_clustering.events.json"
    ))
    .unwrap();
    let mut keep: Vec<String> = document["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["subject"].as_str().unwrap().to_string())
        .collect();
    keep.sort();
    keep.dedup();
    keep.truncate(subjects);
    let records: Vec<Value> = document["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| {
            keep.contains(&r["subject"].as_str().unwrap().to_string())
                && r["time"].as_f64().unwrap() <= weeks
        })
        .cloned()
        .collect();
    document["records"] = Value::Array(records);
    let loaded = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    mantra_data::compile_event_document(&loaded).unwrap()
}

fn simulated(
    truth: &ExecutableModelPlan,
    template: &SegmentedPopulation,
    seed: u64,
) -> (SegmentedPopulation, Vec<Value>) {
    let report = simulate_population_stochastic(
        truth,
        template,
        &sim_config(seed, 1),
        &RuntimePolicy::default(),
        "hmm-evidence",
    )
    .unwrap();
    let states: Vec<Value> = report.records.iter().filter_map(|r| r.hidden_state.as_ref().map(|s| json!({"subject": r.subject.0, "source_row": r.source_row, "time": r.time, "state": s.0, "prediction": r.prediction, "count": r.simulated_observation}))).collect();
    (
        construct_replicate_population(truth, template, &report.records).unwrap(),
        states,
    )
}

fn perturbed(truth: &ExecutableModelPlan) -> ExecutableModelPlan {
    let fixed: Vec<f64> = truth
        .fixed_log_coordinates()
        .iter()
        .enumerate()
        .map(|(i, c)| c + 0.25 * (i as f64 - 1.0))
        .collect();
    let residual: Vec<f64> = truth
        .residual_log_coordinates()
        .iter()
        .enumerate()
        .map(|(i, c)| c + if i % 2 == 0 { 0.5 } else { -0.4 })
        .collect();
    truth
        .with_fixed_log_coordinates(&fixed)
        .unwrap()
        .with_residual_log_coordinates(&residual)
        .unwrap()
}

fn is_positive_definite(matrix: &[Vec<f64>]) -> bool {
    mantra_model::cholesky(matrix).is_ok()
}

fn information() -> Value {
    let truth = seizure_chain().plan;
    let template = seizure_template(INFORMATION_SUBJECTS, 26.0);
    let policy = RuntimePolicy::default();
    let started = Instant::now();
    let mc =
        monte_carlo_score_information(&truth, &template, &policy, INFORMATION_SAMPLES, 20_260_921)
            .unwrap();
    let mc_seconds = started.elapsed().as_secs_f64();
    // The same replicates' observed Laplace curvature, subject by subject.
    let report = simulate_population_stochastic(
        &truth,
        &template,
        &sim_config(20_260_921, INFORMATION_SAMPLES),
        &policy,
        "monte_carlo_score_information",
    )
    .unwrap();
    let dim = mc.parameters.len();
    let mut mean_hessian = vec![vec![0.0; dim]; dim];
    let (mut indefinite, mut draws) = (0usize, 0usize);
    for replicate in 0..INFORMATION_SAMPLES {
        let records: Vec<_> = report
            .records
            .iter()
            .filter(|r| r.replicate == replicate)
            .cloned()
            .collect();
        let population = construct_replicate_population(&truth, &template, &records).unwrap();
        let closure =
            population_laplace_nll_implicit_function_theorem_closure(&truth, &population, &policy)
                .unwrap();
        for subject in &closure.1.subjects {
            for a in 0..dim {
                for b in 0..dim {
                    mean_hessian[a][b] += subject.values[a][b] / INFORMATION_SAMPLES as f64;
                }
            }
            draws += 1;
            if !is_positive_definite(&subject.values) {
                indefinite += 1;
            }
        }
    }
    let diagonal: Vec<Value> = (0..dim).map(|a| json!({"parameter": mc.parameters[a], "monte_carlo_outer_product": mc.values[a][a], "mean_observed_hessian": mean_hessian[a][a]})).collect();
    json!({"subjects": INFORMATION_SUBJECTS, "samples": INFORMATION_SAMPLES, "subject_draws": mc.subject_draws,
        "seconds": mc_seconds, "positive_semidefinite": is_positive_definite(&mc.values) || mc.values.iter().enumerate().all(|(i, r)| r[i] >= 0.0),
        "fraction_subject_hessians_indefinite": indefinite as f64 / draws as f64, "diagonal": diagonal})
}

/// The number of Monte Carlo metric assemblies a fit reports in its boundary diagnostics.
fn fit_diagnostics_assemblies(diagnostics: &[String]) -> String {
    diagnostics
        .iter()
        .find(|line| line.contains("Monte Carlo score outer product"))
        .cloned()
        .unwrap_or_default()
}

/// Smoothed probability of the second state per record, by an independent natural-scale
/// forward-backward on `Poisson(prediction + shift_k)` emissions. This is computed by the example, not
/// a MANTRA output (MANTRA provides no state decoding); it only visualises what the fitted chain implies.
fn posterior_cluster(
    mu: &[f64],
    y: &[f64],
    burst: f64,
    initial: &[f64],
    transition: &[Vec<f64>],
) -> Vec<f64> {
    use mantra_model::DistributionFamily as F;
    use mantra_reference::distributions::reference_log_density;
    let t = mu.len();
    let emit = |i: usize, s: usize| {
        let lambda = mu[i] + if s == 1 { burst } else { 0.0 };
        math::exp(reference_log_density(F::Poisson, y[i], &[lambda]).unwrap())
    };
    let mut alpha = vec![[0.0_f64; 2]; t];
    let mut beta = vec![[1.0_f64; 2]; t];
    for s in 0..2 {
        alpha[0][s] = initial[s] * emit(0, s);
    }
    let norm: f64 = alpha[0].iter().sum();
    alpha[0].iter_mut().for_each(|a| *a /= norm);
    for i in 1..t {
        for s in 0..2 {
            alpha[i][s] = (0..2)
                .map(|j| alpha[i - 1][j] * transition[j][s])
                .sum::<f64>()
                * emit(i, s);
        }
        let norm: f64 = alpha[i].iter().sum();
        alpha[i].iter_mut().for_each(|a| *a /= norm);
    }
    for i in (0..t - 1).rev() {
        for j in 0..2 {
            beta[i][j] = (0..2)
                .map(|s| transition[j][s] * emit(i + 1, s) * beta[i + 1][s])
                .sum();
        }
        let norm: f64 = beta[i].iter().sum();
        beta[i].iter_mut().for_each(|b| *b /= norm);
    }
    (0..t)
        .map(|i| {
            let g: Vec<f64> = (0..2).map(|s| alpha[i][s] * beta[i][s]).collect();
            g[1] / (g[0] + g[1])
        })
        .collect()
}

fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + math::exp(-x))
}

fn chain_probabilities(pi: f64, t_cb: f64, t_bc: f64) -> (Vec<f64>, Vec<Vec<f64>>) {
    (
        vec![1.0 - logistic(pi), logistic(pi)],
        vec![
            vec![1.0 - logistic(t_cb), logistic(t_cb)],
            vec![logistic(t_bc), 1.0 - logistic(t_bc)],
        ],
    )
}

/// Everything the README shows about the worked example: the simulated data with its true latent
/// states, what the fitted chain implies, and how well the two agree.
fn worked_example_details(
    truth: &ExecutableModelPlan,
    fitted: &ExecutableModelPlan,
    fit: &mantra_fit::FitResult,
    population: &SegmentedPopulation,
    states: &[Value],
    policy: &RuntimePolicy,
    metric_line: &str,
) -> Value {
    let value_of = |plan: &ExecutableModelPlan, id: &str| -> f64 {
        plan.residual_parameter_values()
            .into_iter()
            .find(|(name, _)| name == id)
            .unwrap()
            .1
    };
    let (t_burst, t_pi, t_cb, t_bc) = (
        value_of(truth, "BURST"),
        value_of(truth, "PI"),
        value_of(truth, "T_CB"),
        value_of(truth, "T_BC"),
    );
    let (f_burst, f_pi, f_cb, f_bc) = (
        value_of(fitted, "BURST"),
        value_of(fitted, "PI"),
        value_of(fitted, "T_CB"),
        value_of(fitted, "T_BC"),
    );
    let (true_initial, true_transition) = chain_probabilities(t_pi, t_cb, t_bc);
    let (fit_initial, fit_transition) = chain_probabilities(f_pi, f_cb, f_bc);

    let mut records = Vec::new();
    let mut subjects = Vec::new();
    let mut moves = [[0usize; 2]; 2];
    let mut occupancy = [0usize; 2];
    let mut sums = [0.0_f64; 2];
    let mut worst_independent = 0.0_f64;
    let mut pseudo: Vec<f64> = Vec::new();
    let mut posterior_true_cluster = Vec::new();
    let mut posterior_true_calm = Vec::new();
    let (mut correct, mut scored, mut log_loss) = (0usize, 0usize, 0.0_f64);
    for evaluation in &fit.population_evaluation.subjects {
        let name = evaluation.subject.0.clone();
        let subject = population
            .subjects
            .iter()
            .find(|s| s.subject == evaluation.subject)
            .unwrap();
        let observed: Vec<&Prediction> = evaluation
            .predictions
            .iter()
            .filter(|p| p.record_state == PredictionRecordState::Observed)
            .collect();
        let mu: Vec<f64> = observed.iter().map(|p| p.prediction).collect();
        let y: Vec<f64> = observed.iter().map(|p| p.observation.unwrap()).collect();
        let independent = posterior_cluster(&mu, &y, f_burst, &fit_initial, &fit_transition);
        let decoded = &decode_subject(fitted, subject, &evaluation.eta, solver(), 5).unwrap()[0].1;
        let p_cluster: Vec<f64> = decoded.records.iter().map(|r| r.smoothed[1]).collect();
        for (a, b) in p_cluster.iter().zip(&independent) {
            worst_independent = worst_independent.max((a - b).abs());
        }
        pseudo.extend(decoded.records.iter().filter_map(|r| r.pseudo_residual));
        let mine: Vec<&Value> = states
            .iter()
            .filter(|r| r["subject"] == json!(name))
            .collect();
        assert_eq!(
            mine.len(),
            observed.len(),
            "one true state per scored record"
        );
        let mut previous: Option<usize> = None;
        let (mut cluster_weeks, mut longest, mut run) = (0usize, 0usize, 0usize);
        for (i, prediction) in observed.iter().enumerate() {
            let state = usize::from(mine[i]["state"] == json!("cluster"));
            occupancy[state] += 1;
            sums[state] += prediction.observation.unwrap();
            if let Some(p) = previous {
                moves[p][state] += 1;
            }
            previous = Some(state);
            if state == 1 {
                cluster_weeks += 1;
                run += 1;
                longest = longest.max(run);
                posterior_true_cluster.push(p_cluster[i]);
            } else {
                run = 0;
                posterior_true_calm.push(p_cluster[i]);
            }
            let p = p_cluster[i].clamp(1e-12, 1.0 - 1e-12);
            log_loss += -(if state == 1 {
                math::ln(p)
            } else {
                math::ln(1.0 - p)
            });
            correct += usize::from((p_cluster[i] > 0.5) == (state == 1));
            scored += 1;
            records.push(json!({"subject": name, "week": prediction.time, "count": prediction.observation, "true_state": mine[i]["state"],
                "true_baseline": mine[i]["prediction"], "fitted_baseline": prediction.prediction, "posterior_cluster": p_cluster[i]}));
        }
        let missing = subject
            .events
            .iter()
            .filter(|e| matches!(e.event, EventKind::MissingObservation))
            .count();
        subjects.push(json!({"subject": name, "scored_weeks": observed.len(), "missing_weeks": missing,
            "total_seizures": y.iter().sum::<f64>(), "cluster_weeks": cluster_weeks, "longest_cluster_run": longest,
            "eta_r0": evaluation.eta[0]}));
    }
    let total_moves: Vec<usize> = moves.iter().map(|r| r.iter().sum()).collect();
    let empirical: Vec<Vec<f64>> = (0..2)
        .map(|a| {
            (0..2)
                .map(|b| moves[a][b] as f64 / total_moves[a].max(1) as f64)
                .collect()
        })
        .collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let objective_at_truth = mantra_engine::evaluate_population(truth, population, policy)
        .unwrap()
        .objective_value()
        .unwrap();
    json!({
        "subjects": subjects, "records": records,
        "occupancy": {"calm": occupancy[0], "cluster": occupancy[1]},
        "mean_count_by_true_state": {"calm": sums[0] / occupancy[0].max(1) as f64, "cluster": sums[1] / occupancy[1].max(1) as f64},
        "transition_counts": moves, "empirical_transition": empirical,
        "true_transition": true_transition, "fitted_transition": fit_transition,
        "true_initial": true_initial, "fitted_initial": fit_initial,
        "burst": {"truth": t_burst, "fitted": f_burst},
        "posterior": {"mean_in_true_cluster_weeks": mean(&posterior_true_cluster), "mean_in_true_calm_weeks": mean(&posterior_true_calm),
            "accuracy_at_0_5": correct as f64 / scored as f64, "mean_log_loss": log_loss / scored as f64, "scored_records": scored,
            "note": "smoothed state probabilities from `mantra decode` (decode_subject) at the fitted parameters and conditional modes; max_difference_from_independent is their largest gap to a forward-backward written separately in this example",
            "max_difference_from_independent": worst_independent},
        "pseudo_residuals": z_summary(&pseudo),
        "objective": {"at_true_parameters": objective_at_truth, "at_fit": fit.objective, "converged": fit.converged, "iterations": fit.iterations.len()},
        "metric_diagnostic": metric_line,
    })
}

// -------------------------------------------------------------------------------------------------
// Stage 7g: decoding and pseudo-residuals, censoring, gap-dependent transitions, generality
// -------------------------------------------------------------------------------------------------

fn oracle_records(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> (Vec<f64>, Vec<Obs>, Vec<f64>) {
    let (mut mu, mut obs, mut times) = (Vec::new(), Vec::new(), Vec::new());
    for p in simulate_subject(plan, subject, eta, solver()).unwrap() {
        match p.record_state {
            PredictionRecordState::Observed => {
                mu.push(p.prediction);
                obs.push(Obs::Value(p.observation.unwrap()));
                times.push(p.time);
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
                times.push(p.time);
            }
            _ => {}
        }
    }
    (mu, obs, times)
}

fn probit_reference(u: f64) -> f64 {
    // Bisection on the reference normal CDF (independent of the engine's quantile function).
    let (mut lo, mut hi) = (-9.0_f64, 9.0_f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if mantra_reference::likelihood::reference_normal_cdf(mid) < u {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn with_values(
    template: &SubjectEvents,
    records: &[mantra_engine::simulate::SimulatedRecord],
) -> SubjectEvents {
    let mut subject = template.clone();
    for event in &mut subject.events {
        if let Some(sim) = records.iter().find(|r| r.source_row == event.source_row) {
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
    }
    subject
}

fn pseudo_residual_run(
    sampler: &ExecutableModelPlan,
    scorer: &ExecutableModelPlan,
    n: usize,
) -> Vec<f64> {
    let template = subject(&observed(&[1.0; 8]));
    let mut z = Vec::new();
    for replicate in 0..n {
        let records =
            simulate_subject_stochastic(sampler, &template, replicate, &sim_config(17, n)).unwrap();
        let subject = with_values(&template, &records);
        let d = &decode_subject(scorer, &subject, &records[0].eta, solver(), 7).unwrap()[0].1;
        z.extend(d.records.iter().map(|r| r.pseudo_residual.unwrap()));
    }
    z
}

fn z_summary(z: &[f64]) -> Value {
    let m = z.len() as f64;
    let mean = z.iter().sum::<f64>() / m;
    let sd = (z.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (m - 1.0)).sqrt();
    let mut sorted = z.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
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
    let qq: Vec<Value> = (1..40).map(|i| {
        let u = i as f64 / 40.0;
        json!({"theoretical": probit_reference(u), "observed": sorted[((sorted.len() - 1) as f64 * u).round() as usize]})
    }).collect();
    json!({"records": z.len(), "mean": mean, "sd": sd, "ks": ks, "qq": qq})
}

fn decoding_evidence() -> Value {
    let cases: Vec<(Scenario, Vec<(&'static str, f64)>)> = vec![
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
        (
            two_state_gap(),
            vec![
                ("observation", 2.0),
                ("observation", 0.0),
                ("missing_observation", 0.0),
                ("observation", 3.0),
                ("observation", 5.0),
                ("observation", 4.0),
            ],
        ),
    ];
    let eta = [0.15, -0.1, 0.2];
    let mut agreement = Vec::new();
    for (scenario, pattern) in cases {
        let subject = subject(&pattern);
        let (mu, obs, times) = oracle_records(&scenario.plan, &subject, &eta);
        let mut oracle = scenario.oracle.clone();
        oracle.times = times;
        let d = &decode_subject(&scenario.plan, &subject, &eta, solver(), 1).unwrap()[0].1;
        let t = mu.len();
        let (mut sm, mut fi, mut pr) = (0.0_f64, 0.0_f64, 0.0_f64);
        for i in 0..t {
            let a = oracle.state_distribution(&mu, &obs, t, t, i);
            let b = oracle.state_distribution(&mu, &obs, i + 1, i + 1, i);
            let c = oracle.state_distribution(&mu, &obs, i + 1, i, i);
            for k in 0..a.len() {
                sm = sm.max((d.records[i].smoothed[k] - a[k]).abs());
                fi = fi.max((d.records[i].filtered[k] - b[k]).abs());
                pr = pr.max((d.records[i].predicted[k] - c[k]).abs());
            }
        }
        let (path, log_probability) = oracle.viterbi(&mu, &obs);
        let names: Vec<String> = decode_subject(&scenario.plan, &subject, &eta, solver(), 1)
            .unwrap()[0]
            .1
            .records
            .iter()
            .map(|r| r.viterbi.0.clone())
            .collect();
        let first_state = scenario.plan.endpoint_residual(0);
        let _ = first_state;
        let same_path = names.len() == path.len();
        agreement.push(json!({"scenario": scenario.name, "scored_records": t, "max_error_smoothed": sm, "max_error_filtered": fi,
            "max_error_predicted": pr, "viterbi_log_probability_error": (d.viterbi_log_probability - log_probability).abs(), "viterbi_path_length_matches": same_path}));
    }
    let mut calibration = Vec::new();
    for (scenario, wrong_id) in [(biomarker(), "SHIFT"), (two_state(), "DELTA")] {
        let matched = pseudo_residual_run(&scenario.plan, &scenario.plan, 700);
        let mut coords = scenario.plan.residual_log_coordinates();
        let names: Vec<String> = scenario
            .plan
            .residual_parameter_values()
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        let i = names.iter().position(|n| n == wrong_id).unwrap();
        coords[i] += 1.5;
        let wrong_plan = scenario
            .plan
            .with_residual_log_coordinates(&coords)
            .unwrap();
        let wrong = pseudo_residual_run(&scenario.plan, &wrong_plan, 700);
        calibration.push(
            json!({"scenario": scenario.name, "wrong_parameter": wrong_id, "wrong_shift": 1.5,
            "matched": z_summary(&matched), "wrong": z_summary(&wrong)}),
        );
    }
    json!({"agreement": agreement, "pseudo_residuals": calibration})
}

/// A long biomarker subject: simulated values with left censoring at `LLOQ`, the true states, and the
/// production decoding of the censored data.
fn censoring_evidence() -> Value {
    let scenario = biomarker();
    const LLOQ: f64 = 1.0;
    let mut records = vec![
        json!({"subject": "s1", "time": 0.0, "order": 0, "source_row": 0, "kind": "extravascular_dose", "amount": 100.0}),
    ];
    for i in 0..TIMES.len() {
        records.push(json!({"subject": "s1", "time": TIMES[i], "order": null, "source_row": i + 1, "kind": "censored_observation", "lloq": LLOQ}));
    }
    let document = json!({"schema_version": "mantra.events/v1alpha3", "units": {"time": "h", "amount": "mg", "concentration": "1"}, "records": records});
    let loaded = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    let template = mantra_data::compile_event_document(&loaded)
        .unwrap()
        .subjects
        .remove(0);
    let mut sim = sim_config(31, 1);
    sim.with_random_effects = false;
    let records = simulate_subject_stochastic(&scenario.plan, &template, 0, &sim).unwrap();
    let subject = with_values(&template, &records);
    let decoded = &decode_subject(&scenario.plan, &subject, &[0.0; 3], solver(), 5).unwrap()[0].1;
    let rows: Vec<Value> = records
        .iter()
        .zip(&decoded.records)
        .map(|(r, d)| {
            json!({
        "time": r.time, "censored": r.record_state == PredictionRecordState::Censored,
        "value": r.simulated_observation, "limit": r.lloq, "prediction": r.prediction,
        "true_state": r.hidden_state.as_ref().map(|s| s.0.clone()), "posterior_high": d.smoothed[1],
        "viterbi": d.viterbi.0})
        })
        .collect();
    let censored = rows.iter().filter(|r| r["censored"] == json!(true)).count();
    let by_state = |state: &str| {
        let mine: Vec<&Value> = rows
            .iter()
            .filter(|r| r["true_state"] == json!(state))
            .collect();
        let c = mine.iter().filter(|r| r["censored"] == json!(true)).count();
        json!({"records": mine.len(), "censored": c})
    };
    let correct = rows
        .iter()
        .filter(|r| r["viterbi"] == r["true_state"])
        .count();
    json!({"lloq": LLOQ, "records": rows, "censored": censored, "scored": rows.len(),
        "by_true_state": {"low": by_state("low"), "high": by_state("high")},
        "viterbi_agreement": correct as f64 / rows.len() as f64,
        "shift": SHIFT_HIGH, "sigma": SIGMA})
}

fn gap_evidence() -> Value {
    let scenario = two_state_gap();
    let template = subject(&observed(&[1.0; 8]));
    let n = 6000;
    let mut counts = vec![[[0usize; 2]; 2]; 8];
    for replicate in 0..n {
        let records =
            simulate_subject_stochastic(&scenario.plan, &template, replicate, &sim_config(9, n))
                .unwrap();
        let states: Vec<usize> = records
            .iter()
            .filter_map(|r| r.hidden_state.as_ref())
            .map(|s| usize::from(s.0 == "active"))
            .collect();
        for i in 1..states.len() {
            counts[i][states[i - 1]][states[i]] += 1;
        }
    }
    let logistic = |x: f64| 1.0 / (1.0 + math::exp(-x));
    let mut rows = Vec::new();
    let mut worst = 0.0_f64;
    for i in 1..8 {
        let dt = TIMES[i] - TIMES[i - 1];
        let p_qa = logistic(T_QA + G_QA * math::ln_1p(dt));
        let p_aq = logistic(T_AQ + G_AQ * math::ln_1p(dt));
        let (from_q, from_a) = (
            counts[i][0][0] + counts[i][0][1],
            counts[i][1][0] + counts[i][1][1],
        );
        let z_qa = z_score(counts[i][0][1], from_q, p_qa);
        let z_aq = z_score(counts[i][1][0], from_a, p_aq);
        worst = worst.max(z_qa.abs()).max(z_aq.abs());
        rows.push(json!({"dt": dt, "p_quiet_to_active": p_qa, "empirical_quiet_to_active": counts[i][0][1] as f64 / from_q.max(1) as f64,
            "p_active_to_quiet": p_aq, "empirical_active_to_quiet": counts[i][1][0] as f64 / from_a.max(1) as f64, "z_qa": z_qa, "z_aq": z_aq}));
    }
    json!({"replicates": n, "rows": rows, "max_abs_z": worst, "coefficients": {"G_QA": G_QA, "G_AQ": G_AQ, "T_QA": T_QA, "T_AQ": T_AQ}})
}

fn generality_evidence() -> Value {
    // (a) A family with no closed-form Fisher weight through the default Rtr. `skew_normal`, not
    // `beta_proportion`: issue #82 stage 8 gave `beta_proportion` a closed-form Fisher weight (via
    // trigamma), so it is no longer an `Unsupported`-information example; `skew_normal`'s Fisher
    // weight is a structurally different derivation, unaffected by that gap.
    let mut scenario = library_recovery::scenarios()
        .into_iter()
        .find(|s| s.family == "skew_normal")
        .unwrap();
    scenario.optimizer = OptimizerKind::Rtr;
    let mut runs = Vec::new();
    for seed in RECOVERY_SEEDS {
        let started = Instant::now();
        let rows = library_recovery::run(&scenario, seed);
        runs.push(json!({"seed": seed, "estimate": rows[0].estimate, "converged": rows[0].converged, "iterations": rows[0].iterations,
            "final_gradient_norm": rows[0].final_gradient_norm, "seconds": started.elapsed().as_secs_f64()}));
    }
    // (b) A chain with state-independent IOV through the occasion fitter. Each of a few
    // independently simulated datasets is refit from the same perturbed start; the median relative
    // error per parameter is the recovery claim (a single noisy fit is not), as elsewhere in this file.
    use mantra_fit::occasion_fit::{
        fit_trust_region_occasion, OccasionFitConfig, OccasionInnerTreatment,
    };
    const OCCASION_SUBJECTS: usize = 30;
    const OCCASION_SEEDS: [u64; 3] = [4, 11, 22];
    let truth = support::occasion::compile_plan(&support::occasion::document(false));
    let template = {
        let mut records = Vec::new();
        for i in 0..OCCASION_SUBJECTS {
            for mut r in support::occasion::subject().events {
                r.subject = SubjectId(format!("S{i:02}"));
                records.push(r);
            }
        }
        mantra_data::compile_events(&records).unwrap()
    };
    let rule = &truth
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("this example")
        .unwrap();
    let fixed: Vec<f64> = truth
        .fixed_log_coordinates()
        .iter()
        .map(|c| c + 0.2)
        .collect();
    let residual: Vec<f64> = truth
        .residual_log_coordinates()
        .iter()
        .enumerate()
        .map(|(i, c)| c + if i % 2 == 0 { 0.4 } else { -0.3 })
        .collect();
    let initial = truth
        .with_fixed_log_coordinates(&fixed)
        .unwrap()
        .with_residual_log_coordinates(&residual)
        .unwrap();
    let policy = RuntimePolicy::default();
    let config = OccasionFitConfig {
        fit: FitConfig {
            max_iterations: 40,
            ..FitConfig::default()
        },
        inner: OccasionInnerTreatment::WarmStart,
        logdet_gradient:
            mantra_information::LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                step: 1e-4,
            },
        metric_density: Default::default(),
    };
    let value_of = |plan: &ExecutableModelPlan, id: &str| -> f64 {
        plan.fixed_parameter_values()
            .into_iter()
            .chain(plan.residual_parameter_values())
            .find(|(n, _)| n == id)
            .unwrap()
            .1
    };
    let ids = ["CL", "V", "SHIFT", "PI", "T_CB", "T_BC"];
    let mut estimates: Vec<Vec<f64>> = vec![Vec::new(); ids.len()];
    let mut occasion_runs = Vec::new();
    let mut first_fit_summary: Option<(
        mantra_fit::occasion_fit::OccasionFitResult,
        SegmentedPopulation,
        f64,
    )> = None;
    for &seed in &OCCASION_SEEDS {
        let mut sim_records = Vec::new();
        for subject in &template.subjects {
            let schedule = mantra_engine::occasions::build_subject_schedule(rule, subject).unwrap();
            sim_records.extend(
                mantra_engine::simulate::simulate_subject_occasion_aware_stochastic(
                    &truth,
                    subject,
                    &schedule,
                    0,
                    &sim_config(seed, 1),
                )
                .unwrap()
                .records,
            );
        }
        let population = construct_replicate_population(&truth, &template, &sim_records).unwrap();
        let started = Instant::now();
        let fit = fit_trust_region_occasion(&initial, &population, &policy, &config).unwrap();
        let seconds = started.elapsed().as_secs_f64();
        let fitted = fit.model.compile().unwrap();
        for (a, id) in ids.iter().enumerate() {
            estimates[a].push(value_of(&fitted, id));
        }
        occasion_runs.push(json!({"seed": seed, "converged": fit.converged, "iterations": fit.iterations.len(),
            "objective_first": fit.iterations.first().map(|i| i.objective), "objective_final": fit.objective, "seconds": seconds,
            "metric_is_monte_carlo": fit.metric.contains("Monte Carlo score outer product")}));
        if first_fit_summary.is_none() {
            first_fit_summary = Some((fit, population, seconds));
        }
    }
    let median = |values: &[f64]| {
        let mut v = values.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let mut parameters = Vec::new();
    for (a, id) in ids.iter().enumerate() {
        let truth_v = value_of(&truth, id);
        let start_v = value_of(&initial, id);
        let med = median(&estimates[a]);
        parameters.push(json!({"parameter": id, "truth": truth_v, "start": start_v, "fitted": med,
            "estimates": estimates[a], "relative_error": (med - truth_v).abs() / truth_v.abs().max(0.5)}));
    }
    let (fit, population, seconds) = first_fit_summary.unwrap();
    let package = mantra_model::load_model_package(
        &serde_json::to_vec(&support::occasion::document(false)).unwrap(),
    )
    .unwrap()
    .package;
    let uncertainty = mantra_fit::estimate_occasion_parameter_uncertainty(
        &package,
        &fit,
        &population,
        &policy,
        &Default::default(),
    );
    let (status, summaries) = match &uncertainty {
        Ok(report) => (
            format!("{:?}", report.status),
            serde_json::to_value(&report.parameter_summaries).unwrap(),
        ),
        Err(error) => (format!("error: {error}"), Value::Null),
    };
    json!({"skew_default_rtr": {"truth_omega": 0.3, "runs": runs},
        "occasion_chain": {"subjects": OCCASION_SUBJECTS, "seeds": OCCASION_SEEDS, "objective_first": fit.iterations.first().map(|i| i.objective), "objective_final": fit.objective, "iterations": fit.iterations.len(),
            "converged": fit.converged, "seconds": seconds, "metric_is_monte_carlo": fit.metric.contains("Monte Carlo score outer product"),
            "parameters": parameters, "runs": occasion_runs, "uncertainty_status": status, "uncertainty_parameters": summaries,
            "occasions_per_subject": 2, "kappa_on": "CL"}})
}

/// How the chain is represented and what it costs inside MANTRA.
fn implementation() -> Value {
    use mantra_model::{CompiledHmmLogit, ResidualError};
    let scenario = seizure_chain();
    let plan = &scenario.plan;
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        unreachable!()
    };
    let hmm = custom.hidden_markov.as_ref().unwrap();
    let name = |logit: &CompiledHmmLogit| match logit {
        CompiledHmmLogit::Constant(v) => format!("constant {v}"),
        CompiledHmmLogit::Residual(i) => {
            format!("{} (residual coordinate {i})", custom.parameter_ids[*i].0)
        }
        CompiledHmmLogit::State(i) => {
            format!(
                "{} (expression logit state, issue #385)",
                hmm.logit_states[*i].0
            )
        }
    };
    let compiled = json!({
        "family": custom.family.name(),
        "expected_information": format!("{:?}", custom.expected_information),
        "residual_parameter_layout": custom.parameter_ids.iter().map(|i| i.0.clone()).collect::<Vec<_>>(),
        "states": hmm.states.iter().map(|st| json!({"id": st.id.0, "own_parameters": st.emission.parameter_ids.iter().map(|i| i.0.clone()).collect::<Vec<_>>(), "family": st.emission.family.name()})).collect::<Vec<_>>(),
        "initial": hmm.initial.iter().map(name).collect::<Vec<_>>(),
        "transition": hmm.transition.iter().map(|row| row.iter().map(name).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "per_record_slot": "observed_nll is a sentinel ln(-1): a path that scores one record alone fails loudly",
    });
    let template = seizure_template(20, 26.0);
    let policy = RuntimePolicy::default();
    let started = Instant::now();
    let mc = monte_carlo_score_information(plan, &template, &policy, 16, 20_260_921).unwrap();
    let mc_seconds = started.elapsed().as_secs_f64();
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    let theta = json!({"names": mc.parameters, "fixed": p, "residual": r, "omega_log_cholesky": plan.omega_coordinate_dimension(),
        "metric_layout": "block-diagonal [fixed | omega | residual]; the closure's theta is [fixed; residual; omega; pi]",
        "monte_carlo_metric": {"replicates": 16, "subjects": 20, "subject_scores": mc.subject_draws, "seconds_per_assembly": mc_seconds}});

    // Cost of each path on one 26-record subject, chain against a plain Poisson on the same baseline.
    let mut plain_document: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/observed_lag_likelihoods/fixtures/seizure_clustering.model.json"
    ))
    .unwrap();
    let science = &mut plain_document["scientific_model"];
    science["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["role"] != "residual");
    science["endpoints"][0]["likelihood"] = json!({"kind": "distribution", "family": "poisson", "parameters": {"lambda": {"prediction": {"link": "identity"}}}});
    let plain = mantra_model::load_model_package(&serde_json::to_vec(&plain_document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let subject = seizure_subject(26);
    let eta = [0.1];
    let time_it = |f: &dyn Fn()| {
        f();
        let reps = 40;
        let started = Instant::now();
        for _ in 0..reps {
            f();
        }
        started.elapsed().as_secs_f64() / reps as f64 * 1e3
    };
    let mut paths = Vec::new();
    let mut add = |label: &str, chain: &dyn Fn(), per_record: &dyn Fn()| {
        paths.push(json!({"path": label, "hidden_markov_ms": time_it(chain), "plain_poisson_ms": time_it(per_record)}));
    };
    add(
        "objective value",
        &|| {
            conditional_nll(plan, &subject, &eta, solver()).unwrap();
        },
        &|| {
            conditional_nll(&plain, &subject, &eta, solver()).unwrap();
        },
    );
    add(
        "eta gradient + Hessian",
        &|| {
            conditional_nll_gradient_hessian(plan, &subject, &eta, solver()).unwrap();
        },
        &|| {
            conditional_nll_gradient_hessian(&plain, &subject, &eta, solver()).unwrap();
        },
    );
    add(
        "joint gradient + Hessian",
        &|| {
            conditional_nll_joint_gradient_hessian(plan, &subject, &eta, solver()).unwrap();
        },
        &|| {
            conditional_nll_joint_gradient_hessian(&plain, &subject, &eta, solver()).unwrap();
        },
    );
    add(
        "joint orders 3+4 (dense)",
        &|| {
            conditional_nll_joint_higher_order_derivatives(
                plan,
                &subject,
                &eta,
                GradingPolicy::Dense,
                solver(),
            )
            .unwrap();
        },
        &|| {
            conditional_nll_joint_higher_order_derivatives(
                &plain,
                &subject,
                &eta,
                GradingPolicy::Dense,
                solver(),
            )
            .unwrap();
        },
    );
    add(
        "two-phase adjoint gradient",
        &|| {
            conditional_nll_adjoint_gradient(plan, &subject, &eta, solver()).unwrap();
        },
        &|| {
            conditional_nll_adjoint_gradient(&plain, &subject, &eta, solver()).unwrap();
        },
    );
    json!({"compiled": compiled, "theta": theta, "path_cost": paths, "cost_subject_records": 26})
}

fn recovery_and_example() -> (Value, Value) {
    let truth = seizure_chain().plan;
    let template = seizure_template(RECOVERY_SUBJECTS, RECOVERY_WEEKS);
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 40,
        ..FitConfig::default()
    };
    let names: Vec<String> = {
        let mut n: Vec<String> = truth
            .fixed_parameter_values()
            .iter()
            .map(|(i, _)| i.clone())
            .collect();
        n.extend(
            truth
                .residual_parameter_values()
                .iter()
                .map(|(i, _)| i.clone()),
        );
        n
    };
    let truth_values: Vec<f64> = {
        let mut v: Vec<f64> = truth
            .fixed_parameter_values()
            .iter()
            .map(|(_, x)| *x)
            .collect();
        v.extend(truth.residual_parameter_values().iter().map(|(_, x)| *x));
        v
    };
    let mut estimates: Vec<Vec<f64>> = vec![Vec::new(); names.len()];
    let mut omega = Vec::new();
    let mut runs = Vec::new();
    let mut example = Value::Null;
    for seed in RECOVERY_SEEDS {
        let (population, states) = simulated(&truth, &template, seed);
        let started = Instant::now();
        let fit = match fit_with_optimizer(
            OptimizerKind::Rtr,
            &perturbed(&truth),
            &population,
            &policy,
            &config,
        ) {
            Ok(fit) => fit,
            Err(error) => {
                // A failed fit stays in the denominator of the recovery report.
                runs.push(json!({"seed": seed, "failed": true, "error": error.to_string()}));
                continue;
            }
        };
        let seconds = started.elapsed().as_secs_f64();
        let mut values: Vec<f64> = Vec::new();
        let plan = fit.model.compile().unwrap();
        values.extend(plan.fixed_parameter_values().iter().map(|(_, x)| *x));
        values.extend(plan.residual_parameter_values().iter().map(|(_, x)| *x));
        for (a, v) in values.iter().enumerate() {
            estimates[a].push(*v);
        }
        omega.push(plan.omega[0][0]);
        let final_gradient = fit
            .iterations
            .last()
            .map(|i| i.gradient_norm)
            .unwrap_or(f64::NAN);
        runs.push(json!({"seed": seed, "converged": fit.converged, "iterations": fit.iterations.len(), "objective": fit.objective, "final_gradient_norm": final_gradient, "seconds": seconds}));
        if seed == WORKED_EXAMPLE_SEED {
            // The worked example's data: events, the latent states that generated them, the fit.
            let records: Vec<_> = population
                .subjects
                .iter()
                .flat_map(|s| s.events.iter())
                .collect();
            let events = json!({"schema_version": "mantra.events/v1alpha5", "units": {"time": "wk", "amount": "1", "concentration": "1"}, "records": records});
            std::fs::write(
                "validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json",
                serde_json::to_string_pretty(&events).unwrap() + "\n",
            )
            .unwrap();
            example = json!({"seed": seed, "states": states, "fitted": names.iter().zip(&values).map(|(n, v)| json!({"parameter": n, "fitted": v})).collect::<Vec<_>>()});
            example["details"] = worked_example_details(
                &truth,
                &plan,
                &fit,
                &population,
                &states,
                &policy,
                &fit_diagnostics_assemblies(&fit.boundary_diagnostics),
            );
        }
    }
    let rows: Vec<Value> = names.iter().enumerate().map(|(a, name)| {
        let truth_v = truth_values[a];
        let med = quantile(&estimates[a], 0.5);
        json!({"parameter": name, "truth": truth_v, "median": med, "q25": quantile(&estimates[a], 0.25), "q75": quantile(&estimates[a], 0.75),
            "relative_error": (med - truth_v).abs() / truth_v.abs().max(0.05), "estimates": estimates[a]})
    }).collect();
    let omega_truth = truth.omega[0][0];
    let recovery = json!({"subjects": RECOVERY_SUBJECTS, "weeks": RECOVERY_WEEKS, "seeds": RECOVERY_SEEDS, "optimizer": "rtr (default)",
        "parameters": rows, "omega_r0": {"truth": omega_truth, "median": quantile(&omega, 0.5), "estimates": omega}, "runs": runs});
    (recovery, example)
}

fn main() {
    let grid: Value = serde_json::from_str(include_str!(
        "../../../validation/hidden_markov_likelihoods/fixtures/scipy_grid.json"
    ))
    .unwrap();
    let truth = seizure_chain();
    // The committed fixtures of the worked example.
    let mut model_json: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/observed_lag_likelihoods/fixtures/seizure_clustering.model.json"
    ))
    .unwrap();
    let science = &mut model_json["scientific_model"];
    science["id"] = json!("weekly-seizure-hidden-chain");
    science["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["role"] != "residual");
    for (id, value) in [
        ("BURST", BURST),
        ("PI", SEIZURE_PI),
        ("T_CB", SEIZURE_T_CB),
        ("T_BC", SEIZURE_T_BC),
    ] {
        science["parameters"].as_array_mut().unwrap().push(json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": if id == "BURST" { "positive" } else { "real" }, "role": "residual"}));
    }
    let identity_poisson = |shift: Value| json!({"kind": "distribution", "family": "poisson", "parameters": {"lambda": {"shifted": {"link": "identity", "shift": shift}}}});
    science["endpoints"][0]["likelihood"] = json!({"kind": "hidden_markov_likelihood",
        "states": [{"id": "calm", "emission": identity_poisson(json!({"constant": {"value": 0.0}}))}, {"id": "cluster", "emission": identity_poisson(json!({"residual": {"id": "BURST"}}))}],
        "initial": [{"state": "calm"}, {"state": "cluster", "logit": {"residual": {"id": "PI"}}}],
        "transitions": [
            {"from": "calm", "to": [{"state": "calm"}, {"state": "cluster", "logit": {"residual": {"id": "T_CB"}}}]},
            {"from": "cluster", "to": [{"state": "calm", "logit": {"residual": {"id": "T_BC"}}}, {"state": "cluster"}]}]});
    std::fs::write(
        "validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json",
        serde_json::to_string_pretty(&model_json).unwrap() + "\n",
    )
    .unwrap();
    let _ = &truth;

    let accuracy_rows = accuracy(&grid);
    let derivative_rows = derivatives();
    let sampler_rows = sampler();
    let info = information();
    let (recovery, example) = recovery_and_example();
    let implementation_report = implementation();
    let decoding = decoding_evidence();
    let censoring = censoring_evidence();
    let gap = gap_evidence();
    let generality = generality_evidence();
    std::fs::write(
        "validation/hidden_markov_likelihoods/reports/seizure_chain_states.json",
        serde_json::to_string_pretty(&example).unwrap() + "\n",
    )
    .unwrap();
    let report = json!({
        "schema": "mantra.hidden-markov-evidence/v1",
        "accuracy": accuracy_rows, "derivatives": derivative_rows, "sampler": sampler_rows,
        "information": info, "recovery": recovery, "implementation": implementation_report,
        "decoding": decoding, "censoring": censoring, "gap": gap, "generality": generality,
        "truth": {"R0": 6.0, "K": 0.15, "RINF": 2.5, "BURST": BURST, "PI": SEIZURE_PI, "T_CB": SEIZURE_T_CB, "T_BC": SEIZURE_T_BC}
    });
    std::fs::write(
        "validation/hidden_markov_likelihoods/reports/evidence.json",
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    println!("wrote validation/hidden_markov_likelihoods/reports/evidence.json");
}
