//! Issue #82, stage 6: evidence for the observed-lag likelihoods.
//!
//! Writes `validation/observed_lag_likelihoods/reports/evidence.json`: per scenario the accuracy of the
//! production expressions against scipy and the independent oracle, normalisation residuals, derivative
//! errors (prediction and residual coordinates, through second order), the exact Fisher weight
//! conditional on each lag state against the oracle's expected score squared, simulated transition
//! frequencies against the model's probabilities with a lag-blind negative control, the autoregression
//! a Gaussian chain reproduces, and parameter recovery through the default `Rtr` optimizer.
//! `validation/scripts/plot_observed_lag_likelihoods.py` renders the figures and README tables from this
//! file; nothing in the README is typed by hand.

use mantra_types::math;
#[path = "../tests/support/library_recovery.rs"]
mod recovery;
#[path = "../../mantra-engine/tests/support/observed_lag_scenarios.rs"]
mod scenarios_support;

use mantra_engine::custom_likelihood::{
    evaluate_custom_nll, evaluate_custom_nll_derivatives, evaluate_custom_nll_joint_derivatives,
};
use mantra_engine::rng::KeyedRng;
use mantra_engine::simulate::{sample_observation_noise, sample_observation_noise_with_lag};
use mantra_types::ObservedLag;
use scenarios_support::*;
use serde_json::{json, Value};

const CHAIN_STEPS: usize = 400_000;
const RECOVERY_SEEDS: [u64; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 9];
const REPORT_PREDICTION: f64 = 0.45;

fn quantile(values: &[f64], q: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn rel(got: f64, want: f64) -> f64 {
    (got - want).abs() / (1.0 + want.abs())
}

fn description(name: &str) -> (&'static str, Vec<&'static str>) {
    match name {
        "binary" => (
            "Binary Markov chain: persistence after a 1",
            vec![
                "initial and previous = 0: bernoulli(theta = expit(pred))",
                "previous = 1: bernoulli(theta = expit(pred + BETA * lag))",
            ],
        ),
        "ordinal" => (
            "Three-state ordinal chain with state shifts",
            vec![
                "initial and previous = 1: ordered_logistic(eta = pred)",
                "previous = 2: ordered_logistic(eta = pred + G1 * lag)",
                "previous = 3: ordered_logistic(eta = pred + G2 * lag)",
            ],
        ),
        "count" => (
            "Count autoregression with a log1p(lag) term",
            vec![
                "initial: poisson(lambda = exp(pred))",
                "otherwise: poisson(lambda = exp(pred + RHO * ln(1 + lag)))",
            ],
        ),
        _ => (
            "Gaussian AR with lag and time-gap terms, a shared sigma",
            vec![
                "initial: normal(mu = pred, sigma = SIG)",
                "otherwise: normal(mu = pred + RHO * lag + TAU * ln(1 + dt), sigma = SIG)",
            ],
        ),
    }
}

fn lag_text(lag: Option<ObservedLag>) -> String {
    match lag {
        None => "none (initial)".into(),
        Some(l) => format!("previous {} (dt {})", l.value, l.dt),
    }
}

/// Empirical transition frequencies `P(y = k | previous = s)` of a chain drawn at a fixed prediction,
/// `lag_aware = false` drawing every record without its lag (the negative control).
fn empirical_transitions(
    name: &str,
    states: &[f64],
    outcomes: &[f64],
    lag_aware: bool,
) -> Vec<Vec<f64>> {
    let plans = scenarios();
    let plan = &plans.iter().find(|(n, _)| *n == name).unwrap().1;
    let residual = plan.endpoint_residual(0);
    let mut rng = KeyedRng::new(97, None, 0, "s", "residual_error");
    let mut counts = vec![vec![0.0; outcomes.len()]; states.len()];
    let mut previous: Option<f64> = None;
    for _ in 0..CHAIN_STEPS {
        let lag = previous.map(|value| ObservedLag { value, dt: 1.0 });
        let draw = if lag_aware {
            sample_observation_noise_with_lag(residual, REPORT_PREDICTION, lag, &mut rng).unwrap()
        } else {
            sample_observation_noise(residual, REPORT_PREDICTION, &mut rng).unwrap()
        };
        if let Some(state) = previous.and_then(|p| states.iter().position(|s| *s == p)) {
            if let Some(k) = outcomes.iter().position(|o| *o == draw) {
                counts[state][k] += 1.0;
            }
        }
        previous = Some(draw);
    }
    counts
        .into_iter()
        .map(|row| {
            let total: f64 = row.iter().sum();
            row.into_iter().map(|c| c / total).collect()
        })
        .collect()
}

fn main() {
    let mut scenario_rows = Vec::new();
    let grid: Value = serde_json::from_str(include_str!(
        "../../../validation/observed_lag_likelihoods/fixtures/scipy_grid.json"
    ))
    .unwrap();
    let grid_cases = grid["cases"].as_array().unwrap();

    for (name, plan) in scenarios() {
        let custom = custom(&plan);
        let values = values_of(name);
        let (mut nll_scipy, mut nll_oracle, mut normalisation) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut d1_error, mut d2_error, mut residual_error) = (0.0_f64, 0.0_f64, 0.0_f64);
        let h = 1e-4;
        for lag in lags_of(name) {
            for &pred in &PREDICTIONS {
                let mut mass = 0.0;
                for &y in &outcomes_of(name) {
                    let record = row(pred, Some(y), lag);
                    let got = evaluate_custom_nll(&record, custom).unwrap();
                    let want = oracle_nll(name, &values, pred, y, lag);
                    nll_oracle = nll_oracle.max(rel(got, want));
                    let scipy = grid_cases
                        .iter()
                        .find(|c| {
                            c["scenario"] == name
                                && c["prediction"].as_f64() == Some(pred)
                                && c["y"].as_f64() == Some(y)
                                && c["lag"].as_object().map(|l| l["value"].as_f64().unwrap())
                                    == lag.map(|l| l.value)
                                && c["lag"].as_object().map(|l| l["dt"].as_f64().unwrap())
                                    == lag.map(|l| l.dt)
                        })
                        .expect("every case is in the scipy grid");
                    nll_scipy = nll_scipy.max(rel(got, scipy["nll"].as_f64().unwrap()));
                    mass += math::exp(-got);

                    let (_, d1, d2) = evaluate_custom_nll_derivatives(&record, custom).unwrap();
                    let at = |p: f64| oracle_nll(name, &values, p, y, lag);
                    let fd1 = (at(pred + h) - at(pred - h)) / (2.0 * h);
                    let fd2 = (at(pred + h) - 2.0 * at(pred) + at(pred - h)) / (h * h);
                    d1_error = d1_error.max(rel(d1, fd1));
                    d2_error = d2_error.max(rel(d2, fd2));
                    let (_, gradient, _) =
                        evaluate_custom_nll_joint_derivatives(&record, custom).unwrap();
                    for (k, id) in custom.parameter_ids.iter().enumerate() {
                        let shifted = |sign: f64| {
                            let mut v = values.clone();
                            *v.get_mut(id.0.as_str()).unwrap() += sign * h;
                            oracle_nll(name, &v, pred, y, lag)
                        };
                        let fd = (shifted(1.0) - shifted(-1.0)) / (2.0 * h);
                        residual_error = residual_error.max(rel(gradient[1 + k], fd));
                    }
                }
                if name != "gauss" {
                    // The listed outcomes are a subset of the support for counts; normalisation is
                    // reported only where they cover it (the two discrete state chains).
                    if name == "binary" || name == "ordinal" {
                        normalisation = normalisation.max((mass - 1.0).abs());
                    }
                }
            }
        }
        if name == "gauss" || name == "count" {
            // Normalise by a wide sum / trapezoid, as the test does.
            for lag in lags_of(name) {
                let pred = REPORT_PREDICTION;
                let total: f64 = if name == "gauss" {
                    let (lo, hi, n) = (pred - 12.0, pred + 12.0, 24_000);
                    let step = (hi - lo) / f64::from(n);
                    (0..=n)
                        .map(|i| {
                            let y = lo + step * f64::from(i);
                            let w = if i == 0 || i == n { 0.5 } else { 1.0 };
                            w * step
                                * math::exp(
                                    -evaluate_custom_nll(&row(pred, Some(y), lag), custom).unwrap(),
                                )
                        })
                        .sum()
                } else {
                    (0..=400)
                        .filter_map(|y| {
                            evaluate_custom_nll(&row(pred, Some(f64::from(y)), lag), custom).ok()
                        })
                        .map(|nll| math::exp(-nll))
                        .sum()
                };
                normalisation = normalisation.max((total - 1.0).abs());
            }
        }

        let fisher: Vec<Value> = lags_of(name)
            .into_iter()
            .map(|lag| {
                let production = plan
                    .endpoint_residual(0)
                    .fisher_weight(REPORT_PREDICTION, lag);
                let oracle = oracle_expected_score_squared(name, REPORT_PREDICTION, lag);
                json!({"lag": lag_text(lag), "production": production, "oracle": oracle,
                       "relative_error": rel(production, oracle)})
            })
            .collect();
        let (title, branches) = description(name);
        scenario_rows.push(json!({
            "name": name,
            "title": title,
            "branches": branches,
            "nll_vs_scipy": nll_scipy,
            "nll_vs_oracle": nll_oracle,
            "normalisation": normalisation,
            "d1_error": d1_error,
            "d2_error": d2_error,
            "residual_gradient_error": residual_error,
            "expected_information": format!("{:?}", custom.expected_information),
            "fisher": fisher,
        }));
    }

    // Transition matrices of the two state chains, drawn by the chain sampler.
    let mut transitions = Vec::new();
    for (name, states, outcomes) in [
        ("binary", vec![0.0, 1.0], vec![0.0, 1.0]),
        ("ordinal", vec![1.0, 2.0, 3.0], vec![1.0, 2.0, 3.0]),
    ] {
        let plans = scenarios();
        let plan = &plans.iter().find(|(n, _)| *n == name).unwrap().1;
        let custom = custom(plan);
        let model: Vec<Vec<f64>> = states
            .iter()
            .map(|&s| {
                let lag = Some(ObservedLag { value: s, dt: 1.0 });
                outcomes
                    .iter()
                    .map(|&y| {
                        math::exp(
                            -evaluate_custom_nll(&row(REPORT_PREDICTION, Some(y), lag), custom)
                                .unwrap(),
                        )
                    })
                    .collect()
            })
            .collect();
        let empirical = empirical_transitions(name, &states, &outcomes, true);
        let blind = empirical_transitions(name, &states, &outcomes, false);
        let deviation = |m: &Vec<Vec<f64>>| {
            m.iter()
                .flatten()
                .zip(model.iter().flatten())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max)
        };
        transitions.push(json!({
            "scenario": name,
            "prediction": REPORT_PREDICTION,
            "states": states,
            "outcomes": outcomes,
            "model": model,
            "empirical": empirical,
            "blind": blind,
            "max_abs_error": deviation(&empirical),
            "blind_max_abs_error": deviation(&blind),
            "steps": CHAIN_STEPS,
        }));
    }

    let strict_z: Vec<f64> = [3_u64, 4, 5]
        .iter()
        .map(|&s| binary_chain_z(true, s))
        .collect();
    let blind_z = binary_chain_z(false, 3);

    // The Gaussian chain's autoregression (dt = 0 so the time-gap term vanishes).
    let plans = scenarios();
    let gauss = &plans.iter().find(|(n, _)| *n == "gauss").unwrap().1;
    let regress = |lag_aware: bool| {
        let mut rng = KeyedRng::new(11, None, 0, "s", "residual_error");
        let (mut previous, mut sxy, mut sxx) = (None::<f64>, 0.0, 0.0);
        for _ in 0..200_000 {
            let lag = previous.map(|value| ObservedLag { value, dt: 0.0 });
            let draw = if lag_aware {
                sample_observation_noise_with_lag(gauss.endpoint_residual(0), 0.0, lag, &mut rng)
            } else {
                sample_observation_noise(gauss.endpoint_residual(0), 0.0, &mut rng)
            }
            .unwrap();
            if let Some(x) = previous {
                sxy += x * draw;
                sxx += x * x;
            }
            previous = Some(draw);
        }
        sxy / sxx
    };
    let autoregression = json!({"truth": values_of("gauss")["RHO"], "estimate": regress(true),
                                "blind_estimate": regress(false)});

    let mut recovery_rows = Vec::new();
    for scenario in recovery::lag_scenarios() {
        let fits: Vec<_> = RECOVERY_SEEDS
            .iter()
            .map(|&seed| recovery::run(&scenario, seed))
            .collect();
        let converged = fits.iter().filter(|f| f[0].converged).count();
        let max_gradient = fits
            .iter()
            .map(|f| f[0].final_gradient_norm)
            .fold(0.0, f64::max);
        for (index, (id, truth, _, start)) in scenario.residuals.iter().enumerate() {
            let estimates: Vec<f64> = fits.iter().map(|f| f[index].estimate).collect();
            recovery_rows.push(json!({
                "scenario": scenario.label,
                "family": scenario.family,
                "optimizer": format!("{:?}", scenario.optimizer),
                "parameter": id,
                "truth": truth,
                "start": start,
                "estimates": estimates,
                "median": quantile(&estimates, 0.5),
                "q25": quantile(&estimates, 0.25),
                "q75": quantile(&estimates, 0.75),
                "converged": converged,
                "fits": fits.len(),
                "max_final_gradient_norm": max_gradient,
                "subjects": recovery::SUBJECTS,
                "observations": recovery::SUBJECTS * recovery::LAG_TIMES.len(),
            }));
        }
    }

    let report = json!({
        "schema": "mantra.observed-lag-evidence/v1",
        "scipy_grid_cases": grid_cases.len(),
        "chain_steps": CHAIN_STEPS,
        "scenarios": scenario_rows,
        "transitions": transitions,
        "chain_z": {"strict": strict_z, "blind": blind_z},
        "autoregression": autoregression,
        "recovery": recovery_rows,
    });
    let out = std::path::Path::new("validation/observed_lag_likelihoods/reports/evidence.json");
    std::fs::create_dir_all(out.parent().unwrap()).unwrap();
    std::fs::write(out, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!(
        "wrote {}: {} scenarios, {} recovery rows",
        out.display(),
        scenarios().len(),
        recovery_rows.len()
    );
}
