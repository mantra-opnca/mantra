//! Issue #82, stage 6b: the `observed_lag_likelihood` kind.
//!
//! Four scenarios cover the branch selectors: a binary Markov chain (`bernoulli`, a persistence
//! shift after a 1), a three-state ordinal chain (`ordered_logistic`, state-specific shifts), a count
//! AR chain (`poisson` with a `log1p(lag)` term on an `otherwise` branch) and a Gaussian AR chain
//! (`normal` with a lag term and a time-gap term, a `sigma` shared by both branches). An
//! independent natural-scale oracle (`reference_log_density` plus hand-written parameter
//! arithmetic that shares no expression code with the kind) scores every record; a lag-blind or
//! branch-swapping implementation fails each check, and the sampler tests carry negative controls.

use mantra_engine::custom_likelihood::{
    evaluate_custom_nll, evaluate_custom_nll_derivatives, evaluate_custom_nll_joint_derivatives,
};
use mantra_engine::rng::KeyedRng;
use mantra_engine::simulate::{sample_observation_noise, sample_observation_noise_with_lag};
use mantra_engine::{Prediction, PredictionRecordState};
use mantra_model::{
    load_model_package, CompiledCustomLikelihood, DistributionFamily as F, ExecutableModelPlan,
    ExpectedInformationSupport, ResidualError,
};
use mantra_reference::distributions::reference_log_density;
use mantra_types::{ObservedLag, SubjectId};
use serde_json::{json, Value};
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------------------------

fn plan_with(
    likelihood: Value,
    residuals: &[(&str, f64, &str)],
) -> Result<ExecutableModelPlan, String> {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/custom_likelihood/fixtures/one_compartment_negative_binomial.model.json"
    ))
    .unwrap();
    let science = &mut document["scientific_model"];
    let parameters = science["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["role"] != "residual");
    for (id, value, domain) in residuals {
        parameters.push(json!({"id": id, "value": value, "unit": {"symbol": "1"},
                               "domain": domain, "role": "residual"}));
    }
    science["endpoints"][0]["likelihood"] = likelihood;
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .map_err(|error| error.to_string())?
        .package
        .compile()
        .map_err(|error| error.to_string())
}

fn dist(family: &str, parameters: Value) -> Value {
    json!({"kind": "distribution", "family": family, "parameters": parameters})
}

fn pred_logit() -> Value {
    json!({"prediction": {"link": "logit"}})
}

fn pred_log() -> Value {
    json!({"prediction": {"link": "log"}})
}

fn term(source: &str, transform: &str, id: &str) -> Value {
    json!({"source": source, "transform": transform, "coefficient": {"residual": {"id": id}}})
}

const BETA: f64 = 0.9;
const G1: f64 = 0.6;
const G2: f64 = -0.4;
const RHO: f64 = 0.35;
const TAU: f64 = -0.2;
const SIG: f64 = 0.7;
const C1: f64 = -0.5;
const D2: f64 = 1.2;

fn binary_plan() -> ExecutableModelPlan {
    let stay = dist("bernoulli", json!({"theta": pred_logit()}));
    plan_with(
        json!({"kind": "observed_lag_likelihood", "initial": stay.clone(),
               "transitions": [
                   {"from": 0.0, "to": stay},
                   {"from": 1.0, "to": dist("bernoulli", json!({"theta": {"lagged": {
                        "link": "logit", "terms": [term("lag", "identity", "BETA")]}}}))}]}),
        &[("BETA", BETA, "real")],
    )
    .unwrap()
}

fn ordinal_branch(eta: Value) -> Value {
    dist(
        "ordered_logistic",
        json!({"eta": eta, "c1": {"constant": {"value": C1}}, "d2": {"constant": {"value": D2}}}),
    )
}

fn ordinal_plan() -> ExecutableModelPlan {
    let lagged =
        |id: &str| json!({"lagged": {"link": "identity", "terms": [term("lag", "identity", id)]}});
    plan_with(
        json!({"kind": "observed_lag_likelihood",
               "initial": ordinal_branch(json!({"prediction": {}})),
               "transitions": [
                   {"from": 0.0, "to": ordinal_branch(json!({"prediction": {}}))},
                   {"from": 1.0, "to": ordinal_branch(lagged("G1"))},
                   {"from": 2.0, "to": ordinal_branch(lagged("G2"))}]}),
        &[("G1", G1, "real"), ("G2", G2, "real")],
    )
    .unwrap()
}

fn count_plan() -> ExecutableModelPlan {
    plan_with(
        json!({"kind": "observed_lag_likelihood",
               "initial": dist("poisson", json!({"lambda": pred_log()})),
               "otherwise": dist("poisson", json!({"lambda": {"lagged": {
                    "link": "log", "terms": [term("lag", "log1p", "RHO")]}}}))}),
        &[("RHO", RHO, "real")],
    )
    .unwrap()
}

fn gauss_plan() -> ExecutableModelPlan {
    plan_with(
        json!({"kind": "observed_lag_likelihood",
               "initial": dist("normal", json!({"mu": {"prediction": {}},
                                                "sigma": {"residual": {"id": "SIG"}}})),
               "otherwise": dist("normal", json!({
                    "mu": {"lagged": {"link": "identity", "terms": [
                        term("lag", "identity", "RHO"), term("dt", "log1p", "TAU")]}},
                    "sigma": {"residual": {"id": "SIG"}}}))}),
        &[
            ("SIG", SIG, "positive"),
            ("RHO", RHO, "real"),
            ("TAU", TAU, "real"),
        ],
    )
    .unwrap()
}

fn custom(plan: &ExecutableModelPlan) -> &CompiledCustomLikelihood {
    match plan.endpoint_residual(0) {
        ResidualError::Custom(custom) => custom,
        other => panic!("expected a custom likelihood, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------------------------
// The independent oracle: natural-scale parameters written out by hand per scenario
// ---------------------------------------------------------------------------------------------

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `-ln p(y | pred, lag)` for `scenario`, with natural residual values `values`.
fn oracle_nll(
    scenario: &str,
    values: &BTreeMap<&str, f64>,
    pred: f64,
    y: f64,
    lag: Option<ObservedLag>,
) -> f64 {
    try_oracle_nll(scenario, values, pred, y, lag).unwrap()
}

/// [`oracle_nll`], or `None` where the natural-scale density is not representable or `y` is
/// outside the support.
fn try_oracle_nll(
    scenario: &str,
    values: &BTreeMap<&str, f64>,
    pred: f64,
    y: f64,
    lag: Option<ObservedLag>,
) -> Option<f64> {
    let lag_value = lag.map(|l| l.value);
    let (family, params): (F, Vec<f64>) = match scenario {
        "binary" => {
            let shift = if lag_value == Some(1.0) {
                values["BETA"]
            } else {
                0.0
            };
            (F::Bernoulli, vec![expit(pred + shift)])
        }
        "ordinal" => {
            let shift = match lag_value {
                Some(1.0) => values["G1"],
                Some(2.0) => 2.0 * values["G2"],
                _ => 0.0,
            };
            (F::OrderedLogistic, vec![pred + shift, C1, D2])
        }
        "count" => {
            let log_rate = match lag {
                Some(l) => pred + values["RHO"] * (1.0 + l.value).ln(),
                None => pred,
            };
            (F::Poisson, vec![log_rate.exp()])
        }
        "gauss" => {
            let mu = match lag {
                Some(l) => pred + values["RHO"] * l.value + values["TAU"] * (1.0 + l.dt).ln(),
                None => pred,
            };
            (F::Normal, vec![mu, values["SIG"]])
        }
        other => panic!("unknown scenario {other}"),
    };
    reference_log_density(family, y, &params)
        .ok()
        .map(|log_density| -log_density)
}

fn values_of(scenario: &str) -> BTreeMap<&'static str, f64> {
    match scenario {
        "binary" => BTreeMap::from([("BETA", BETA)]),
        "ordinal" => BTreeMap::from([("G1", G1), ("G2", G2)]),
        "count" => BTreeMap::from([("RHO", RHO)]),
        _ => BTreeMap::from([("SIG", SIG), ("RHO", RHO), ("TAU", TAU)]),
    }
}

fn scenarios() -> Vec<(&'static str, ExecutableModelPlan)> {
    vec![
        ("binary", binary_plan()),
        ("ordinal", ordinal_plan()),
        ("count", count_plan()),
        ("gauss", gauss_plan()),
    ]
}

/// Lags each scenario is scored under: none, and each listed state (or a spread of values for the
/// open-ended lags).
fn lags_of(scenario: &str) -> Vec<Option<ObservedLag>> {
    let l = |value: f64, dt: f64| Some(ObservedLag { value, dt });
    match scenario {
        "binary" => vec![None, l(0.0, 1.0), l(1.0, 2.5)],
        "ordinal" => vec![None, l(0.0, 1.0), l(1.0, 1.0), l(2.0, 3.0)],
        "count" => vec![None, l(0.0, 1.0), l(3.0, 1.0), l(11.0, 4.0)],
        _ => vec![None, l(-1.3, 0.5), l(0.0, 2.0), l(2.2, 7.5)],
    }
}

fn outcomes_of(scenario: &str) -> Vec<f64> {
    match scenario {
        "binary" => vec![0.0, 1.0],
        "ordinal" => vec![1.0, 2.0, 3.0],
        "count" => vec![0.0, 1.0, 2.0, 5.0, 9.0],
        _ => vec![-2.0, -0.4, 0.3, 1.9],
    }
}

const PREDICTIONS: [f64; 4] = [-0.8, 0.0, 0.45, 1.3];

fn row(prediction: f64, y: Option<f64>, lag: Option<ObservedLag>) -> Prediction {
    Prediction {
        subject: SubjectId("s1".into()),
        time: 1.0,
        source_row: 1,
        endpoint: 0,
        prediction,
        record_state: if y.is_some() {
            PredictionRecordState::Observed
        } else {
            PredictionRecordState::Censored
        },
        observation: y,
        lloq: y.is_none().then_some(0.5),
        uloq: None,
        exclusion_reason: None,
        lag,
    }
}

// ---------------------------------------------------------------------------------------------
// Scoring
// ---------------------------------------------------------------------------------------------

#[test]
fn production_matches_the_independent_oracle_in_every_lag_state() {
    for (name, plan) in scenarios() {
        let custom = custom(&plan);
        let values = values_of(name);
        for lag in lags_of(name) {
            for &pred in &PREDICTIONS {
                for &y in &outcomes_of(name) {
                    let got = evaluate_custom_nll(&row(pred, Some(y), lag), custom).unwrap();
                    let want = oracle_nll(name, &values, pred, y, lag);
                    assert!(
                        (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
                        "{name} pred {pred} y {y} lag {lag:?}: {got} vs {want}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_lag_state_changes_the_score_so_a_lag_blind_kind_would_fail() {
    // Fails an implementation that scores every record on the initial branch: each lagged state
    // must differ from the initial one for the same prediction and outcome.
    for (name, plan) in scenarios() {
        let custom = custom(&plan);
        let (pred, y) = (0.45, outcomes_of(name)[1]);
        let initial = evaluate_custom_nll(&row(pred, Some(y), None), custom).unwrap();
        let lagged: Vec<f64> = lags_of(name)
            .into_iter()
            .flatten()
            .map(|lag| evaluate_custom_nll(&row(pred, Some(y), Some(lag)), custom).unwrap())
            .collect();
        assert!(
            lagged.iter().any(|v| (v - initial).abs() > 1e-3),
            "{name}: no lag state differs from the initial branch"
        );
    }
}

#[test]
fn every_lag_state_is_a_proper_distribution() {
    for (name, plan) in scenarios() {
        let custom = custom(&plan);
        for lag in lags_of(name) {
            for &pred in &PREDICTIONS {
                let total: f64 = if name == "gauss" {
                    // Trapezoid over +-14 sigma of the Gaussian.
                    let (lo, hi, n) = (pred - 12.0, pred + 12.0, 24_000);
                    let h = (hi - lo) / f64::from(n);
                    (0..=n)
                        .map(|i| {
                            let y = lo + h * f64::from(i);
                            let w = if i == 0 || i == n { 0.5 } else { 1.0 };
                            w * h
                                * (-evaluate_custom_nll(&row(pred, Some(y), lag), custom).unwrap())
                                    .exp()
                        })
                        .sum()
                } else {
                    // Counts and states: 0..=400 covers every scenario's mass to machine precision.
                    (0..=400)
                        .filter_map(|y| {
                            evaluate_custom_nll(&row(pred, Some(f64::from(y)), lag), custom).ok()
                        })
                        .map(|nll| (-nll).exp())
                        .sum()
                };
                assert!(
                    (total - 1.0).abs() < 1e-9,
                    "{name} pred {pred} lag {lag:?}: mass {total}"
                );
            }
        }
    }
}

#[test]
fn a_lag_no_branch_names_is_a_record_error_not_a_fallback() {
    // The binary chain lists only 0 and 1; a previous value of 2 has no transition and no
    // `otherwise`. Fails an implementation that falls back to the initial branch.
    let plan = binary_plan();
    let custom = custom(&plan);
    let unnamed = Some(ObservedLag {
        value: 2.0,
        dt: 1.0,
    });
    assert!(evaluate_custom_nll(&row(0.3, Some(1.0), unnamed), custom).is_err());
    let mut rng = KeyedRng::new(1, None, 0, "s", "residual_error");
    let error =
        sample_observation_noise_with_lag(plan.endpoint_residual(0), 0.3, unnamed, &mut rng)
            .unwrap_err()
            .to_string();
    assert!(
        error.contains("no transition") && error.contains('2'),
        "{error}"
    );
}

#[test]
fn a_censored_record_is_an_explicit_error() {
    for (name, plan) in scenarios() {
        let error = evaluate_custom_nll(&row(0.3, None, None), custom(&plan))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("does not define") && error.contains("observed_lag_likelihood"),
            "{name}: {error}"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Derivatives
// ---------------------------------------------------------------------------------------------

#[test]
fn derivatives_match_finite_differences_of_the_oracle() {
    for (name, plan) in scenarios() {
        let custom = custom(&plan);
        let values = values_of(name);
        for lag in lags_of(name) {
            let (pred, y) = (0.45, outcomes_of(name)[1]);
            let record = row(pred, Some(y), lag);
            let (value, d1, d2) = evaluate_custom_nll_derivatives(&record, custom).unwrap();
            let at = |p: f64| oracle_nll(name, &values, p, y, lag);
            let h = 1e-4;
            let fd1 = (at(pred + h) - at(pred - h)) / (2.0 * h);
            let fd2 = (at(pred + h) - 2.0 * at(pred) + at(pred - h)) / (h * h);
            assert!((value - at(pred)).abs() < 1e-12);
            assert!(
                (d1 - fd1).abs() < 1e-7 * (1.0 + fd1.abs()),
                "{name} {lag:?}: d1 {d1} vs {fd1}"
            );
            assert!(
                (d2 - fd2).abs() < 1e-5 * (1.0 + fd2.abs()),
                "{name} {lag:?}: d2 {d2} vs {fd2}"
            );

            // Derivatives with respect to every residual coordinate, natural scale.
            let (_, gradient, hessian) =
                evaluate_custom_nll_joint_derivatives(&record, custom).unwrap();
            for (k, id) in custom.parameter_ids.iter().enumerate() {
                let key = id.0.as_str();
                let shifted = |sign: f64| {
                    let mut v = values.clone();
                    *v.get_mut(key).unwrap() += sign * h;
                    oracle_nll(name, &v, pred, y, lag)
                };
                let fd = (shifted(1.0) - shifted(-1.0)) / (2.0 * h);
                assert!(
                    (gradient[1 + k] - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                    "{name} {lag:?} d/d{key}: {} vs {fd}",
                    gradient[1 + k]
                );
                let fd_cross = {
                    let at_shift = |sign: f64| {
                        let mut v = values.clone();
                        *v.get_mut(key).unwrap() += sign * h;
                        (oracle_nll(name, &v, pred + h, y, lag)
                            - oracle_nll(name, &v, pred - h, y, lag))
                            / (2.0 * h)
                    };
                    (at_shift(1.0) - at_shift(-1.0)) / (2.0 * h)
                };
                assert!(
                    (hessian[0][1 + k] - fd_cross).abs() < 1e-5 * (1.0 + fd_cross.abs()),
                    "{name} {lag:?} d2/dpred d{key}: {} vs {fd_cross}",
                    hessian[0][1 + k]
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Expected information, conditional on the realised lag
// ---------------------------------------------------------------------------------------------

/// `E[(d nll / d pred)^2 | pred, lag]` from the oracle: outcomes weighted by their oracle mass.
fn oracle_expected_score_squared(name: &str, pred: f64, lag: Option<ObservedLag>) -> f64 {
    let values = values_of(name);
    let h = 1e-5;
    let score = |y: f64| {
        (oracle_nll(name, &values, pred + h, y, lag) - oracle_nll(name, &values, pred - h, y, lag))
            / (2.0 * h)
    };
    if name == "gauss" {
        let (lo, hi, n) = (pred - 12.0, pred + 12.0, 24_000);
        let step = (hi - lo) / f64::from(n);
        (0..=n)
            .map(|i| {
                let y = lo + step * f64::from(i);
                let w = if i == 0 || i == n { 0.5 } else { 1.0 };
                w * step * (-oracle_nll(name, &values, pred, y, lag)).exp() * score(y).powi(2)
            })
            .sum()
    } else {
        (0..=400)
            .filter_map(|y| {
                let y = f64::from(y);
                let mass = (-try_oracle_nll(name, &values, pred, y, lag)?).exp();
                let plus = try_oracle_nll(name, &values, pred + h, y, lag)?;
                let minus = try_oracle_nll(name, &values, pred - h, y, lag)?;
                Some(mass * ((plus - minus) / (2.0 * h)).powi(2))
            })
            .sum()
    }
}

#[test]
fn expected_information_is_the_exact_conditional_expectation() {
    let expected_support = [
        ("binary", ExpectedInformationSupport::ClosedForm),
        ("ordinal", ExpectedInformationSupport::Enumerated),
        ("count", ExpectedInformationSupport::ClosedForm),
        ("gauss", ExpectedInformationSupport::ClosedForm),
    ];
    for ((name, plan), (expected_name, support)) in scenarios().into_iter().zip(expected_support) {
        assert_eq!(name, expected_name);
        assert_eq!(
            plan.endpoint_residual(0).expected_information_support(),
            support,
            "{name}"
        );
        plan.require_expected_information("test").unwrap();
        let mut distinct = Vec::new();
        for lag in lags_of(name) {
            for &pred in &PREDICTIONS {
                let got = plan.endpoint_residual(0).fisher_weight(pred, lag);
                let want = oracle_expected_score_squared(name, pred, lag);
                assert!(
                    (got - want).abs() <= 1e-6 * (1.0 + want.abs()),
                    "{name} pred {pred} lag {lag:?}: {got} vs {want}"
                );
                if pred == 0.45 {
                    distinct.push(got);
                }
            }
        }
        // The weight is conditional on the lag: it differs between states, so a weight that ignored
        // the lag (evaluated every record as the initial branch) fails. A Gaussian location model
        // is the exception that proves the rule: its information about the mean is `1 / sigma^2`
        // whatever the lag, which the oracle comparison above already checks.
        if name != "gauss" {
            assert!(
                distinct.iter().any(|w| (w - distinct[0]).abs() > 1e-4),
                "{name}: the Fisher weight does not depend on the lag: {distinct:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Simulation
// ---------------------------------------------------------------------------------------------

/// The `z` statistic of `sum(y_j - E[y_j | chain])` over a simulated chain, `~ N(0, 1)` when each
/// draw follows its conditional distribution. `lag_aware = false` draws every record without its
/// lag (the negative control).
fn binary_chain_z(lag_aware: bool, seed: u64) -> f64 {
    let plan = binary_plan();
    let residual = plan.endpoint_residual(0);
    let mut rng = KeyedRng::new(seed, None, 0, "s", "residual_error");
    let (mut previous, mut sum_error, mut sum_variance) = (None::<f64>, 0.0, 0.0);
    for j in 0..20_000 {
        let pred = 0.2 * f64::from(j % 7 - 3);
        let lag = previous.map(|value| ObservedLag { value, dt: 1.0 });
        let draw = if lag_aware {
            sample_observation_noise_with_lag(residual, pred, lag, &mut rng).unwrap()
        } else {
            sample_observation_noise(residual, pred, &mut rng).unwrap()
        };
        // The distribution the *model* assigns this record given the simulated previous value.
        let p = expit(pred + if previous == Some(1.0) { BETA } else { 0.0 });
        sum_error += draw - p;
        sum_variance += p * (1.0 - p);
        previous = Some(draw);
    }
    sum_error / sum_variance.sqrt()
}

#[test]
fn a_simulated_chain_follows_its_transition_probabilities() {
    for seed in [3, 4, 5] {
        let z = binary_chain_z(true, seed);
        assert!(z.abs() < 4.0, "seed {seed}: z = {z}");
    }
    // Negative control: a sampler that ignores the lag leaves a persistence effect the model says
    // is there (BETA = 0.9), which the statistic sees as a large bias.
    let blind = binary_chain_z(false, 3);
    assert!(
        blind.abs() > 8.0,
        "a lag-blind sampler was not rejected: z = {blind}"
    );
}

#[test]
fn a_gaussian_ar_chain_has_the_declared_autoregression() {
    let plan = gauss_plan();
    let residual = plan.endpoint_residual(0);
    let mut rng = KeyedRng::new(11, None, 0, "s", "residual_error");
    let (mut previous, mut sxy, mut sxx) = (None::<f64>, 0.0, 0.0);
    // The lag term is RHO * lag with |RHO| < 1, so the chain is stationary and bounded; regress the
    // centred draw on the lag (dt fixed at 0 so the TAU term is exactly zero).
    for _ in 0..40_000 {
        let lag = previous.map(|value| ObservedLag { value, dt: 0.0 });
        let draw = sample_observation_noise_with_lag(residual, 0.0, lag, &mut rng).unwrap();
        if let Some(x) = previous {
            sxy += x * draw;
            sxx += x * x;
        }
        previous = Some(draw);
    }
    let slope = sxy / sxx;
    assert!(
        (slope - RHO).abs() < 0.03,
        "estimated autoregression {slope} vs {RHO}"
    );
}

// ---------------------------------------------------------------------------------------------
// Structure and rejections
// ---------------------------------------------------------------------------------------------

#[test]
fn a_parameter_shared_between_branches_is_one_residual_coordinate() {
    let plan = gauss_plan();
    let ids: Vec<String> = plan
        .residual_parameter_ids()
        .into_iter()
        .map(|id| id.0)
        .collect();
    assert_eq!(ids, ["SIG", "RHO", "TAU"]);
    assert_eq!(custom(&plan).parameter_values, [SIG, RHO, TAU]);
}

fn rejected(likelihood: Value, residuals: &[(&str, f64, &str)]) -> String {
    plan_with(likelihood, residuals).unwrap_err()
}

#[test]
fn ill_formed_lag_likelihoods_are_rejected_with_a_reason() {
    let stay = || dist("bernoulli", json!({"theta": pred_logit()}));
    let lagged_theta = |ids: &[&str]| {
        dist(
            "bernoulli",
            json!({"theta": {"lagged": {"link": "logit",
            "terms": ids.iter().map(|id| term("lag", "identity", id)).collect::<Vec<_>>()}}}),
        )
    };
    let real = |ids: &[&'static str]| -> Vec<(&'static str, f64, &'static str)> {
        ids.iter().map(|id| (*id, 0.5, "real")).collect()
    };

    let error = rejected(
        json!({"kind": "observed_lag_likelihood", "initial": stay()}),
        &[],
    );
    assert!(error.contains("at least one transition"), "{error}");

    let error = rejected(
        json!({"kind": "observed_lag_likelihood", "initial": lagged_theta(&["A"]),
               "otherwise": stay()}),
        &real(&["A"]),
    );
    assert!(
        error.contains("initial branch") && error.contains("lagged"),
        "{error}"
    );

    let error = rejected(
        json!({"kind": "observed_lag_likelihood", "initial": stay(),
               "transitions": [{"from": 1.0, "to": stay()}, {"from": 1.0, "to": stay()}]}),
        &[],
    );
    assert!(error.contains("start from 1"), "{error}");

    let error = rejected(
        json!({"kind": "observed_lag_likelihood", "initial": stay(),
               "otherwise": lagged_theta(&["A", "A"])}),
        &real(&["A"]),
    );
    assert!(error.contains("more than once within one"), "{error}");

    let error = rejected(
        json!({"kind": "observed_lag_likelihood", "initial": stay(),
               "otherwise": dist("normal", json!({"mu": {"prediction": {}},
                                                  "sigma": {"constant": {"value": 1.0}}}))}),
        &[],
    );
    assert!(error.contains("discrete and continuous"), "{error}");

    let error = rejected(
        json!({"kind": "observed_lag_likelihood", "initial": stay(),
               "otherwise": dist("bernoulli", json!({"theta": {"lagged": {"link": "logit", "terms": []}}}))}),
        &[],
    );
    assert!(error.contains("no terms"), "{error}");

    // A lag coefficient is a real number: a positive-domain residual is rejected.
    let error = rejected(
        json!({"kind": "observed_lag_likelihood", "initial": stay(),
               "otherwise": lagged_theta(&["A"])}),
        &[("A", 0.5, "positive")],
    );
    assert!(error.contains("domain 'real'"), "{error}");

    // No branch binds the prediction: it would never enter the likelihood.
    let constant = || dist("bernoulli", json!({"theta": {"constant": {"value": 0.3}}}));
    let error = rejected(
        json!({"kind": "observed_lag_likelihood", "initial": constant(),
               "otherwise": constant()}),
        &[],
    );
    assert!(error.contains("prediction"), "{error}");
}

#[test]
fn a_lagged_binding_is_legal_only_inside_a_lag_transition() {
    let lagged = json!({"theta": {"lagged": {"link": "logit",
        "terms": [term("lag", "identity", "A")]}}});
    let error = rejected(dist("bernoulli", lagged.clone()), &[("A", 0.5, "real")]);
    assert!(error.contains("observed_lag_likelihood"), "{error}");
    let mixture = json!({"kind": "mixed_likelihood", "components": [
        {"kind": "distribution", "family": "bernoulli", "parameters": lagged},
        {"kind": "point_mass", "value": 0.0, "weight": {"constant": {"value": -1.0}}}]});
    let error = rejected(mixture, &[("A", 0.5, "real")]);
    assert!(error.contains("observed_lag_likelihood"), "{error}");
}

#[test]
fn the_kind_serialises_and_round_trips() {
    let plan = gauss_plan();
    let text = serde_json::to_string(&plan.model.endpoints[0].likelihood).unwrap();
    let again: mantra_model::ObservationLikelihood = serde_json::from_str(&text).unwrap();
    assert_eq!(again, plan.model.endpoints[0].likelihood);
    assert!(plan.uses_observed_lag());
}
