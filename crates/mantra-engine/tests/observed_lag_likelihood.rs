//! Issue #82, stage 6b: the `observed_lag_likelihood` kind.
//!
//! Four scenarios cover the branch selectors: a binary Markov chain (`bernoulli`, a persistence
//! shift after a 1), a three-state ordinal chain (`ordered_logistic`, state-specific shifts), a count
//! AR chain (`poisson` with a `log1p(lag)` term on an `otherwise` branch) and a Gaussian AR chain
//! (`normal` with a lag term and a time-gap term, a `sigma` shared by both branches). An
//! independent natural-scale oracle (`reference_log_density` plus hand-written parameter
//! arithmetic that shares no expression code with the kind) scores every record; a lag-blind or
//! branch-swapping implementation fails each check, and the sampler tests carry negative controls.

#[path = "support/observed_lag_scenarios.rs"]
mod support;

use mantra_engine::custom_likelihood::{
    evaluate_custom_nll, evaluate_custom_nll_derivatives, evaluate_custom_nll_joint_derivatives,
};
use mantra_engine::rng::KeyedRng;
use mantra_engine::simulate::sample_observation_noise_with_lag;
use mantra_model::ExpectedInformationSupport;
use mantra_types::ObservedLag;
use serde_json::{json, Value};
use support::*;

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
fn every_case_matches_the_committed_scipy_grid() {
    // A third-party reference (scipy.stats / scipy.special), so a mistake shared by production and
    // the hand-written oracle cannot pass. The grid must cover exactly the cases the scenarios
    // define, so a silently missing case fails too.
    let grid: serde_json::Value = serde_json::from_str(include_str!(
        "../../../validation/observed_lag_likelihoods/fixtures/scipy_grid.json"
    ))
    .unwrap();
    let cases = grid["cases"].as_array().unwrap();
    let expected: usize = scenarios()
        .iter()
        .map(|(name, _)| lags_of(name).len() * PREDICTIONS.len() * outcomes_of(name).len())
        .sum();
    assert_eq!(cases.len(), expected);
    let plans: std::collections::BTreeMap<&str, _> = scenarios().into_iter().collect();
    for case in cases {
        let name = case["scenario"].as_str().unwrap();
        let lag = case["lag"].as_object().map(|l| ObservedLag {
            value: l["value"].as_f64().unwrap(),
            dt: l["dt"].as_f64().unwrap(),
        });
        let (pred, y) = (
            case["prediction"].as_f64().unwrap(),
            case["y"].as_f64().unwrap(),
        );
        let got = evaluate_custom_nll(&row(pred, Some(y), lag), custom(&plans[name])).unwrap();
        let want = case["nll"].as_f64().unwrap();
        assert!(
            (got - want).abs() <= 1e-11 * (1.0 + want.abs()),
            "{name} pred {pred} y {y} lag {lag:?}: {got} vs scipy {want}"
        );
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

/// Issue #82, stage 8e: a censoring direction is available for the whole `observed_lag_likelihood`
/// only when every branch's family has one, so the four scenarios now split three ways. `row`'s
/// hardcoded `lloq = 0.5` is deliberately not an integer, which is exactly what still rejects the
/// two discrete-family scenarios below (their branches gained a CDF in stage 8b/8c, but it is exact
/// only at an integer threshold; the grammar has no `floor`).
#[test]
fn a_censored_record_is_an_explicit_error_where_no_branch_family_has_a_cdf() {
    // `ordinal` (ordered_logistic) has no CDF at all: still a blanket rejection.
    let (name, plan) = scenarios()
        .into_iter()
        .find(|(n, _)| *n == "ordinal")
        .unwrap();
    let error = evaluate_custom_nll(&row(0.3, None, None), custom(&plan))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("does not define") && error.contains("observed_lag_likelihood"),
        "{name}: {error}"
    );
}

#[test]
fn a_censored_record_fails_on_the_integer_threshold_check_for_discrete_branch_families() {
    // `binary` (bernoulli) and `count` (poisson) both gained a CDF (stage 8b/8c), but it is exact
    // only at an integer threshold; `row`'s `lloq = 0.5` fails that check, not a blanket rejection.
    for name in ["binary", "count"] {
        let (_, plan) = scenarios().into_iter().find(|(n, _)| *n == name).unwrap();
        let error = evaluate_custom_nll(&row(0.3, None, None), custom(&plan))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("log expression received a non-positive value"),
            "{name}: {error}"
        );
    }
}

#[test]
fn a_censored_record_is_scored_where_every_branch_family_has_a_continuous_cdf() {
    // `gauss` (normal) already had a CDF before issue #82 stage 8; only `observed_lag`'s own
    // blanket rejection (removed in stage 8e) was stopping it from being used. Normal has no
    // integer restriction, so `row`'s `lloq = 0.5` is scored, not rejected.
    let (_, plan) = scenarios()
        .into_iter()
        .find(|(n, _)| *n == "gauss")
        .unwrap();
    let value = evaluate_custom_nll(&row(0.3, None, None), custom(&plan)).unwrap();
    assert!(
        value.is_finite(),
        "gauss: expected a finite censored nll, got {value}"
    );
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
