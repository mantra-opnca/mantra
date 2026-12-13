//! Shared scenarios for the observed-lag likelihood checks (issue #82, stage 6): the four models, the
//! independent natural-scale oracle written by hand per scenario, and the sampler statistic. Used by
//! `tests/observed_lag_likelihood.rs` (assertions) and `mantra-fit`'s `observed_lag_evidence` example
//! (the README tables).

#![allow(dead_code)]

use mantra_engine::rng::KeyedRng;
use mantra_engine::simulate::{sample_observation_noise, sample_observation_noise_with_lag};
use mantra_engine::{Prediction, PredictionRecordState};
use mantra_model::{
    load_model_package, CompiledCustomLikelihood, DistributionFamily as F, ExecutableModelPlan,
    ResidualError,
};
use mantra_reference::distributions::reference_log_density;
use mantra_types::math;
use mantra_types::{ObservedLag, SubjectId};
use serde_json::{json, Value};
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------------------------

pub fn plan_with(
    likelihood: Value,
    residuals: &[(&str, f64, &str)],
) -> Result<ExecutableModelPlan, String> {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../../validation/custom_likelihood/fixtures/one_compartment_negative_binomial.model.json"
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

pub fn dist(family: &str, parameters: Value) -> Value {
    json!({"kind": "distribution", "family": family, "parameters": parameters})
}

pub fn pred_logit() -> Value {
    json!({"prediction": {"link": "logit"}})
}

pub fn pred_log() -> Value {
    json!({"prediction": {"link": "log"}})
}

pub fn term(source: &str, transform: &str, id: &str) -> Value {
    json!({"source": source, "transform": transform, "coefficient": {"residual": {"id": id}}})
}

pub const BETA: f64 = 0.9;
pub const G1: f64 = 0.6;
pub const G2: f64 = -0.4;
pub const RHO: f64 = 0.35;
pub const TAU: f64 = -0.2;
pub const SIG: f64 = 0.7;
pub const C1: f64 = -0.5;
pub const D2: f64 = 1.2;

pub fn binary_plan() -> ExecutableModelPlan {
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

pub fn ordinal_branch(eta: Value) -> Value {
    dist(
        "ordered_logistic",
        json!({"eta": eta, "c1": {"constant": {"value": C1}}, "d2": {"constant": {"value": D2}}}),
    )
}

pub fn ordinal_plan() -> ExecutableModelPlan {
    let lagged =
        |id: &str| json!({"lagged": {"link": "identity", "terms": [term("lag", "identity", id)]}});
    plan_with(
        json!({"kind": "observed_lag_likelihood",
               "initial": ordinal_branch(json!({"prediction": {}})),
               "transitions": [
                   {"from": 1.0, "to": ordinal_branch(json!({"prediction": {}}))},
                   {"from": 2.0, "to": ordinal_branch(lagged("G1"))},
                   {"from": 3.0, "to": ordinal_branch(lagged("G2"))}]}),
        &[("G1", G1, "real"), ("G2", G2, "real")],
    )
    .unwrap()
}

pub fn count_plan() -> ExecutableModelPlan {
    plan_with(
        json!({"kind": "observed_lag_likelihood",
               "initial": dist("poisson", json!({"lambda": pred_log()})),
               "otherwise": dist("poisson", json!({"lambda": {"lagged": {
                    "link": "log", "terms": [term("lag", "log1p", "RHO")]}}}))}),
        &[("RHO", RHO, "real")],
    )
    .unwrap()
}

pub fn gauss_plan() -> ExecutableModelPlan {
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

pub fn custom(plan: &ExecutableModelPlan) -> &CompiledCustomLikelihood {
    match plan.endpoint_residual(0) {
        ResidualError::Custom(custom) => custom,
        other => panic!("expected a custom likelihood, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------------------------
// The independent oracle: natural-scale parameters written out by hand per scenario
// ---------------------------------------------------------------------------------------------

pub fn expit(x: f64) -> f64 {
    1.0 / (1.0 + math::exp(-x))
}

/// `-ln p(y | pred, lag)` for `scenario`, with natural residual values `values`.
pub fn oracle_nll(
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
pub fn try_oracle_nll(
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
                Some(2.0) => 2.0 * values["G1"],
                Some(3.0) => 3.0 * values["G2"],
                _ => 0.0,
            };
            (F::OrderedLogistic, vec![pred + shift, C1, D2])
        }
        "count" => {
            let log_rate = match lag {
                Some(l) => pred + values["RHO"] * math::ln(1.0 + l.value),
                None => pred,
            };
            (F::Poisson, vec![math::exp(log_rate)])
        }
        "gauss" => {
            let mu = match lag {
                Some(l) => pred + values["RHO"] * l.value + values["TAU"] * math::ln(1.0 + l.dt),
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

pub fn values_of(scenario: &str) -> BTreeMap<&'static str, f64> {
    match scenario {
        "binary" => BTreeMap::from([("BETA", BETA)]),
        "ordinal" => BTreeMap::from([("G1", G1), ("G2", G2)]),
        "count" => BTreeMap::from([("RHO", RHO)]),
        _ => BTreeMap::from([("SIG", SIG), ("RHO", RHO), ("TAU", TAU)]),
    }
}

pub fn scenarios() -> Vec<(&'static str, ExecutableModelPlan)> {
    vec![
        ("binary", binary_plan()),
        ("ordinal", ordinal_plan()),
        ("count", count_plan()),
        ("gauss", gauss_plan()),
    ]
}

/// Lags each scenario is scored under: none, and each listed state (or a spread of values for the
/// open-ended lags).
pub fn lags_of(scenario: &str) -> Vec<Option<ObservedLag>> {
    let l = |value: f64, dt: f64| Some(ObservedLag { value, dt });
    match scenario {
        "binary" => vec![None, l(0.0, 1.0), l(1.0, 2.5)],
        "ordinal" => vec![None, l(1.0, 1.0), l(2.0, 1.0), l(3.0, 3.0)],
        "count" => vec![None, l(0.0, 1.0), l(3.0, 1.0), l(11.0, 4.0)],
        _ => vec![None, l(-1.3, 0.5), l(0.0, 2.0), l(2.2, 7.5)],
    }
}

pub fn outcomes_of(scenario: &str) -> Vec<f64> {
    match scenario {
        "binary" => vec![0.0, 1.0],
        "ordinal" => vec![1.0, 2.0, 3.0],
        "count" => vec![0.0, 1.0, 2.0, 5.0, 9.0],
        _ => vec![-2.0, -0.4, 0.3, 1.9],
    }
}

pub const PREDICTIONS: [f64; 4] = [-0.8, 0.0, 0.45, 1.3];

pub fn row(prediction: f64, y: Option<f64>, lag: Option<ObservedLag>) -> Prediction {
    Prediction {
        record_values: Default::default(),
        state: None,
        clocks: None,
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
        summary: None,
    }
}

/// `E[(d nll / d pred)^2 | pred, lag]` from the oracle: outcomes weighted by their oracle mass.
pub fn oracle_expected_score_squared(name: &str, pred: f64, lag: Option<ObservedLag>) -> f64 {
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
                w * step * math::exp(-oracle_nll(name, &values, pred, y, lag)) * score(y).powi(2)
            })
            .sum()
    } else {
        (0..=400)
            .filter_map(|y| {
                let y = f64::from(y);
                let mass = math::exp(-try_oracle_nll(name, &values, pred, y, lag)?);
                let plus = try_oracle_nll(name, &values, pred + h, y, lag)?;
                let minus = try_oracle_nll(name, &values, pred - h, y, lag)?;
                Some(mass * ((plus - minus) / (2.0 * h)).powi(2))
            })
            .sum()
    }
}

/// The `z` statistic of `sum(y_j - E[y_j | chain])` over a simulated chain, `~ N(0, 1)` when each
/// draw follows its conditional distribution. `lag_aware = false` draws every record without its
/// lag (the negative control).
pub fn binary_chain_z(lag_aware: bool, seed: u64) -> f64 {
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
