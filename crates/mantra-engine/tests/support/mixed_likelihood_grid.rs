//! Shared helpers for the mixture/inflation validation (issue #82, stage 5): named scenarios, the
//! independent natural-scale oracle they are checked against, and the derivative, normalisation and
//! sampler checks. Included by `tests/mixed_likelihood_library.rs` and by the evidence example, so both use
//! identical code.

#![allow(dead_code)]

use mantra_engine::rng::KeyedRng;
use mantra_engine::simulate::sample_observation_noise;
use mantra_model::distributions::mixed::build;
use mantra_model::{
    evaluate_likelihood_expression, evaluate_likelihood_expression_forward,
    DistributionFamily as F, DualNumber, GradingPolicy, HigherOrderDual, MixedComponent,
    MixedWeight, ObservationLikelihood, ParameterBinding, ParameterLink, PredictionTransform,
    ResidualError,
};
use mantra_reference::distributions::{
    reference_mixed_mean, reference_mixed_probability, ReferenceComponent,
};
use mantra_types::math;
use mantra_types::{CensoringLimits, SemanticId};
use std::collections::BTreeMap;

pub type Params = BTreeMap<SemanticId, f64>;
pub type Reference = Vec<(ReferenceComponent, f64)>;

/// Where the observation lives, for normalisation and sampling checks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sample {
    /// Non-negative integers.
    Discrete,
    /// The open unit interval plus atoms.
    Unit,
    /// The positive half line plus atoms.
    PositiveLine,
}

pub struct Scenario {
    pub name: &'static str,
    pub description: &'static str,
    pub components: Vec<MixedComponent>,
    pub params: Params,
    /// The prediction the endpoint's prediction-bound parameter(s) are evaluated at.
    pub prediction: f64,
    pub grid: Vec<f64>,
    pub sample: Sample,
    /// The atoms (point-mass values), whose mass is checked separately from the density.
    pub atoms: Vec<f64>,
    /// The oracle mixture at `(params, prediction)`: each component with its relative logit.
    pub reference: fn(&Params, f64) -> Reference,
    /// The residual coordinate the derivative check differentiates besides the prediction.
    pub wrt: &'static str,
}

pub fn pid(name: &str) -> SemanticId {
    SemanticId(format!("P_{name}"))
}

fn residual(name: &str) -> ParameterBinding {
    ParameterBinding::Residual { id: pid(name) }
}

fn predicted(link: ParameterLink) -> ParameterBinding {
    ParameterBinding::Prediction { link }
}

fn constant(value: f64) -> ParameterBinding {
    ParameterBinding::Constant { value }
}

fn distribution(
    family: F,
    parameters: &[(&str, ParameterBinding)],
    exclude: &[f64],
    weight: Option<MixedWeight>,
) -> MixedComponent {
    MixedComponent::Distribution {
        family,
        parameters: parameters
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()))
            .collect(),
        exclude: exclude.to_vec(),
        weight,
    }
}

fn atom(value: f64, weight: MixedWeight) -> MixedComponent {
    MixedComponent::PointMass {
        value,
        weight: Some(weight),
    }
}

fn logit_weight(name: &str) -> MixedWeight {
    MixedWeight::Residual { id: pid(name) }
}

fn params(pairs: &[(&str, f64)]) -> Params {
    pairs.iter().map(|(k, v)| (pid(k), *v)).collect()
}

fn dist_ref(family: F, params: Vec<f64>, exclude: &[f64]) -> ReferenceComponent {
    ReferenceComponent::Distribution {
        family,
        params,
        exclude: exclude.to_vec(),
    }
}

fn count_grid() -> Vec<f64> {
    (0..=16).map(f64::from).collect()
}

pub fn scenarios() -> Vec<Scenario> {
    vec![
        Scenario {
            name: "zero_inflated_poisson",
            description: "Poisson(lambda = exp(pred)) with a point mass at 0, weight logit_zero",
            components: vec![
                distribution(
                    F::Poisson,
                    &[("lambda", predicted(ParameterLink::Log))],
                    &[],
                    None,
                ),
                atom(0.0, logit_weight("logit_zero")),
            ],
            params: params(&[("logit_zero", -0.7)]),
            prediction: math::ln(3.2_f64),
            grid: count_grid(),
            sample: Sample::Discrete,
            atoms: vec![0.0],
            reference: |p, pred| {
                vec![
                    (dist_ref(F::Poisson, vec![math::exp(pred)], &[]), 0.0),
                    (ReferenceComponent::PointMass(0.0), p[&pid("logit_zero")]),
                ]
            },
            wrt: "logit_zero",
        },
        Scenario {
            name: "zero_inflated_negative_binomial",
            description: "NegBinomial2(mu = exp(pred), phi) with a point mass at 0",
            components: vec![
                distribution(
                    F::NegBinomial2,
                    &[
                        ("mu", predicted(ParameterLink::Log)),
                        ("phi", residual("phi")),
                    ],
                    &[],
                    None,
                ),
                atom(0.0, logit_weight("logit_zero")),
            ],
            params: params(&[("phi", 4.0), ("logit_zero", -0.4)]),
            prediction: math::ln(5.0_f64),
            grid: count_grid(),
            sample: Sample::Discrete,
            atoms: vec![0.0],
            reference: |p, pred| {
                vec![
                    (
                        dist_ref(F::NegBinomial2, vec![math::exp(pred), p[&pid("phi")]], &[]),
                        0.0,
                    ),
                    (ReferenceComponent::PointMass(0.0), p[&pid("logit_zero")]),
                ]
            },
            wrt: "phi",
        },
        Scenario {
            name: "hurdle_poisson",
            description: "Poisson with 0 excluded and renormalised, beside a point mass at 0",
            components: vec![
                distribution(
                    F::Poisson,
                    &[("lambda", predicted(ParameterLink::Log))],
                    &[0.0],
                    None,
                ),
                atom(0.0, logit_weight("logit_zero")),
            ],
            params: params(&[("logit_zero", 0.3)]),
            prediction: math::ln(2.4_f64),
            grid: count_grid(),
            sample: Sample::Discrete,
            atoms: vec![0.0],
            reference: |p, pred| {
                vec![
                    (dist_ref(F::Poisson, vec![math::exp(pred)], &[0.0]), 0.0),
                    (ReferenceComponent::PointMass(0.0), p[&pid("logit_zero")]),
                ]
            },
            wrt: "logit_zero",
        },
        Scenario {
            name: "zero_one_inflated_beta",
            description: "BetaProportion(mu = expit(pred), kappa) with point masses at 0 and 1",
            components: vec![
                distribution(
                    F::BetaProportion,
                    &[
                        ("mu", predicted(ParameterLink::Logit)),
                        ("kappa", residual("kappa")),
                    ],
                    &[],
                    None,
                ),
                atom(0.0, logit_weight("logit_zero")),
                atom(1.0, logit_weight("logit_one")),
            ],
            params: params(&[("kappa", 6.0), ("logit_zero", -1.2), ("logit_one", -0.5)]),
            prediction: math::ln(0.4_f64 / 0.6),
            grid: vec![0.0, 0.05, 0.2, 0.4, 0.55, 0.8, 0.95, 1.0],
            sample: Sample::Unit,
            atoms: vec![0.0, 1.0],
            reference: |p, pred| {
                let mu = 1.0 / (1.0 + math::exp(-pred));
                vec![
                    (
                        dist_ref(F::BetaProportion, vec![mu, p[&pid("kappa")]], &[]),
                        0.0,
                    ),
                    (ReferenceComponent::PointMass(0.0), p[&pid("logit_zero")]),
                    (ReferenceComponent::PointMass(1.0), p[&pid("logit_one")]),
                ]
            },
            wrt: "logit_one",
        },
        Scenario {
            name: "zero_inflated_beta_singular",
            description: "BetaProportion(mu = expit(pred), kappa) with alpha < 1 (density singular at 0) and a point mass at 0",
            components: vec![
                distribution(
                    F::BetaProportion,
                    &[
                        ("mu", predicted(ParameterLink::Logit)),
                        ("kappa", residual("kappa")),
                    ],
                    &[],
                    None,
                ),
                atom(0.0, logit_weight("logit_zero")),
            ],
            params: params(&[("kappa", 6.0), ("logit_zero", -0.6)]),
            prediction: math::ln(0.1_f64 / 0.9),
            grid: vec![0.0, 0.001, 0.02, 0.1, 0.3, 0.7, 0.95],
            sample: Sample::Unit,
            atoms: vec![0.0],
            reference: |p, pred| {
                let mu = 1.0 / (1.0 + math::exp(-pred));
                vec![
                    (dist_ref(F::BetaProportion, vec![mu, p[&pid("kappa")]], &[]), 0.0),
                    (ReferenceComponent::PointMass(0.0), p[&pid("logit_zero")]),
                ]
            },
            wrt: "kappa",
        },
        Scenario {
            name: "cub",
            description:
                "CUB: ShiftedBinomial(n = 4, theta = expit(pred)) beside DiscreteUniform(1, 5)",
            components: vec![
                distribution(
                    F::ShiftedBinomial,
                    &[
                        ("n", constant(4.0)),
                        ("theta", predicted(ParameterLink::Logit)),
                    ],
                    &[],
                    None,
                ),
                distribution(
                    F::DiscreteUniform,
                    &[("lower", constant(1.0)), ("upper", constant(5.0))],
                    &[],
                    Some(logit_weight("logit_uniform")),
                ),
            ],
            params: params(&[("logit_uniform", -0.9)]),
            prediction: math::ln(0.3_f64 / 0.7),
            grid: (1..=5).map(f64::from).collect(),
            sample: Sample::Discrete,
            atoms: vec![],
            reference: |p, pred| {
                let theta = 1.0 / (1.0 + math::exp(-pred));
                vec![
                    (dist_ref(F::ShiftedBinomial, vec![4.0, theta], &[]), 0.0),
                    (
                        dist_ref(F::DiscreteUniform, vec![1.0, 5.0], &[]),
                        p[&pid("logit_uniform")],
                    ),
                ]
            },
            wrt: "logit_uniform",
        },
        Scenario {
            name: "inflation_rising_with_prediction",
            description: "Poisson(lambda = exp(pred)) with a zero mass whose logit is a + b * pred",
            components: vec![
                distribution(
                    F::Poisson,
                    &[("lambda", predicted(ParameterLink::Log))],
                    &[],
                    None,
                ),
                atom(
                    0.0,
                    MixedWeight::LinearInPrediction {
                        intercept: pid("a"),
                        slope: pid("b"),
                        transform: PredictionTransform::Identity,
                    },
                ),
            ],
            params: params(&[("a", -1.0), ("b", 0.4)]),
            prediction: math::ln(3.0_f64),
            grid: count_grid(),
            sample: Sample::Discrete,
            atoms: vec![0.0],
            reference: |p, pred| {
                vec![
                    (dist_ref(F::Poisson, vec![math::exp(pred)], &[]), 0.0),
                    (
                        ReferenceComponent::PointMass(0.0),
                        p[&pid("a")] + p[&pid("b")] * pred,
                    ),
                ]
            },
            wrt: "b",
        },
        Scenario {
            name: "inflation_log_prediction",
            description: "Poisson(lambda = pred) with a zero mass whose logit is a + b * ln(pred)",
            components: vec![
                distribution(
                    F::Poisson,
                    &[("lambda", predicted(ParameterLink::Identity))],
                    &[],
                    None,
                ),
                atom(
                    0.0,
                    MixedWeight::LinearInPrediction {
                        intercept: pid("a"),
                        slope: pid("b"),
                        transform: PredictionTransform::Log,
                    },
                ),
            ],
            params: params(&[("a", 0.5), ("b", -0.9)]),
            prediction: 3.5,
            grid: count_grid(),
            sample: Sample::Discrete,
            atoms: vec![0.0],
            reference: |p, pred| {
                vec![
                    (dist_ref(F::Poisson, vec![pred], &[]), 0.0),
                    (
                        ReferenceComponent::PointMass(0.0),
                        p[&pid("a")] + p[&pid("b")] * math::ln(pred),
                    ),
                ]
            },
            wrt: "a",
        },
        Scenario {
            name: "zero_inflated_lognormal",
            description:
                "Lognormal(mu = pred, sigma) with a point mass at 0 (continuous plus atom)",
            components: vec![
                distribution(
                    F::Lognormal,
                    &[
                        ("mu", predicted(ParameterLink::Identity)),
                        ("sigma", residual("sigma")),
                    ],
                    &[],
                    None,
                ),
                atom(0.0, logit_weight("logit_zero")),
            ],
            params: params(&[("sigma", 0.6), ("logit_zero", -0.8)]),
            prediction: 0.2,
            grid: vec![0.0, 0.15, 0.4, 0.9, 1.5, 3.0, 7.0],
            sample: Sample::PositiveLine,
            atoms: vec![0.0],
            reference: |p, pred| {
                vec![
                    (
                        dist_ref(F::Lognormal, vec![pred, p[&pid("sigma")]], &[]),
                        0.0,
                    ),
                    (ReferenceComponent::PointMass(0.0), p[&pid("logit_zero")]),
                ]
            },
            wrt: "sigma",
        },
    ]
}

pub fn likelihood(scenario: &Scenario) -> ObservationLikelihood {
    ObservationLikelihood::MixedLikelihood {
        components: scenario.components.clone(),
    }
}

pub fn compile(scenario: &Scenario, params: &Params) -> ResidualError {
    mantra_model::resolve_likelihood(&likelihood(scenario), params).unwrap()
}

pub fn rel(actual: f64, expected: f64) -> f64 {
    (actual - expected).abs() / expected.abs().max(1.0)
}

fn eval(
    expression: &mantra_model::Expression,
    scenario: &Scenario,
    observation: f64,
) -> mantra_types::Result<f64> {
    evaluate_likelihood_expression(
        expression,
        &BTreeMap::new(),
        &scenario.params,
        scenario.prediction,
        Some(observation),
        CensoringLimits::NONE,
    )
}

/// Largest relative error of the production nll against `-ln` of the oracle probability over the
/// scenario's grid, and of the expected observation against the oracle mean.
pub fn oracle_errors(scenario: &Scenario) -> (f64, f64) {
    let built = build(&scenario.components).unwrap().built;
    let reference = (scenario.reference)(&scenario.params, scenario.prediction);
    let mut nll_error = 0.0_f64;
    for &y in &scenario.grid {
        let production = eval(&built.observed_nll, scenario, y).unwrap();
        let oracle = -math::ln(reference_mixed_probability(&reference, y).unwrap());
        nll_error = nll_error.max(rel(production, oracle));
    }
    let mean = eval(built.expected_observation.as_ref().unwrap(), scenario, 0.0).unwrap();
    let mean_error = rel(mean, reference_mixed_mean(&reference).unwrap());
    (nll_error, mean_error)
}

/// `|total probability - 1|` of the production expression: a sum over `0..=400` for counts, and
/// for continuous-plus-atom mixtures the atoms' masses plus a quadrature of the density between
/// them (after a smoothing change of variable).
pub fn normalisation_residual(scenario: &Scenario) -> f64 {
    let built = build(&scenario.components).unwrap().built;
    let mass = |y: f64| -> f64 {
        eval(&built.observed_nll, scenario, y)
            .map(|nll| math::exp(-nll))
            .unwrap_or(0.0)
    };
    let total = match scenario.sample {
        Sample::Discrete => (0..=400).map(|k| mass(f64::from(k))).sum::<f64>(),
        Sample::Unit | Sample::PositiveLine => {
            let atoms: f64 = scenario.atoms.iter().map(|&a| mass(a)).sum();
            let step = 0.005;
            let mut u: f64 = -40.0 + step / 2.0;
            let mut integral = 0.0;
            while u <= 40.0 {
                let (x, jacobian) = if scenario.sample == Sample::Unit {
                    let x = 1.0 / (1.0 + math::exp(-u));
                    (x, x * (1.0 - x))
                } else {
                    (math::exp(u), math::exp(u))
                };
                let value = mass(x) * jacobian;
                if value.is_finite() {
                    integral += value * step;
                }
                u += step;
            }
            atoms + integral
        }
    };
    (total - 1.0).abs()
}

/// Largest relative error of the AD value and derivatives (orders 0-4) against Richardson
/// stencils of the oracle, differentiating with respect to the prediction (`wrt = None`) or a named
/// residual coordinate.
pub fn ad_errors(scenario: &Scenario, wrt: Option<&str>) -> [f64; 5] {
    let built = build(&scenario.components).unwrap().built;
    let x0 = match wrt {
        None => scenario.prediction,
        Some(name) => scenario.params[&pid(name)],
    };
    let mut constants: BTreeMap<SemanticId, HigherOrderDual> = scenario
        .params
        .iter()
        .map(|(k, v)| (k.clone(), HigherOrderDual::constant(*v, 1)))
        .collect();
    let mut prediction = HigherOrderDual::constant(scenario.prediction, 1);
    let seeded = HigherOrderDual::seeded_coordinate_through_order(
        x0,
        1,
        4,
        1,
        GradingPolicy::Dense,
        0,
        [1.0, 0.0, 0.0, 0.0],
        None,
    );
    match wrt {
        None => prediction = seeded,
        Some(name) => {
            constants.insert(pid(name), seeded);
        }
    }
    let mut worst = [0.0_f64; 5];
    for &y in scenario.grid.iter().step_by(2) {
        let dual = evaluate_likelihood_expression_forward(
            &built.observed_nll,
            &BTreeMap::new(),
            &constants,
            &prediction,
            Some(y),
            CensoringLimits::NONE,
        )
        .unwrap();
        let f = |x: f64| -> f64 {
            let mut p = scenario.params.clone();
            let mut pred = scenario.prediction;
            match wrt {
                None => pred = x,
                Some(name) => {
                    p.insert(pid(name), x);
                }
            }
            -math::ln(reference_mixed_probability(&(scenario.reference)(&p, pred), y).unwrap())
        };
        let stencils = |h: f64| {
            let (f0, fp1, fm1, fp2, fm2) = (
                f(x0),
                f(x0 + h),
                f(x0 - h),
                f(x0 + 2.0 * h),
                f(x0 - 2.0 * h),
            );
            [
                f0,
                (fp1 - fm1) / (2.0 * h),
                (fp1 - 2.0 * f0 + fm1) / (h * h),
                (fp2 - 2.0 * fp1 + 2.0 * fm1 - fm2) / (2.0 * h.powi(3)),
                (fp2 - 4.0 * fp1 + 6.0 * f0 - 4.0 * fm1 + fm2) / h.powi(4),
            ]
        };
        let (coarse, fine) = (stencils(0.02), stencils(0.01));
        let ad = [
            dual.value,
            dual.d1[0],
            dual.d2[0][0],
            dual.d3[[0, 0, 0]],
            dual.d4[[0, 0, 0, 0]],
        ];
        for k in 0..5 {
            let oracle = if k == 0 {
                fine[0]
            } else {
                (4.0 * fine[k] - coarse[k]) / 3.0
            };
            worst[k] = worst[k].max(rel(ad[k], oracle));
        }
    }
    worst
}

/// One sampler goodness-of-fit result.
pub struct SamplerCheck {
    pub statistic_name: &'static str,
    pub statistic: f64,
    pub limit: f64,
}

/// `n` draws from the compiled mixture through the production simulation path, tested against the
/// oracle for `oracle_params`: chi-square against the exact pmf for counts (cells under 5 expected
/// merged); for continuous-plus-atom mixtures the largest standardised deviation of the atom
/// fractions from their oracle masses and of the sample mean from the oracle mean.
pub fn sampler_check(scenario: &Scenario, sampler_params: &Params, n: usize) -> SamplerCheck {
    let residual = compile(scenario, sampler_params);
    let mut rng = KeyedRng::new(29, Some("mixed_likelihood"), 0, "S", scenario.name);
    let draws: Vec<f64> = (0..n)
        .map(|_| sample_observation_noise(&residual, scenario.prediction, &mut rng).unwrap())
        .collect();
    let reference = (scenario.reference)(&scenario.params, scenario.prediction);
    if scenario.sample == Sample::Discrete {
        let nf = n as f64;
        let upper = 200_usize;
        let mut observed = vec![0.0; upper + 1];
        for &d in &draws {
            observed[(d as usize).min(upper)] += 1.0;
        }
        let (mut cells, mut o_acc, mut e_acc) = (Vec::new(), 0.0, 0.0);
        for (k, &o) in observed.iter().enumerate() {
            let e = reference_mixed_probability(&reference, k as f64)
                .map(|p| nf * p)
                .unwrap_or(0.0);
            o_acc += o;
            e_acc += e;
            if e_acc >= 5.0 {
                cells.push((o_acc, e_acc));
                (o_acc, e_acc) = (0.0, 0.0);
            }
        }
        if let Some(last) = cells.last_mut() {
            last.0 += o_acc;
            last.1 += e_acc;
        }
        let statistic: f64 = cells.iter().map(|(o, e)| (o - e).powi(2) / e).sum();
        let df = (cells.len() - 1) as f64;
        SamplerCheck {
            statistic_name: "chi-square / (df + 6 sqrt(2 df))",
            statistic: statistic / (df + 6.0 * (2.0 * df).sqrt()),
            limit: 1.0,
        }
    } else {
        let nf = n as f64;
        let mut worst = 0.0_f64;
        for &a in &scenario.atoms {
            let p = reference_mixed_probability(&reference, a).unwrap();
            let fraction = draws.iter().filter(|&&d| d == a).count() as f64 / nf;
            worst = worst.max((fraction - p).abs() / (p * (1.0 - p) / nf).sqrt());
        }
        let mean = draws.iter().sum::<f64>() / nf;
        let variance = draws.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (nf - 1.0);
        let oracle_mean = reference_mixed_mean(&reference).unwrap();
        worst = worst.max((mean - oracle_mean).abs() / (variance / nf).sqrt());
        SamplerCheck {
            statistic_name: "max |z| of atom fractions and mean",
            statistic: worst,
            limit: 5.0,
        }
    }
}

/// The mixing weights at `params`, from the compiled likelihood.
pub fn weights(scenario: &Scenario, params: &Params) -> Vec<f64> {
    match compile(scenario, params) {
        ResidualError::Custom(custom) => custom.mixed_weights(scenario.prediction).unwrap(),
        _ => unreachable!(),
    }
}

/// The oracle's `E[(d nll / d pred)^2]`: the central-difference score of the natural-scale oracle
/// probability, weighted by that probability, summed over counts (0..=400) or, for a
/// continuous-plus-atom mixture, summed over the atoms and integrated (trapezoid after a smoothing
/// change of variable) elsewhere.
pub fn oracle_expected_score_squared(scenario: &Scenario) -> f64 {
    oracle_expected_score_squared_at(scenario, scenario.prediction)
}

/// [`oracle_expected_score_squared`] at an arbitrary `prediction`.
pub fn oracle_expected_score_squared_at(scenario: &Scenario, prediction: f64) -> f64 {
    let h = 1e-5;
    let at = |y: f64, pred: f64| {
        reference_mixed_probability(&(scenario.reference)(&scenario.params, pred), y)
    };
    let term = |y: f64| -> f64 {
        let (Ok(p), Ok(up), Ok(down)) = (
            at(y, prediction),
            at(y, prediction + h),
            at(y, prediction - h),
        ) else {
            return 0.0;
        };
        let score = -(math::ln(up) - math::ln(down)) / (2.0 * h);
        p * score * score
    };
    match scenario.sample {
        Sample::Discrete => (0..=400).map(|k| term(f64::from(k))).sum(),
        Sample::Unit | Sample::PositiveLine => {
            let atoms: f64 = scenario.atoms.iter().map(|&a| term(a)).sum();
            let step = 0.02;
            let mut u: f64 = -80.0 + step / 2.0;
            let mut integral = 0.0;
            while u <= 80.0 {
                let (x, jacobian) = if scenario.sample == Sample::Unit {
                    let x = 1.0 / (1.0 + math::exp(-u));
                    (x, x * (1.0 - x))
                } else {
                    (math::exp(u), math::exp(u))
                };
                let value = term(x) * jacobian;
                if value.is_finite() {
                    integral += value * step;
                }
                u += step;
            }
            atoms + integral
        }
    }
}

/// The production Fisher weight of the compiled mixture at the scenario's prediction.
pub fn production_fisher_weight(scenario: &Scenario) -> f64 {
    production_fisher_weight_at(scenario, scenario.prediction)
}

/// [`production_fisher_weight`] at an arbitrary `prediction`.
pub fn production_fisher_weight_at(scenario: &Scenario, prediction: f64) -> f64 {
    compile(scenario, &scenario.params).fisher_weight(prediction, None)
}

pub const SCIPY_GRID: &str =
    include_str!("../../../../validation/mixed_likelihoods/fixtures/scipy_grid.json");

/// The committed scipy mixture grid: `(scenario name, observations, ln probability, mean)`.
pub fn scipy_cases() -> Vec<(String, Vec<f64>, Vec<f64>, f64)> {
    let doc: serde_json::Value = serde_json::from_str(SCIPY_GRID).unwrap();
    let floats = |v: &serde_json::Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            (
                c["scenario"].as_str().unwrap().to_string(),
                floats(&c["y"]),
                floats(&c["logp"]),
                c["mean"].as_f64().unwrap(),
            )
        })
        .collect()
}

/// Largest relative error of the production nll and mean against scipy for `scenario`.
pub fn scipy_errors(scenario: &Scenario, y: &[f64], logp: &[f64], mean: f64) -> (f64, f64) {
    let built = build(&scenario.components).unwrap().built;
    let mut nll_error = 0.0_f64;
    for (&y, &logp) in y.iter().zip(logp) {
        let production = eval(&built.observed_nll, scenario, y).unwrap();
        nll_error = nll_error.max(rel(production, -logp));
    }
    let production_mean =
        eval(built.expected_observation.as_ref().unwrap(), scenario, 0.0).unwrap();
    (nll_error, rel(production_mean, mean))
}

/// The production probability (mass, or density beside an atom's mass) at `y`.
pub fn production_probability(scenario: &Scenario, y: f64) -> f64 {
    let built = build(&scenario.components).unwrap().built;
    eval(&built.observed_nll, scenario, y)
        .map(|nll| math::exp(-nll))
        .unwrap_or(0.0)
}

/// `n` draws through the production simulation path with the residual parameters `params`.
pub fn sampler_draws(scenario: &Scenario, params: &Params, n: usize) -> Vec<f64> {
    let residual = compile(scenario, params);
    let mut rng = KeyedRng::new(29, Some("mixed_likelihood"), 0, "S", scenario.name);
    (0..n)
        .map(|_| sample_observation_noise(&residual, scenario.prediction, &mut rng).unwrap())
        .collect()
}

/// The oracle probability at `y` (natural scale), or 0 outside the support.
pub fn oracle_probability(scenario: &Scenario, y: f64) -> f64 {
    reference_mixed_probability(
        &(scenario.reference)(&scenario.params, scenario.prediction),
        y,
    )
    .unwrap_or(0.0)
}
