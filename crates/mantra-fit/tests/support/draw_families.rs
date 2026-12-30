//! Issue #308's fixtures for the record families the M-step over draws was not shown on: a
//! one-compartment IV bolus with one random effect, on clearance, whose concentration drives a
//! count, a category, an event time, a mixture with a point mass or a lagged record.
//!
//! Nothing here is production's: every record is drawn by hand and scored from its family's
//! definition, each subject's marginal is `record_families`' fixed Simpson rule under the standard
//! normal, and the reference estimate is a damped Newton search on that marginal's central
//! differences, over the production chart `[ln CL, ln V, (residual,) ln omega_sd]`.

#![allow(dead_code)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_model::{load_model_package, ExecutableModelPlan};
use mantra_reference::agq::fd_gradient_hessian;
use mantra_reference::likelihood::{reference_ln_gamma, reference_normal_cdf};
use mantra_types::math::{exp, ln};
use serde_json::{json, Value};

use crate::record_families::{invert, shifted_expectation, ReferenceFit, Stream};

/// A residual parameter: its value at the truth and at the start, on a positive (log chart) or a
/// real (identity chart) domain.
#[derive(Debug, Clone, Copy)]
pub struct Extra {
    pub truth: f64,
    pub start: f64,
    pub positive: bool,
}

/// One family's fixture. `draw` and `nll` read the concentration, the previous record's value in
/// the subject (`None` at the first) and the residual parameter.
pub struct Case {
    pub key: &'static str,
    pub likelihood: fn() -> Value,
    pub dose: f64,
    pub times: &'static [f64],
    pub subjects: usize,
    pub extra: Option<Extra>,
    pub draw: fn(&mut Stream, f64, Option<f64>, f64) -> f64,
    pub nll: fn(f64, f64, Option<f64>, f64) -> f64,
}

/// The case whose records are censored in all three directions.
pub const CENSORED: &str = "censored_normal";

const V: f64 = 10.0;
const CL: f64 = 2.0;
const OMEGA: f64 = 0.25;
const TIMES: &[f64] = &[0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0];
const DENSE: &[f64] = &[
    0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 14.0, 16.0,
];

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + exp(-x))
}

/// `ln(1 + e^x)`.
fn softplus(x: f64) -> f64 {
    x.max(0.0) + ln(1.0 + exp(-x.abs()))
}

fn ln_choose(n: f64, k: f64) -> f64 {
    reference_ln_gamma(n + 1.0) - reference_ln_gamma(k + 1.0) - reference_ln_gamma(n - k + 1.0)
}

fn bernoulli(stream: &mut Stream, p: f64) -> f64 {
    f64::from(u8::from(stream.uniform() < p))
}

fn poisson_nll(y: f64, rate: f64) -> f64 {
    rate - y * ln(rate) + reference_ln_gamma(y + 1.0)
}

/// A negative binomial of mean `mu` and size `r`.
fn negative_binomial_nll(y: f64, mu: f64, r: f64) -> f64 {
    reference_ln_gamma(r) + reference_ln_gamma(y + 1.0)
        - reference_ln_gamma(y + r)
        - r * ln(r / (r + mu))
        - y * ln(mu / (r + mu))
}

/// A gamma of integer shape and unit mean.
fn unit_gamma(stream: &mut Stream, shape: usize) -> f64 {
    -(0..shape).map(|_| ln(stream.uniform())).sum::<f64>() / shape as f64
}

fn ln_beta(a: f64, b: f64) -> f64 {
    reference_ln_gamma(a) + reference_ln_gamma(b) - reference_ln_gamma(a + b)
}

/// The cumulative logits' cutpoints of the ordered fixture.
const CUTPOINTS: [f64; 3] = [0.5, 1.7, 3.2];

pub fn cases() -> Vec<Case> {
    let library = |key, likelihood, dose, subjects, extra, draw, nll| Case {
        key,
        likelihood,
        dose,
        times: TIMES,
        subjects,
        extra,
        draw,
        nll,
    };
    let positive = |truth, start| {
        Some(Extra {
            truth,
            start,
            positive: true,
        })
    };
    let real = |truth, start| {
        Some(Extra {
            truth,
            start,
            positive: false,
        })
    };
    vec![
        // `Var = mu + alpha mu^2`: size `1 / alpha`.
        library(
            "negative_binomial",
            || json!({"kind": "negative_binomial", "alpha": "EXTRA"}),
            100.0,
            80,
            positive(0.25, 0.5),
            |s, c, _, alpha| {
                let shape = (1.0 / alpha).round() as usize;
                let rate = c * unit_gamma(s, shape);
                s.poisson(rate)
            },
            |y, c, _, alpha| negative_binomial_nll(y, c, 1.0 / alpha),
        ),
        Case {
            times: DENSE,
            ..library(
                "bernoulli_logit",
                || json!({"kind": "bernoulli_logit"}),
                50.0,
                200,
                None,
                |s, c, _, _| bernoulli(s, expit(c)),
                |y, c, _, _| softplus(c) - y * c,
            )
        },
        // Repeated waiting times, each exponential with the concentration at its record as rate.
        library(
            "exponential_tte",
            || json!({"kind": "exponential_tte"}),
            50.0,
            80,
            None,
            |s, c, _, _| -ln(s.uniform()) / c,
            |y, c, _, _| c * y - ln(c),
        ),
        library(
            "neg_binomial_2",
            || {
                json!({"kind": "distribution", "family": "neg_binomial_2", "parameters": {
                "mu": {"prediction": {}}, "phi": {"residual": {"id": "EXTRA"}}}})
            },
            100.0,
            80,
            positive(4.0, 2.0),
            |s, c, _, phi| {
                let rate = c * unit_gamma(s, phi.round() as usize);
                s.poisson(rate)
            },
            |y, c, _, phi| negative_binomial_nll(y, c, phi),
        ),
        library(
            "binomial",
            || {
                json!({"kind": "distribution", "family": "binomial", "parameters": {
                "n": {"constant": {"value": 12.0}}, "theta": {"prediction": {"link": "logit"}}}})
            },
            40.0,
            100,
            None,
            |s, c, _, _| (0..12).map(|_| bernoulli(s, expit(c))).sum(),
            |y, c, _, _| 12.0 * softplus(c) - y * c - ln_choose(12.0, y),
        ),
        Case {
            times: DENSE,
            ..library(
                "bernoulli",
                || {
                    json!({"kind": "distribution", "family": "bernoulli", "parameters": {
                    "theta": {"prediction": {"link": "logit"}}}})
                },
                50.0,
                200,
                None,
                |s, c, _, _| bernoulli(s, expit(c)),
                |y, c, _, _| softplus(c) - y * c,
            )
        },
        // `alpha` is the concentration, `beta` the residual parameter.
        library(
            "beta_binomial",
            || {
                json!({"kind": "distribution", "family": "beta_binomial", "parameters": {
                "n": {"constant": {"value": 12.0}}, "alpha": {"prediction": {}},
                "beta": {"residual": {"id": "EXTRA"}}}})
            },
            60.0,
            100,
            positive(2.0, 3.0),
            |s, a, _, b| {
                // By inversion of the mass function itself, whose sum is one.
                let u = s.uniform();
                let mut total = 0.0;
                for y in 0..=12 {
                    let y = f64::from(y);
                    total += exp(ln_choose(12.0, y) + ln_beta(y + a, 12.0 - y + b) - ln_beta(a, b));
                    if u < total {
                        return y;
                    }
                }
                12.0
            },
            |y, a, _, b| ln_beta(a, b) - ln_choose(12.0, y) - ln_beta(y + a, 12.0 - y + b),
        ),
        Case {
            times: DENSE,
            ..library(
                "geometric",
                || {
                    json!({"kind": "distribution", "family": "geometric", "parameters": {
                    "p": {"prediction": {"link": "logit"}}}})
                },
                50.0,
                150,
                None,
                |s, c, _, _| {
                    let mut failures = 0.0;
                    while bernoulli(s, expit(c)) == 0.0 {
                        failures += 1.0;
                    }
                    failures
                },
                |y, c, _, _| softplus(-c) + y * softplus(c),
            )
        },
        library(
            "shifted_binomial",
            || {
                json!({"kind": "distribution", "family": "shifted_binomial", "parameters": {
                "n": {"constant": {"value": 12.0}}, "theta": {"prediction": {"link": "logit"}}}})
            },
            40.0,
            100,
            None,
            |s, c, _, _| 1.0 + (0..12).map(|_| bernoulli(s, expit(c))).sum::<f64>(),
            |y, c, _, _| 12.0 * softplus(c) - (y - 1.0) * c - ln_choose(12.0, y - 1.0),
        ),
        Case {
            times: DENSE,
            ..library(
                "ordered_logistic",
                || {
                    json!({"kind": "distribution", "family": "ordered_logistic", "parameters": {
                    "eta": {"prediction": {}}, "c1": {"constant": {"value": CUTPOINTS[0]}},
                    "d2": {"constant": {"value": CUTPOINTS[1] - CUTPOINTS[0]}},
                    "d3": {"constant": {"value": CUTPOINTS[2] - CUTPOINTS[1]}}}})
                },
                50.0,
                100,
                None,
                |s, c, _, _| {
                    let u = s.uniform();
                    1.0 + CUTPOINTS.iter().filter(|k| u < expit(c - **k)).count() as f64
                },
                |y, c, _, _| {
                    // `P(Y > k) = expit(eta - c_k)`.
                    let above = |k: usize| match k {
                        0 => 1.0,
                        k if k > CUTPOINTS.len() => 0.0,
                        k => expit(c - CUTPOINTS[k - 1]),
                    };
                    -ln(above(y as usize - 1) - above(y as usize))
                },
            )
        },
        // A Poisson count with a point mass at zero, the mass on the logit scale.
        library(
            "zero_inflated_poisson",
            || {
                json!({"kind": "mixed_likelihood", "components": [
                {"kind": "distribution", "family": "poisson",
                 "parameters": {"lambda": {"prediction": {}}}},
                {"kind": "point_mass", "value": 0.0, "weight": {"residual": {"id": "EXTRA"}}}]})
            },
            80.0,
            100,
            real(-1.0, -0.3),
            |s, c, _, weight| {
                if s.uniform() < expit(weight) {
                    0.0
                } else {
                    s.poisson(c)
                }
            },
            |y, c, _, weight| {
                let count = (1.0 - expit(weight)) * exp(-poisson_nll(y, c));
                -ln(count + if y == 0.0 { expit(weight) } else { 0.0 })
            },
        ),
        // A normal record reported as below, above or between limits where it falls there.
        library(
            CENSORED,
            || {
                json!({"kind": "distribution", "family": "normal", "parameters": {
                "mu": {"prediction": {}}, "sigma": {"residual": {"id": "EXTRA"}}}})
            },
            100.0,
            80,
            positive(0.6, 1.0),
            |s, c, _, sigma| c + sigma * s.normal(),
            |y, c, _, sigma| {
                let below = |limit: f64| reference_normal_cdf((limit - c) / sigma);
                match limits(y) {
                    None => {
                        let z = (y - c) / sigma;
                        0.5 * z * z + ln(sigma) + 0.5 * ln(2.0 * std::f64::consts::PI)
                    }
                    Some((Some(lower), None)) => -ln(below(lower)),
                    Some((None, Some(upper))) => -ln(reference_normal_cdf((c - upper) / sigma)),
                    Some((Some(lower), Some(upper))) if lower > c => {
                        -ln(reference_normal_cdf((c - lower) / sigma)
                            - reference_normal_cdf((c - upper) / sigma))
                    }
                    Some((Some(lower), Some(upper))) => -ln(below(upper) - below(lower)),
                    Some((None, None)) => unreachable!(),
                }
            },
        ),
        // A binary Markov record: 1 with logit the concentration, plus `EXTRA` after a 1 (a
        // `lagged` binding adds its terms to the prediction).
        Case {
            times: DENSE,
            ..library(
                "binary_markov",
                || {
                    json!({"kind": "observed_lag_likelihood",
                    "initial": {"kind": "distribution", "family": "bernoulli", "parameters":
                        {"theta": {"prediction": {"link": "logit"}}}},
                    "transitions": [
                        {"from": 0.0, "to": {"kind": "distribution", "family": "bernoulli",
                            "parameters": {"theta": {"prediction": {"link": "logit"}}}}},
                        {"from": 1.0, "to": {"kind": "distribution", "family": "bernoulli",
                            "parameters": {"theta": {"lagged": {"link": "logit", "terms": [
                                {"source": "lag", "coefficient": {"residual": {"id": "EXTRA"}}}
                            ]}}}}}]})
                },
                50.0,
                250,
                real(-0.8, 0.0),
                |s, c, previous, beta| {
                    let logit = c + if previous == Some(1.0) { beta } else { 0.0 };
                    bernoulli(s, expit(logit))
                },
                |y, c, previous, beta| {
                    let logit = c + if previous == Some(1.0) { beta } else { 0.0 };
                    softplus(logit) - y * logit
                },
            )
        },
    ]
}

/// What the censored case records of a value: the value itself, or the limits it fell outside or
/// between.
fn limits(y: f64) -> Option<(Option<f64>, Option<f64>)> {
    match y {
        y if y < 2.0 => Some((Some(2.0), None)),
        y if y > 7.5 => Some((None, Some(7.5))),
        y if (3.0..4.5).contains(&y) => Some((Some(3.0), Some(4.5))),
        _ => None,
    }
}

/// `CL`, `V`, the residual parameter and the variance of `ETA_CL`.
#[derive(Debug, Clone, Copy)]
pub struct Point {
    pub cl: f64,
    pub v: f64,
    pub extra: f64,
    pub omega: f64,
}

impl Case {
    pub fn truth(&self) -> Point {
        Point {
            cl: CL,
            v: V,
            extra: self.extra.map_or(0.0, |e| e.truth),
            omega: OMEGA,
        }
    }

    /// The fits' start: every value away from the truth.
    pub fn start(&self) -> Point {
        Point {
            cl: 1.25 * CL,
            v: 0.8 * V,
            extra: self.extra.map_or(0.0, |e| e.start),
            omega: 0.5 * OMEGA,
        }
    }

    pub fn chart(&self, at: &Point) -> Vec<f64> {
        let mut x = vec![ln(at.cl), ln(at.v)];
        if let Some(extra) = self.extra {
            x.push(if extra.positive {
                ln(at.extra)
            } else {
                at.extra
            });
        }
        x.push(0.5 * ln(at.omega));
        x
    }

    fn at(&self, x: &[f64]) -> Point {
        Point {
            cl: exp(x[0]),
            v: exp(x[1]),
            extra: self
                .extra
                .map_or(0.0, |e| if e.positive { exp(x[2]) } else { x[2] }),
            omega: exp(2.0 * x[x.len() - 1]),
        }
    }

    pub fn package(&self, at: &Point) -> Value {
        let mut parameters = vec![
            json!({"id": "CL", "value": at.cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"}),
            json!({"id": "V", "value": at.v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}),
        ];
        if let Some(extra) = self.extra {
            let domain = if extra.positive { "positive" } else { "real" };
            parameters.push(
                json!({"id": "EXTRA", "value": at.extra, "unit": {"symbol": "1"},
                "domain": domain, "role": "residual"}),
            );
        }
        json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": format!("issue-308-{}", self.key),
                "parameters": parameters,
                "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[at.omega]]}],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [{"kind": "one_compartment_linear", "id": "PK",
                    "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
                "endpoints": [{"id": "Y", "component": "PK", "prediction": "central_concentration",
                    "likelihood": (self.likelihood)()}]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        })
    }

    pub fn plan(&self, at: &Point) -> ExecutableModelPlan {
        load_model_package(&serde_json::to_vec(&self.package(at)).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    fn concentration(&self, at: &Point, eta: f64, time: f64) -> f64 {
        self.dose / at.v * exp(-at.cl * exp(eta) / at.v * time)
    }

    /// The population at the truth and each subject's values, in the order of `times`.
    pub fn simulate(&self, seed: u64) -> (SegmentedPopulation, Vec<Vec<f64>>) {
        let truth = self.truth();
        let mut stream = Stream(seed);
        let (mut records, mut reference) = (Vec::new(), Vec::new());
        for i in 0..self.subjects {
            let subject = format!("s{i:03}");
            let eta = truth.omega.sqrt() * stream.normal();
            records.push(json!({"subject": subject, "time": 0.0, "order": 0,
                "source_row": records.len(), "kind": "dose", "administration": "iv",
                "amount": self.dose}));
            let mut own: Vec<f64> = Vec::new();
            for &time in self.times {
                let c = self.concentration(&truth, eta, time);
                let value = (self.draw)(&mut stream, c, own.last().copied(), truth.extra);
                let mut record = json!({"subject": subject, "time": time, "order": null,
                    "source_row": records.len()});
                match limits(value).filter(|_| self.key == CENSORED) {
                    None => {
                        record["kind"] = json!("observation");
                        record["value"] = json!(value);
                    }
                    Some((lower, upper)) => {
                        record["kind"] = json!("censored_observation");
                        record["direction"] = json!(match (lower, upper) {
                            (Some(_), None) => "left",
                            (None, _) => "right",
                            (Some(_), Some(_)) => "interval",
                        });
                        for (key, limit) in [("lloq", lower), ("uloq", upper)] {
                            if let Some(limit) = limit {
                                record[key] = json!(limit);
                            }
                        }
                    }
                }
                records.push(record);
                own.push(value);
            }
            reference.push(own);
        }
        let document = json!({"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
        let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
        (compile_event_document(&events.document).unwrap(), reference)
    }

    /// One subject's records' negative log-likelihood at `eta`.
    pub fn data_nll(&self, at: &Point, values: &[f64], eta: f64) -> f64 {
        let mut previous = None;
        let mut total = 0.0;
        for (&time, &y) in self.times.iter().zip(values) {
            total += (self.nll)(y, self.concentration(at, eta, time), previous, at.extra);
            previous = Some(y);
        }
        total
    }

    pub fn population_nll(&self, reference: &[Vec<f64>], x: &[f64]) -> f64 {
        let at = self.at(x);
        reference
            .iter()
            .map(|values| {
                let g = |eta: f64| self.data_nll(&at, values, eta);
                let (baseline, mass) = shifted_expectation(&g, at.omega.sqrt(), &|_| 1.0);
                baseline - ln(mass)
            })
            .sum()
    }

    /// The exact maximum-likelihood estimate from the start, by the search of
    /// `record_families::reference_fit`.
    pub fn reference_fit(&self, reference: &[Vec<f64>]) -> ReferenceFit {
        reference_search(
            self.key,
            &|x: &[f64]| self.population_nll(reference, x),
            self.chart(&self.start()),
        )
    }
}

/// The minimum of `objective` from `chart`: a damped Newton search on central differences.
pub fn reference_search(
    key: &str,
    objective: &dyn Fn(&[f64]) -> f64,
    mut chart: Vec<f64>,
) -> ReferenceFit {
    let mut value = objective(&chart);
    let mut decrement = f64::INFINITY;
    for _ in 0..60 {
        let (gradient, hessian) = fd_gradient_hessian(&objective, &chart, 1e-4);
        let inverse = invert(&hessian);
        let newton: Vec<f64> = inverse
            .iter()
            .map(|row| -row.iter().zip(&gradient).map(|(h, g)| h * g).sum::<f64>())
            .collect();
        decrement = -0.5
            * gradient
                .iter()
                .zip(&newton)
                .map(|(g, s)| g * s)
                .sum::<f64>();
        if decrement > 0.0 && decrement < 1e-9 {
            break;
        }
        let step: Vec<f64> = if decrement > 0.0 {
            let longest = newton.iter().fold(1.0_f64, |m, s| m.max(s.abs()));
            newton.iter().map(|s| s / longest).collect()
        } else {
            gradient.iter().map(|g| -g / g.abs().max(1.0)).collect()
        };
        let mut length = 1.0;
        let moved = loop {
            let trial: Vec<f64> = chart
                .iter()
                .zip(&step)
                .map(|(x, s)| x + length * s)
                .collect();
            let trial_value = objective(&trial);
            if trial_value < value {
                (chart, value) = (trial, trial_value);
                break true;
            }
            length *= 0.5;
            if length < 1e-6 {
                break false;
            }
        };
        if !moved {
            break;
        }
    }
    assert!(
        decrement > 0.0 && decrement < 1e-6,
        "{}: the reference search ended with a decrement of {decrement} at {chart:?}",
        key
    );
    let information = fd_gradient_hessian(&objective, &chart, 1e-4).1;
    let covariance = invert(&information);
    ReferenceFit {
        objective: value,
        standard_errors: (0..chart.len()).map(|i| covariance[i][i].sqrt()).collect(),
        chart,
        information,
    }
}
