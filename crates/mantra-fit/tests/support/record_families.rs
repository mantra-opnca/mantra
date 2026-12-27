//! Issue #355's two fixtures whose records are not Gaussian observations: a one-compartment IV
//! bolus whose late concentrations fall below a quantification limit (left-censored records on an
//! additive normal error), and the same kinetics read as `poisson` counts. One random effect, on
//! clearance, so the exact marginal likelihood is a one-dimensional integral.
//!
//! Everything a production result is compared with here is independent of production's
//! algorithms: the data are simulated by hand (a 64-bit LCG, Box-Muller normals and Knuth's
//! Poisson sampler, the concentration from its closed form), each record's negative log-likelihood
//! is written from its definition with `mantra-reference`'s normal CDF and log-gamma, and each
//! subject's marginal is a fixed composite Simpson rule under the standard normal
//! (`mantra-reference`'s `reference_simpson_normal_expectation_on_interval`) over the whitened
//! effect. The reference maximum-likelihood estimate is damped Newton on central differences of
//! that marginal (on `mantra-reference`'s `fd_gradient_hessian`) and its observed information their
//! central second differences, over the production chart `[ln CL, ln V, (ln SIGMA_ADD,) ln
//! omega_sd]`.

#![allow(dead_code)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_model::{load_model_package, ExecutableModelPlan};
use mantra_reference::agq::fd_gradient_hessian;
use mantra_reference::likelihood::{reference_ln_gamma, reference_normal_cdf};
use mantra_reference::variability::reference_simpson_normal_expectation_on_interval;
use mantra_types::math;
use serde_json::{json, Value};

/// Which fixture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Additive normal error; a concentration below [`LLOQ`] is a left-censored record.
    Censored,
    /// A `poisson` likelihood whose rate is the concentration.
    Poisson,
}

pub const LLOQ: f64 = 0.8;

impl Family {
    pub fn name(self) -> &'static str {
        match self {
            Family::Censored => "left-censored concentrations, additive normal error",
            Family::Poisson => "poisson counts",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Family::Censored => "censored",
            Family::Poisson => "poisson",
        }
    }

    pub fn dose(self) -> f64 {
        match self {
            Family::Censored => 100.0,
            Family::Poisson => 50.0,
        }
    }

    pub fn times(self) -> &'static [f64] {
        match self {
            Family::Censored => &[0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0],
            Family::Poisson => &[0.5, 1.0, 2.0, 4.0, 6.0, 8.0],
        }
    }

    /// The simulation's truth.
    pub fn truth(self) -> Values {
        match self {
            Family::Censored => Values {
                cl: 4.0,
                v: 20.0,
                omega: 0.16,
                sigma: Some(0.3),
            },
            Family::Poisson => Values {
                cl: 2.0,
                v: 10.0,
                omega: 0.25,
                sigma: None,
            },
        }
    }

    /// The fits' start: every value away from the truth.
    pub fn start(self) -> Values {
        let truth = self.truth();
        Values {
            cl: 1.25 * truth.cl,
            v: 0.8 * truth.v,
            omega: 0.5 * truth.omega,
            sigma: truth.sigma.map(|s| 1.5 * s),
        }
    }
}

/// The model's parameter values: `CL`, `V`, the variance of `ETA_CL`, and `SIGMA_ADD` where the
/// fixture has a residual parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Values {
    pub cl: f64,
    pub v: f64,
    pub omega: f64,
    pub sigma: Option<f64>,
}

impl Values {
    /// The production chart's coordinates, in its theta order: the fixed effects on their log
    /// charts, the residual scale on its log chart, then the log of Omega's Cholesky factor.
    pub fn chart(&self) -> Vec<f64> {
        let mut x = vec![math::ln(self.cl), math::ln(self.v)];
        if let Some(sigma) = self.sigma {
            x.push(math::ln(sigma));
        }
        x.push(0.5 * math::ln(self.omega));
        x
    }

    pub fn from_chart(family: Family, x: &[f64]) -> Self {
        let omega = math::exp(2.0 * x[x.len() - 1]);
        Self {
            cl: math::exp(x[0]),
            v: math::exp(x[1]),
            omega,
            sigma: match family {
                Family::Censored => Some(math::exp(x[2])),
                Family::Poisson => None,
            },
        }
    }
}

/// The model package at `values`.
pub fn package(family: Family, values: Values) -> Value {
    let mut parameters = vec![
        json!({"id": "CL", "value": values.cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"}),
        json!({"id": "V", "value": values.v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}),
    ];
    let likelihood = match family {
        Family::Censored => {
            parameters.push(json!({"id": "SIGMA_ADD", "value": values.sigma.unwrap(),
                "unit": {"symbol": "mg/L"}, "domain": "positive", "role": "residual"}));
            json!({"kind": "additive_normal", "sigma_add": "SIGMA_ADD"})
        }
        Family::Poisson => json!({"kind": "poisson"}),
    };
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": format!("issue-355-{}", family.key()),
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[values.omega]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                "likelihood": likelihood}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

pub fn plan(family: Family, values: Values) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&package(family, values)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// One record as the reference reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Record {
    Observed { time: f64, value: f64 },
    BelowLimit { time: f64 },
}

/// A deterministic uniform stream (a 64-bit LCG), with Box-Muller normals and Knuth's Poisson
/// sampler.
pub struct Stream(pub u64);

impl Stream {
    pub fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(u)).sqrt() * math::cos(2.0 * std::f64::consts::PI * v)
    }

    pub fn poisson(&mut self, rate: f64) -> f64 {
        let limit = math::exp(-rate);
        let (mut count, mut product) = (0.0, self.uniform());
        while product > limit {
            count += 1.0;
            product *= self.uniform();
        }
        count
    }
}

/// The concentration at `time` after the dose, from its closed form.
pub fn concentration(family: Family, values: &Values, eta: f64, time: f64) -> f64 {
    let cl = values.cl * math::exp(eta);
    family.dose() / values.v * math::exp(-cl / values.v * time)
}

/// `subjects` subjects simulated at the family's truth from `seed`: the population, and each
/// subject's records as the reference reads them.
pub fn simulate(
    family: Family,
    subjects: usize,
    seed: u64,
) -> (SegmentedPopulation, Vec<Vec<Record>>) {
    let truth = family.truth();
    let mut stream = Stream(seed);
    let mut records = Vec::new();
    let mut reference = Vec::new();
    let mut row = 0;
    for i in 0..subjects {
        let subject = format!("s{i:03}");
        let eta = truth.omega.sqrt() * stream.normal();
        records.push(
            json!({"subject": subject, "time": 0.0, "order": 0, "source_row": row,
            "kind": "dose", "administration": "iv", "amount": family.dose()}),
        );
        row += 1;
        let mut own = Vec::new();
        for &time in family.times() {
            let mean = concentration(family, &truth, eta, time);
            let record = match family {
                Family::Censored => {
                    let value = mean + truth.sigma.unwrap() * stream.normal();
                    if value < LLOQ {
                        Record::BelowLimit { time }
                    } else {
                        Record::Observed { time, value }
                    }
                }
                Family::Poisson => Record::Observed {
                    time,
                    value: stream.poisson(mean),
                },
            };
            records.push(match record {
                Record::Observed { value, .. } => json!({"subject": subject, "time": time,
                    "order": null, "source_row": row, "kind": "observation", "value": value}),
                Record::BelowLimit { .. } => json!({"subject": subject, "time": time,
                    "order": null, "source_row": row, "kind": "censored_observation", "lloq": LLOQ}),
            });
            row += 1;
            own.push(record);
        }
        reference.push(own);
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    (compile_event_document(&events.document).unwrap(), reference)
}

/// The share of records below the limit.
pub fn censored_share(reference: &[Vec<Record>]) -> f64 {
    let total: usize = reference.iter().map(Vec::len).sum();
    let below = reference
        .iter()
        .flatten()
        .filter(|r| matches!(r, Record::BelowLimit { .. }))
        .count();
    below as f64 / total as f64
}

/// How a censored record is scored: by its tail probability (the definition), or by the plausible
/// wrong implementation a test must tell apart from it, the normal density at the limit (as
/// though the limit had been observed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scoring {
    Exact,
    DensityAtLimit,
}

fn normal_nll(value: f64, mean: f64, sigma: f64) -> f64 {
    let residual = (value - mean) / sigma;
    0.5 * math::ln(2.0 * std::f64::consts::PI) + math::ln(sigma) + 0.5 * residual * residual
}

/// One subject's data negative log-likelihood at `eta`, from each record's definition: the normal
/// density of an observed concentration, `-ln Phi((LLOQ - c) / sigma)` of a censored one, and
/// `c - y ln c + ln y!` of a count.
pub fn data_nll(family: Family, values: &Values, records: &[Record], eta: f64) -> f64 {
    data_nll_scored(family, values, records, eta, Scoring::Exact)
}

/// [`data_nll`] with a censored record scored as `scoring` says.
pub fn data_nll_scored(
    family: Family,
    values: &Values,
    records: &[Record],
    eta: f64,
    scoring: Scoring,
) -> f64 {
    let mut total = 0.0;
    for record in records {
        total += match (family, *record) {
            (Family::Censored, Record::Observed { time, value }) => normal_nll(
                value,
                concentration(family, values, eta, time),
                values.sigma.unwrap(),
            ),
            (Family::Censored, Record::BelowLimit { time }) => {
                let sigma = values.sigma.unwrap();
                let c = concentration(family, values, eta, time);
                match scoring {
                    Scoring::Exact => -math::ln(reference_normal_cdf((LLOQ - c) / sigma)),
                    Scoring::DensityAtLimit => normal_nll(LLOQ, c, sigma),
                }
            }
            (Family::Poisson, Record::Observed { time, value }) => {
                let rate = concentration(family, values, eta, time);
                rate - value * math::ln(rate) + reference_ln_gamma(value + 1.0)
            }
            (Family::Poisson, Record::BelowLimit { .. }) => unreachable!("counts are not censored"),
        };
    }
    total
}

/// The half-width, in prior standard deviations, and the (even) panel count of the reference rule:
/// a node every 0.045 prior standard deviations, against conditional distributions no narrower
/// than about 0.25 of them here, where a composite rule on a smooth peak is accurate to rounding
/// (its error falls as `exp(-2 pi^2 s^2 / h^2)` in the spread `s` over the spacing `h`).
const HALF_WIDTH: f64 = 9.0;
const PANELS: usize = 400;

/// `(baseline, E_z[exp(-(g(sd z) - baseline)) f(sd z)])` for `z ~ N(0, 1)` by the reference rule,
/// `g` a data negative log-likelihood in the random effect, the baseline its smallest value on the
/// rule's nodes. `g` is evaluated once per node.
pub fn shifted_expectation(g: &dyn Fn(f64) -> f64, sd: f64, f: &dyn Fn(f64) -> f64) -> (f64, f64) {
    let step = 2.0 * HALF_WIDTH / PANELS as f64;
    let values: Vec<f64> = (0..=PANELS)
        .map(|k| g(sd * (-HALF_WIDTH + k as f64 * step)))
        .collect();
    let baseline = values.iter().copied().fold(f64::INFINITY, f64::min);
    // The rule evaluates its integrand at exactly these nodes, in order.
    let node = |z: f64| ((z + HALF_WIDTH) / step).round() as usize;
    let expectation = reference_simpson_normal_expectation_on_interval(
        |z| math::exp(-(values[node(z)] - baseline)) * f(sd * z),
        -HALF_WIDTH,
        HALF_WIDTH,
        PANELS,
    );
    (baseline, expectation)
}

/// One subject's exact marginal negative log-likelihood, `-ln int p(y | omega_sd z) phi(z) dz`, by
/// a fixed composite Simpson rule over `[-9, 9]` (a fixed rule, so the value is smooth in the
/// parameters and differences of it are clean). The integrand is shifted by its largest value on
/// the rule's nodes before it is exponentiated.
pub fn subject_marginal_nll(family: Family, values: &Values, records: &[Record]) -> f64 {
    subject_marginal_nll_scored(family, values, records, Scoring::Exact)
}

/// [`subject_marginal_nll`] with a censored record scored as `scoring` says.
pub fn subject_marginal_nll_scored(
    family: Family,
    values: &Values,
    records: &[Record],
    scoring: Scoring,
) -> f64 {
    let g = |eta: f64| data_nll_scored(family, values, records, eta, scoring);
    let (baseline, expectation) = shifted_expectation(&g, values.omega.sqrt(), &|_| 1.0);
    baseline - math::ln(expectation)
}

/// One subject's conditional mean of the random effect, `E[eta | y]`, by the same rule, with a
/// censored record scored as `scoring` says.
pub fn subject_posterior_mean(
    family: Family,
    values: &Values,
    records: &[Record],
    scoring: Scoring,
) -> f64 {
    let g = |eta: f64| data_nll_scored(family, values, records, eta, scoring);
    let sd = values.omega.sqrt();
    let (_, mass) = shifted_expectation(&g, sd, &|_| 1.0);
    let (_, first) = shifted_expectation(&g, sd, &|eta| eta);
    first / mass
}

/// The population's exact marginal negative log-likelihood at chart coordinates `x`.
pub fn population_nll(family: Family, reference: &[Vec<Record>], x: &[f64]) -> f64 {
    population_nll_scored(family, reference, x, Scoring::Exact)
}

/// The population's marginal negative log-likelihood at chart coordinates `x`, with a censored
/// record scored as `scoring` says.
pub fn population_nll_scored(
    family: Family,
    reference: &[Vec<Record>],
    x: &[f64],
    scoring: Scoring,
) -> f64 {
    let values = Values::from_chart(family, x);
    reference
        .iter()
        .map(|records| subject_marginal_nll_scored(family, &values, records, scoring))
        .sum()
}

/// The exact maximum-likelihood estimate and the exact observed information there, over the
/// production chart.
pub struct ReferenceFit {
    pub chart: Vec<f64>,
    pub objective: f64,
    pub information: Vec<Vec<f64>>,
    pub standard_errors: Vec<f64>,
}

/// The central-difference observed information of the exact marginal at `x`.
pub fn observed_information(family: Family, reference: &[Vec<Record>], x: &[f64]) -> Vec<Vec<f64>> {
    fd_gradient_hessian(&|x: &[f64]| population_nll(family, reference, x), x, 1e-4).1
}

/// The exact maximum-likelihood estimate from the family's start.
///
/// Newton on central differences of the exact marginal (`mantra-reference`'s
/// `fd_gradient_hessian`), each step halved until it decreases the objective, stopped where the
/// Newton decrement `0.5 g' H^-1 g` is below `1e-10` nats: the resolution of a difference of the
/// objective. (`fd_newton_mode` stops on an absolute gradient of `1e-8`, which a difference of an
/// objective of a few hundred nats cannot reach, and then crawls.)
pub fn reference_fit(family: Family, reference: &[Vec<Record>]) -> ReferenceFit {
    let objective = |x: &[f64]| population_nll(family, reference, x);
    let mut chart = family.start().chart();
    let mut value = objective(&chart);
    let mut decrement = f64::INFINITY;
    for _ in 0..100 {
        let (gradient, hessian) = fd_gradient_hessian(&objective, &chart, 1e-4);
        let inverse = invert(&hessian);
        let newton: Vec<f64> = (0..chart.len())
            .map(|i| {
                -(0..chart.len())
                    .map(|j| inverse[i][j] * gradient[j])
                    .sum::<f64>()
            })
            .collect();
        decrement = -0.5
            * gradient
                .iter()
                .zip(&newton)
                .map(|(g, s)| g * s)
                .sum::<f64>();
        // Far from the optimum, where the Hessian is not positive definite, a gradient step.
        let step = if decrement > 0.0 {
            newton
        } else {
            gradient.iter().map(|g| -g / g.abs().max(1.0)).collect()
        };
        if decrement > 0.0 && decrement < 1e-10 {
            break;
        }
        let mut length = 1.0;
        let mut moved = false;
        while length > 1e-6 {
            let trial: Vec<f64> = chart
                .iter()
                .zip(&step)
                .map(|(x, s)| x + length * s)
                .collect();
            let trial_value = objective(&trial);
            if trial_value < value {
                chart = trial;
                value = trial_value;
                moved = true;
                break;
            }
            length *= 0.5;
        }
        if !moved {
            break;
        }
    }
    assert!(
        decrement > 0.0 && decrement < 1e-6,
        "the reference Newton search ended with a decrement of {decrement}"
    );
    let information = observed_information(family, reference, &chart);
    let covariance = invert(&information);
    ReferenceFit {
        objective: value,
        standard_errors: (0..chart.len()).map(|i| covariance[i][i].sqrt()).collect(),
        chart,
        information,
    }
}

/// Gauss-Jordan inverse with partial pivoting.
pub fn invert(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = matrix.len();
    let mut a: Vec<Vec<f64>> = matrix
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut row = row.clone();
            row.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            row
        })
        .collect();
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&p, &q| a[p][column].abs().total_cmp(&a[q][column].abs()))
            .unwrap();
        a.swap(column, pivot);
        let diagonal = a[column][column];
        for value in &mut a[column] {
            *value /= diagonal;
        }
        for row in 0..n {
            if row != column {
                let factor = a[row][column];
                let source = a[column].clone();
                for (value, s) in a[row].iter_mut().zip(&source) {
                    *value -= factor * s;
                }
            }
        }
    }
    a.into_iter().map(|row| row[n..].to_vec()).collect()
}
