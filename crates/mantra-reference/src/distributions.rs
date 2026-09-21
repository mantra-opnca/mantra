//! Independent closed-form oracles for the library distributions (issue #82).
//!
//! Production builds each family as a log-space expression tree (`mantra_model::distributions`);
//! these oracles are deliberately a different algorithm: the density or mass is formed on the
//! **natural scale** from textbook formulas (powers, exponentials, an integer-product binomial
//! coefficient), with this crate's own `ln Gamma` and quadrature normal CDF, and only then logged.
//! They share the family enum and the canonical parameter order (`DistributionFamily::param_specs`)
//! and nothing else. Values are meant for moderate arguments, where the natural-scale product does
//! not under/overflow; the tests choose grids accordingly.

use crate::likelihood::{reference_ln_gamma, reference_normal_cdf};
use mantra_model::DistributionFamily as F;
use std::f64::consts::PI;

fn gamma_fn(x: f64) -> f64 {
    reference_ln_gamma(x).exp()
}

fn beta_fn(a: f64, b: f64) -> f64 {
    gamma_fn(a) * gamma_fn(b) / gamma_fn(a + b)
}

/// `C(n, k)` as an exact integer-valued product, for `0 <= k <= n` and `n` up to a few hundred.
fn choose(n: u64, k: u64) -> f64 {
    let k = k.min(n - k);
    (1..=k).fold(1.0, |acc, i| acc * (n - k + i) as f64 / i as f64)
}

fn support(ok: bool, what: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(format!("observation outside the support: {what}"))
    }
}

fn is_integer(y: f64) -> bool {
    (y - y.round()).abs() < 1e-9
}

/// The ordinal-logistic cutpoints `c1, c1 + d2, ...` from `[eta, c1, d2, ...]`.
fn cutpoints(p: &[f64]) -> Vec<f64> {
    let mut cuts = vec![p[1]];
    for d in &p[2..] {
        cuts.push(cuts.last().unwrap() + d);
    }
    cuts
}

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `ln f(y)` for `family(params)`, `params` in canonical order.
pub fn reference_log_density(family: F, y: f64, p: &[f64]) -> Result<f64, String> {
    let density: f64 = match family {
        F::Normal => {
            let (mu, s) = (p[0], p[1]);
            (-0.5 * ((y - mu) / s).powi(2)).exp() / (s * (2.0 * PI).sqrt())
        }
        F::StudentT => {
            let (nu, mu, s) = (p[0], p[1], p[2]);
            let z = (y - mu) / s;
            gamma_fn((nu + 1.0) / 2.0) / (gamma_fn(nu / 2.0) * (nu * PI).sqrt() * s)
                * (1.0 + z * z / nu).powf(-(nu + 1.0) / 2.0)
        }
        F::Cauchy => {
            let (mu, s) = (p[0], p[1]);
            1.0 / (PI * s * (1.0 + ((y - mu) / s).powi(2)))
        }
        F::DoubleExponential => {
            let (mu, s) = (p[0], p[1]);
            (-(y - mu).abs() / s).exp() / (2.0 * s)
        }
        F::Logistic => {
            let (mu, s) = (p[0], p[1]);
            let e = (-(y - mu) / s).exp();
            e / (s * (1.0 + e).powi(2))
        }
        F::Gumbel => {
            let (mu, b) = (p[0], p[1]);
            let z = (y - mu) / b;
            (-(z + (-z).exp())).exp() / b
        }
        F::SkewNormal => {
            let (xi, w, a) = (p[0], p[1], p[2]);
            let z = (y - xi) / w;
            2.0 / w * (-0.5 * z * z).exp() / (2.0 * PI).sqrt() * reference_normal_cdf(a * z)
        }
        F::Lognormal => {
            support(y > 0.0, "y > 0")?;
            let (mu, s) = (p[0], p[1]);
            (-0.5 * ((y.ln() - mu) / s).powi(2)).exp() / (y * s * (2.0 * PI).sqrt())
        }
        F::Gamma => {
            support(y > 0.0, "y > 0")?;
            let (a, b) = (p[0], p[1]);
            b.powf(a) * y.powf(a - 1.0) * (-b * y).exp() / gamma_fn(a)
        }
        F::GammaMean => {
            support(y > 0.0, "y > 0")?;
            let (mu, a) = (p[0], p[1]);
            let b = a / mu;
            b.powf(a) * y.powf(a - 1.0) * (-b * y).exp() / gamma_fn(a)
        }
        F::InvGamma => {
            support(y > 0.0, "y > 0")?;
            let (a, b) = (p[0], p[1]);
            b.powf(a) * y.powf(-a - 1.0) * (-b / y).exp() / gamma_fn(a)
        }
        F::ChiSquare => {
            support(y > 0.0, "y > 0")?;
            let nu = p[0];
            y.powf(nu / 2.0 - 1.0) * (-y / 2.0).exp() / (2f64.powf(nu / 2.0) * gamma_fn(nu / 2.0))
        }
        F::Exponential => {
            support(y >= 0.0, "y >= 0")?;
            p[0] * (-p[0] * y).exp()
        }
        F::Weibull => {
            support(y > 0.0, "y > 0")?;
            let (a, s) = (p[0], p[1]);
            a / s * (y / s).powf(a - 1.0) * (-(y / s).powf(a)).exp()
        }
        F::WeibullPh => {
            support(y > 0.0, "y > 0")?;
            let (lambda, k) = (p[0], p[1]);
            // The hazard times the survival function, both on the natural scale.
            lambda * k * y.powf(k - 1.0) * (-lambda * y.powf(k)).exp()
        }
        F::Gompertz => {
            support(y > 0.0, "y > 0")?;
            let (lambda, gamma) = (p[0], p[1]);
            lambda * (gamma * y).exp() * (-lambda / gamma * ((gamma * y).exp() - 1.0)).exp()
        }
        F::LogLogistic => {
            support(y > 0.0, "y > 0")?;
            let (a, b) = (p[0], p[1]);
            b / a * (y / a).powf(b - 1.0) / (1.0 + (y / a).powf(b)).powi(2)
        }
        F::Frechet => {
            support(y > 0.0, "y > 0")?;
            let (a, s) = (p[0], p[1]);
            a / s * (y / s).powf(-1.0 - a) * (-(y / s).powf(-a)).exp()
        }
        F::Rayleigh => {
            support(y > 0.0, "y > 0")?;
            let s = p[0];
            y / (s * s) * (-y * y / (2.0 * s * s)).exp()
        }
        F::Pareto => {
            let (ym, a) = (p[0], p[1]);
            support(y >= ym, "y >= y_min")?;
            a * ym.powf(a) / y.powf(a + 1.0)
        }
        F::Beta => {
            support(y > 0.0 && y < 1.0, "0 < y < 1")?;
            let (a, b) = (p[0], p[1]);
            y.powf(a - 1.0) * (1.0 - y).powf(b - 1.0) / beta_fn(a, b)
        }
        F::BetaProportion => {
            support(y > 0.0 && y < 1.0, "0 < y < 1")?;
            let (a, b) = (p[0] * p[1], (1.0 - p[0]) * p[1]);
            y.powf(a - 1.0) * (1.0 - y).powf(b - 1.0) / beta_fn(a, b)
        }
        F::Poisson => {
            support(y >= 0.0 && is_integer(y), "a nonnegative integer")?;
            let l = p[0];
            l.powf(y) * (-l).exp() / gamma_fn(y + 1.0)
        }
        F::NegBinomial2 => {
            support(y >= 0.0 && is_integer(y), "a nonnegative integer")?;
            let (mu, phi) = (p[0], p[1]);
            gamma_fn(y + phi) / (gamma_fn(y + 1.0) * gamma_fn(phi))
                * (phi / (phi + mu)).powf(phi)
                * (mu / (phi + mu)).powf(y)
        }
        F::Binomial => {
            let (n, theta) = (p[0] as u64, p[1]);
            support(
                y >= 0.0 && y <= n as f64 && is_integer(y),
                "an integer in 0..=n",
            )?;
            let k = y.round() as u64;
            choose(n, k) * theta.powi(k as i32) * (1.0 - theta).powi((n - k) as i32)
        }
        F::Bernoulli => {
            support(y == 0.0 || y == 1.0, "0 or 1")?;
            if y == 1.0 {
                p[0]
            } else {
                1.0 - p[0]
            }
        }
        F::BetaBinomial => {
            let (n, a, b) = (p[0] as u64, p[1], p[2]);
            support(
                y >= 0.0 && y <= n as f64 && is_integer(y),
                "an integer in 0..=n",
            )?;
            let k = y.round() as u64;
            choose(n, k) * beta_fn(k as f64 + a, (n - k) as f64 + b) / beta_fn(a, b)
        }
        F::Geometric => {
            support(y >= 0.0 && is_integer(y), "a nonnegative integer")?;
            p[0] * (1.0 - p[0]).powf(y)
        }
        F::ShiftedBinomial => {
            let (n, theta) = (p[0] as u64, p[1]);
            support(
                y >= 1.0 && y <= (n + 1) as f64 && is_integer(y),
                "an integer in 1..=n+1",
            )?;
            let k = y.round() as u64 - 1;
            choose(n, k) * theta.powi(k as i32) * (1.0 - theta).powi((n - k) as i32)
        }
        F::DiscreteUniform => {
            let (lo, hi) = (p[0], p[1]);
            support(
                y >= lo && y <= hi && is_integer(y),
                "an integer in lower..=upper",
            )?;
            1.0 / (hi - lo + 1.0)
        }
        F::OrderedLogistic => {
            let cuts = cutpoints(p);
            let categories = cuts.len() + 1;
            support(
                y >= 1.0 && y <= categories as f64 && is_integer(y),
                "an integer in 1..=K",
            )?;
            let k = y.round() as usize;
            let cdf = |i: usize| expit(cuts[i] - p[0]);
            if k == 1 {
                cdf(0)
            } else if k == categories {
                1.0 - cdf(categories - 2)
            } else {
                cdf(k - 1) - cdf(k - 2)
            }
        }
    };
    if density > 0.0 && density.is_finite() {
        Ok(density.ln())
    } else {
        Err(format!(
            "natural-scale density {density} is not representable"
        ))
    }
}

/// `ln P(Y <= y)` for the families whose CDF is closed-form; `None` otherwise.
pub fn reference_log_cdf(family: F, y: f64, p: &[f64]) -> Option<Result<f64, String>> {
    let cdf = match family {
        F::Normal => reference_normal_cdf((y - p[0]) / p[1]),
        F::Cauchy => 0.5 + ((y - p[0]) / p[1]).atan() / PI,
        F::DoubleExponential => {
            let z = (y - p[0]) / p[1];
            if z < 0.0 {
                0.5 * z.exp()
            } else {
                1.0 - 0.5 * (-z).exp()
            }
        }
        F::Logistic => 1.0 / (1.0 + (-(y - p[0]) / p[1]).exp()),
        F::Gumbel => (-(-(y - p[0]) / p[1]).exp()).exp(),
        F::Lognormal => reference_normal_cdf((y.ln() - p[0]) / p[1]),
        F::Exponential => 1.0 - (-p[0] * y).exp(),
        F::Weibull => 1.0 - (-(y / p[1]).powf(p[0])).exp(),
        F::WeibullPh => 1.0 - (-p[0] * y.powf(p[1])).exp(),
        F::Gompertz => 1.0 - (-p[0] / p[1] * ((p[1] * y).exp() - 1.0)).exp(),
        F::LogLogistic => 1.0 / (1.0 + (y / p[0]).powf(-p[1])),
        F::Frechet => (-(y / p[1]).powf(-p[0])).exp(),
        F::Rayleigh => 1.0 - (-y * y / (2.0 * p[0] * p[0])).exp(),
        F::Pareto => 1.0 - (p[0] / y).powf(p[1]),
        _ => return None,
    };
    Some(if cdf > 0.0 && cdf.is_finite() {
        Ok(cdf.ln())
    } else {
        Err(format!(
            "CDF {cdf} is not representable on the natural scale"
        ))
    })
}

/// The natural-scale CDF `P(Y <= y)` of a closed-form family, or `None`.
fn natural_cdf(family: F, y: f64, p: &[f64]) -> Option<f64> {
    reference_log_cdf(family, y, p)
        .and_then(|r| r.ok())
        .map(f64::exp)
}

/// `ln P(Y > y)` for the families whose survival function is closed-form; `None` otherwise. Each
/// survival function is written directly (not as `1 - CDF`), so a tail where the CDF is within
/// rounding of 1 is still accurate.
pub fn reference_log_sf(family: F, y: f64, p: &[f64]) -> Option<Result<f64, String>> {
    let survival = match family {
        F::Normal => reference_normal_cdf(-(y - p[0]) / p[1]),
        F::Cauchy => 0.5 - ((y - p[0]) / p[1]).atan() / PI,
        F::DoubleExponential => {
            let z = (y - p[0]) / p[1];
            if z < 0.0 {
                1.0 - 0.5 * z.exp()
            } else {
                0.5 * (-z).exp()
            }
        }
        F::Logistic => 1.0 / (1.0 + ((y - p[0]) / p[1]).exp()),
        F::Gumbel => -(-(-(y - p[0]) / p[1]).exp()).exp_m1(),
        F::Lognormal => reference_normal_cdf(-(y.ln() - p[0]) / p[1]),
        F::Exponential => (-p[0] * y).exp(),
        F::Weibull => (-(y / p[1]).powf(p[0])).exp(),
        F::WeibullPh => (-p[0] * y.powf(p[1])).exp(),
        F::Gompertz => (-p[0] / p[1] * (p[1] * y).exp_m1()).exp(),
        F::LogLogistic => 1.0 / (1.0 + (y / p[0]).powf(p[1])),
        F::Frechet => -(-(y / p[1]).powf(-p[0])).exp_m1(),
        F::Rayleigh => (-y * y / (2.0 * p[0] * p[0])).exp(),
        F::Pareto => (p[0] / y).powf(p[1]),
        _ => return None,
    };
    Some(if survival > 0.0 && survival.is_finite() {
        Ok(survival.ln())
    } else {
        Err(format!(
            "survival {survival} is not representable on the natural scale"
        ))
    })
}

/// `ln P(lower < Y < upper)` as the natural-scale difference of two CDFs; `None` where the family
/// has no closed-form CDF.
pub fn reference_interval_log_mass(
    family: F,
    lower: f64,
    upper: f64,
    p: &[f64],
) -> Option<Result<f64, String>> {
    let (lo, hi) = (
        natural_cdf(family, lower, p)?,
        natural_cdf(family, upper, p)?,
    );
    let mass = hi - lo;
    Some(if mass > 0.0 {
        Ok(mass.ln())
    } else {
        Err(format!("interval mass {mass} is not representable"))
    })
}

/// `E[Y]` where it exists in closed form (the same set production supplies).
pub fn reference_mean(family: F, p: &[f64]) -> Option<f64> {
    Some(match family {
        F::Normal | F::Logistic | F::DoubleExponential | F::StudentT => {
            p[if family == F::StudentT { 1 } else { 0 }]
        }
        F::Gumbel => p[0] + 0.577_215_664_901_532_9 * p[1],
        F::SkewNormal => {
            let delta = p[2] / (1.0 + p[2] * p[2]).sqrt();
            p[0] + p[1] * delta * (2.0 / PI).sqrt()
        }
        F::Lognormal => (p[0] + 0.5 * p[1] * p[1]).exp(),
        F::Gamma => p[0] / p[1],
        F::GammaMean => p[0],
        F::ChiSquare => p[0],
        F::Exponential => 1.0 / p[0],
        F::Weibull => p[1] * gamma_fn(1.0 + 1.0 / p[0]),
        F::WeibullPh => p[0].powf(-1.0 / p[1]) * gamma_fn(1.0 + 1.0 / p[1]),
        F::Rayleigh => p[0] * (PI / 2.0).sqrt(),
        F::Beta => p[0] / (p[0] + p[1]),
        F::BetaProportion => p[0],
        F::Poisson => p[0],
        F::NegBinomial2 => p[0],
        F::Binomial => p[0] * p[1],
        F::Bernoulli => p[0],
        F::BetaBinomial => p[0] * p[1] / (p[1] + p[2]),
        F::Geometric => (1.0 - p[0]) / p[0],
        F::ShiftedBinomial => 1.0 + p[0] * p[1],
        F::DiscreteUniform => (p[0] + p[1]) / 2.0,
        F::Cauchy
        | F::InvGamma
        | F::Frechet
        | F::Pareto
        | F::Gompertz
        | F::LogLogistic
        | F::OrderedLogistic => return None,
    })
}

// ---- finite mixtures (issue #82, stage 5) ---------------------------------------------------------

/// One mixture component for the oracle: a library distribution with canonical-order `params` (and
/// the discrete values a hurdle removes), or all mass at one value.
#[derive(Debug, Clone, PartialEq)]
pub enum ReferenceComponent {
    Distribution {
        family: F,
        params: Vec<f64>,
        exclude: Vec<f64>,
    },
    PointMass(f64),
}

/// The natural-scale weights `exp(eta_k) / sum_j exp(eta_j)` (no log-sum-exp shift: the oracle's
/// moderate arguments do not overflow).
fn softmax_weights(etas: &[f64]) -> Vec<f64> {
    let total: f64 = etas.iter().map(|e| e.exp()).sum();
    etas.iter().map(|e| e.exp() / total).collect()
}

/// The mass (discrete component, point mass) or density (continuous component) one component gives
/// `y`, or `None` where `y` is outside its support. `atoms` are the point-mass values of the whole
/// mixture: a continuous component has density but no mass there.
fn component_mass(component: &ReferenceComponent, y: f64, atoms: &[f64]) -> Option<f64> {
    match component {
        ReferenceComponent::PointMass(value) => (y == *value).then_some(1.0),
        ReferenceComponent::Distribution {
            family,
            params,
            exclude,
        } => {
            if exclude.contains(&y) || (!family.is_discrete() && atoms.contains(&y)) {
                return None;
            }
            let density = reference_log_density(*family, y, params).ok()?.exp();
            let removed: f64 = exclude
                .iter()
                .map(|v| reference_log_density(*family, *v, params).unwrap().exp())
                .sum();
            Some(density / (1.0 - removed))
        }
    }
}

/// `P(Y = y)` (or the density where every component is continuous) of the mixture, on the natural
/// scale, or an error when no component supports `y`. `components` pairs each component with the
/// relative logit of its weight.
pub fn reference_mixture_probability(
    components: &[(ReferenceComponent, f64)],
    y: f64,
) -> Result<f64, String> {
    let atoms: Vec<f64> = components
        .iter()
        .filter_map(|(c, _)| match c {
            ReferenceComponent::PointMass(v) => Some(*v),
            ReferenceComponent::Distribution { .. } => None,
        })
        .collect();
    let weights = softmax_weights(&components.iter().map(|(_, e)| *e).collect::<Vec<_>>());
    let mut total = 0.0;
    let mut supported = false;
    for ((component, _), weight) in components.iter().zip(weights) {
        if let Some(mass) = component_mass(component, y, &atoms) {
            supported = true;
            total += weight * mass;
        }
    }
    if supported {
        Ok(total)
    } else {
        Err("observation outside the support of every mixture component".into())
    }
}

/// `E[Y]` of the mixture, where every component has a closed-form mean.
pub fn reference_mixture_mean(components: &[(ReferenceComponent, f64)]) -> Option<f64> {
    let weights = softmax_weights(&components.iter().map(|(_, e)| *e).collect::<Vec<_>>());
    let mut total = 0.0;
    for ((component, _), weight) in components.iter().zip(weights) {
        let mean = match component {
            ReferenceComponent::PointMass(value) => *value,
            ReferenceComponent::Distribution {
                family,
                params,
                exclude,
            } => {
                let mean = reference_mean(*family, params)?;
                let mass: Vec<f64> = exclude
                    .iter()
                    .map(|v| reference_log_density(*family, *v, params).unwrap().exp())
                    .collect();
                let removed: f64 = mass.iter().sum();
                let first_moment: f64 = mass.iter().zip(exclude).map(|(m, v)| m * v).sum();
                (mean - first_moment) / (1.0 - removed)
            }
        };
        total += weight * mean;
    }
    Some(total)
}
