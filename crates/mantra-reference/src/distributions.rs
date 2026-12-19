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
use mantra_types::math;
use std::f64::consts::PI;

fn gamma_fn(x: f64) -> f64 {
    math::exp(reference_ln_gamma(x))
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
    1.0 / (1.0 + math::exp(-x))
}

/// `ln f(y)` for `family(params)`, `params` in canonical order.
pub fn reference_log_density(family: F, y: f64, p: &[f64]) -> Result<f64, String> {
    let density: f64 = match family {
        F::Normal => {
            let (mu, s) = (p[0], p[1]);
            math::exp(-0.5 * ((y - mu) / s).powi(2)) / (s * (2.0 * PI).sqrt())
        }
        F::StudentT => {
            let (nu, mu, s) = (p[0], p[1], p[2]);
            let z = (y - mu) / s;
            gamma_fn((nu + 1.0) / 2.0) / (gamma_fn(nu / 2.0) * (nu * PI).sqrt() * s)
                * math::powf(1.0 + z * z / nu, -(nu + 1.0) / 2.0)
        }
        F::Cauchy => {
            let (mu, s) = (p[0], p[1]);
            1.0 / (PI * s * (1.0 + ((y - mu) / s).powi(2)))
        }
        F::DoubleExponential => {
            let (mu, s) = (p[0], p[1]);
            math::exp(-(y - mu).abs() / s) / (2.0 * s)
        }
        F::Logistic => {
            let (mu, s) = (p[0], p[1]);
            let e = math::exp(-(y - mu) / s);
            e / (s * (1.0 + e).powi(2))
        }
        F::Gumbel => {
            let (mu, b) = (p[0], p[1]);
            let z = (y - mu) / b;
            math::exp(-(z + math::exp(-z))) / b
        }
        F::SkewNormal => {
            let (xi, w, a) = (p[0], p[1], p[2]);
            let z = (y - xi) / w;
            2.0 / w * math::exp(-0.5 * z * z) / (2.0 * PI).sqrt() * reference_normal_cdf(a * z)
        }
        F::Lognormal => {
            support(y > 0.0, "y > 0")?;
            let (mu, s) = (p[0], p[1]);
            math::exp(-0.5 * ((math::ln(y) - mu) / s).powi(2)) / (y * s * (2.0 * PI).sqrt())
        }
        F::Gamma => {
            support(y > 0.0, "y > 0")?;
            let (a, b) = (p[0], p[1]);
            math::powf(b, a) * math::powf(y, a - 1.0) * math::exp(-b * y) / gamma_fn(a)
        }
        F::GammaMean => {
            support(y > 0.0, "y > 0")?;
            let (mu, a) = (p[0], p[1]);
            let b = a / mu;
            math::powf(b, a) * math::powf(y, a - 1.0) * math::exp(-b * y) / gamma_fn(a)
        }
        F::InvGamma => {
            support(y > 0.0, "y > 0")?;
            let (a, b) = (p[0], p[1]);
            math::powf(b, a) * math::powf(y, -a - 1.0) * math::exp(-b / y) / gamma_fn(a)
        }
        F::ChiSquare => {
            support(y > 0.0, "y > 0")?;
            let nu = p[0];
            math::powf(y, nu / 2.0 - 1.0) * math::exp(-y / 2.0)
                / (math::powf(2f64, nu / 2.0) * gamma_fn(nu / 2.0))
        }
        F::Exponential => {
            support(y >= 0.0, "y >= 0")?;
            p[0] * math::exp(-p[0] * y)
        }
        F::Weibull => {
            support(y > 0.0, "y > 0")?;
            let (a, s) = (p[0], p[1]);
            a / s * math::powf(y / s, a - 1.0) * math::exp(-math::powf(y / s, a))
        }
        F::WeibullPh => {
            support(y > 0.0, "y > 0")?;
            let (lambda, k) = (p[0], p[1]);
            // The hazard times the survival function, both on the natural scale.
            lambda * k * math::powf(y, k - 1.0) * math::exp(-lambda * math::powf(y, k))
        }
        F::Gompertz => {
            support(y > 0.0, "y > 0")?;
            let (lambda, gamma) = (p[0], p[1]);
            lambda
                * math::exp(gamma * y)
                * math::exp(-lambda / gamma * (math::exp(gamma * y) - 1.0))
        }
        F::LogLogistic => {
            support(y > 0.0, "y > 0")?;
            let (a, b) = (p[0], p[1]);
            b / a * math::powf(y / a, b - 1.0) / (1.0 + math::powf(y / a, b)).powi(2)
        }
        F::Frechet => {
            support(y > 0.0, "y > 0")?;
            let (a, s) = (p[0], p[1]);
            a / s * math::powf(y / s, -1.0 - a) * math::exp(-math::powf(y / s, -a))
        }
        F::Rayleigh => {
            support(y > 0.0, "y > 0")?;
            let s = p[0];
            y / (s * s) * math::exp(-y * y / (2.0 * s * s))
        }
        F::Pareto => {
            let (ym, a) = (p[0], p[1]);
            support(y >= ym, "y >= y_min")?;
            a * math::powf(ym, a) / math::powf(y, a + 1.0)
        }
        F::Beta => {
            support(y > 0.0 && y < 1.0, "0 < y < 1")?;
            let (a, b) = (p[0], p[1]);
            math::powf(y, a - 1.0) * math::powf(1.0 - y, b - 1.0) / beta_fn(a, b)
        }
        F::BetaProportion => {
            support(y > 0.0 && y < 1.0, "0 < y < 1")?;
            let (a, b) = (p[0] * p[1], (1.0 - p[0]) * p[1]);
            math::powf(y, a - 1.0) * math::powf(1.0 - y, b - 1.0) / beta_fn(a, b)
        }
        F::Poisson => {
            support(y >= 0.0 && is_integer(y), "a nonnegative integer")?;
            let l = p[0];
            math::powf(l, y) * math::exp(-l) / gamma_fn(y + 1.0)
        }
        F::NegBinomial2 => {
            support(y >= 0.0 && is_integer(y), "a nonnegative integer")?;
            let (mu, phi) = (p[0], p[1]);
            gamma_fn(y + phi) / (gamma_fn(y + 1.0) * gamma_fn(phi))
                * math::powf(phi / (phi + mu), phi)
                * math::powf(mu / (phi + mu), y)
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
            p[0] * math::powf(1.0 - p[0], y)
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
        Ok(math::ln(density))
    } else {
        Err(format!(
            "natural-scale density {density} is not representable"
        ))
    }
}

/// `ln P(Y < y)` (the strict left tail, matching production's own convention) for a family whose
/// CDF is closed-form; `None` only for a family with no production CDF (none remains). Covers the original elementary-CDF
/// families below plus, via [`extended_log_cdf`], the issue #82 stage 8 incomplete-gamma/-beta and
/// elementary discrete step families (issue #204) — by a genuinely different algorithm from
/// production's continued-fraction/series evaluation in each case (direct pmf summation for the
/// discrete families, quadrature of [`reference_log_density`] for the continuous ones).
pub fn reference_log_cdf(family: F, y: f64, p: &[f64]) -> Option<Result<f64, String>> {
    if let Some(result) = extended_log_cdf(family, y, p) {
        return Some(result);
    }
    let cdf = match family {
        F::Normal => reference_normal_cdf((y - p[0]) / p[1]),
        F::Cauchy => 0.5 + math::atan((y - p[0]) / p[1]) / PI,
        F::DoubleExponential => {
            let z = (y - p[0]) / p[1];
            if z < 0.0 {
                0.5 * math::exp(z)
            } else {
                1.0 - 0.5 * math::exp(-z)
            }
        }
        F::Logistic => 1.0 / (1.0 + math::exp(-(y - p[0]) / p[1])),
        F::Gumbel => math::exp(-math::exp(-(y - p[0]) / p[1])),
        F::Lognormal => reference_normal_cdf((math::ln(y) - p[0]) / p[1]),
        F::Exponential => 1.0 - math::exp(-p[0] * y),
        F::Weibull => 1.0 - math::exp(-math::powf(y / p[1], p[0])),
        F::WeibullPh => 1.0 - math::exp(-p[0] * math::powf(y, p[1])),
        F::Gompertz => 1.0 - math::exp(-p[0] / p[1] * (math::exp(p[1] * y) - 1.0)),
        F::LogLogistic => 1.0 / (1.0 + math::powf(y / p[0], -p[1])),
        F::Frechet => math::exp(-math::powf(y / p[1], -p[0])),
        F::Rayleigh => 1.0 - math::exp(-y * y / (2.0 * p[0] * p[0])),
        F::Pareto => 1.0 - math::powf(p[0] / y, p[1]),
        _ => return None,
    };
    Some(if cdf > 0.0 && cdf.is_finite() {
        Ok(math::ln(cdf))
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
        .map(math::exp)
}

/// `ln P(Y > y)` for the families whose survival function is closed-form; `None` for the four
/// families with no production CDF at all (see [`reference_log_cdf`]). Each survival function is
/// written directly (not as `1 - CDF`), so a tail where the CDF is within rounding of 1 is still
/// accurate; the same is true of the issue #204 extension in [`extended_log_sf`].
pub fn reference_log_sf(family: F, y: f64, p: &[f64]) -> Option<Result<f64, String>> {
    if let Some(result) = extended_log_sf(family, y, p) {
        return Some(result);
    }
    let survival = match family {
        F::Normal => reference_normal_cdf(-(y - p[0]) / p[1]),
        F::Cauchy => 0.5 - math::atan((y - p[0]) / p[1]) / PI,
        F::DoubleExponential => {
            let z = (y - p[0]) / p[1];
            if z < 0.0 {
                1.0 - 0.5 * math::exp(z)
            } else {
                0.5 * math::exp(-z)
            }
        }
        F::Logistic => 1.0 / (1.0 + math::exp((y - p[0]) / p[1])),
        F::Gumbel => -math::exp_m1(-math::exp(-(y - p[0]) / p[1])),
        F::Lognormal => reference_normal_cdf(-(math::ln(y) - p[0]) / p[1]),
        F::Exponential => math::exp(-p[0] * y),
        F::Weibull => math::exp(-math::powf(y / p[1], p[0])),
        F::WeibullPh => math::exp(-p[0] * math::powf(y, p[1])),
        F::Gompertz => math::exp(-p[0] / p[1] * math::exp_m1(p[1] * y)),
        F::LogLogistic => 1.0 / (1.0 + math::powf(y / p[0], p[1])),
        F::Frechet => -math::exp_m1(-math::powf(y / p[1], -p[0])),
        F::Rayleigh => math::exp(-y * y / (2.0 * p[0] * p[0])),
        F::Pareto => math::powf(p[0] / y, p[1]),
        _ => return None,
    };
    Some(if survival > 0.0 && survival.is_finite() {
        Ok(math::ln(survival))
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
        Ok(math::ln(mass))
    } else {
        Err(format!("interval mass {mass} is not representable"))
    })
}

// ---- issue #82 stage 8 oracle extension: incomplete-gamma/-beta and discrete step CDFs
// (issue #204) ---------------------------------------------------------------------------------
//
// Production computes these families' CDFs/SFs with `lgamma_p`/`lgamma_q`/`lgamma_ix` — a
// continued-fraction/series evaluation of the regularized incomplete gamma/beta functions. The
// oracle must not share that algorithm, so: the discrete families are checked by direct pmf
// summation (exact, no series), and the continuous families by numerical quadrature of this
// module's own elementary `reference_log_density` under a smoothing change of variables (the same
// substitutions `library_grid.rs`'s `integrate()` uses for these family shapes), never by forming
// an incomplete gamma/beta value directly.

/// `ln P(Y < y)` for a discrete or continuous stage-8 family; `None` for every other family
/// (handled, if at all, by the elementary closed forms in [`reference_log_cdf`]).
fn extended_log_cdf(family: F, y: f64, p: &[f64]) -> Option<Result<f64, String>> {
    match family {
        F::Poisson
        | F::NegBinomial2
        | F::Binomial
        | F::Bernoulli
        | F::Geometric
        | F::DiscreteUniform
        | F::BetaBinomial
        | F::ShiftedBinomial
        | F::OrderedLogistic => Some(discrete_log_cdf(family, y, p)),
        F::Gamma
        | F::GammaMean
        | F::InvGamma
        | F::ChiSquare
        | F::StudentT
        | F::SkewNormal
        | F::Beta
        | F::BetaProportion => Some(continuous_log_cdf(family, y, p)),
        _ => None,
    }
}

/// `ln P(Y > y)`; see [`extended_log_cdf`].
fn extended_log_sf(family: F, y: f64, p: &[f64]) -> Option<Result<f64, String>> {
    match family {
        F::Poisson
        | F::NegBinomial2
        | F::Binomial
        | F::Bernoulli
        | F::Geometric
        | F::DiscreteUniform
        | F::BetaBinomial
        | F::ShiftedBinomial
        | F::OrderedLogistic => Some(discrete_log_sf(family, y, p)),
        F::Gamma
        | F::GammaMean
        | F::InvGamma
        | F::ChiSquare
        | F::StudentT
        | F::SkewNormal
        | F::Beta
        | F::BetaProportion => Some(continuous_log_sf(family, y, p)),
        _ => None,
    }
}

// -- discrete: direct pmf summation --------------------------------------------------------------

/// The integer lower bound of a discrete stage-8 family's support.
fn discrete_lower_bound(family: F, p: &[f64]) -> f64 {
    match family {
        F::DiscreteUniform | F::ShiftedBinomial | F::OrderedLogistic => {
            if family == F::DiscreteUniform {
                p[0]
            } else {
                1.0
            }
        }
        F::Poisson
        | F::NegBinomial2
        | F::Binomial
        | F::Bernoulli
        | F::Geometric
        | F::BetaBinomial => 0.0,
        _ => unreachable!("discrete_lower_bound called for a non-stage-8-discrete family"),
    }
}

/// The integer upper bound of a discrete stage-8 family's support, `None` when unbounded above.
fn discrete_upper_bound(family: F, p: &[f64]) -> Option<f64> {
    match family {
        F::Binomial | F::BetaBinomial => Some(p[0]),
        F::ShiftedBinomial => Some(p[0] + 1.0),
        F::OrderedLogistic => Some((cutpoints(p).len() + 1) as f64),
        F::Bernoulli => Some(1.0),
        F::DiscreteUniform => Some(p[1]),
        F::Poisson | F::NegBinomial2 | F::Geometric => None,
        _ => unreachable!("discrete_upper_bound called for a non-stage-8-discrete family"),
    }
}

/// `ln P(Y < y)` for a stage-8 discrete family: sums `pmf(k)` over the integers `k` from the
/// support's lower bound up to (not including) `y` — the same strict convention production and the
/// scipy grid use, so `y` at or below the lower bound sums to `0.0` and correctly falls into the
/// `Err` branch (the shared `P = 0` domain-error boundary).
fn discrete_log_cdf(family: F, y: f64, p: &[f64]) -> Result<f64, String> {
    let mut total = 0.0;
    let mut k = discrete_lower_bound(family, p);
    while k < y - 0.5 {
        total += reference_log_density(family, k, p)
            .map(math::exp)
            .unwrap_or(0.0);
        k += 1.0;
    }
    if total > 0.0 && total.is_finite() {
        Ok(math::ln(total))
    } else {
        Err(format!(
            "CDF {total} is not representable on the natural scale"
        ))
    }
}

/// `ln P(Y > y)` for a stage-8 discrete family: sums `pmf(k)` over the integers `k` from `y + 1` up
/// to the support's upper bound, or (for the three unbounded-above families) until the term is
/// negligible relative to the running total. Written as a direct forward sum, not `1 - CDF`, so it
/// stays accurate deep in the right tail.
fn discrete_log_sf(family: F, y: f64, p: &[f64]) -> Result<f64, String> {
    let upper = discrete_upper_bound(family, p);
    let mut total = 0.0_f64;
    let mut k = y + 1.0;
    let mut steps = 0;
    loop {
        if let Some(u) = upper {
            if k > u + 0.5 {
                break;
            }
        }
        let term = reference_log_density(family, k, p)
            .map(math::exp)
            .unwrap_or(0.0);
        total += term;
        steps += 1;
        if upper.is_none() && steps > 20 && term < total * 1e-17 {
            break;
        }
        if steps > 200_000 {
            break; // safety cap; unreached for the grid's moderate parameters
        }
        k += 1.0;
    }
    if total > 0.0 && total.is_finite() {
        Ok(math::ln(total))
    } else {
        Err(format!(
            "survival {total} is not representable on the natural scale"
        ))
    }
}

// -- continuous: quadrature of `reference_log_density` under a smoothing substitution -----------

/// A change of variables `u -> (y, dy/du)` that keeps a stage-8 continuous family's density smooth
/// and finite over a fixed `u`-range, mirroring `library_grid.rs`'s `integrate()` substitutions.
enum Substitution {
    /// `y = exp(u)`, `u` real -- the positive half-line families (no power-law singularity at 0
    /// survives multiplication by the Jacobian `y`).
    Exponential,
    /// `y = centre + scale * tan(u)`, `u` in `(-B, B)` -- the real-line family (`student_t`).
    Tan { centre: f64, scale: f64 },
    /// `y = expit(u)`, `u` real -- the `(0, 1)` families.
    Expit,
}

impl Substitution {
    fn for_family(family: F, p: &[f64]) -> Self {
        match family {
            F::Gamma | F::GammaMean | F::InvGamma | F::ChiSquare => Substitution::Exponential,
            F::StudentT => Substitution::Tan {
                centre: p[1],
                scale: p[2],
            },
            F::Beta | F::BetaProportion => Substitution::Expit,
            _ => {
                unreachable!("Substitution::for_family called for a non-stage-8-continuous family")
            }
        }
    }

    /// The fixed `(lower, upper)` bound on `u` the quadrature integrates within.
    fn bounds(&self) -> (f64, f64) {
        match self {
            Substitution::Exponential | Substitution::Expit => (-40.0, 40.0),
            // `tan` blows up at +/- pi/2; stopped just short of the poles, as in `integrate()`.
            Substitution::Tan { .. } => (-1.569, 1.569),
        }
    }

    /// `(y(u), dy/du)`.
    fn eval(&self, u: f64) -> (f64, f64) {
        match self {
            Substitution::Exponential => (math::exp(u), math::exp(u)),
            Substitution::Tan { centre, scale } => {
                (centre + scale * math::tan(u), scale / math::cos(u).powi(2))
            }
            Substitution::Expit => {
                let y = 1.0 / (1.0 + math::exp(-u));
                (y, y * (1.0 - y))
            }
        }
    }

    /// `u(y)`, the inverse of `eval`'s first component.
    fn inverse(&self, y: f64) -> f64 {
        match self {
            Substitution::Exponential => math::ln(y),
            Substitution::Tan { centre, scale } => math::atan((y - centre) / scale),
            Substitution::Expit => math::ln(y / (1.0 - y)),
        }
    }
}

/// Absolute-mass tolerance for [`continuous_log_cdf`]/[`continuous_log_sf`]'s quadrature: loose
/// enough to keep the per-call evaluation count small (`ks_distance` only needs ~1000 calls per
/// case now, not one per draw, but `production_expressions_match_scipy_and_the_independent_oracle`
/// still holds the resulting `ln(mass)` to `1e-8` relative), yet tight enough to clear that bound
/// with margin across every stage-8 family and case.
const QUADRATURE_TOL: f64 = 1e-10;

/// Adaptive Simpson quadrature of `f` on `[a, b]`: a numerical-integration algorithm, independent
/// of the continued-fraction/series incomplete-gamma/-beta evaluation this oracle is checking.
fn adaptive_simpson(f: &dyn Fn(f64) -> f64, a: f64, b: f64, tol: f64) -> f64 {
    fn simpson(fa: f64, fb: f64, fm: f64, width: f64) -> f64 {
        width / 6.0 * (fa + 4.0 * fm + fb)
    }
    #[allow(clippy::too_many_arguments)]
    fn recurse(
        f: &dyn Fn(f64) -> f64,
        a: f64,
        b: f64,
        fa: f64,
        fb: f64,
        fm: f64,
        whole: f64,
        tol: f64,
        depth: u32,
    ) -> f64 {
        let m = (a + b) / 2.0;
        let (lm, rm) = ((a + m) / 2.0, (m + b) / 2.0);
        let (flm, frm) = (f(lm), f(rm));
        let left = simpson(fa, fm, flm, m - a);
        let right = simpson(fm, fb, frm, b - m);
        let combined = left + right;
        if depth == 0 || (combined - whole).abs() <= 15.0 * tol {
            combined + (combined - whole) / 15.0
        } else {
            recurse(f, a, m, fa, fm, flm, left, tol / 2.0, depth - 1)
                + recurse(f, m, b, fm, fb, frm, right, tol / 2.0, depth - 1)
        }
    }
    let (fa, fb) = (f(a), f(b));
    let m = (a + b) / 2.0;
    let fm = f(m);
    let whole = simpson(fa, fb, fm, b - a);
    recurse(f, a, b, fa, fb, fm, whole, tol, 40)
}

/// Composite Simpson's rule on `n` (even) panels.
fn composite_simpson(f: &dyn Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut total = f(a) + f(b);
    for i in 1..n {
        total += f(a + h * i as f64) * if i % 2 == 1 { 4.0 } else { 2.0 };
    }
    total * h / 3.0
}

/// The substituted integrand `density(y(u)) * dy/du`, `0.0` outside the family's support.
fn substituted_density<'a>(
    family: F,
    sub: &'a Substitution,
    p: &'a [f64],
) -> impl Fn(f64) -> f64 + 'a {
    move |u: f64| {
        let (y, jacobian) = sub.eval(u);
        reference_log_density(family, y, p)
            .map(|ld| math::exp(ld) * jacobian)
            .unwrap_or(0.0)
    }
}

/// `ln P(Y < y)` (`left`) or `ln P(Y > y)` of a skew-normal by composite Simpson in the log of the
/// distance from the threshold, `t = y -/+ e^u`. A deep tail is a positive integral peaked within a
/// tiny distance of `y` (scale `~1/((1 + alpha^2) |z|)`), which the logarithmic variable resolves
/// at every scale from `1e-14 omega` out to the far end of the window (14 scales past the
/// threshold or the location, whichever is further into the tail), whereas an adaptive rule with a
/// halving absolute tolerance cannot converge there. The mass is never formed as `1 - F`.
fn skew_normal_log_mass(y: f64, p: &[f64], left: bool) -> Result<f64, String> {
    let (omega, window) = (p[1], 14.0 * p[1]);
    let sign = if left { -1.0 } else { 1.0 };
    let reach = if left {
        y - y.min(p[0]) + window
    } else {
        y.max(p[0]) - y + window
    };
    let integrand = |u: f64| {
        let distance = math::exp(u);
        reference_log_density(F::SkewNormal, y + sign * distance, p)
            .map(math::exp)
            .unwrap_or(0.0)
            * distance
    };
    let mass = composite_simpson(&integrand, math::ln(1e-14 * omega), math::ln(reach), 6000);
    if mass > 0.0 && mass.is_finite() {
        Ok(math::ln(mass))
    } else {
        Err(format!(
            "mass {mass} is not representable on the natural scale"
        ))
    }
}

/// `ln P(Y < y)` for a stage-8 continuous family, by quadrature from the substituted support's
/// lower bound up to `y`'s image.
fn continuous_log_cdf(family: F, y: f64, p: &[f64]) -> Result<f64, String> {
    if family == F::SkewNormal {
        return skew_normal_log_mass(y, p, true);
    }
    let sub = Substitution::for_family(family, p);
    let (lower, _) = sub.bounds();
    let target = sub.inverse(y);
    let integrand = substituted_density(family, &sub, p);
    let mass = adaptive_simpson(&integrand, lower, target, QUADRATURE_TOL);
    if mass > 0.0 && mass.is_finite() {
        Ok(math::ln(mass))
    } else {
        Err(format!(
            "CDF {mass} is not representable on the natural scale"
        ))
    }
}

/// `ln P(Y > y)` for a stage-8 continuous family, by quadrature from `y`'s image up to the
/// substituted support's upper bound -- a direct right-tail integral, not `1 - CDF`.
fn continuous_log_sf(family: F, y: f64, p: &[f64]) -> Result<f64, String> {
    if family == F::SkewNormal {
        return skew_normal_log_mass(y, p, false);
    }
    let sub = Substitution::for_family(family, p);
    let (_, upper) = sub.bounds();
    let target = sub.inverse(y);
    let integrand = substituted_density(family, &sub, p);
    let mass = adaptive_simpson(&integrand, target, upper, QUADRATURE_TOL);
    if mass > 0.0 && mass.is_finite() {
        Ok(math::ln(mass))
    } else {
        Err(format!(
            "survival {mass} is not representable on the natural scale"
        ))
    }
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
        F::Lognormal => math::exp(p[0] + 0.5 * p[1] * p[1]),
        F::Gamma => p[0] / p[1],
        F::GammaMean => p[0],
        F::ChiSquare => p[0],
        F::Exponential => 1.0 / p[0],
        F::Weibull => p[1] * gamma_fn(1.0 + 1.0 / p[0]),
        F::WeibullPh => math::powf(p[0], -1.0 / p[1]) * gamma_fn(1.0 + 1.0 / p[1]),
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
        // Issue #422: the expected category, summed over the reference's own category masses.
        F::OrderedLogistic => (1..=cutpoints(p).len() + 1)
            .map(|m| {
                let m = m as f64;
                reference_log_density(family, m, p).map_or(0.0, |l| m * math::exp(l))
            })
            .sum(),
        F::Cauchy | F::InvGamma | F::Frechet | F::Pareto | F::Gompertz | F::LogLogistic => {
            return None
        }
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
    let total: f64 = etas.iter().map(|e| math::exp(*e)).sum();
    etas.iter().map(|e| math::exp(*e) / total).collect()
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
            let density = math::exp(reference_log_density(*family, y, params).ok()?);
            let removed: f64 = exclude
                .iter()
                .map(|v| math::exp(reference_log_density(*family, *v, params).unwrap()))
                .sum();
            Some(density / (1.0 - removed))
        }
    }
}

/// `P(Y = y)` (or the density where every component is continuous) of the mixture, on the natural
/// scale, or an error when no component supports `y`. `components` pairs each component with the
/// relative logit of its weight.
pub fn reference_mixed_probability(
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
pub fn reference_mixed_mean(components: &[(ReferenceComponent, f64)]) -> Option<f64> {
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
                    .map(|v| math::exp(reference_log_density(*family, *v, params).unwrap()))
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
