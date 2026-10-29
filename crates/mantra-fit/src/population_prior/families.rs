//! The scalar densities of a population prior, as `-log p(v)` with its first and second derivatives
//! in the factor's own variable `v` (a natural value or a chart coordinate). Normalizing constants
//! are included; a truncation's normalizer is a constant and enters the value only.

use super::document::{student_t_scale, ScalarFamily};
use mantra_model::special::{ln_gamma, ln_ndtr, regularized_incomplete_beta};
use mantra_types::{math, MantraError, Result};

const LN_2PI: f64 = 1.837_877_066_409_345_5;

/// A resolved scalar density: the family with its numbers, and the interval it is truncated to.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ScalarDensity {
    pub(crate) kind: ScalarKind,
    /// `ln Z` of a truncation to `(lower, upper)`; `0` when untruncated.
    pub(crate) log_truncation: f64,
    pub(crate) truncation: Option<(Option<f64>, Option<f64>)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ScalarKind {
    Normal { mean: f64, sd: f64 },
    Lognormal { mu: f64, sigma: f64 },
    StudentT { nu: f64, location: f64, scale: f64 },
    Beta { alpha: f64, beta: f64 },
    InverseGamma { alpha: f64, beta: f64 },
}

/// `-log p(v)` and its first two derivatives in `v`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Jet {
    pub(crate) value: f64,
    pub(crate) first: f64,
    pub(crate) second: f64,
}

fn student_t_cdf(t: f64, nu: f64) -> f64 {
    let tail = 0.5 * regularized_incomplete_beta(nu / (nu + t * t), 0.5 * nu, 0.5);
    if t < 0.0 {
        tail
    } else {
        1.0 - tail
    }
}

impl ScalarKind {
    pub(crate) fn from_family(family: &ScalarFamily) -> Result<Self> {
        Ok(match family {
            ScalarFamily::Normal { mean, dispersion } => Self::Normal {
                mean: *mean,
                sd: dispersion.sd(*mean)?,
            },
            ScalarFamily::Lognormal { .. } => {
                let (mu, sigma) = family.lognormal_parameters()?;
                Self::Lognormal { mu, sigma }
            }
            ScalarFamily::StudentT {
                nu,
                location,
                dispersion,
            } => Self::StudentT {
                nu: *nu,
                location: *location,
                scale: student_t_scale(*nu, dispersion)?,
            },
            ScalarFamily::Beta { alpha, beta } => Self::Beta {
                alpha: *alpha,
                beta: *beta,
            },
            ScalarFamily::InverseGamma { alpha, beta } => Self::InverseGamma {
                alpha: *alpha,
                beta: *beta,
            },
        })
    }

    /// The untruncated `-log p(v)` with its derivatives. `v` is inside the support (resolution
    /// guarantees the parameter's domain lies within it).
    pub(crate) fn jet(&self, v: f64) -> Jet {
        match *self {
            Self::Normal { mean, sd } => {
                let z = (v - mean) / sd;
                Jet {
                    value: 0.5 * z * z + math::ln(sd) + 0.5 * LN_2PI,
                    first: z / sd,
                    second: 1.0 / (sd * sd),
                }
            }
            Self::Lognormal { mu, sigma } => {
                let l = math::ln(v);
                let z = (l - mu) / sigma;
                let s2 = sigma * sigma;
                Jet {
                    value: l + 0.5 * z * z + math::ln(sigma) + 0.5 * LN_2PI,
                    first: (1.0 + (l - mu) / s2) / v,
                    second: (-1.0 + (1.0 - (l - mu)) / s2) / (v * v),
                }
            }
            Self::StudentT {
                nu,
                location,
                scale,
            } => {
                let z = (v - location) / scale;
                let u = nu + z * z;
                Jet {
                    value: -ln_gamma(0.5 * (nu + 1.0))
                        + ln_gamma(0.5 * nu)
                        + 0.5 * math::ln(nu * std::f64::consts::PI)
                        + math::ln(scale)
                        + 0.5 * (nu + 1.0) * math::ln(u / nu),
                    first: (nu + 1.0) * z / (scale * u),
                    second: (nu + 1.0) * (nu - z * z) / (scale * scale * u * u),
                }
            }
            Self::Beta { alpha, beta } => Jet {
                value: -(alpha - 1.0) * math::ln(v) - (beta - 1.0) * math::ln(1.0 - v)
                    + ln_gamma(alpha)
                    + ln_gamma(beta)
                    - ln_gamma(alpha + beta),
                first: -(alpha - 1.0) / v + (beta - 1.0) / (1.0 - v),
                second: (alpha - 1.0) / (v * v) + (beta - 1.0) / ((1.0 - v) * (1.0 - v)),
            },
            Self::InverseGamma { alpha, beta } => Jet {
                value: -alpha * math::ln(beta)
                    + ln_gamma(alpha)
                    + (alpha + 1.0) * math::ln(v)
                    + beta / v,
                first: (alpha + 1.0) / v - beta / (v * v),
                second: -(alpha + 1.0) / (v * v) + 2.0 * beta / (v * v * v),
            },
        }
    }

    /// `ln Z` for the truncation of this density to `(lower, upper)`: the probability the
    /// untruncated density gives the interval. Only normal and Student-t are ever truncated.
    pub(crate) fn log_truncation(&self, lower: Option<f64>, upper: Option<f64>) -> Result<f64> {
        let value = match *self {
            Self::Normal { mean, sd } => {
                let standardize = |x: f64| (x - mean) / sd;
                let lower = lower.map(standardize);
                let upper = upper.map(standardize);
                let cdf = |x: f64| math::exp(ln_ndtr(x));
                let ln_cdf = |x: f64| ln_ndtr(x);
                match (lower, upper) {
                    (None, None) => 0.0,
                    (Some(a), None) => ln_cdf(-a),
                    (None, Some(b)) => ln_cdf(b),
                    (Some(a), Some(b)) => {
                        let p = if a > 0.0 {
                            cdf(-a) - cdf(-b)
                        } else {
                            cdf(b) - cdf(a)
                        };
                        math::ln(p)
                    }
                }
            }
            Self::StudentT {
                nu,
                location,
                scale,
            } => {
                let standardize = |x: f64| (x - location) / scale;
                let (lower, upper) = (lower.map(standardize), upper.map(standardize));
                let cdf = |t: f64| student_t_cdf(t, nu);
                let ln_cdf = |t: f64| math::ln(student_t_cdf(t, nu));
                match (lower, upper) {
                    (None, None) => 0.0,
                    // A Student-t is symmetric: P(T > a) = F(-a).
                    (Some(a), None) => ln_cdf(-a),
                    (None, Some(b)) => ln_cdf(b),
                    (Some(a), Some(b)) => {
                        let p = if a > 0.0 {
                            cdf(-a) - cdf(-b)
                        } else {
                            cdf(b) - cdf(a)
                        };
                        math::ln(p)
                    }
                }
            }
            _ => {
                return Err(MantraError::Validation(
                    "population prior: only normal and Student-t factors are truncated".into(),
                ))
            }
        };
        if !value.is_finite() {
            return Err(MantraError::Validation(format!(
                "population prior: the declared density gives the parameter's domain no \
                 probability that can be represented (ln Z = {value}); it cannot be truncated to \
                 it"
            )));
        }
        Ok(value)
    }
}

impl ScalarDensity {
    /// `-log p(v)` of the (possibly truncated) density.
    pub(crate) fn jet(&self, v: f64) -> Jet {
        let mut jet = self.kind.jet(v);
        jet.value += self.log_truncation;
        jet
    }
}
