// The Gauss-Legendre tables and Genz's branches read several parallel arrays by index.
#![allow(clippy::needless_range_loop)]

//! Interval probabilities of the latent threshold model for ordinal FREM covariates (issue
//! #302).
//!
//! An ordinal covariate `c` with ordered levels `1..K` is the interval its latent Gaussian
//! coordinate `l` falls in, `c = k` exactly when `tau_{k-1} < l <= tau_k` (`tau_0 = -inf`,
//! `tau_K = +inf`). Given the response effects and the subject's observed continuous covariates,
//! the latent coordinates of its observed ordinal covariates are Gaussian, so a subject's term is
//! the log-probability of a rectangle under a normal law: one interval for one ordinal covariate,
//! a bivariate rectangle for two. Three or more are refused by name.
//!
//! - [`bvn_lower`] is the bivariate standard normal CDF `Phi_2(h, k; rho)` by Genz's BVND
//!   (Drezner & Wesolowsky 1990, Genz 2004): Gauss-Legendre quadrature of 6, 12 or 20 nodes over
//!   the Plackett integral, with the same fixed nodes at every point, written for any derivative
//!   type so the closures differentiate the quadrature exactly through every order they read.
//! - [`rectangle_log_probability`] is `ln P(l in rectangle)` for one or two latent coordinates
//!   on any derivative type, in a form that keeps its digits in both tails.
//! - [`RectangleNll`] is the engine's own: `-ln P` and its gradient and Hessian with respect to
//!   the conditional means, from closed-form identities of `phi` and `Phi`
//!   (`d Phi_2 / dh = phi(h) Phi((k - rho h) / sqrt(1 - rho^2))`), a different route to the same
//!   derivatives from the closures' differentiated quadrature, which the tests compare.

use mantra_types::{math, MantraError, Result};

use crate::{special_functions, DualNumber, ForwardValue, SpecialUnary};

/// A plain number as the derivative type with no derivatives.
fn plain(value: f64) -> ForwardValue {
    ForwardValue::constant(value, 0)
}

/// `Phi(x)` on a plain number.
pub fn normal_cdf(x: f64) -> f64 {
    math::exp(special_functions::ln_ndtr(x))
}

/// [`bvn_lower`] on plain numbers.
pub fn bvn_lower_value(h: f64, k: f64, rho: f64) -> Result<f64> {
    Ok(bvn_lower(&plain(h), &plain(k), &plain(rho))?.value)
}

const TWO_PI: f64 = 2.0 * std::f64::consts::PI;

/// `Phi(x)` on any derivative type.
fn ndtr<T: DualNumber>(x: &T) -> Result<T> {
    Ok(x.special_unary(SpecialUnary::LogNdtr)?.exp())
}

/// Gauss-Legendre nodes on `(-1, 1)`'s positive half and weights for Genz's three rules.
// Genz's tables as published.
#[allow(clippy::excessive_precision)]
fn legendre(r: f64) -> (&'static [f64], &'static [f64]) {
    const W6: [f64; 3] = [0.1713244923791705, 0.3607615730481384, 0.4679139345726904];
    const X6: [f64; 3] = [0.9324695142031522, 0.6612093864662647, 0.2386191860831970];
    const W12: [f64; 6] = [
        0.04717533638651177,
        0.1069393259953183,
        0.1600783285433464,
        0.2031674267230659,
        0.2334925365383547,
        0.2491470458134029,
    ];
    const X12: [f64; 6] = [
        0.9815606342467191,
        0.9041172563704750,
        0.7699026741943050,
        0.5873179542866171,
        0.3678314989981802,
        0.1252334085114692,
    ];
    const W20: [f64; 10] = [
        0.01761400713915212,
        0.04060142980038694,
        0.06267204833410906,
        0.08327674157670475,
        0.1019301198172404,
        0.1181945319615184,
        0.1316886384491766,
        0.1420961093183821,
        0.1491729864726037,
        0.1527533871307259,
    ];
    const X20: [f64; 10] = [
        0.9931285991850949,
        0.9639719272779138,
        0.9122344282513259,
        0.8391169718222188,
        0.7463319064601508,
        0.6360536807265150,
        0.5108670019508271,
        0.3737060887154196,
        0.2277858511416451,
        0.07652652113349733,
    ];
    if r.abs() < 0.3 {
        (&W6, &X6)
    } else if r.abs() < 0.75 {
        (&W12, &X12)
    } else {
        (&W20, &X20)
    }
}

/// `P(X > dh, Y > dk)` for a standard bivariate normal of correlation `r` (Genz's BVNU).
fn bvn_upper<T: DualNumber>(dh: &T, dk: &T, r: &T) -> Result<T> {
    let dimension = dh.dimension();
    let constant = |v: f64| T::constant(v, dimension);
    let rho = r.value();
    if rho == 0.0 {
        return Ok(ndtr(&dh.scale(-1.0))?.multiply(&ndtr(&dk.scale(-1.0))?));
    }
    let (w_half, x_half) = legendre(rho);
    // Nodes `1 - x` and `1 + x` on `(0, 2)`, the weights twice.
    let nodes: Vec<(f64, f64)> = w_half
        .iter()
        .zip(x_half)
        .flat_map(|(&w, &x)| [(w, 1.0 - x), (w, 1.0 + x)])
        .collect();
    let h = dh.clone();
    let mut k = dk.clone();
    let mut hk = h.multiply(&k);
    if rho.abs() < 0.925 {
        let hs = h.multiply(&h).add(&k.multiply(&k)).scale(0.5);
        let asr = r.asin()?.scale(0.5);
        let mut sum = constant(0.0);
        for &(w, x) in &nodes {
            let sn = asr.scale(x).sin();
            let numerator = sn.multiply(&hk).subtract(&hs);
            let denominator = constant(1.0).subtract(&sn.multiply(&sn));
            sum = sum.add(&numerator.divide(&denominator).exp().scale(w));
        }
        let product = ndtr(&h.scale(-1.0))?.multiply(&ndtr(&k.scale(-1.0))?);
        return Ok(sum.multiply(&asr).scale(1.0 / TWO_PI).add(&product));
    }
    if rho < 0.0 {
        k = k.scale(-1.0);
        hk = hk.scale(-1.0);
    }
    let mut bvn = constant(0.0);
    if rho.abs() < 1.0 {
        let as_ = constant(1.0).subtract(&r.multiply(r));
        let a = as_.sqrt()?;
        let diff = h.subtract(&k);
        let bs = diff.multiply(&diff);
        let c = constant(4.0).subtract(&hk).scale(1.0 / 8.0);
        let d = constant(12.0).subtract(&hk).scale(1.0 / 80.0);
        let asr = bs.divide(&as_).add(&hk).scale(-0.5);
        if asr.value() > -100.0 {
            // a exp(asr) (1 - c (bs - as)(1 - d bs)/3 + c d as^2)
            let correction = constant(1.0)
                .subtract(
                    &c.multiply(&bs.subtract(&as_))
                        .multiply(&constant(1.0).subtract(&d.multiply(&bs)))
                        .scale(1.0 / 3.0),
                )
                .add(&c.multiply(&d).multiply(&as_.multiply(&as_)));
            bvn = a.multiply(&asr.exp()).multiply(&correction);
        }
        if hk.value() > -100.0 {
            let b = bs.sqrt()?;
            let sp = ndtr(&b.divide(&a).scale(-1.0))?.scale(TWO_PI.sqrt());
            let factor = constant(1.0).subtract(
                &c.multiply(&bs)
                    .multiply(&constant(1.0).subtract(&d.multiply(&bs)))
                    .scale(1.0 / 3.0),
            );
            bvn = bvn.subtract(
                &hk.scale(-0.5)
                    .exp()
                    .multiply(&sp)
                    .multiply(&b)
                    .multiply(&factor),
            );
        }
        let a = a.scale(0.5);
        let mut sum = constant(0.0);
        for &(w, x) in &nodes {
            let ax = a.scale(x);
            let xs = ax.multiply(&ax);
            let asr = bs.divide(&xs).add(&hk).scale(-0.5);
            if asr.value() <= -100.0 {
                continue;
            }
            let sp = constant(1.0).add(
                &c.multiply(&xs)
                    .multiply(&constant(1.0).add(&d.scale(5.0).multiply(&xs))),
            );
            let rs = constant(1.0).subtract(&xs).sqrt()?;
            let one_rs = constant(1.0).add(&rs);
            let ep = hk
                .scale(-0.5)
                .multiply(&xs)
                .divide(&one_rs.multiply(&one_rs))
                .exp()
                .divide(&rs);
            sum = sum.add(&asr.exp().multiply(&sp.subtract(&ep)).scale(w));
        }
        bvn = a.multiply(&sum).subtract(&bvn).scale(1.0 / TWO_PI);
    }
    if rho > 0.0 {
        let larger = if h.value() >= k.value() { &h } else { &k };
        Ok(bvn.add(&ndtr(&larger.scale(-1.0))?))
    } else if h.value() >= k.value() {
        Ok(bvn.scale(-1.0))
    } else {
        let l = if h.value() < 0.0 {
            ndtr(&k)?.subtract(&ndtr(&h)?)
        } else {
            ndtr(&h.scale(-1.0))?.subtract(&ndtr(&k.scale(-1.0))?)
        };
        Ok(l.subtract(&bvn))
    }
}

/// `Phi_2(h, k; rho) = P(X <= h, Y <= k)` for a standard bivariate normal of correlation `rho`,
/// `|rho| < 1`, on any derivative type (see the module documentation).
pub fn bvn_lower<T: DualNumber>(h: &T, k: &T, rho: &T) -> Result<T> {
    if rho.value().abs().partial_cmp(&1.0) != Some(std::cmp::Ordering::Less) {
        return Err(MantraError::Numerical(format!(
            "a bivariate normal probability needs a correlation inside (-1, 1), not {}",
            rho.value()
        )));
    }
    bvn_upper(&h.scale(-1.0), &k.scale(-1.0), rho)
}

/// `ln P(lower < l <= upper)` for `l ~ N(m, s^2)`, a bound `None` where it is infinite, on any
/// derivative type: through `ln Phi` of the tail that keeps the digits.
fn interval_log_probability<T: DualNumber>(
    m: &T,
    s: &T,
    lower: Option<&T>,
    upper: Option<&T>,
) -> Result<T> {
    let standard = |bound: &T| bound.subtract(m).divide(s);
    let alpha = lower.map(&standard);
    let beta = upper.map(&standard);
    let log_ndtr = |x: &T| x.special_unary(SpecialUnary::LogNdtr);
    // Above the mean, the upper tail: `P = Phi(-alpha) - Phi(-beta)`.
    let upper_tail = alpha.as_ref().is_some_and(|a| a.value() > 0.0);
    let (big, small) = if upper_tail {
        (
            log_ndtr(&alpha.as_ref().expect("checked").scale(-1.0))?,
            beta.as_ref()
                .map(|b| log_ndtr(&b.scale(-1.0)))
                .transpose()?,
        )
    } else {
        (
            match &beta {
                Some(b) => log_ndtr(b)?,
                None => T::constant(0.0, m.dimension()),
            },
            alpha.as_ref().map(&log_ndtr).transpose()?,
        )
    };
    match small {
        None => Ok(big),
        Some(small) => {
            let ratio = small.subtract(&big).exp().scale(-1.0);
            Ok(big.add(&ratio.special_unary(SpecialUnary::Log1p)?))
        }
    }
}

/// One latent coordinate's interval: its conditional mean and standard deviation, and its
/// bounds, `None` where infinite.
pub struct LatentInterval<T> {
    pub mean: T,
    pub sd: T,
    pub lower: Option<T>,
    pub upper: Option<T>,
}

/// `ln P` of a subject's observed ordinal covariates' rectangle on any derivative type: one
/// latent interval, or two with the correlation `rho` of their conditional law.
pub fn rectangle_log_probability<T: DualNumber>(
    intervals: &[LatentInterval<T>],
    rho: Option<&T>,
) -> Result<T> {
    match intervals {
        [one] => {
            interval_log_probability(&one.mean, &one.sd, one.lower.as_ref(), one.upper.as_ref())
        }
        [first, second] => {
            let rho = rho.ok_or_else(|| {
                MantraError::Validation("two latent intervals need their correlation".into())
            })?;
            let dimension = first.mean.dimension();
            let standard = |interval: &LatentInterval<T>, bound: &Option<T>| {
                bound
                    .as_ref()
                    .map(|b| b.subtract(&interval.mean).divide(&interval.sd))
            };
            let (a1, b1) = (standard(first, &first.lower), standard(first, &first.upper));
            let (a2, b2) = (
                standard(second, &second.lower),
                standard(second, &second.upper),
            );
            // `Phi_2` at a corner, a bound `None` on the lower side is `-inf` (zero) and on the
            // upper side `+inf` (the other margin).
            let corner =
                |h: &Option<T>, h_upper: bool, k: &Option<T>, k_upper: bool| -> Result<T> {
                    match (h, k) {
                        (None, _) if !h_upper => Ok(T::constant(0.0, dimension)),
                        (_, None) if !k_upper => Ok(T::constant(0.0, dimension)),
                        (None, None) => Ok(T::constant(1.0, dimension)),
                        (None, Some(k)) => ndtr(k),
                        (Some(h), None) => ndtr(h),
                        (Some(h), Some(k)) => bvn_lower(h, k, rho),
                    }
                };
            let probability = corner(&b1, true, &b2, true)?
                .subtract(&corner(&a1, false, &b2, true)?)
                .subtract(&corner(&b1, true, &a2, false)?)
                .add(&corner(&a1, false, &a2, false)?);
            if probability.value().partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                return Err(MantraError::Numerical(format!(
                    "the probability of an ordinal rectangle is {} in floating point; the levels \
                     recorded are farther in the tails than a bivariate probability keeps digits",
                    probability.value()
                )));
            }
            probability.log()
        }
        _ => Err(MantraError::Unsupported(format!(
            "{} ordinal covariates observed together: their rectangle probability needs a normal \
             law of that dimension, which is supported for one and two (issue #302)",
            intervals.len()
        ))),
    }
}

/// `ln phi(x)`.
fn ln_phi(x: f64) -> f64 {
    -0.5 * x * x - 0.5 * math::ln(TWO_PI)
}

/// `-ln P` of a rectangle with its gradient and Hessian in the conditional means, from
/// closed-form identities (see the module documentation).
#[derive(Debug, Clone, PartialEq)]
pub struct RectangleNll {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}

impl RectangleNll {
    /// At conditional means `means`, standard deviations `sds`, correlation `rho` (two only) and
    /// bounds.
    pub fn at(
        means: &[f64],
        sds: &[f64],
        rho: f64,
        bounds: &[(Option<f64>, Option<f64>)],
    ) -> Result<Self> {
        match means.len() {
            1 => Self::one(means[0], sds[0], bounds[0]),
            2 => Self::two(means, sds, rho, bounds),
            n => Err(MantraError::Unsupported(format!(
                "{n} ordinal covariates observed together (issue #302 supports one and two)"
            ))),
        }
    }

    /// [`Self::at`] with the derivatives in the bounds instead: each interval's lower bound, then its
    /// upper one, an infinite bound's zero (issue #494).
    pub fn by_bounds(
        means: &[f64],
        sds: &[f64],
        rho: f64,
        bounds: &[(Option<f64>, Option<f64>)],
    ) -> Result<Self> {
        let k = 2 * means.len();
        let standard = |i: usize| {
            let of = |bound: Option<f64>| bound.map(|b| (b - means[i]) / sds[i]);
            (of(bounds[i].0), of(bounds[i].1))
        };
        // The value, and `P`'s derivatives in the standardized bounds over `P`.
        let value = Self::at(means, sds, rho, bounds)?.value;
        let over = |x: f64, others: f64| math::exp(ln_phi(x) + value) * others;
        let mut first = vec![0.0; k];
        let mut second = vec![vec![0.0; k]; k];
        if means.len() == 1 {
            for (a, bound) in [standard(0).0, standard(0).1].into_iter().enumerate() {
                let Some(x) = bound else { continue };
                first[a] = [-1.0, 1.0][a] * over(x, 1.0);
                second[a][a] = -x * first[a];
            }
        } else {
            let r = (1.0 - rho * rho).sqrt();
            let sides = [standard(0), standard(1)];
            // `P = sum sign Phi_2(h, k)`: an infinite upper bound's corner is the other margin, an
            // infinite lower one's is zero.
            for (i, j) in [(0, 1), (1, 0)] {
                for (a, bound) in [sides[i].0, sides[i].1].into_iter().enumerate() {
                    let Some(h) = bound else { continue };
                    let at = 2 * i + a;
                    for (b, other) in [sides[j].0, sides[j].1].into_iter().enumerate() {
                        let sign = if a == b { 1.0 } else { -1.0 };
                        let Some(other) = other else {
                            if b == 1 {
                                first[at] += sign * over(h, 1.0);
                                second[at][at] -= sign * h * over(h, 1.0);
                            }
                            continue;
                        };
                        let u = (other - rho * h) / r;
                        let (inside, density) = (normal_cdf(u), math::exp(ln_phi(u)));
                        first[at] += sign * over(h, inside);
                        second[at][at] -= sign * over(h, h * inside + rho / r * density);
                        second[at][2 * j + b] += sign * over(h, density / r);
                    }
                }
            }
        }
        let scale = |a: usize| sds[a / 2];
        Ok(Self {
            value,
            gradient: (0..k).map(|a| -first[a] / scale(a)).collect(),
            hessian: (0..k)
                .map(|a| {
                    let of =
                        |b: usize| (first[a] * first[b] - second[a][b]) / (scale(a) * scale(b));
                    (0..k).map(of).collect()
                })
                .collect(),
        })
    }

    fn one(m: f64, s: f64, (lower, upper): (Option<f64>, Option<f64>)) -> Result<Self> {
        let alpha = lower.map(|a| (a - m) / s);
        let beta = upper.map(|b| (b - m) / s);
        let log_p = interval_log_probability(
            &plain(m),
            &plain(s),
            lower.map(plain).as_ref(),
            upper.map(plain).as_ref(),
        )?
        .value;
        // `phi(x) / P` at each finite standardized bound, zero at an infinite one.
        let ratio = |x: Option<f64>| x.map_or(0.0, |x| math::exp(ln_phi(x) - log_p));
        let (ra, rb) = (ratio(alpha), ratio(beta));
        // dP/dm = (phi(alpha) - phi(beta)) / s; d2P/dm2 = (alpha phi(alpha) - beta phi(beta)) / s^2.
        let first = (ra - rb) / s;
        let second = (alpha.map_or(0.0, |a| a * ra) - beta.map_or(0.0, |b| b * rb)) / (s * s);
        Ok(Self {
            value: -log_p,
            gradient: vec![-first],
            hessian: vec![vec![-second + first * first]],
        })
    }

    fn two(
        means: &[f64],
        sds: &[f64],
        rho: f64,
        bounds: &[(Option<f64>, Option<f64>)],
    ) -> Result<Self> {
        let r = (1.0 - rho * rho).sqrt();
        let ndtr = |x: f64| math::exp(special_functions::ln_ndtr(x));
        let phi = |x: f64| math::exp(ln_phi(x));
        // The rectangle's corners: standardized bounds and the sign of each in `P`.
        let x: Vec<(Option<f64>, Option<f64>)> = (0..2)
            .map(|i| {
                (
                    bounds[i].0.map(|a| (a - means[i]) / sds[i]),
                    bounds[i].1.map(|b| (b - means[i]) / sds[i]),
                )
            })
            .collect();
        let corners = [
            (x[0].1, true, x[1].1, true, 1.0),
            (x[0].0, false, x[1].1, true, -1.0),
            (x[0].1, true, x[1].0, false, -1.0),
            (x[0].0, false, x[1].0, false, 1.0),
        ];
        let mut probability = 0.0;
        let mut dp = [0.0; 2];
        let mut d2p = [[0.0; 2]; 2];
        for &(h, h_upper, k, k_upper, sign) in &corners {
            // An infinite lower bound zeroes its corner; an infinite upper bound leaves a margin.
            if (h.is_none() && !h_upper) || (k.is_none() && !k_upper) {
                continue;
            }
            match (h, k) {
                (None, None) => probability += sign,
                (None, Some(k)) => {
                    probability += sign * ndtr(k);
                    dp[1] += sign * phi(k);
                    d2p[1][1] += -sign * k * phi(k);
                }
                (Some(h), None) => {
                    probability += sign * ndtr(h);
                    dp[0] += sign * phi(h);
                    d2p[0][0] += -sign * h * phi(h);
                }
                (Some(h), Some(k)) => {
                    probability += sign * bvn_lower_value(h, k, rho)?;
                    let (u, v) = ((k - rho * h) / r, (h - rho * k) / r);
                    dp[0] += sign * phi(h) * ndtr(u);
                    dp[1] += sign * phi(k) * ndtr(v);
                    d2p[0][0] += sign * (-h * phi(h) * ndtr(u) - rho / r * phi(h) * phi(u));
                    d2p[1][1] += sign * (-k * phi(k) * ndtr(v) - rho / r * phi(k) * phi(v));
                    let density = phi(h) * phi(u) / r;
                    d2p[0][1] += sign * density;
                    d2p[1][0] += sign * density;
                }
            }
        }
        if probability.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(MantraError::Numerical(format!(
                "the probability of an ordinal rectangle is {probability} in floating point"
            )));
        }
        // In the means: `d x_i / d m_i = -1 / s_i`.
        let gradient_p: Vec<f64> = (0..2).map(|i| -dp[i] / sds[i]).collect();
        let hessian_p: Vec<Vec<f64>> = (0..2)
            .map(|i| (0..2).map(|j| d2p[i][j] / (sds[i] * sds[j])).collect())
            .collect();
        Ok(Self {
            value: -math::ln(probability),
            gradient: gradient_p.iter().map(|g| -g / probability).collect(),
            hessian: (0..2)
                .map(|i| {
                    (0..2)
                        .map(|j| {
                            -hessian_p[i][j] / probability
                                + gradient_p[i] * gradient_p[j] / (probability * probability)
                        })
                        .collect()
                })
                .collect(),
        })
    }
}

/// Checks the ordinal covariates of a FREM section (`(declaration, latent effect, thresholds)`,
/// in order) and compiles their threshold models: two levels or more, a reference among them,
/// `K - 1` strictly increasing `covariate_threshold` parameters, at most two ordinal covariates,
/// and no `covariate_threshold` parameter the section does not name.
pub(crate) fn compile_ordinals(
    model: &crate::ScientificModel,
    ordinals: &[(
        &crate::frem_categorical::FremCategorical,
        &mantra_types::SemanticId,
        &[mantra_types::SemanticId],
    )],
) -> Result<Vec<crate::frem::CompiledOrdinal>> {
    use crate::{ParameterDomain, ParameterRole};
    let invalid = |message: String| MantraError::Validation(message);
    if ordinals.len() > 2 {
        return Err(MantraError::Unsupported(format!(
            "a FREM section declares {} ordinal covariates under the threshold model; their joint \
             interval probability is supported for one and two (issue #302), so model the others \
             under the general location model",
            ordinals.len()
        )));
    }
    let mut named = std::collections::BTreeSet::new();
    let mut compiled = Vec::with_capacity(ordinals.len());
    for (declaration, _, thresholds) in ordinals {
        let name = &declaration.covariate.0;
        let levels = &declaration.levels;
        let unique: std::collections::BTreeSet<&String> = levels.iter().collect();
        if levels.len() < 2 || unique.len() != levels.len() {
            return Err(invalid(format!(
                "ordinal FREM covariate {name} declares {} level(s), some repeated; it needs two \
                 or more distinct levels in their order",
                levels.len()
            )));
        }
        let reference = levels
            .iter()
            .position(|l| *l == declaration.reference)
            .ok_or_else(|| {
                invalid(format!(
                    "ordinal FREM covariate {name}'s reference {} is not one of its levels",
                    declaration.reference
                ))
            })?;
        if thresholds.len() + 1 != levels.len() {
            return Err(invalid(format!(
                "ordinal FREM covariate {name} has {} levels and {} thresholds; the threshold \
                 model has one fewer threshold than levels",
                levels.len(),
                thresholds.len()
            )));
        }
        let mut values = Vec::with_capacity(thresholds.len());
        for id in thresholds.iter() {
            if !named.insert(id.clone()) {
                return Err(invalid(format!(
                    "threshold parameter {} is named more than once",
                    id.0
                )));
            }
            let parameter = model
                .parameters
                .iter()
                .find(|p| p.id == *id)
                .ok_or_else(|| invalid(format!("threshold parameter {} is not declared", id.0)))?;
            let dimensionless = parameter.unit.signature().is_ok_and(|s| {
                s.dimension()
                    == mantra_types::Unit { symbol: "1".into() }
                        .signature()
                        .expect("1")
                        .dimension()
            });
            if parameter.role != ParameterRole::CovariateThreshold
                || parameter.domain != ParameterDomain::Real
                || !dimensionless
                || !parameter.value.is_finite()
            {
                return Err(invalid(format!(
                    "threshold parameter {} must have role 'covariate_threshold', domain 'real', \
                     a dimensionless unit and a finite value",
                    id.0
                )));
            }
            values.push(parameter.value);
        }
        if values
            .windows(2)
            .any(|w| w[1].partial_cmp(&w[0]) != Some(std::cmp::Ordering::Greater))
        {
            return Err(invalid(format!(
                "ordinal FREM covariate {name}'s thresholds {values:?} must increase strictly"
            )));
        }
        compiled.push(crate::frem::CompiledOrdinal {
            levels: levels.clone(),
            reference,
            thresholds: thresholds.to_vec(),
            values,
        });
    }
    if let Some(orphan) = model
        .parameters
        .iter()
        .find(|p| p.role == ParameterRole::CovariateThreshold && !named.contains(&p.id))
    {
        return Err(invalid(format!(
            "parameter {} has role 'covariate_threshold' but no ordinal FREM covariate names it",
            orphan.id.0
        )));
    }
    Ok(compiled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ForwardValue;

    /// `Phi_2` by Simpson's rule on a fine grid of `phi(x) Phi((k - rho x) / r)`: a test-only
    /// cross-check of the quadrature; the independent oracle is `mantra-reference`'s.
    fn simpson(h: f64, k: f64, rho: f64) -> f64 {
        let r = (1.0 - rho * rho).sqrt();
        let (a, n) = (-12.0_f64, 20_000);
        let step = (h - a) / n as f64;
        let f = |x: f64| {
            math::exp(ln_phi(x)) * math::exp(special_functions::ln_ndtr((k - rho * x) / r))
        };
        let mut total = f(a) + f(h);
        for i in 1..n {
            total += if i % 2 == 1 { 4.0 } else { 2.0 } * f(a + i as f64 * step);
        }
        total * step / 3.0
    }

    #[test]
    fn genz_matches_a_fine_quadrature_in_every_branch() {
        for &rho in &[-0.97, -0.8, -0.5, -0.1, 0.0, 0.2, 0.6, 0.9, 0.95, 0.995] {
            for &(h, k) in &[
                (-1.5, 0.3),
                (0.4, 0.9),
                (2.0, -0.5),
                (-0.2, -0.2),
                (1.1, 1.1),
            ] {
                let genz = bvn_lower_value(h, k, rho).unwrap();
                let fine = simpson(h, k, rho);
                assert!(
                    (genz - fine).abs() < 2e-9,
                    "({h}, {k}, {rho}): {genz} vs {fine}"
                );
            }
        }
    }

    #[test]
    fn the_closed_form_derivatives_are_the_quadratures_derivatives() {
        // One and two latent coordinates, finite and infinite bounds, both tails.
        type Case = (Vec<f64>, Vec<f64>, f64, Vec<(Option<f64>, Option<f64>)>);
        let cases: Vec<Case> = vec![
            (vec![0.3], vec![1.2], 0.0, vec![(Some(-0.5), Some(1.0))]),
            (vec![-3.0], vec![0.7], 0.0, vec![(Some(1.0), None)]),
            (vec![4.0], vec![0.9], 0.0, vec![(None, Some(-0.2))]),
            (
                vec![0.2, -0.4],
                vec![1.1, 0.8],
                0.55,
                vec![(Some(-0.3), Some(0.9)), (None, Some(0.1))],
            ),
            (
                vec![0.1, 0.6],
                vec![0.9, 1.3],
                -0.94,
                vec![(Some(0.2), None), (Some(-1.0), Some(1.4))],
            ),
        ];
        for (means, sds, rho, bounds) in cases {
            let closed = RectangleNll::at(&means, &sds, rho, &bounds).unwrap();
            let n = means.len();
            let seeded: Vec<ForwardValue> = (0..n)
                .map(|i| {
                    let mut g = vec![0.0; n];
                    g[i] = 1.0;
                    ForwardValue::with_gradient(means[i], &g).unwrap()
                })
                .collect();
            let constant = |v: f64| ForwardValue::constant(v, n);
            let intervals: Vec<LatentInterval<ForwardValue>> = (0..n)
                .map(|i| LatentInterval {
                    mean: seeded[i].clone(),
                    sd: constant(sds[i]),
                    lower: bounds[i].0.map(constant),
                    upper: bounds[i].1.map(constant),
                })
                .collect();
            let rho_dual = constant(rho);
            let dual =
                rectangle_log_probability(&intervals, (n == 2).then_some(&rho_dual)).unwrap();
            assert!((closed.value + dual.value).abs() < 1e-12);
            for i in 0..n {
                assert!(
                    (closed.gradient[i] + dual.derivatives[i]).abs() < 1e-9,
                    "{means:?} gradient {i}: {} vs {}",
                    closed.gradient[i],
                    -dual.derivatives[i]
                );
            }
            // The Hessian against differences of the closed-form gradient.
            let h = 1e-6;
            for j in 0..n {
                let (mut plus, mut minus) = (means.clone(), means.clone());
                plus[j] += h;
                minus[j] -= h;
                let gp = RectangleNll::at(&plus, &sds, rho, &bounds)
                    .unwrap()
                    .gradient;
                let gm = RectangleNll::at(&minus, &sds, rho, &bounds)
                    .unwrap()
                    .gradient;
                for i in 0..n {
                    let fd = (gp[i] - gm[i]) / (2.0 * h);
                    assert!(
                        (closed.hessian[i][j] - fd).abs() < 1e-6 * fd.abs().max(1.0),
                        "{means:?} Hessian ({i}, {j}): {} vs {fd}",
                        closed.hessian[i][j]
                    );
                }
            }
        }
    }

    #[test]
    fn three_ordinal_covariates_together_are_refused() {
        let interval = || LatentInterval {
            mean: plain(0.0),
            sd: plain(1.0),
            lower: Some(plain(0.0)),
            upper: None,
        };
        let error =
            rectangle_log_probability(&[interval(), interval(), interval()], Some(&plain(0.0)))
                .unwrap_err()
                .to_string();
        assert!(error.contains("supported for one and two"), "{error}");
    }

    /// Issue #494: the derivatives in the bounds are central differences of the value, an infinite
    /// bound's are zero, and moving both of an interval's bounds together is moving its mean back.
    #[test]
    fn the_derivatives_in_the_bounds_are_the_values_differences() {
        type Case = (Vec<f64>, Vec<f64>, f64, Vec<(Option<f64>, Option<f64>)>);
        let cases: Vec<Case> = vec![
            (vec![0.3], vec![1.2], 0.0, vec![(Some(-0.5), Some(1.0))]),
            (vec![-1.0], vec![0.7], 0.0, vec![(Some(1.0), None)]),
            (vec![2.0], vec![0.9], 0.0, vec![(None, Some(-0.2))]),
            (
                vec![0.2, -0.4],
                vec![1.1, 0.8],
                0.55,
                vec![(Some(-0.3), Some(0.9)), (None, Some(0.1))],
            ),
            (
                vec![0.1, 0.6],
                vec![0.9, 1.3],
                -0.8,
                vec![(Some(0.2), None), (Some(-1.0), Some(1.4))],
            ),
        ];
        for (means, sds, rho, bounds) in cases {
            let k = 2 * means.len();
            let found = RectangleNll::by_bounds(&means, &sds, rho, &bounds).unwrap();
            let moved = |by: &[(usize, f64)]| {
                let mut bounds = bounds.clone();
                for &(a, step) in by {
                    let side = if a % 2 == 0 {
                        &mut bounds[a / 2].0
                    } else {
                        &mut bounds[a / 2].1
                    };
                    *side = side.map(|b| b + step);
                }
                RectangleNll::at(&means, &sds, rho, &bounds).unwrap()
            };
            let h = 1e-4;
            for a in 0..k {
                let slope = (moved(&[(a, h)]).value - moved(&[(a, -h)]).value) / (2.0 * h);
                assert!((found.gradient[a] - slope).abs() < 1e-6, "{a}: {slope}");
                for b in 0..k {
                    let corner = |s: f64, t: f64| moved(&[(a, s * h), (b, t * h)]).value;
                    let mixed = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                        + corner(-1.0, -1.0))
                        / (4.0 * h * h);
                    let entry = found.hessian[a][b];
                    assert!((entry - mixed).abs() < 1e-5, "{a} {b}: {entry} vs {mixed}");
                }
            }
            let at = RectangleNll::at(&means, &sds, rho, &bounds).unwrap();
            for i in 0..means.len() {
                let together = found.gradient[2 * i] + found.gradient[2 * i + 1];
                assert!((together + at.gradient[i]).abs() < 1e-9);
            }
        }
    }
}
