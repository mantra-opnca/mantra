//! An independent oracle of aggregate contributions derived from an individual model (issue
//! #207, `docs/aggregate-integration.md`, `validation/aggregate_integration/`).
//!
//! An arm's individuals are draws of a standard normal vector `u` (covariates and subject effects
//! are functions of it that the caller writes) and each reports an observation with mean `m(u)`
//! and variance `v(u)`. Everything here is written from that statement alone:
//!
//! - the integrated moments are a tensor Gauss-Hermite sum over `u` with this crate's own rule
//!   ([`crate::agq::hermite_rule`], Newton on the recurrence), never the production rule, Sobol'
//!   points or moving basis;
//! - derivatives are dense second-order jets ([`crate::frem_geometry::Jet2`]) through the same
//!   finite sum, never the engine's sensitivities;
//! - shared effects are integrated by a nested rule over the product of what shares them, and
//!   the linear-Gaussian closed forms the tests hold it to are written out by hand;
//! - the plausible wrong reductions are variants, so a test shows each is told apart.

// Index loops mirror the formulas they are checked against.
#![allow(clippy::needless_range_loop)]

use crate::agq::hermite_rule;
use crate::frem_geometry::{jet_cholesky, jet_gaussian_loglik, Jet2};
use mantra_types::math;

/// One individual's reported-scale moments at each of an arm's records.
#[derive(Debug, Clone)]
pub struct IndividualMoments {
    /// `E[Y_t | u]`.
    pub mean: Vec<Jet2>,
    /// `Var(Y_t | u)`.
    pub variance: Vec<Jet2>,
}

/// An arm's integrated moments: `mean[t] = E[m_t]` and `covariance[t][s] = Cov[m_t, m_s] + [t =
/// s] E[v_t]`, the covariance of one individual's records. The covariance of the arm's means is
/// this over `n`.
#[derive(Debug, Clone)]
pub struct IntegratedMoments {
    pub mean: Vec<Jet2>,
    pub covariance: Vec<Vec<Jet2>>,
}

/// How the moments are reduced. Every variant but `Right` is a mistake a test must tell apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    /// `E[m]`, and `Cov[m] + diag E[v]`.
    Right,
    /// The individual at `u = 0` taken for the arm: no averaging, no spread of means.
    PlugIn,
    /// `E[m]` with `diag E[v]` alone: the spread of individual means left out.
    WithoutBetweenIndividualVariance,
    /// Records of one cohort scored as if each were its own cohort: off-diagonal terms dropped.
    IndependentRecords,
}

/// Every point of the tensor rule of `order` nodes in each of `dimension` standard normal
/// coordinates, with its probability weight, last coordinate fastest.
pub fn tensor_rule(dimension: usize, order: usize) -> Vec<(Vec<f64>, f64)> {
    let rule: Vec<(f64, f64)> = hermite_rule(order)
        .into_iter()
        .map(|(x, w)| (x * std::f64::consts::SQRT_2, w))
        .collect();
    let mut points = vec![(Vec::new(), 1.0)];
    for _ in 0..dimension {
        let mut next = Vec::with_capacity(points.len() * rule.len());
        for (point, weight) in &points {
            for (x, w) in &rule {
                let mut extended = point.clone();
                extended.push(*x);
                next.push((extended, weight * w));
            }
        }
        points = next;
    }
    points
}

/// The integrated moments of an arm whose individual at standard normal `u` (of `dimension`
/// coordinates) has the moments `individual(u)`, in `m` parameter coordinates, by a tensor rule of
/// `order` nodes.
pub fn integrated_moments(
    m: usize,
    dimension: usize,
    order: usize,
    reduction: Reduction,
    individual: &dyn Fn(&[f64]) -> IndividualMoments,
) -> IntegratedMoments {
    if reduction == Reduction::PlugIn {
        let at_zero = individual(&vec![0.0; dimension]);
        let records = at_zero.mean.len();
        let covariance = (0..records)
            .map(|t| {
                (0..records)
                    .map(|s| {
                        if t == s {
                            at_zero.variance[t].clone()
                        } else {
                            Jet2::constant(m, 0.0)
                        }
                    })
                    .collect()
            })
            .collect();
        return IntegratedMoments {
            mean: at_zero.mean,
            covariance,
        };
    }
    let points = tensor_rule(dimension, order);
    let evaluated: Vec<(IndividualMoments, f64)> = points
        .iter()
        .map(|(u, weight)| (individual(u), *weight))
        .collect();
    let records = evaluated[0].0.mean.len();
    let zero = Jet2::constant(m, 0.0);
    let mut mean = vec![zero.clone(); records];
    let mut residual = vec![zero.clone(); records];
    for (moments, weight) in &evaluated {
        for t in 0..records {
            mean[t] = mean[t].add(&moments.mean[t].scale(*weight));
            residual[t] = residual[t].add(&moments.variance[t].scale(*weight));
        }
    }
    let mut covariance = vec![vec![zero; records]; records];
    for t in 0..records {
        for s in 0..records {
            let mut between = Jet2::constant(m, 0.0);
            if reduction != Reduction::WithoutBetweenIndividualVariance
                && (t == s || reduction != Reduction::IndependentRecords)
            {
                for (moments, weight) in &evaluated {
                    let a = moments.mean[t].sub(&mean[t]);
                    let b = moments.mean[s].sub(&mean[s]);
                    between = between.add(&a.mul(&b).scale(*weight));
                }
            }
            covariance[t][s] = if t == s {
                between.add(&residual[t])
            } else {
                between
            };
        }
    }
    IntegratedMoments { mean, covariance }
}

/// A mixture's integrated moments from its components' and their weights: the mean is the
/// weighted mean, and the covariance adds the spread of the components' means to the weighted
/// covariances.
pub fn mixture_moments(components: &[(f64, IntegratedMoments)]) -> IntegratedMoments {
    let records = components[0].1.mean.len();
    let m = components[0].1.mean[0].m;
    let zero = Jet2::constant(m, 0.0);
    let mut mean = vec![zero.clone(); records];
    for (weight, moments) in components {
        for t in 0..records {
            mean[t] = mean[t].add(&moments.mean[t].scale(*weight));
        }
    }
    let mut covariance = vec![vec![zero; records]; records];
    for (weight, moments) in components {
        for t in 0..records {
            for s in 0..records {
                let spread = moments.mean[t]
                    .sub(&mean[t])
                    .mul(&moments.mean[s].sub(&mean[s]));
                covariance[t][s] =
                    covariance[t][s].add(&moments.covariance[t][s].add(&spread).scale(*weight));
            }
        }
    }
    IntegratedMoments { mean, covariance }
}

/// `ln N(ybar; mean, covariance / n)`: the central-limit law of an arm's reported means.
pub fn arm_log_density(ybar: &[f64], n: f64, moments: &IntegratedMoments) -> Jet2 {
    let m = moments.mean[0].m;
    let scaled: Vec<Vec<Jet2>> = moments
        .covariance
        .iter()
        .map(|row| row.iter().map(|cell| cell.scale(1.0 / n)).collect())
        .collect();
    let lower = jet_cholesky(&scaled);
    let deviation: Vec<Jet2> = ybar
        .iter()
        .zip(&moments.mean)
        .map(|(y, mean)| mean.neg().add_constant(*y))
        .collect();
    jet_gaussian_loglik(m, &deviation, &lower)
}

/// `ln sum_k w_k exp(l_k)` of jets, taken about the largest value.
pub fn log_weighted_sum(terms: &[(f64, Jet2)]) -> Jet2 {
    let largest = terms
        .iter()
        .map(|(_, term)| term.v)
        .fold(f64::NEG_INFINITY, f64::max);
    let m = terms[0].1.m;
    let mut total = Jet2::constant(m, 0.0);
    for (weight, term) in terms {
        total = total.add(&term.add_constant(-largest).exp().scale(*weight));
    }
    total.ln().add_constant(largest)
}

/// `ln int N(b; 0, I) exp(conditional(b)) db` over `dimension` whitened shared effects: the
/// integral over a shared effect, outside the product of everything `conditional` sums the log
/// densities of.
///
/// By the trapezoid rule on `points` equally spaced values of each coordinate over `[-9, 9]`,
/// which converges geometrically for an integrand of this kind once its narrowest feature spans a
/// few steps. A Gauss-Hermite rule centred on the prior does not serve here: an arm of a few
/// dozen individuals makes the integrand far narrower than the prior, and sixty nodes are then
/// wrong in the fourth digit (a test holds that), which is why production centres and scales its
/// rule and this oracle uses neither.
pub fn log_integral_over_shared(
    dimension: usize,
    points: usize,
    conditional: &dyn Fn(&[f64]) -> Jet2,
) -> Jet2 {
    assert!(points >= 3);
    const HALF_WIDTH: f64 = 9.0;
    let step = 2.0 * HALF_WIDTH / (points - 1) as f64;
    let axis: Vec<(f64, f64)> = (0..points)
        .map(|k| {
            let b = -HALF_WIDTH + step * k as f64;
            let edge = if k == 0 || k == points - 1 { 0.5 } else { 1.0 };
            let density = math::exp(-0.5 * b * b) / (2.0 * std::f64::consts::PI).sqrt();
            (b, edge * step * density)
        })
        .collect();
    let mut grid = vec![(Vec::new(), 1.0)];
    for _ in 0..dimension {
        let mut next = Vec::with_capacity(grid.len() * points);
        for (point, weight) in &grid {
            for (b, w) in &axis {
                let mut extended = point.clone();
                extended.push(*b);
                next.push((extended, weight * w));
            }
        }
        grid = next;
    }
    let terms: Vec<(f64, Jet2)> = grid
        .into_iter()
        .map(|(b, weight)| (weight, conditional(&b)))
        .collect();
    log_weighted_sum(&terms)
}

/// The mean and variance of an arm's reported mean with its shared effect integrated: `E_b[mu]`
/// and `E_b[V / n] + Var_b[mu]`, for one record. The second term is what does not vanish with
/// `n`; `shared_over_n` is the mistake of dividing it by `n` too.
pub fn marginal_mean_and_variance(
    dimension: usize,
    order: usize,
    n: f64,
    shared_over_n: bool,
    conditional: &dyn Fn(&[f64]) -> (f64, f64),
) -> (f64, f64) {
    let evaluated: Vec<(f64, f64, f64)> = tensor_rule(dimension, order)
        .into_iter()
        .map(|(b, weight)| {
            let (mu, v) = conditional(&b);
            (weight, mu, v)
        })
        .collect();
    let mean: f64 = evaluated.iter().map(|(w, mu, _)| w * mu).sum();
    let within: f64 = evaluated.iter().map(|(w, _, v)| w * v / n).sum();
    let between: f64 = evaluated
        .iter()
        .map(|(w, mu, _)| w * (mu - mean) * (mu - mean))
        .sum();
    let between = if shared_over_n { between / n } else { between };
    (mean, within + between)
}

/// The Taylor baselines about `u = 0`, from the individual's moments as jets **in `u`** (so `m`
/// is `u`'s dimension): `order` 1 is the mean at zero with `g_t . g_s` between records; `order` 2
/// integrates the quadratic exactly, `E[q] = m + tr(H)/2` and `Cov[q_t, q_s] = g_t . g_s +
/// tr(H_t H_s)/2`, with `E[v] ~ v + tr(H_v)/2`.
pub fn taylor_moments(order: usize, at_zero: &IndividualMoments) -> (Vec<f64>, Vec<Vec<f64>>) {
    assert!(order == 1 || order == 2);
    let records = at_zero.mean.len();
    let d = at_zero.mean[0].m;
    let trace = |jet: &Jet2| (0..d).map(|i| jet.h_at(i, i)).sum::<f64>();
    let mean: Vec<f64> = at_zero
        .mean
        .iter()
        .map(|jet| {
            if order == 2 {
                jet.v + 0.5 * trace(jet)
            } else {
                jet.v
            }
        })
        .collect();
    let mut covariance = vec![vec![0.0; records]; records];
    for t in 0..records {
        for s in 0..records {
            let (a, b) = (&at_zero.mean[t], &at_zero.mean[s]);
            let mut value: f64 = (0..d).map(|i| a.g[i] * b.g[i]).sum();
            if order == 2 {
                for i in 0..d {
                    for j in 0..d {
                        value += 0.5 * a.h_at(i, j) * b.h_at(j, i);
                    }
                }
            }
            if t == s {
                let v = &at_zero.variance[t];
                value += if order == 2 {
                    v.v + 0.5 * trace(v)
                } else {
                    v.v
                };
            }
            covariance[t][s] = value;
        }
    }
    (mean, covariance)
}

/// `E[exp(a + c . x)]` for `x ~ N(mean, covariance)`: `exp(a + c . mean + c' covariance c / 2)`.
pub fn exponential_affine_normal_mean(
    a: f64,
    c: &[f64],
    mean: &[f64],
    covariance: &[Vec<f64>],
) -> f64 {
    let linear: f64 = c.iter().zip(mean).map(|(c, m)| c * m).sum();
    let mut quadratic = 0.0;
    for i in 0..c.len() {
        for j in 0..c.len() {
            quadratic += c[i] * covariance[i][j] * c[j];
        }
    }
    math::exp(a + linear + 0.5 * quadratic)
}

/// `E[a + c . x + x' Q x / 2]` for `x` of the given mean and covariance (any law with those two
/// moments): `a + c . mean + (mean' Q mean + tr(Q covariance)) / 2`.
pub fn quadratic_mean(
    a: f64,
    c: &[f64],
    q: &[Vec<f64>],
    mean: &[f64],
    covariance: &[Vec<f64>],
) -> f64 {
    let mut value = a;
    for i in 0..c.len() {
        value += c[i] * mean[i];
        for j in 0..c.len() {
            value += 0.5 * q[i][j] * (mean[i] * mean[j] + covariance[i][j]);
        }
    }
    value
}

/// The reported-scale moments of a log-normal observation with median `prediction` and
/// log-scale standard deviation `sigma`: `(pred exp(sigma^2/2), pred^2 exp(sigma^2) (exp(sigma^2)
/// - 1))`.
pub fn log_normal_reported_moments(prediction: &Jet2, sigma: &Jet2) -> (Jet2, Jet2) {
    let s2 = sigma.mul(sigma);
    let mean = prediction.mul(&s2.scale(0.5).exp());
    let variance = prediction
        .mul(prediction)
        .mul(&s2.exp())
        .mul(&s2.exp().add_constant(-1.0));
    (mean, variance)
}

/// The sigmoid Emax response `e0 + emax dose^h / (ec50^h + dose^h)` for a positive dose.
pub fn jet_emax(e0: &Jet2, emax: &Jet2, ec50: &Jet2, hill: &Jet2, dose: f64) -> Jet2 {
    let dose_h = hill.scale(math::ln(dose)).exp();
    let ec50_h = hill.mul(&ec50.ln()).exp();
    e0.add(&emax.mul(&dose_h.div(&ec50_h.add(&dose_h))))
}

/// The lower Cholesky factor of a symmetric positive definite matrix of numbers.
pub fn lower_factor(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let jets: Vec<Vec<Jet2>> = matrix
        .iter()
        .map(|row| row.iter().map(|x| Jet2::constant(0, *x)).collect())
        .collect();
    let n = matrix.len();
    let lower = jet_cholesky(&jets);
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| if j <= i { lower[i][j].v } else { 0.0 })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests;
