//! Exact-marginal references for the information of one unit's records (issue #53,
//! `validation/laplace_information/`): the value, score and observed information of
//!
//! ```text
//! ln p(y) = ln int p(y | x) p(x) dx
//! ```
//!
//! over a stacked latent vector `x` (`eta`, or `[eta; kappa_1; ...; kappa_K]` with interoccasion
//! variability) and any caller's coordinates, by two routes that share only the integrand:
//!
//! - [`reference_quadrature_marginal`], a tensor Gauss-Hermite rule centred at the integrand's
//!   mode, whose error doubling the nodes measures;
//! - [`reference_importance_marginal`], an importance sample from a Student's t proposal there,
//!   whose Monte Carlo error is estimated for every entry, for a latent vector too long to tile.
//!
//! The caller writes `ln p(y | x) + ln p(x)` in the second-order jets of
//! [`crate::frem_geometry::Jet2`], so every derivative is of the integrand at a fixed node: no
//! mode is differentiated and no Laplace term appears, which is what production's closures do.
//! An observed information here is at the records given, over the caller's coordinates, with the
//! latent vector integrated out; an expectation over records is the caller's to take.
//!
//! **Which latent vector is held is the caller's choice, and matters to the importance sample.**
//! The integral is the same over the random effects or over the individual parameters (`phi = mu +
//! eta`), but Louis' two terms are not: with the effects held, the score in `mu` is the records'
//! own, its conditional variance nearly cancels the complete-data term, and a Monte Carlo error on
//! either is many times what is left. Written over `phi`, `mu` enters through the prior alone. A
//! quadrature that has converged gives the same entries either way.

#![allow(clippy::needless_range_loop)]

use crate::agq::{fd_gradient_hessian, hermite_rule};
use crate::frem::cholesky;
use crate::frem_geometry::{reference_inverse_and_log_det, Jet2};
use crate::likelihood::{reference_ln_gamma, reference_normal_cdf, reference_standard_normal_pdf};
use mantra_types::math;
use std::f64::consts::PI;

type Matrix = Vec<Vec<f64>>;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `ln Phi(z)`, finite and with its derivatives to full relative accuracy however far in the left
/// tail: there the inverse Mills ratio is `x + f`, `x = -z`, with `f` the rest of Laplace's
/// continued fraction, and the second derivative `-lambda (z + lambda)` is `-lambda f`, with no
/// difference taken.
pub fn jet_log_normal_cdf(z: &Jet2) -> Jet2 {
    if z.v < -2.5 {
        let x = -z.v;
        let mut rest = 0.0;
        for k in (1..=400).rev() {
            rest = k as f64 / (x + rest);
        }
        let ratio = x + rest;
        let log_density = -0.5 * x * x - 0.5 * math::ln(2.0 * PI);
        return z.compose(log_density - math::ln(ratio), ratio, -ratio * rest);
    }
    let probability = reference_normal_cdf(z.v);
    let ratio = reference_standard_normal_pdf(z.v) / probability;
    z.compose(math::ln(probability), ratio, -ratio * (z.v + ratio))
}

/// `ln P(Y < limit)`, `Y ~ N(mean, sd^2)`: one record known only to lie below its limit.
///
/// Forty or more SDs under the limit the record is certain, and the density that carries every
/// derivative is zero in floating point. It is returned as zero there, because a mean that
/// underflowed under a proportional error gives a standardized limit whose own derivatives are
/// not numbers.
pub fn jet_left_censored_normal_loglik(limit: f64, mean: &Jet2, sd: &Jet2) -> Jet2 {
    if (limit - mean.v) / sd.v >= 40.0 {
        return Jet2::constant(mean.m, 0.0);
    }
    jet_log_normal_cdf(&mean.neg().add_constant(limit).div(sd))
}

/// One unit's marginal `ln p(y)` by quadrature over its latent vector, with its derivatives over
/// the caller's coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceMarginal {
    pub loglik: f64,
    pub score: Vec<f64>,
    /// `-d2 ln p(y)`.
    pub observed_information: Matrix,
    /// Louis' first term with the latent vector missing: `E[-d2 ln p(y, x) | y]`.
    pub expected_complete: Matrix,
    /// Louis' second term, `Cov[d ln p(y, x) | y]`.
    pub missing: Matrix,
    pub mode: Vec<f64>,
    pub nodes_evaluated: usize,
    /// Nodes left out because the density had no finite value there.
    pub nodes_without_density: usize,
}

/// Where a unit's integral is centred: a point near the minimum of `objective` over `q`
/// coordinates, by damped Newton steps on central differences from the origin.
///
/// The rule integrates the same function wherever it is centred, and its error is measured by
/// doubling the nodes, so the search stops where the differences stop resolving a descent rather
/// than at a gradient tolerance: on a stiff conditional density a difference step biases the
/// gradient by more than a tolerance fit for a mode would allow. `None` where no finite point
/// with a positive definite curvature is reached.
fn integral_centre<F: Fn(&[f64]) -> f64>(objective: &F, q: usize) -> Option<Vec<f64>> {
    let mut x = vec![0.0; q];
    let mut value = objective(&x);
    if !value.is_finite() {
        return None;
    }
    for _ in 0..200 {
        let (gradient, hessian) = fd_gradient_hessian(objective, &x, 1e-5);
        if gradient.iter().any(|g| !g.is_finite()) {
            return None;
        }
        // Levenberg damping until the shifted curvature has an inverse that gives a descent.
        let mut damping = 0.0;
        let step = loop {
            let mut shifted = hessian.clone();
            for (i, row) in shifted.iter_mut().enumerate() {
                row[i] += damping;
            }
            let found = reference_inverse_and_log_det(&shifted).map(|(inverse, _)| {
                inverse
                    .iter()
                    .map(|row| -dot(row, &gradient))
                    .collect::<Vec<f64>>()
            });
            match found {
                Some(step) if dot(&step, &gradient) < 0.0 => break Some(step),
                _ if damping > 1e12 => break None,
                _ => damping = if damping == 0.0 { 1e-6 } else { damping * 10.0 },
            }
        };
        let Some(step) = step else { break };
        let mut length = 1.0;
        let mut moved = false;
        while length > 1e-10 {
            let trial: Vec<f64> = x.iter().zip(&step).map(|(a, s)| a + length * s).collect();
            let candidate = objective(&trial);
            if candidate < value {
                moved = dot(&step, &step).sqrt() * length > 1e-10;
                x = trial;
                value = candidate;
                break;
            }
            length *= 0.5;
        }
        if !moved {
            break;
        }
    }
    let (_, hessian) = fd_gradient_hessian(objective, &x, 1e-5);
    let positive = cholesky(&hessian).iter().flatten().all(|v| v.is_finite());
    positive.then_some(x)
}

/// Where and how widely a unit's integrand lies: its mode, the lower factor of its inverse
/// curvature there, and the curvature's log-determinant.
struct Placement {
    mode: Vec<f64>,
    scale: Matrix,
    log_det_curvature: f64,
}

fn placement<F: Fn(&[f64]) -> Jet2>(complete: &F, q: usize) -> Option<Placement> {
    // A point where the density has no value (a prediction that underflowed) is no candidate
    // for the mode: the search is told so, and steps back from it.
    let objective = |x: &[f64]| {
        let value = -complete(x).v;
        if value.is_nan() {
            f64::INFINITY
        } else {
            value
        }
    };
    let mode = integral_centre(&objective, q)?;
    let (_, hessian) = fd_gradient_hessian(&objective, &mode, 1e-5);
    let (inverse, log_det_curvature) = reference_inverse_and_log_det(&hessian)?;
    Some(Placement {
        mode,
        scale: cholesky(&inverse),
        log_det_curvature,
    })
}

/// The marginal of a unit with a latent vector of length `q`, `complete(x) = ln p(y | x) + ln
/// p(x)` as a jet of the caller's coordinates at a numeric `x`.
///
/// The integral is a tensor Gauss-Hermite rule of `nodes` points per coordinate, centred at the
/// integrand's mode and scaled by the factor of its inverse curvature, both found by finite
/// differences of the value; the nodes are numbers, so differentiating the sum differentiates the
/// integral to the rule's own error, which doubling `nodes` measures. `None` where no centre or
/// curvature is found, or no node has a density.
pub fn reference_quadrature_marginal<F: Fn(&[f64]) -> Jet2>(
    complete: &F,
    q: usize,
    nodes: usize,
) -> Option<ReferenceMarginal> {
    let Placement {
        mode,
        scale,
        log_det_curvature,
    } = placement(complete, q)?;
    let rule = hermite_rule(nodes);
    let total = nodes.pow(q as u32);
    let mut terms: Vec<(f64, Jet2)> = Vec::with_capacity(total);
    for index in 0..total {
        let mut rest = index;
        let mut t = vec![0.0; q];
        let mut log_weight = 0.0;
        for j in 0..q {
            let (node, weight) = rule[rest % nodes];
            rest /= nodes;
            t[j] = node;
            log_weight += math::ln(weight) + node * node;
        }
        let x: Vec<f64> = (0..q)
            .map(|i| {
                mode[i]
                    + std::f64::consts::SQRT_2 * (0..=i).map(|j| scale[i][j] * t[j]).sum::<f64>()
            })
            .collect();
        let value = complete(&x);
        // A node where the density has no value in floating point (a prediction that underflowed
        // far in a tail) carries no mass the rule could add: it is left out and counted.
        if value.v.is_finite() {
            terms.push((log_weight, value));
        }
    }
    let nodes_without_density = total - terms.len();
    let largest = terms
        .iter()
        .map(|(w, f)| w + f.v)
        .fold(f64::NEG_INFINITY, f64::max);
    if !largest.is_finite() {
        return None;
    }
    // A term whose weight underflows adds exactly nothing, and its derivatives need not be
    // numbers: a prediction far in a tail overflows them before its density.
    terms.retain(|(w, f)| math::exp(w + f.v - largest) > 0.0);
    let m = terms[0].1.m;
    let mut sum = Jet2::constant(m, 0.0);
    let mut weights = Vec::with_capacity(total);
    for (log_weight, f) in &terms {
        let term = f.add_constant(log_weight - largest).exp();
        weights.push(term.v);
        sum = sum.add(&term);
    }
    let loglik = sum
        .ln()
        .add_constant(largest + 0.5 * q as f64 * math::ln(2.0 * PI) - 0.5 * log_det_curvature);
    let mut mean_gradient = vec![0.0; m];
    let mut expected_complete = vec![vec![0.0; m]; m];
    let mut outer = vec![vec![0.0; m]; m];
    for ((_, f), weight) in terms.iter().zip(&weights) {
        let share = weight / sum.v;
        for a in 0..m {
            mean_gradient[a] += share * f.g[a];
            for b in 0..m {
                expected_complete[a][b] -= share * f.h_at(a, b);
                outer[a][b] += share * f.g[a] * f.g[b];
            }
        }
    }
    let missing = (0..m)
        .map(|a| {
            (0..m)
                .map(|b| outer[a][b] - mean_gradient[a] * mean_gradient[b])
                .collect()
        })
        .collect();
    Some(ReferenceMarginal {
        loglik: loglik.v,
        score: loglik.g.clone(),
        observed_information: loglik
            .hessian()
            .into_iter()
            .map(|row| row.into_iter().map(|v| -v).collect())
            .collect(),
        expected_complete,
        missing,
        mode,
        nodes_evaluated: total,
        nodes_without_density,
    })
}

/// Degrees of freedom of the importance proposal: heavier tails than a normal prior leaves a
/// conditional density.
const PROPOSAL_DEGREES: usize = 5;

/// An importance-sampling estimate of one unit's marginal, with the Monte Carlo standard error of
/// every entry.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceImportanceMarginal {
    pub loglik: f64,
    pub loglik_error: f64,
    pub score: Vec<f64>,
    pub score_error: Vec<f64>,
    /// `-d2 ln p(y)`, by Louis' identity over the weighted draws.
    pub observed_information: Matrix,
    pub observed_information_error: Matrix,
    pub draws: usize,
    /// `1 / sum w_i^2` of the normalized weights.
    pub effective_draws: f64,
    /// Draws whose density had no value; they stay in `draws`, with no weight.
    pub draws_without_density: usize,
}

/// A uniform in `(0, 1)` that is a function of `(key, counter)` alone, by SplitMix64's finalizer.
pub fn keyed_uniform(key: u64, counter: u64) -> f64 {
    const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
    let mix = |mut z: u64| {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let stream = mix(key.wrapping_add(GAMMA));
    let bits = mix(stream.wrapping_add(counter.wrapping_add(1).wrapping_mul(GAMMA)));
    ((bits >> 12) as f64 + 0.5) / (1u64 << 52) as f64
}

/// The marginal of a unit with a latent vector of length `q`, estimated from `draws` importance
/// draws of a Student's t with [`PROPOSAL_DEGREES`] degrees of freedom at the integrand's mode, its
/// scale the factor of the inverse curvature. Draw `i` is a function of `(key, i)` alone.
///
/// Each error is the delta method's over the normalized weights `w_i`: for a ratio estimate
/// `sum w_i f_i` it is `sqrt(sum w_i^2 (f_i - f)^2)`, and for an information entry `f_i` is one
/// draw's influence on the entry, its two score means included.
pub fn reference_importance_marginal<F: Fn(&[f64]) -> Jet2>(
    complete: &F,
    q: usize,
    draws: usize,
    key: u64,
) -> Option<ReferenceImportanceMarginal> {
    let Placement {
        mode,
        scale,
        log_det_curvature,
    } = placement(complete, q)?;
    let nu = PROPOSAL_DEGREES as f64;
    let dimension = q as f64;
    let log_normalizer = reference_ln_gamma(0.5 * (nu + dimension))
        - reference_ln_gamma(0.5 * nu)
        - 0.5 * dimension * math::ln(nu * PI)
        + 0.5 * log_det_curvature;
    // Box-Muller gives two normals from two uniforms: `q` for the direction, the rest for the
    // chi-square that stretches it.
    let normals = q + PROPOSAL_DEGREES;
    let uniforms = 2 * normals.div_ceil(2);
    let mut kept: Vec<(f64, Jet2)> = Vec::with_capacity(draws);
    for i in 0..draws {
        let mut z = Vec::with_capacity(uniforms);
        for pair in 0..uniforms / 2 {
            let at = |offset: usize| keyed_uniform(key, (i * uniforms + 2 * pair + offset) as u64);
            let radius = (-2.0 * math::ln(at(0))).sqrt();
            let angle = 2.0 * PI * at(1);
            z.push(radius * math::cos(angle));
            z.push(radius * math::sin(angle));
        }
        let chi_square = dot(&z[q..normals], &z[q..normals]);
        let stretch = (nu / chi_square).sqrt();
        let u: Vec<f64> = z[..q].iter().map(|v| v * stretch).collect();
        let x: Vec<f64> = (0..q)
            .map(|a| mode[a] + dot(&scale[a][..=a], &u[..=a]))
            .collect();
        let log_proposal =
            log_normalizer - 0.5 * (nu + dimension) * math::ln(1.0 + dot(&u, &u) / nu);
        let value = complete(&x);
        if value.v.is_finite() {
            kept.push((value.v - log_proposal, value));
        }
    }
    let largest = kept
        .iter()
        .map(|(w, _)| *w)
        .fold(f64::NEG_INFINITY, f64::max);
    if !largest.is_finite() {
        return None;
    }
    let draws_without_density = draws - kept.len();
    // As in the quadrature: a weight that underflows adds exactly nothing.
    kept.retain(|(w, _)| math::exp(w - largest) > 0.0);
    let mut weights: Vec<f64> = kept.iter().map(|(w, _)| math::exp(w - largest)).collect();
    let total: f64 = weights.iter().sum();
    weights.iter_mut().for_each(|w| *w /= total);
    let square_sum: f64 = weights.iter().map(|w| w * w).sum();

    let m = kept[0].1.m;
    let mut score = vec![0.0; m];
    let mut complete_mean = vec![vec![0.0; m]; m];
    for (w, (_, f)) in weights.iter().zip(&kept) {
        for a in 0..m {
            score[a] += w * f.g[a];
            for b in 0..m {
                complete_mean[a][b] -= w * f.h_at(a, b);
            }
        }
    }
    let mut covariance = vec![vec![0.0; m]; m];
    for (w, (_, f)) in weights.iter().zip(&kept) {
        for a in 0..m {
            for b in 0..m {
                covariance[a][b] += w * (f.g[a] - score[a]) * (f.g[b] - score[b]);
            }
        }
    }
    let mut score_square = vec![0.0; m];
    let mut information_square = vec![vec![0.0; m]; m];
    for (w, (_, f)) in weights.iter().zip(&kept) {
        for a in 0..m {
            let da = f.g[a] - score[a];
            score_square[a] += (w * da).powi(2);
            for b in 0..m {
                let db = f.g[b] - score[b];
                let influence =
                    (-f.h_at(a, b) - complete_mean[a][b]) - (da * db - covariance[a][b]);
                information_square[a][b] += (w * influence).powi(2);
            }
        }
    }
    let root = |values: &[f64]| values.iter().map(|v| v.sqrt()).collect::<Vec<f64>>();
    Some(ReferenceImportanceMarginal {
        loglik: largest + math::ln(total / draws as f64),
        // Var(w) / (n mean(w)^2) over every draw, the weightless ones included.
        loglik_error: (square_sum - 1.0 / draws as f64).max(0.0).sqrt(),
        score,
        score_error: root(&score_square),
        observed_information: (0..m)
            .map(|a| {
                (0..m)
                    .map(|b| complete_mean[a][b] - covariance[a][b])
                    .collect()
            })
            .collect(),
        observed_information_error: information_square.iter().map(|row| root(row)).collect(),
        draws,
        effective_draws: 1.0 / square_sum,
        draws_without_density,
    })
}

#[cfg(test)]
mod tests;
