//! The latent basis in which a Laplace block's Gaussian prior is the identity (issue #280).
//!
//! A Laplace block is a latent vector `x` with a block-diagonal prior `Sigma = L L^T` and a
//! conditional objective `f(x) = obs(x) + 0.5 x' Sigma^-1 x + 0.5 ln|Sigma| + 0.5 n ln 2 pi`. With
//! `x = L z` the same objective is
//!
//! ```text
//! f(z) = obs(L z) + 0.5 z'z + 0.5 ln|Sigma| + 0.5 n ln 2 pi
//! gradient  = L^T g + z
//! Hessian   = I + L^T A L
//! ```
//!
//! for the observation term's own gradient `g` and Hessian `A` in `x`. Everything a mode search
//! and the Laplace value read is of order one there, however small `Sigma`'s smallest eigenvalue
//! is: the gradient whose norm the search stops on, the damping a non-convex observation term
//! needs, the factor the log-determinant is read from. In the `x` basis the same quantities carry
//! `Sigma^-1`, and three things went wrong as `Sigma` went singular with a null direction that is
//! not a coordinate axis:
//!
//! - the gradient could not be resolved below `eps * |Sigma^-1| * |x|`, so a search stopped by its
//!   iteration budget at a tolerance it had in fact met;
//! - `cholesky_with_damping_floor`'s Gershgorin floor is the size of `Sigma^-1`'s off-diagonal
//!   entries, so a search that started where the observation term is not convex was damped by
//!   `1e4` and more, and crawled;
//! - the same floor went into the factor the log-determinant is read from, and the reported
//!   Laplace value was off by nats.
//!
//! This is a change of basis, not of parameterization: `L` is the factor of the prior at the
//! current population point, the mode is reported as `x = L z`, and the Laplace value is the same
//! number. It is the value-path counterpart of `mantra-information`'s `whitened_eta`.
//!
//! **A search's own coordinates.** Whitening is the right scale where the prior is tight. Where it
//! is loose it is the wrong one, by the mirror image of the same argument: a unit of `z_j` is
//! `|L e_j|` units of the latent vector, so `L^T A L` grows as the square of a large prior
//! standard deviation, the Gershgorin floor of a non-convex start grows with it, and at a
//! standard deviation near `1e11` it passes the ceiling at which a damped search gives up. A
//! search therefore runs in `u` with `x = L C u`, `C` diagonal and `C_jj = min(1, 1 / |L e_j|)`
//! ([`PriorWhitening::for_search`]): pure whitening wherever a column of `L` is at most one
//! latent unit long, and the latent vector's own scale along the columns that are longer. There
//!
//! ```text
//! f(u) = obs(L C u) + 0.5 u' C^2 u + 0.5 ln|Sigma| + 0.5 n ln 2 pi
//! gradient  = C L^T g + C^2 u
//! Hessian   = C^2 + C L^T A L C
//! ```
//!
//! whose entries are bounded by those of `A` and of the identity at either extreme. `z = C u`,
//! so what is read at the mode in the whitened basis proper (a closure's elimination, the
//! conditional-Hessian audit, the quadrature grid) is a diagonal rescaling of the search's own
//! quantities ([`PriorWhitening::whitened`] and its siblings), and with every `C_jj = 1` the two
//! are the same numbers to the bit.

use crate::prior_whitened_curvature::PriorBlock;
use crate::{solve_cholesky, solve_cholesky_forward_substitution, SubjectModeCarrier};
use mantra_types::math;
use mantra_types::{MantraError, Result};
use std::cmp::Ordering;

/// The block-diagonal Cholesky factor `L` of a Laplace block's prior, over the block's whole
/// latent vector, and the diagonal `C` of the coordinates it maps: `x = L C u`.
///
/// `C` is the identity unless the object was made [`Self::for_search`], and the coordinates are
/// then the whitened ones, `z`. The documentation of each method says `z` and `L` for that case;
/// for a search's object read `u` and `L C`, and `C^2` for the identity the prior contributes.
#[derive(Debug, Clone, PartialEq)]
pub struct PriorWhitening {
    /// The blocks of `L C`: of `L` itself unless made for a search.
    blocks: Vec<PriorBlock>,
    dimension: usize,
    /// `C`'s diagonal.
    scale: Vec<f64>,
}

/// One prior block's term of the prior's negative log density (issue #225), in its two parts:
/// the quadratic `0.5 z_b'z_b` and the normalization `0.5 ln|Sigma_b| + d_b/2 ln 2 pi`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BlockPriorTerm {
    pub offset: usize,
    pub dimension: usize,
    pub quadratic: f64,
    pub normalization: f64,
    /// The sum of the magnitudes the two parts add.
    pub magnitude: f64,
}

/// Where a whitened search begins: a latent point `x_0` and its whitened coordinates
/// `z_0 = L^-1 x_0`.
///
/// The search maps its coordinates to the latent vector as `x_0 + L (z - z_0)`
/// ([`PriorWhitening::latent_from`]). From the prior mean that is `L z`. From a latent seed it
/// makes the seed itself, to the bit, the point evaluated at `z_0`: a search that is already
/// converged where it starts reports the mode it was given, where `L (L^-1 x_0)` would differ
/// from it in its last digits and with it everything computed at the mode.
#[derive(Debug, Clone, PartialEq)]
pub struct WhitenedStart {
    latent: Vec<f64>,
    z: Vec<f64>,
}

/// How far from the prior mean, in the search's own coordinates (prior standard deviations where
/// the prior is tight), a seed may be and still be where a search starts: `2^26`, about
/// `1 / sqrt(eps)`.
///
/// A search from a seed maps its coordinates to the latent vector as `x_0 + L (z - z_0)`, which
/// holds `z` only to about `eps |z_0|`: the latent vector of a mode far from the seed is the
/// rounding left over from cancelling the seed. In latent units that is nothing (`eps |x_0|`), so
/// the search's own objective is right, but everything that differentiates at the reported mode
/// reads it back in whitened coordinates, where it is `eps |z_0|` prior standard deviations off.
/// At the reach that is `1.5e-8` of one. Beyond it the seed is no start at all (a prior this
/// tight puts the mode at the prior mean to within a few of its standard deviations unless the
/// data overwhelm it), and the search begins at the prior mean. It arises when a fit moves a
/// variance down by many orders of magnitude in one step and the modes of the previous point
/// seed the next (issue #278: at a variance of `1e-68` after one of `4e-6`, a seed of `1e-5` is
/// `1e29` standard deviations out, the reported mode was `8e-22` where it is `8e-68`, and the
/// Omega gradient computed there was `-1e26`).
pub const WARM_START_REACH: f64 = 67_108_864.0;

impl WhitenedStart {
    /// `z_0`: the search's starting coordinates.
    pub fn coordinates(&self) -> &[f64] {
        &self.z
    }
}

/// The Laplace approximation's terms at the point a mode search ended
/// ([`PriorWhitening::laplace_terms`]).
pub(crate) struct LaplaceTerms {
    /// `ln|H|` of the latent-basis Hessian `L^-T W L^-1` (`ln|W| - ln|Sigma|`).
    pub log_determinant: f64,
    /// The latent posterior variances `diag(L W^-1 L^T)`.
    pub posterior_variance: Vec<f64>,
}

impl PriorWhitening {
    /// `blocks` must tile `dimension` coordinates exactly, in order: a coordinate with no prior
    /// has no whitened counterpart.
    pub fn new(blocks: Vec<PriorBlock>, dimension: usize) -> Result<Self> {
        let mut next = 0usize;
        for block in &blocks {
            let d = block.dimension();
            if block.offset != next
                || d == 0
                || block.covariance_lower.iter().any(|row| row.len() != d)
            {
                return Err(MantraError::Validation(format!(
                    "prior whitening: prior blocks must tile the {dimension} latent coordinates in \
                     order; a block of dimension {d} starts at {} where {next} was expected",
                    block.offset
                )));
            }
            next += d;
        }
        if next != dimension {
            return Err(MantraError::Validation(format!(
                "prior whitening: prior blocks cover {next} of {dimension} latent coordinates"
            )));
        }
        Ok(Self {
            blocks,
            dimension,
            scale: vec![1.0; dimension],
        })
    }

    /// The coordinates a mode search of this prior runs in: `x = L C u` with
    /// `C_jj = min(1, 1 / |L e_j|)` (see the module documentation). Where every column of `L` is
    /// at most one latent unit long this is the object itself.
    pub fn for_search(&self) -> Self {
        let mut search = self.clone();
        for block in &mut search.blocks {
            let d = block.dimension();
            for j in 0..d {
                let length = (j..d)
                    .map(|i| block.covariance_lower[i][j].powi(2))
                    .sum::<f64>()
                    .sqrt();
                if length > 1.0 {
                    let scale = 1.0 / length;
                    search.scale[block.offset + j] = scale;
                    for row in block.covariance_lower.iter_mut().skip(j) {
                        row[j] *= scale;
                    }
                }
            }
        }
        search
    }

    /// `C`'s diagonal: all ones unless the object was made [`Self::for_search`].
    pub fn scale(&self) -> &[f64] {
        &self.scale
    }

    /// `z = C u`: a search's coordinates as whitened ones.
    pub fn whitened(&self, coordinates: &[f64]) -> Vec<f64> {
        coordinates
            .iter()
            .zip(&self.scale)
            .map(|(u, c)| c * u)
            .collect()
    }

    /// `C^-1 g`: a derivative with respect to a search's coordinates as one with respect to `z`.
    pub fn whitened_covector(&self, covector: &[f64]) -> Vec<f64> {
        covector
            .iter()
            .zip(&self.scale)
            .map(|(g, c)| g / c)
            .collect()
    }

    /// `C^-1 W C^-1`: a search's Hessian as the whitened one, `I + L^T A L`.
    pub fn whitened_matrix(&self, matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
        matrix
            .iter()
            .zip(&self.scale)
            .map(|(row, c_i)| {
                row.iter()
                    .zip(&self.scale)
                    .map(|(value, c_j)| value / c_i / c_j)
                    .collect()
            })
            .collect()
    }

    /// `C^-1 R`: the Cholesky factor of a search's Hessian as that of the whitened one.
    pub fn whitened_lower(&self, lower: &[Vec<f64>]) -> Vec<Vec<f64>> {
        lower
            .iter()
            .zip(&self.scale)
            .map(|(row, c)| row.iter().map(|value| value / c).collect())
            .collect()
    }

    /// `ln|I + L^T A L|` from the log-determinant of a search's Hessian.
    pub fn whitened_log_determinant(&self, log_determinant: f64) -> f64 {
        log_determinant - 2.0 * self.scale.iter().map(|c| math::ln(*c)).sum::<f64>()
    }

    /// `ln|H|` of the latent-basis Hessian `(L C)^-T W (L C)^-1` from the log-determinant of the
    /// Hessian `W` in this object's coordinates.
    pub fn latent_log_determinant(&self, log_determinant: f64) -> f64 {
        log_determinant - self.factor_log_determinant()
    }

    /// `ln|L C (L C)^T|`.
    fn factor_log_determinant(&self) -> f64 {
        self.blocks
            .iter()
            .map(|block| crate::logdet_from_cholesky(&block.covariance_lower))
            .sum()
    }

    /// The prior's quadratic form `0.5 u' C^2 u`: `0.5 z'z`.
    pub fn prior_quadratic(&self, coordinates: &[f64]) -> f64 {
        0.5 * coordinates
            .iter()
            .zip(&self.scale)
            .map(|(u, c)| (c * u) * (c * u))
            .sum::<f64>()
    }

    /// Adds the prior's gradient `C^2 u` (`z`) to a gradient in these coordinates.
    pub fn add_prior_gradient(&self, coordinates: &[f64], gradient: &mut [f64]) {
        for ((g, u), c) in gradient.iter_mut().zip(coordinates).zip(&self.scale) {
            *g += c * c * u;
        }
    }

    /// Adds the prior's Hessian `C^2` (the identity) to a Hessian in these coordinates.
    pub fn add_prior_hessian(&self, hessian: &mut [Vec<f64>]) {
        for ((i, row), c) in hessian.iter_mut().enumerate().zip(&self.scale) {
            row[i] += c * c;
        }
    }

    /// One dense block: the whitening of a single covariance.
    pub fn single(covariance_lower: Vec<Vec<f64>>) -> Result<Self> {
        let dimension = covariance_lower.len();
        // The empty covariance of a model with no random effect (issue #389) is no block.
        let blocks = match dimension {
            0 => Vec::new(),
            _ => vec![PriorBlock {
                offset: 0,
                covariance_lower,
            }],
        };
        Self::new(blocks, dimension)
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn blocks(&self) -> &[PriorBlock] {
        &self.blocks
    }

    /// `ln|Sigma|`.
    pub fn prior_log_determinant(&self) -> f64 {
        self.whitened_log_determinant(self.factor_log_determinant())
    }

    /// `L z`: the latent vector of whitened coordinates `z`.
    pub fn latent(&self, z: &[f64]) -> Vec<f64> {
        debug_assert_eq!(z.len(), self.dimension);
        let mut latent = vec![0.0; self.dimension];
        for block in &self.blocks {
            let lower = &block.covariance_lower;
            for i in 0..lower.len() {
                latent[block.offset + i] = (0..=i).map(|j| lower[i][j] * z[block.offset + j]).sum();
            }
        }
        latent
    }

    /// The start of a search at the prior mean.
    pub fn cold_start(&self) -> WhitenedStart {
        WhitenedStart {
            latent: vec![0.0; self.dimension],
            z: vec![0.0; self.dimension],
        }
    }

    /// The start of a search at a latent `seed`, or at the prior mean where the seed is out of
    /// reach ([`WARM_START_REACH`]).
    pub fn warm_start(&self, seed: &[f64]) -> Result<WhitenedStart> {
        let z = self.coordinates(seed)?;
        if z.iter()
            .any(|z| z.abs().partial_cmp(&WARM_START_REACH) != Some(Ordering::Less))
        {
            return Ok(self.cold_start());
        }
        Ok(WhitenedStart {
            z,
            latent: seed.to_vec(),
        })
    }

    /// The latent vector of whitened coordinates `z` in a search that began at `start`:
    /// `x_0 + L (z - z_0)`. At a cold start this is `L z`.
    pub fn latent_from(&self, start: &WhitenedStart, z: &[f64]) -> Vec<f64> {
        let moved: Vec<f64> = z.iter().zip(&start.z).map(|(z, z_0)| z - z_0).collect();
        let mut latent = self.latent(&moved);
        for (value, x_0) in latent.iter_mut().zip(&start.latent) {
            *value += x_0;
        }
        latent
    }

    /// `L^-1 x`: the whitened coordinates of a latent vector.
    pub fn coordinates(&self, latent: &[f64]) -> Result<Vec<f64>> {
        if latent.len() != self.dimension {
            return Err(MantraError::Validation(format!(
                "prior whitening: a latent vector of dimension {} where {} was expected",
                latent.len(),
                self.dimension
            )));
        }
        let mut z = vec![0.0; self.dimension];
        for block in &self.blocks {
            let range = block.offset..block.offset + block.dimension();
            z[range.clone()].copy_from_slice(&solve_cholesky_forward_substitution(
                &block.covariance_lower,
                &latent[range],
            )?);
        }
        Ok(z)
    }

    /// `L^T g`: a derivative with respect to the latent vector as one with respect to `z`.
    pub fn covector(&self, covector: &[f64]) -> Vec<f64> {
        debug_assert_eq!(covector.len(), self.dimension);
        let mut out = vec![0.0; self.dimension];
        for block in &self.blocks {
            let lower = &block.covariance_lower;
            let d = lower.len();
            for k in 0..d {
                out[block.offset + k] = (k..d)
                    .map(|i| lower[i][k] * covector[block.offset + i])
                    .sum();
            }
        }
        out
    }

    /// `L^-T g`: a derivative with respect to `z` as one with respect to the latent vector.
    ///
    /// A mode search runs in `z`, where its gradient is `L^T g_x + z` without the prior's
    /// inverse. What it stops on, what a gradient-norm merit compares and what it reports is the
    /// norm of the gradient with respect to the latent vector itself, as it was before the
    /// search moved basis: this map of the search's own gradient, by back substitution. Its
    /// rounding error grows as the inverse of `L`'s smallest pivot, where the latent-basis
    /// gradient computed through `Sigma^-1` had one that grows as its inverse square.
    pub fn latent_covector(&self, covector: &[f64]) -> Vec<f64> {
        debug_assert_eq!(covector.len(), self.dimension);
        let mut out = vec![0.0; self.dimension];
        for block in &self.blocks {
            let lower = &block.covariance_lower;
            let d = lower.len();
            for i in (0..d).rev() {
                let tail: f64 = ((i + 1)..d)
                    .map(|k| lower[k][i] * out[block.offset + k])
                    .sum();
                out[block.offset + i] = (covector[block.offset + i] - tail) / lower[i][i];
            }
        }
        out
    }

    /// The Euclidean norm of [`Self::latent_covector`]: a whitened gradient's norm in the latent
    /// basis.
    pub fn latent_gradient_norm(&self, whitened_gradient: &[f64]) -> f64 {
        self.latent_covector(whitened_gradient)
            .iter()
            .map(|g| g * g)
            .sum::<f64>()
            .sqrt()
    }

    /// The Euclidean norm of `L d`: a whitened step's length in the latent basis.
    pub fn latent_step_norm(&self, whitened_step: &[f64]) -> f64 {
        self.latent(whitened_step)
            .iter()
            .map(|d| d * d)
            .sum::<f64>()
            .sqrt()
    }

    /// `L^T M L` for any square `M`: a second derivative with respect to the latent vector, or
    /// the Jacobian of an estimating equation in it, as one with respect to `z`.
    pub fn congruence(&self, matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let n = self.dimension;
        debug_assert_eq!(matrix.len(), n);
        // B = M L, row by row: each row of M is a covector.
        let right: Vec<Vec<f64>> = matrix.iter().map(|row| self.covector(row)).collect();
        // L^T B, column by column.
        let mut out = vec![vec![0.0; n]; n];
        let mut column = vec![0.0; n];
        for j in 0..n {
            for (slot, row) in column.iter_mut().zip(&right) {
                *slot = row[j];
            }
            for (i, value) in self.covector(&column).into_iter().enumerate() {
                out[i][j] = value;
            }
        }
        out
    }

    /// `L^T A L` for a symmetric `A`, symmetrized.
    #[allow(clippy::needless_range_loop)]
    pub fn curvature(&self, matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let n = self.dimension;
        let mut out = self.congruence(matrix);
        for i in 0..n {
            for j in (i + 1)..n {
                let average = 0.5 * (out[i][j] + out[j][i]);
                out[i][j] = average;
                out[j][i] = average;
            }
        }
        out
    }

    /// The conditional objective's carrier in `z`, from the observation term's carrier at
    /// `x = L z` (value, gradient and Hessian in `x`, no prior): the prior is added here, as
    /// `0.5 z'z`, `z` and the identity.
    pub(crate) fn conditional_carrier(
        &self,
        z: &[f64],
        observation: SubjectModeCarrier,
    ) -> SubjectModeCarrier {
        let mut gradient = self.covector(&observation.gradient);
        self.add_prior_gradient(z, &mut gradient);
        let mut hessian = self.curvature(&observation.hessian);
        self.add_prior_hessian(&mut hessian);
        SubjectModeCarrier {
            conditional_nll: observation.conditional_nll + self.prior_nll(z),
            gradient,
            hessian,
            predictions: observation.predictions,
            endpoints: observation.endpoints,
        }
    }

    /// [`Self::conditional_carrier`] for an estimating equation: `observation.gradient` is the
    /// equation's observation term `F` and `observation.hessian` its Jacobian, which is not
    /// symmetric and is not symmetrized. The prior's term is the same, `z` and the identity.
    pub(crate) fn estimating_equation_carrier(
        &self,
        z: &[f64],
        observation: SubjectModeCarrier,
    ) -> SubjectModeCarrier {
        let mut gradient = self.covector(&observation.gradient);
        self.add_prior_gradient(z, &mut gradient);
        let mut jacobian = self.congruence(&observation.hessian);
        self.add_prior_hessian(&mut jacobian);
        SubjectModeCarrier {
            conditional_nll: observation.conditional_nll + self.prior_nll(z),
            gradient,
            hessian: jacobian,
            predictions: observation.predictions,
            endpoints: observation.endpoints,
        }
    }

    /// The Laplace terms of the whitened Hessian `W` at the point a search ended, through
    /// `algebra`, from one factorization of `W` itself: `None` where `W` has no Cholesky factor,
    /// and the block then has no Laplace term (`crate::occasion_execution::no_laplace_term`).
    pub(crate) fn laplace_terms(
        &self,
        algebra: &dyn crate::occasion_execution::ModeLinearAlgebra,
        whitened_hessian: &[Vec<f64>],
    ) -> Result<Option<LaplaceTerms>> {
        Ok(algebra
            .curvature_terms(whitened_hessian, &self.rows())?
            .map(|terms| LaplaceTerms {
                log_determinant: self.latent_log_determinant(terms.log_determinant),
                // Clamped at zero: a form of a nearly singular factor can come back a few ulps
                // below it, which is rounding and not a negative variance.
                posterior_variance: terms
                    .inverse_quadratic_forms
                    .into_iter()
                    .map(|variance| variance.max(0.0))
                    .collect(),
            }))
    }

    /// Row `i` of `L` over the whole latent index, for every `i`: `L^T e_i`.
    fn rows(&self) -> Vec<Vec<f64>> {
        let mut rows = vec![vec![0.0; self.dimension]; self.dimension];
        for block in &self.blocks {
            for (i, lower_row) in block.covariance_lower.iter().enumerate() {
                rows[block.offset + i][block.offset..=block.offset + i]
                    .copy_from_slice(&lower_row[..=i]);
            }
        }
        rows
    }

    /// Each block's term of [`Self::prior_nll`] at `z`, in block order (issue #225): the same
    /// three parts over the block's own coordinates, `0.5 z_b'z_b + 0.5 ln|Sigma_b| + d_b/2 ln 2 pi`.
    pub(crate) fn block_prior_nll(&self, z: &[f64]) -> Vec<BlockPriorTerm> {
        let constant = 0.5 * math::ln(2.0 * std::f64::consts::PI);
        self.blocks
            .iter()
            .map(|block| {
                let range = block.offset..block.offset + block.dimension();
                let quadratic = 0.5
                    * z[range.clone()]
                        .iter()
                        .zip(&self.scale[range.clone()])
                        .map(|(u, c)| (c * u) * (c * u))
                        .sum::<f64>();
                let log_determinant = crate::logdet_from_cholesky(&block.covariance_lower)
                    - 2.0 * self.scale[range].iter().map(|c| math::ln(*c)).sum::<f64>();
                let constant = constant * block.dimension() as f64;
                BlockPriorTerm {
                    offset: block.offset,
                    dimension: block.dimension(),
                    quadratic,
                    normalization: 0.5 * log_determinant + constant,
                    magnitude: quadratic.abs() + 0.5 * log_determinant.abs() + constant,
                }
            })
            .collect()
    }

    /// `0.5 z'z + 0.5 ln|Sigma| + 0.5 n ln 2 pi`: the prior's negative log density at `x = L z`.
    pub fn prior_nll(&self, z: &[f64]) -> f64 {
        self.prior_quadratic(z)
            + 0.5 * self.prior_log_determinant()
            + 0.5 * self.dimension as f64 * math::ln(2.0 * std::f64::consts::PI)
    }

    /// `diag(L W^-1 L^T)` from the Cholesky factor of the whitened Hessian `W`: the diagonal of
    /// the inverse of the latent-basis Hessian `L^-T W L^-1`, the Laplace posterior variances.
    pub fn latent_inverse_diagonal(&self, whitened_lower: &[Vec<f64>]) -> Result<Vec<f64>> {
        // Row i of L as a vector over the whole latent index; its quadratic form in W^-1.
        self.rows()
            .iter()
            .map(|row| {
                let solved = solve_cholesky(whitened_lower, row)?;
                Ok(row
                    .iter()
                    .zip(&solved)
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    .max(0.0))
            })
            .collect()
    }

    /// `L y` for `W y = rhs`, from the Cholesky factor of the whitened Hessian `W`, where `rhs`
    /// is a whitened covector: the latent-basis solve `H^-1 (L^-T rhs)`.
    pub fn latent_solve(&self, whitened_lower: &[Vec<f64>], rhs: &[f64]) -> Result<Vec<f64>> {
        Ok(self.latent(&solve_cholesky(whitened_lower, rhs)?))
    }
}

/// `W^-1` from the lower Cholesky factor of `W`, by one pair of triangular solves per column and
/// symmetrized: the whitened conditional covariance an EM E-step reads (issue #307). The factor is
/// the one the caller already formed; nothing is factored here.
pub fn inverse_from_cholesky(lower: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = lower.len();
    let mut columns = Vec::with_capacity(n);
    for j in 0..n {
        let mut basis = vec![0.0; n];
        basis[j] = 1.0;
        columns.push(solve_cholesky(lower, &basis)?);
    }
    Ok((0..n)
        .map(|i| {
            (0..n)
                .map(|j| 0.5 * (columns[j][i] + columns[i][j]))
                .collect()
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::cholesky;

    fn whitening() -> PriorWhitening {
        let omega = vec![
            vec![0.09, 0.012, 0.0],
            vec![0.012, 0.04, 0.006],
            vec![0.0, 0.006, 0.0225],
        ];
        let pi = vec![vec![0.05, 0.01], vec![0.01, 0.03]];
        let pi_lower = cholesky(&pi).unwrap();
        PriorWhitening::new(
            vec![
                PriorBlock {
                    offset: 0,
                    covariance_lower: cholesky(&omega).unwrap(),
                },
                PriorBlock {
                    offset: 3,
                    covariance_lower: pi_lower.clone(),
                },
                PriorBlock {
                    offset: 5,
                    covariance_lower: pi_lower,
                },
            ],
            7,
        )
        .unwrap()
    }

    fn dense_lower(whitening: &PriorWhitening) -> Vec<Vec<f64>> {
        let n = whitening.dimension();
        let mut dense = vec![vec![0.0; n]; n];
        for block in whitening.blocks() {
            for (i, row) in block.covariance_lower.iter().enumerate() {
                for (j, value) in row.iter().enumerate().take(i + 1) {
                    dense[block.offset + i][block.offset + j] = *value;
                }
            }
        }
        dense
    }

    #[test]
    fn blocks_that_do_not_tile_the_latent_vector_are_rejected() {
        let lower = vec![vec![1.0]];
        let gap = PriorWhitening::new(
            vec![PriorBlock {
                offset: 1,
                covariance_lower: lower.clone(),
            }],
            2,
        );
        assert!(gap.is_err());
        let short = PriorWhitening::new(
            vec![PriorBlock {
                offset: 0,
                covariance_lower: lower,
            }],
            2,
        );
        assert!(short.is_err());
    }

    #[test]
    fn the_maps_are_those_of_the_dense_block_diagonal_factor() {
        let whitening = whitening();
        let n = whitening.dimension();
        let lower = dense_lower(&whitening);
        let z: Vec<f64> = (0..n).map(|i| 0.3 - 0.11 * i as f64).collect();
        let latent = whitening.latent(&z);
        for i in 0..n {
            let expected: f64 = (0..n).map(|j| lower[i][j] * z[j]).sum();
            assert!((latent[i] - expected).abs() < 1e-15);
        }
        let back = whitening.coordinates(&latent).unwrap();
        for (a, b) in back.iter().zip(&z) {
            assert!((a - b).abs() < 1e-13);
        }
        let covector = whitening.covector(&z);
        for k in 0..n {
            let expected: f64 = (0..n).map(|i| lower[i][k] * z[i]).sum();
            assert!((covector[k] - expected).abs() < 1e-15);
        }
        for (a, b) in whitening.latent_covector(&covector).iter().zip(&z) {
            assert!((a - b).abs() < 1e-13);
        }
        // A symmetric matrix with entries in every block and across blocks.
        let matrix: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| 1.0 / (1.0 + i as f64 + j as f64) + if i == j { 2.0 } else { 0.0 })
                    .collect()
            })
            .collect();
        let curvature = whitening.curvature(&matrix);
        for i in 0..n {
            for j in 0..n {
                let mut expected = 0.0;
                for a in 0..n {
                    for b in 0..n {
                        expected += lower[a][i] * matrix[a][b] * lower[b][j];
                    }
                }
                assert!((curvature[i][j] - expected).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn the_whitened_carrier_is_the_latent_basis_objective() {
        let whitening = whitening();
        let n = whitening.dimension();
        let lower = dense_lower(&whitening);
        // obs(x) = 0.5 x'Ax + b'x, a quadratic with a known Hessian.
        let a: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| if i == j { 3.0 + i as f64 } else { 0.2 })
                    .collect()
            })
            .collect();
        let b: Vec<f64> = (0..n).map(|i| 0.5 - 0.2 * i as f64).collect();
        let z: Vec<f64> = (0..n).map(|i| 0.1 * (i as f64 - 2.5)).collect();
        let x = whitening.latent(&z);
        let ax: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| a[i][j] * x[j]).sum())
            .collect();
        let observation = SubjectModeCarrier {
            conditional_nll: 0.5 * x.iter().zip(&ax).map(|(u, v)| u * v).sum::<f64>()
                + b.iter().zip(&x).map(|(u, v)| u * v).sum::<f64>(),
            gradient: ax.iter().zip(&b).map(|(u, v)| u + v).collect(),
            hessian: a.clone(),
            predictions: Vec::new(),
            endpoints: crate::objective_decomposition::EndpointTerms::unrecorded(),
        };
        let observation_value = observation.conditional_nll;
        let carrier = whitening.conditional_carrier(&z, observation);

        // The latent-basis objective, through Sigma^-1.
        let mut sigma = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                sigma[i][j] = (0..n).map(|k| lower[i][k] * lower[j][k]).sum();
            }
        }
        let sigma_lower = cholesky(&sigma).unwrap();
        let sigma_inverse_x = solve_cholesky(&sigma_lower, &x).unwrap();
        let prior = 0.5
            * x.iter()
                .zip(&sigma_inverse_x)
                .map(|(u, v)| u * v)
                .sum::<f64>()
            + 0.5 * crate::logdet_from_cholesky(&sigma_lower)
            + 0.5 * n as f64 * math::ln(2.0 * std::f64::consts::PI);
        assert!((carrier.conditional_nll - (observation_value + prior)).abs() < 1e-12);

        // Its gradient and Hessian in x, mapped to z.
        let latent_gradient: Vec<f64> = (0..n).map(|i| ax[i] + b[i] + sigma_inverse_x[i]).collect();
        let expected_gradient = whitening.covector(&latent_gradient);
        for (got, want) in carrier.gradient.iter().zip(&expected_gradient) {
            assert!((got - want).abs() < 1e-12);
        }
        let mut latent_hessian = a;
        for column in 0..n {
            let mut basis = vec![0.0; n];
            basis[column] = 1.0;
            for (row, value) in solve_cholesky(&sigma_lower, &basis)
                .unwrap()
                .into_iter()
                .enumerate()
            {
                latent_hessian[row][column] += value;
            }
        }
        let expected_hessian = whitening.curvature(&latent_hessian);
        for (got_row, want_row) in carrier.hessian.iter().zip(&expected_hessian) {
            for (got, want) in got_row.iter().zip(want_row) {
                assert!((got - want).abs() < 1e-11);
            }
        }

        // The posterior variances are those of the latent-basis Hessian's inverse.
        let whitened_lower = cholesky(&carrier.hessian).unwrap();
        let variances = whitening.latent_inverse_diagonal(&whitened_lower).unwrap();
        let latent_lower = cholesky(&latent_hessian).unwrap();
        for (i, variance) in variances.iter().enumerate() {
            let mut basis = vec![0.0; n];
            basis[i] = 1.0;
            let expected = solve_cholesky(&latent_lower, &basis).unwrap()[i];
            assert!((variance - expected).abs() < 1e-12);
        }
    }
    /// A prior with one tight and one very loose direction, the loose one off the axes: the
    /// search's coordinates leave the tight ones whitened and give the loose ones the latent
    /// vector's own scale, and everything read in them is the whitened quantity rescaled.
    fn loose_and_tight() -> PriorWhitening {
        PriorWhitening::single(vec![
            vec![2.0e9, 0.0, 0.0],
            vec![1.5e9, 0.3, 0.0],
            vec![0.01, 0.02, 1.0e-4],
        ])
        .unwrap()
    }

    /// Issue #278: a seed is where a search starts only while the search can resolve its
    /// coordinates from there. Within reach the seed is kept to the bit and is the point at its
    /// own coordinates; a seed `2^26` prior standard deviations out or more, or one that is not a
    /// number, starts the search at the prior mean, where the map is `L z`.
    #[test]
    fn a_seed_out_of_reach_of_the_prior_starts_the_search_at_the_prior_mean() {
        let whitening = PriorWhitening::single(vec![vec![1e-30, 0.0], vec![0.0, 0.5]]).unwrap();
        let within = [1e-25, 3.0];
        let start = whitening.warm_start(&within).unwrap();
        assert_eq!(
            whitening.latent_from(&start, start.coordinates()),
            within.to_vec(),
            "a seed within reach is the point at its own coordinates, to the bit"
        );

        // The first coordinate is `1e-5 / 1e-30 = 1e25` standard deviations out. From there
        // `x_0 + L (z - z_0)` holds a mode of `2e-30` only as the rounding of `1e-5 - 1e-5`.
        for out_of_reach in [[1e-5, 3.0], [f64::NAN, 3.0], [f64::INFINITY, 3.0]] {
            let start = whitening.warm_start(&out_of_reach).unwrap();
            assert_eq!(start, whitening.cold_start(), "{out_of_reach:?}");
            let mode = [2.0, 0.1];
            assert_eq!(
                whitening.latent_from(&start, &mode),
                whitening.latent(&mode),
                "{out_of_reach:?}"
            );
        }
        // What the old map did with that seed: the mode's first latent coordinate is lost.
        let kept = WhitenedStart {
            z: whitening.coordinates(&[1e-5, 3.0]).unwrap(),
            latent: vec![1e-5, 3.0],
        };
        let lost = whitening.latent_from(&kept, &[2.0, 0.1])[0];
        assert!(
            (lost - 2e-30).abs() > 1e-25,
            "control: from the far seed the mode comes back as {lost:e}, not 2e-30"
        );
        // Exactly at the reach is out of it; just inside is kept.
        let unit = PriorWhitening::single(vec![vec![1.0]]).unwrap();
        assert_eq!(
            unit.warm_start(&[WARM_START_REACH]).unwrap(),
            unit.cold_start()
        );
        assert_ne!(
            unit.warm_start(&[WARM_START_REACH / 2.0]).unwrap(),
            unit.cold_start()
        );
    }

    #[test]
    fn a_search_of_a_tight_prior_runs_in_the_whitened_coordinates_themselves() {
        let whitening = whitening();
        assert_eq!(whitening.for_search(), whitening);
    }

    #[test]
    fn a_search_s_coordinates_are_bounded_where_the_prior_is_loose_and_carry_the_same_objective() {
        let pure = loose_and_tight();
        let search = pure.for_search();
        let n = pure.dimension();
        // Every column of the search's factor is at most one latent unit long, and the tight
        // column is untouched.
        for j in 0..n {
            let length = (j..n)
                .map(|i| search.blocks()[0].covariance_lower[i][j].powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(length <= 1.0 + 1e-15, "column {j} has length {length}");
        }
        assert_eq!(
            search.blocks()[0].covariance_lower[2][2],
            pure.blocks()[0].covariance_lower[2][2]
        );
        assert!((search.prior_log_determinant() - pure.prior_log_determinant()).abs() < 1e-12);

        // obs(x) = 0.5 x'Ax + b'x at a search point u, and at the same point z = C u.
        let a = vec![
            vec![4.0, 0.5, -0.3],
            vec![0.5, 3.0, 0.2],
            vec![-0.3, 0.2, 5.0],
        ];
        let b = [0.7, -0.4, 0.1];
        let u = [0.2, -0.5, 0.3];
        let z = search.whitened(&u);
        let x = search.latent(&u);
        for (from_search, from_pure) in x.iter().zip(&pure.latent(&z)) {
            assert!((from_search - from_pure).abs() <= 1e-15 * from_pure.abs().max(1.0));
        }
        let observation = || {
            let ax: Vec<f64> = (0..n)
                .map(|i| (0..n).map(|j| a[i][j] * x[j]).sum())
                .collect();
            SubjectModeCarrier {
                conditional_nll: 0.5 * x.iter().zip(&ax).map(|(p, q)| p * q).sum::<f64>()
                    + b.iter().zip(&x).map(|(p, q)| p * q).sum::<f64>(),
                gradient: ax.iter().zip(&b).map(|(p, q)| p + q).collect(),
                hessian: a.clone(),
                predictions: Vec::new(),
                endpoints: crate::objective_decomposition::EndpointTerms::unrecorded(),
            }
        };
        let in_search = search.conditional_carrier(&u, observation());
        let in_pure = pure.conditional_carrier(&z, observation());
        let close = |got: f64, want: f64| (got - want).abs() <= 1e-12 * want.abs().max(1.0);
        assert!(close(in_search.conditional_nll, in_pure.conditional_nll));
        for (got, want) in search
            .whitened_covector(&in_search.gradient)
            .iter()
            .zip(&in_pure.gradient)
        {
            assert!(close(*got, *want), "gradient {got} against {want}");
        }
        for (got_row, want_row) in search
            .whitened_matrix(&in_search.hessian)
            .iter()
            .zip(&in_pure.hessian)
        {
            for (got, want) in got_row.iter().zip(want_row) {
                assert!(close(*got, *want), "Hessian {got} against {want}");
            }
        }
        // The search's Hessian is of the observation term's own size; the whitened one is not.
        let largest = |matrix: &[Vec<f64>]| {
            matrix
                .iter()
                .flatten()
                .fold(0.0_f64, |largest, value| largest.max(value.abs()))
        };
        assert!(largest(&in_search.hessian) < 10.0);
        assert!(largest(&in_pure.hessian) > 1e18);

        // The same latent norms, Laplace log-determinant and posterior variances.
        assert!(close(
            search.latent_gradient_norm(&in_search.gradient),
            pure.latent_gradient_norm(&in_pure.gradient)
        ));
        let search_lower = cholesky(&in_search.hessian).unwrap();
        let pure_lower = cholesky(&in_pure.hessian).unwrap();
        assert!(close(
            search.latent_log_determinant(crate::logdet_from_cholesky(&search_lower)),
            pure.latent_log_determinant(crate::logdet_from_cholesky(&pure_lower))
        ));
        assert!(close(
            search.whitened_log_determinant(crate::logdet_from_cholesky(&search_lower)),
            crate::logdet_from_cholesky(&pure_lower)
        ));
        for (got_row, want_row) in search.whitened_lower(&search_lower).iter().zip(&pure_lower) {
            for (got, want) in got_row.iter().zip(want_row) {
                assert!(close(*got, *want), "factor {got} against {want}");
            }
        }
        for (got, want) in search
            .latent_inverse_diagonal(&search_lower)
            .unwrap()
            .iter()
            .zip(&pure.latent_inverse_diagonal(&pure_lower).unwrap())
        {
            assert!(
                (got - want).abs() <= 1e-9 * want.abs(),
                "variance {got} against {want}"
            );
        }
    }
}
