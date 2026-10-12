//! The Cholesky factors of a plan's prior covariances (issue #278).
//!
//! A plan holds each prior covariance as a matrix (`omega`, an occasion block's `pi`, a period
//! block's `rho`, a group tier's `sigma_group`). Everything that whitens a random effect needs
//! the factor, and used to take it from the matrix at each use. That is the same factor wherever
//! the matrix is all there is. It is not where the covariance was declared by its factor
//! (`RandomEffectBlock::covariance_cholesky`, which a fit's chart moves write): the product
//! `L L^T` has lost a small pivot to `eps` over that pivot's share of its diagonal entry, so the
//! factor recovered from it is a different one, or none.
//!
//! The accessors here give the factor a consumer should use, once per plan body: the declared
//! factor where there is one and its product is the matrix the body holds, and otherwise the
//! factor of that matrix, by the same `cholesky` call the consumer used to make. A body written
//! to directly (a test that replaces `plan.omega`) therefore still gets the factor of the matrix
//! it now holds, never a stale declared one.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use mantra_types::{MantraError, Result};

use crate::{
    cholesky, covariance_from_lower, ExecutableModelPlan, RandomEffectBlock, RandomEffectLevel,
};

type Factor = Vec<Vec<f64>>;

/// What was factored from one plan body. Reset with everything else derived from the body when
/// the body is written to.
#[derive(Debug, Default)]
pub(crate) struct PriorFactorCache {
    omega: OnceLock<Result<Factor>>,
    free_omega: OnceLock<Result<Factor>>,
    reduced_omega: OnceLock<Result<(Factor, Vec<usize>)>>,
    pi: OnceLock<Result<Factor>>,
    free_pi: OnceLock<Result<Factor>>,
    rho: OnceLock<Result<Factor>>,
    free_rho: OnceLock<Result<Factor>>,
    sigma_group: OnceLock<Vec<Result<Factor>>>,
}

fn not_positive_definite() -> MantraError {
    MantraError::Numerical("matrix is not numerically positive definite".into())
}

fn shared(
    cell: &OnceLock<Result<Factor>>,
    factor: impl FnOnce() -> Result<Factor>,
) -> Result<&Factor> {
    cell.get_or_init(factor).as_ref().map_err(Clone::clone)
}

/// The Cholesky factor of the principal sub-block of `L L^T` on `positions` (ascending), from
/// `L` itself.
///
/// Where the rows of `L` at `positions` have no entry outside those columns (a leading block, or
/// one decoupled from the rest) the factor is that sub-block of `L`, with no arithmetic. Otherwise
/// the sub-block is `A A^T` for `A` the rows of `L` at `positions`, and its factor is the
/// triangular factor of an orthogonal decomposition of `A`: a Householder QR of `A^T`, signs
/// chosen for a positive diagonal. Neither forms the sub-block and factors it, which would square
/// the conditioning the factor was carried to avoid.
#[allow(clippy::needless_range_loop)]
pub fn principal_sub_block_factor(lower: &[Vec<f64>], positions: &[usize]) -> Result<Factor> {
    let n = lower.len();
    let m = positions.len();
    if positions.windows(2).any(|pair| pair[0] >= pair[1]) || positions.iter().any(|&p| p >= n) {
        return Err(MantraError::Validation(
            "principal sub-block positions must be ascending indices of the factor".into(),
        ));
    }
    let inside: BTreeSet<usize> = positions.iter().copied().collect();
    let decoupled = positions
        .iter()
        .all(|&i| (0..n).all(|k| inside.contains(&k) || lower[i][k] == 0.0));
    if decoupled {
        return Ok(positions
            .iter()
            .map(|&i| positions.iter().map(|&j| lower[i][j]).collect())
            .collect());
    }
    // `A^T` is n x m with n >= m; `A^T = Q R` gives `A A^T = R^T R`.
    let transposed = nalgebra::DMatrix::from_fn(n, m, |k, a| lower[positions[a]][k]);
    let r = transposed.qr().r();
    let mut factor = vec![vec![0.0; m]; m];
    for b in 0..m {
        let sign = if r[(b, b)] < 0.0 { -1.0 } else { 1.0 };
        for a in b..m {
            factor[a][b] = sign * r[(b, a)];
        }
    }
    if factor
        .iter()
        .enumerate()
        .any(|(a, row)| !(row[a].is_finite() && row[a] > 0.0))
    {
        return Err(not_positive_definite());
    }
    Ok(factor)
}

impl ExecutableModelPlan {
    fn cache(&self) -> &PriorFactorCache {
        &self.shared.derived.prior_factors
    }

    /// The factor the block selected by `select` declares, if the matrix this body holds for it
    /// is that factor's product.
    fn declared_factor(
        &self,
        select: impl Fn(&RandomEffectBlock) -> bool,
        matrix: &[Vec<f64>],
    ) -> Option<&Factor> {
        let lower = self
            .model
            .random_effects
            .iter()
            .find(|block| select(block))?
            .covariance_cholesky
            .as_ref()?;
        (covariance_from_lower(lower) == matrix).then_some(lower)
    }

    fn declared_omega(&self) -> Option<&Factor> {
        self.declared_factor(|block| block.level.is_subject(), &self.omega)
    }

    fn declared_pi(&self) -> Option<&Factor> {
        let pi = &self.occasion_block.as_ref()?.pi;
        self.declared_factor(
            |block| matches!(block.level, RandomEffectLevel::Occasion(_)),
            pi,
        )
    }

    fn declared_rho(&self) -> Option<&Factor> {
        let rho = &self.period_block.as_ref()?.rho;
        self.declared_factor(
            |block| matches!(block.level, RandomEffectLevel::Period(_)),
            rho,
        )
    }

    /// The factor of the principal sub-block of `matrix` on `positions`: from the declared
    /// factor where there is one, and otherwise the factor of the sub-block itself.
    fn sub_block_factor(
        declared: Option<&Factor>,
        matrix: &[Vec<f64>],
        positions: &[usize],
    ) -> Result<Factor> {
        match declared {
            Some(lower) => principal_sub_block_factor(lower, positions),
            None => cholesky(
                &positions
                    .iter()
                    .map(|&i| positions.iter().map(|&j| matrix[i][j]).collect())
                    .collect::<Vec<Vec<f64>>>(),
            ),
        }
    }

    /// The lower Cholesky factor of `omega`: the one Omega was declared by where it was, and
    /// otherwise `cholesky(&self.omega)`. An error where Omega has a zero variance, as that call
    /// is; [`Self::omega_reduced_lower`] is the factor of the rest.
    pub fn omega_lower(&self) -> Result<&[Vec<f64>]> {
        shared(&self.cache().omega, || match self.declared_omega() {
            Some(lower) if lower.iter().enumerate().all(|(i, row)| row[i] != 0.0) => {
                Ok(lower.clone())
            }
            Some(_) => Err(not_positive_definite()),
            None => cholesky(&self.omega),
        })
        .map(Vec::as_slice)
    }

    /// The factor of Omega's principal sub-block on [`Self::omega_free_indices`], the matrix the
    /// Omega log-Cholesky chart is built on ([`Self::free_omega_matrix`]).
    pub fn free_omega_lower(&self) -> Result<&[Vec<f64>]> {
        shared(&self.cache().free_omega, || {
            Self::sub_block_factor(
                self.declared_omega(),
                &self.omega,
                &self.omega_free_indices(),
            )
        })
        .map(Vec::as_slice)
    }

    /// The factor of Omega with its held-zero effects ([`Self::held_zero_omega_indices`])
    /// removed, and the indices that remain: the prior of the effects that are random.
    pub fn omega_reduced_lower(&self) -> Result<(&[Vec<f64>], &[usize])> {
        self.cache()
            .reduced_omega
            .get_or_init(|| {
                let held_zero = self.held_zero_omega_indices();
                let kept: Vec<usize> = (0..self.omega.len())
                    .filter(|index| !held_zero.contains(index))
                    .collect();
                let lower = Self::sub_block_factor(self.declared_omega(), &self.omega, &kept)?;
                Ok((lower, kept))
            })
            .as_ref()
            .map(|(lower, kept)| (lower.as_slice(), kept.as_slice()))
            .map_err(Clone::clone)
    }

    /// The factor of Omega's principal sub-block on `positions` (ascending): from the factor
    /// Omega was declared by where it was ([`principal_sub_block_factor`]), and otherwise the
    /// factor of that sub-block of the matrix. Not held.
    pub fn omega_sub_block_lower(&self, positions: &[usize]) -> Result<Vec<Vec<f64>>> {
        Self::sub_block_factor(self.declared_omega(), &self.omega, positions)
    }

    /// [`Self::omega_sub_block_lower`] for the occasion block's `pi`.
    pub fn pi_sub_block_lower(&self, positions: &[usize]) -> Result<Vec<Vec<f64>>> {
        let block = self
            .occasion_block
            .as_ref()
            .ok_or_else(|| MantraError::Validation("plan has no occasion-level block".into()))?;
        Self::sub_block_factor(self.declared_pi(), &block.pi, positions)
    }

    /// [`Self::omega_sub_block_lower`] for the period block's `rho`.
    pub fn rho_sub_block_lower(&self, positions: &[usize]) -> Result<Vec<Vec<f64>>> {
        let block = self
            .period_block
            .as_ref()
            .ok_or_else(|| MantraError::Validation("plan has no period-level block".into()))?;
        Self::sub_block_factor(self.declared_rho(), &block.rho, positions)
    }

    /// The lower Cholesky factor of the occasion block's `pi`; an error for a plan with no
    /// occasion block.
    pub fn pi_lower(&self) -> Result<&[Vec<f64>]> {
        shared(&self.cache().pi, || {
            let block = self.occasion_block.as_ref().ok_or_else(|| {
                MantraError::Validation("plan has no occasion-level block".into())
            })?;
            match self.declared_pi() {
                Some(lower) => Ok(lower.clone()),
                None => cholesky(&block.pi),
            }
        })
        .map(Vec::as_slice)
    }

    /// The factor of Pi's principal sub-block on [`Self::pi_free_indices`]
    /// ([`Self::free_pi_matrix`]).
    pub fn free_pi_lower(&self) -> Result<&[Vec<f64>]> {
        shared(&self.cache().free_pi, || {
            let block = self.occasion_block.as_ref().ok_or_else(|| {
                MantraError::Validation("plan has no occasion-level block".into())
            })?;
            Self::sub_block_factor(self.declared_pi(), &block.pi, &self.pi_free_indices())
        })
        .map(Vec::as_slice)
    }

    /// The lower Cholesky factor of the period block's `rho`; an error for a plan with no period
    /// block.
    pub fn rho_lower(&self) -> Result<&[Vec<f64>]> {
        shared(&self.cache().rho, || {
            let block = self
                .period_block
                .as_ref()
                .ok_or_else(|| MantraError::Validation("plan has no period-level block".into()))?;
            match self.declared_rho() {
                Some(lower) => Ok(lower.clone()),
                None => cholesky(&block.rho),
            }
        })
        .map(Vec::as_slice)
    }

    /// The factor of Rho's principal sub-block on [`Self::rho_free_indices`]
    /// ([`Self::free_rho_matrix`]).
    pub fn free_rho_lower(&self) -> Result<&[Vec<f64>]> {
        shared(&self.cache().free_rho, || {
            let block = self
                .period_block
                .as_ref()
                .ok_or_else(|| MantraError::Validation("plan has no period-level block".into()))?;
            Self::sub_block_factor(self.declared_rho(), &block.rho, &self.rho_free_indices())
        })
        .map(Vec::as_slice)
    }

    /// The lower Cholesky factor of group tier `tier`'s `sigma_group`.
    pub fn sigma_group_lower(&self, tier: usize) -> Result<&[Vec<f64>]> {
        self.cache()
            .sigma_group
            .get_or_init(|| {
                self.group_chain
                    .iter()
                    .map(|compiled| {
                        let declared = self.declared_factor(
                            |block| {
                                matches!(
                                    &block.level,
                                    RandomEffectLevel::Group { covariate, .. }
                                        if *covariate == compiled.covariate
                                )
                            },
                            &compiled.sigma_group,
                        );
                        match declared {
                            Some(lower) => Ok(lower.clone()),
                            None => cholesky(&compiled.sigma_group),
                        }
                    })
                    .collect()
            })
            .get(tier)
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "tier {tier} is out of range for a group chain of length {}",
                    self.group_chain.len()
                ))
            })?
            .as_ref()
            .map(Vec::as_slice)
            .map_err(Clone::clone)
    }
}
