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
    /// The response block of a FREM plan's declared joint factor (issue #212).
    frem_response: OnceLock<Option<Factor>>,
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

/// The smallest pivot of a lower Cholesky factor as a fraction of the variance it is the pivot
/// of, `min_i L_ii^2 / sum_k L_ik^2`; one for an empty factor. Read from the factor, so exact
/// however small, where [`crate::min_relative_pivot`] on the product stops at rounding.
pub fn min_pivot_fraction_of_factor(lower: &[Vec<f64>]) -> f64 {
    lower
        .iter()
        .enumerate()
        .map(|(i, row)| row[i] * row[i] / row.iter().map(|value| value * value).sum::<f64>())
        .fold(1.0, f64::min)
}

/// The Cholesky factor of the principal sub-block of `L L^T` on `positions`, in the order given,
/// from `L` itself.
///
/// Where `positions` ascend and the rows of `L` there have no entry outside those columns (a
/// leading block, or one decoupled from the rest) the factor is that sub-block of `L`, with no
/// arithmetic. Otherwise the sub-block is `A A^T` for `A` the rows of `L` at `positions`, and its
/// factor is the triangular factor of an orthogonal decomposition of `A`: a Householder QR of
/// `A^T`, signs chosen for a positive diagonal. Neither forms the sub-block and factors it, which
/// would square the conditioning the factor was carried to avoid.
#[allow(clippy::needless_range_loop)]
pub fn principal_sub_block_factor(lower: &[Vec<f64>], positions: &[usize]) -> Result<Factor> {
    let n = lower.len();
    let m = positions.len();
    let inside: BTreeSet<usize> = positions.iter().copied().collect();
    if inside.len() != m || positions.iter().any(|&p| p >= n) {
        return Err(MantraError::Validation(
            "principal sub-block positions must be distinct indices of the factor".into(),
        ));
    }
    let ascending = positions.windows(2).all(|pair| pair[0] < pair[1]);
    let decoupled = positions
        .iter()
        .all(|&i| (0..n).all(|k| inside.contains(&k) || lower[i][k] == 0.0));
    if ascending && decoupled {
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
    /// is that factor's product (to within the tolerance two covariance cells agree in: a held
    /// variance or a `same` replica is the declared number, not the product's rounding of it).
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
        crate::covariance_disagrees_with_factor(matrix, lower)
            .is_none()
            .then_some(lower)
    }

    fn declared_omega(&self) -> Option<&Factor> {
        if self.frem.is_some() {
            // The model's subject block is the joint one (issue #212); Omega is its response
            // block, whose factor is the joint factor's leading block, to the bit.
            return self
                .cache()
                .frem_response
                .get_or_init(|| {
                    let joint = self
                        .model
                        .random_effects
                        .iter()
                        .find(|block| block.level.is_subject())?
                        .covariance_cholesky
                        .as_ref()?;
                    let q = self.omega.len();
                    let lower: Factor = joint.iter().take(q).map(|row| row[..q].to_vec()).collect();
                    crate::covariance_disagrees_with_factor(&self.omega, &lower)
                        .is_none()
                        .then_some(lower)
                })
                .as_ref();
        }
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

    /// The factor group tier `tier` declares, where its matrix is that factor's product.
    fn declared_group(&self, tier: usize) -> Option<&Factor> {
        let compiled = self.group_chain.get(tier)?;
        self.declared_factor(
            |block| {
                matches!(
                    &block.level,
                    RandomEffectLevel::Group { covariate, .. } if *covariate == compiled.covariate
                )
            },
            &compiled.sigma_group,
        )
    }

    /// The factor of the principal sub-block of `matrix` on `positions`: from the declared
    /// factor where there is one, and otherwise the factor of the sub-block itself.
    fn sub_block_factor(
        declared: Option<&Factor>,
        matrix: &[Vec<f64>],
        positions: &[usize],
    ) -> Result<Factor> {
        // No position: every effect of the block is held (issue #325), and its free part is empty.
        if positions.is_empty() {
            return Ok(Vec::new());
        }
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

    /// The factor of a whole covariance from the factor `free_lower` of its free sub-block (the
    /// point a log-Cholesky chart move arrives at): the free rows scattered to `free`, each `same`
    /// replica the factor of its source's sub-block (from the rows of `free_lower`, never from
    /// that sub-block formed and factored), and each held group the factor this plan carries for
    /// it. A held-zero group keeps its zero rows. Every one of those groups has zero covariance
    /// with the rest, which is what makes the whole factor their factors side by side.
    fn whole_factor_from_free(
        dimension: usize,
        free: &[usize],
        free_lower: &[Vec<f64>],
        replicas: &[crate::CompiledCovarianceReplica],
        held: &[crate::held::CompiledHeldGroup],
        held_factor: impl Fn(&[usize]) -> Result<Factor>,
    ) -> Result<Factor> {
        if free_lower.len() != free.len() || free_lower.iter().any(|row| row.len() != free.len()) {
            return Err(MantraError::Validation(format!(
                "a free covariance factor of dimension {} where {} was expected",
                free_lower.len(),
                free.len()
            )));
        }
        let mut lower = vec![vec![0.0; dimension]; dimension];
        let scatter = |lower: &mut Factor, indices: &[usize], block: &Factor| {
            for (a, &i) in indices.iter().enumerate() {
                for (b, &j) in indices.iter().enumerate() {
                    if j <= i {
                        lower[i][j] = block[a][b];
                    }
                }
            }
        };
        scatter(&mut lower, free, &free_lower.to_vec());
        for replica in replicas {
            // The replica's cells, in ascending replica order, are its source's cells in the
            // order that sorts the replica indices.
            let mut order: Vec<usize> = (0..replica.replica_indices.len()).collect();
            order.sort_by_key(|&k| replica.replica_indices[k]);
            let source_positions = order
                .iter()
                .map(|&k| {
                    free.iter()
                        .position(|&index| index == replica.source_indices[k])
                        .ok_or_else(|| {
                            MantraError::Validation(
                                "a covariance replica's source is not a free effect".into(),
                            )
                        })
                })
                .collect::<Result<Vec<usize>>>()?;
            let block = principal_sub_block_factor(free_lower, &source_positions)?;
            let indices: Vec<usize> = order.iter().map(|&k| replica.replica_indices[k]).collect();
            scatter(&mut lower, &indices, &block);
        }
        for group in held.iter().filter(|group| !group.zero) {
            let mut indices = group.indices.clone();
            indices.sort_unstable();
            let block = held_factor(&indices)?;
            scatter(&mut lower, &indices, &block);
        }
        Ok(lower)
    }

    /// Omega from the lower Cholesky factor of its free sub-block
    /// ([`Self::free_omega_matrix`], [`Self::free_omega_lower`]): the plan a move on Omega's
    /// log-Cholesky chart arrives at, with the factor carried (issue #278). The matrix analogue
    /// is `with_omega(&expand_omega_like(free))`, which has the plan factor the product again.
    pub fn with_free_omega_factor(&self, free_lower: &[Vec<f64>]) -> Result<Self> {
        let mut model = self.model.clone();
        self.write_free_omega_factor(&mut model, free_lower)?;
        self.recompile_carrying(model)
    }

    /// Writes Omega from its free factor into `model`: the write [`Self::with_free_omega_factor`]
    /// recompiles after.
    pub(crate) fn write_free_omega_factor(
        &self,
        model: &mut crate::ScientificModel,
        free_lower: &[Vec<f64>],
    ) -> Result<()> {
        if let Some(groups) = self.free_omega_structure() {
            let mut group_of = vec![0; free_lower.len()];
            for (group, members) in groups.iter().enumerate() {
                for &position in members {
                    if let Some(slot) = group_of.get_mut(position) {
                        *slot = group;
                    }
                }
            }
            for (i, row) in free_lower.iter().enumerate() {
                for (j, value) in row.iter().enumerate().take(i) {
                    if group_of.get(j) != group_of.get(i) && *value != 0.0 {
                        return Err(MantraError::Validation(format!(
                            "the Omega factor's entry ({i}, {j}) is {value}, but Omega's declared                              block-diagonal structure makes it a structural zero (issue #34)"
                        )));
                    }
                }
            }
        }
        let lower = Self::whole_factor_from_free(
            self.eta_dimension(),
            &self.omega_free_indices(),
            free_lower,
            &self.omega_replicas,
            &self.omega_held,
            |indices| self.omega_sub_block_lower(indices),
        )?;
        // The matrix is the one the chart has always written: the free block's product, with
        // each replica a copy of its source and each held cell the declared number.
        let mut free_covariance = covariance_from_lower(free_lower);
        // A held cell (issue #209) is the declared number to the bit, where the product of its
        // factor is that number to rounding.
        // A held correlation (issue #325) is no number of the covariance: its cell follows the
        // variances, from the factor.
        for cell in self
            .free_omega_held_cells()
            .iter()
            .filter(|c| !c.correlation)
        {
            free_covariance[cell.i][cell.j] = cell.value;
            free_covariance[cell.j][cell.i] = cell.value;
        }
        let covariance = self.expand_omega_like(&free_covariance);
        self.write_block_factor(
            model,
            self.eta_dimension(),
            "omega",
            |block| block.level.is_subject(),
            &lower,
            Some(covariance),
        )
    }

    /// Pi from the lower Cholesky factor of its free sub-block ([`Self::free_pi_matrix`]).
    pub fn with_free_pi_factor(&self, free_lower: &[Vec<f64>]) -> Result<Self> {
        let lower = Self::whole_factor_from_free(
            self.kappa_dimension(),
            &self.pi_free_indices(),
            free_lower,
            &[],
            &self.pi_held,
            |indices| self.pi_sub_block_lower(indices),
        )?;
        let mut free_covariance = covariance_from_lower(free_lower);
        // A held cell (issue #325) is the declared number to the bit, as Omega's (issue #209); a
        // held correlation follows the variances, from the factor.
        for cell in self.free_pi_held_cells().iter().filter(|c| !c.correlation) {
            free_covariance[cell.i][cell.j] = cell.value;
            free_covariance[cell.j][cell.i] = cell.value;
        }
        let covariance = self.expand_pi_like(&free_covariance);
        self.with_pi_factor_beside(&lower, Some(covariance))
    }

    /// Rho from the lower Cholesky factor of its free sub-block ([`Self::free_rho_matrix`]).
    pub fn with_free_rho_factor(&self, free_lower: &[Vec<f64>]) -> Result<Self> {
        let lower = Self::whole_factor_from_free(
            self.period_dimension(),
            &self.rho_free_indices(),
            free_lower,
            &[],
            &self.rho_held,
            |indices| self.rho_sub_block_lower(indices),
        )?;
        let mut free_covariance = covariance_from_lower(free_lower);
        // A held cell (issue #325) is the declared number to the bit, as Omega's (issue #209); a
        // held correlation follows the variances, from the factor.
        for cell in self.free_rho_held_cells().iter().filter(|c| !c.correlation) {
            free_covariance[cell.i][cell.j] = cell.value;
            free_covariance[cell.j][cell.i] = cell.value;
        }
        let covariance = self.expand_rho_like(&free_covariance);
        self.with_rho_factor_beside(&lower, Some(covariance))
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

    /// [`Self::omega_sub_block_lower`] for group tier `tier`'s `sigma_group` (issue #325).
    pub fn group_sub_block_lower(&self, tier: usize, positions: &[usize]) -> Result<Vec<Vec<f64>>> {
        let compiled = self.group_chain.get(tier).ok_or_else(|| {
            MantraError::Validation(format!(
                "tier {tier} is out of range for a group chain of length {}",
                self.group_chain.len()
            ))
        })?;
        Self::sub_block_factor(self.declared_group(tier), &compiled.sigma_group, positions)
    }

    /// The factor of group tier `tier`'s principal sub-block on [`Self::group_free_indices`]
    /// (issue #325): [`Self::free_pi_lower`] for a group tier, formed where asked.
    pub fn free_group_lower(&self, tier: usize) -> Result<Vec<Vec<f64>>> {
        self.group_sub_block_lower(tier, &self.group_free_indices(tier))
    }

    /// Group tier `tier`'s `Sigma_group` from the lower Cholesky factor of its free sub-block
    /// ([`Self::free_group_matrix`]), the factor carried (issue #325): a held cell is the declared
    /// number to the bit, and a held correlation follows the variances, from the factor.
    pub fn with_free_group_factor(&self, tier: usize, free_lower: &[Vec<f64>]) -> Result<Self> {
        let width = self
            .group_chain
            .get(tier)
            .map(|compiled| compiled.group_effect_ids.len())
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "tier {tier} is out of range for a group chain of length {}",
                    self.group_chain.len()
                ))
            })?;
        let held: &[crate::held::CompiledHeldGroup] = self
            .group_held
            .get(&tier)
            .map_or(&[][..], |held| held.groups.as_slice());
        let lower = Self::whole_factor_from_free(
            width,
            &self.group_free_indices(tier),
            free_lower,
            &[],
            held,
            |indices| self.group_sub_block_lower(tier, indices),
        )?;
        let mut free_covariance = covariance_from_lower(free_lower);
        for cell in self
            .free_group_held_cells(tier)
            .iter()
            .filter(|c| !c.correlation)
        {
            free_covariance[cell.i][cell.j] = cell.value;
            free_covariance[cell.j][cell.i] = cell.value;
        }
        let covariance = self.expand_group_like(tier, &free_covariance);
        self.with_sigma_group_tier_factor_beside(tier, &lower, Some(covariance))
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
