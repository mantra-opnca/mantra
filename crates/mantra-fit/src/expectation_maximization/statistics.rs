//! The sufficient statistics every EM M-step reads (issue #307), whatever E-step formed them.
//!
//! An E-step provider supplies, for each subject, a weighted set of latent points in the whitened
//! basis `eta = L z` of the factor it was formed under, each with an optional covariance around it:
//! the iterative two-stage stage's one Gaussian per subject, an importance sampler's draws (#304) or
//! an MCMC chain's states (#54). The statistics are their weighted first and second moments per
//! prior block, summed over subjects through the one reduction (`mantra_exec::reduce::Accumulator`)
//! in canonical subject order. A subject without points is a named failure and is never summed
//! away: the provider's policy decides before accumulation what stands in for it.

#![allow(clippy::needless_range_loop)]

use mantra_engine::solve_cholesky_forward_substitution;
use mantra_exec::reduce::Accumulator;
use mantra_types::{MantraError, ReductionOrder, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// One latent point: a whitened effect vector, its normalized weight within its subject, and an
/// optional covariance of `z` around it.
#[derive(Debug, Clone, PartialEq)]
pub struct LatentPoint {
    pub z: Vec<f64>,
    pub weight: f64,
    pub covariance: Option<Vec<Vec<f64>>>,
}

/// Why a subject has no points at an iterate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectUpdateFailure {
    pub subject: SubjectId,
    /// The evaluation stage or rule that failed (`laplace_log_determinant` for a conditional
    /// Hessian with no Cholesky factor at its mode, issue #276).
    pub stage: String,
    pub message: String,
}

/// A subject's points at an iterate, or the reason it has none.
#[derive(Debug, Clone, PartialEq)]
pub enum SubjectLatentSet {
    Points {
        subject: SubjectId,
        points: Vec<LatentPoint>,
    },
    Failed(SubjectUpdateFailure),
}

impl SubjectLatentSet {
    pub fn subject(&self) -> &SubjectId {
        match self {
            Self::Points { subject, .. } => subject,
            Self::Failed(failure) => &failure.subject,
        }
    }
}

/// One prior block's moments, in the whitened basis of `basis`.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockStatistics {
    /// The lower factor `L` the points are whitened by: Omega's whole factor for the subject-level
    /// block.
    pub basis: Vec<Vec<f64>>,
    /// `sum_i sum_s w_is z_is`.
    pub first: Vec<f64>,
    /// `sum_i sum_s w_is (z_is z_is^T + C_is)`.
    pub second: Vec<Vec<f64>>,
    /// Each subject's weighted mean `sum_s w_is z_is`, in the order accumulated: what a
    /// regression with subject-specific regressors (mu-referenced covariate terms) reads. Under a
    /// population mixture a subject has one entry per class, together and in the classes' order,
    /// each summed over its points of that class (issue #308).
    pub subject_first: Vec<Vec<f64>>,
    /// The total weight of the points behind each entry of `subject_first`: a subject's posterior
    /// probability of the class. Empty without a mixture, where every entry's is one.
    pub unit_weights: Vec<f64>,
}

/// The mixture class of every latent point, by subject and point, among `count` classes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PointClasses {
    pub count: usize,
    pub of_subject: Vec<Vec<usize>>,
}

/// What moving a unit's points by `d` takes from their second moments: `m d' + d m' - p d d'`, with
/// `m` their weighted sum and `p` their total weight (one where none is given).
pub(super) fn shift_correction(m: &[f64], d: &[f64], weight: Option<f64>) -> Vec<Vec<f64>> {
    let q = m.len();
    (0..q)
        .map(|r| {
            (0..q)
                .map(|c| {
                    let square = d[r] * d[c];
                    m[r] * d[c] + d[r] * m[c] - weight.map_or(square, |p| p * square)
                })
                .collect()
        })
        .collect()
}

/// The statistics of one iterate: one entry per prior block (the subject-level block only, for a
/// single-level plan) over every subject of the population.
#[derive(Debug, Clone, PartialEq)]
pub struct SufficientStatistics {
    pub blocks: Vec<BlockStatistics>,
    /// The number of subjects summed: the population's, since a failed subject refuses
    /// accumulation.
    pub subjects: usize,
}

/// The tolerance on a subject's weights summing to one.
const WEIGHT_SUM_TOLERANCE: f64 = 1e-12;

impl SufficientStatistics {
    /// Sums the subjects' sets, in the order given (the population's canonical subject order),
    /// under `order`. `basis` is the subject-level block's factor. A failed subject is an error
    /// that names it: the provider applies its declared policy first.
    pub fn accumulate(
        sets: &[SubjectLatentSet],
        basis: &[Vec<f64>],
        order: ReductionOrder,
    ) -> Result<Self> {
        Self::accumulate_by_class(sets, None, basis, order)
    }

    /// [`Self::accumulate`] with each point's mixture class: the first moments are kept by subject
    /// and class (issue #308).
    pub fn accumulate_by_class(
        sets: &[SubjectLatentSet],
        classes: Option<&PointClasses>,
        basis: &[Vec<f64>],
        order: ReductionOrder,
    ) -> Result<Self> {
        let q = basis.len();
        let count = classes.map_or(1, |classes| classes.count);
        let mut unit_weights = Vec::new();
        let mut first = Accumulator::vector(order, q);
        let mut second = Accumulator::matrix(order, q, q);
        let mut subject_first = Vec::with_capacity(sets.len());
        for (at, set) in sets.iter().enumerate() {
            let (subject, points) = match set {
                SubjectLatentSet::Points { subject, points } => (subject, points),
                SubjectLatentSet::Failed(failure) => {
                    return Err(MantraError::Numerical(format!(
                        "subject {} has no latent points at this iterate ({}: {})",
                        failure.subject.0, failure.stage, failure.message
                    )))
                }
            };
            let total: f64 = points.iter().map(|p| p.weight).sum();
            if points.is_empty() || (total - 1.0).abs() > WEIGHT_SUM_TOLERANCE * points.len() as f64
            {
                return Err(MantraError::Validation(format!(
                    "subject {}'s latent weights sum to {total}, not one",
                    subject.0
                )));
            }
            let of_point = match classes.map(|classes| classes.of_subject.get(at)) {
                None => None,
                Some(Some(found))
                    if found.len() == points.len() && found.iter().all(|k| *k < count) =>
                {
                    Some(found)
                }
                Some(_) => {
                    return Err(MantraError::Validation(format!(
                        "subject {}'s latent points do not each have a mixture class",
                        subject.0
                    )))
                }
            };
            let mut of_class = vec![vec![0.0; q]; count];
            let mut class_weights = vec![0.0; count];
            let mut subject_first_point = vec![0.0; q];
            let mut subject_second = vec![vec![0.0; q]; q];
            for (p, point) in points.iter().enumerate() {
                if point.z.len() != q {
                    return Err(MantraError::Validation(format!(
                        "subject {}: a latent point of dimension {} where {q} was expected",
                        subject.0,
                        point.z.len()
                    )));
                }
                if let Some(of_point) = of_point {
                    class_weights[of_point[p]] += point.weight;
                    for (sum, z) in of_class[of_point[p]].iter_mut().zip(&point.z) {
                        *sum += point.weight * z;
                    }
                }
                for i in 0..q {
                    subject_first_point[i] += point.weight * point.z[i];
                    for j in 0..q {
                        let spread = point.covariance.as_ref().map_or(0.0, |c| c[i][j]);
                        subject_second[i][j] += point.weight * (point.z[i] * point.z[j] + spread);
                    }
                }
            }
            first.add(&subject_first_point);
            second.add(&subject_second);
            if of_point.is_some() {
                subject_first.extend(of_class);
                unit_weights.extend(class_weights);
            } else {
                subject_first.push(subject_first_point);
            }
        }
        Ok(Self {
            blocks: vec![BlockStatistics {
                basis: basis.to_vec(),
                first: first.finish(),
                second: second.finish(),
                subject_first,
                unit_weights,
            }],
            subjects: sets.len(),
        })
    }

    /// The same statistics in the whitened basis of `new_basis` (a factor of the same dimension):
    /// `z' = M z`, `C' = M C M^T` with `M = L_new^-1 L_old`, by triangular solves. What a
    /// stochastic-approximation average carried across iterates (#54) needs before it is blended
    /// with statistics formed at the new point.
    pub fn rebased(&self, new_basis: &[Vec<f64>]) -> Result<Self> {
        let block = &self.blocks[0];
        let q = block.basis.len();
        if new_basis.len() != q {
            return Err(MantraError::Validation(
                "a basis of another dimension than the statistics'".into(),
            ));
        }
        // Column j of M is L_new^-1 (L_old e_j).
        let mut m = vec![vec![0.0; q]; q];
        for j in 0..q {
            let column: Vec<f64> = (0..q).map(|i| block.basis[i][j]).collect();
            let solved = solve_cholesky_forward_substitution(new_basis, &column)?;
            for i in 0..q {
                m[i][j] = solved[i];
            }
        }
        let apply = |v: &[f64]| -> Vec<f64> {
            (0..q)
                .map(|i| (0..q).map(|k| m[i][k] * v[k]).sum())
                .collect()
        };
        let first = apply(&block.first);
        let subject_first = block.subject_first.iter().map(|v| apply(v)).collect();
        let mut second = vec![vec![0.0; q]; q];
        for i in 0..q {
            for j in 0..q {
                second[i][j] = (0..q)
                    .flat_map(|a| (0..q).map(move |b| (a, b)))
                    .map(|(a, b)| m[i][a] * block.second[a][b] * m[j][b])
                    .sum();
            }
        }
        Ok(Self {
            blocks: vec![BlockStatistics {
                basis: new_basis.to_vec(),
                first,
                second,
                subject_first,
                unit_weights: block.unit_weights.clone(),
            }],
            subjects: self.subjects,
        })
    }

    /// The same statistics with every subject's points moved by its own shift, `z -> z - d_i`
    /// (in the statistics' basis): what a closed-form update's `shift` does to the points it was
    /// formed from, applied to their moments. A running average carried across iterates (#54)
    /// takes each M-step's shift, so that it stays the moments of the effects about the current
    /// population means: `first_i - d_i`, and `second - sum_i (m_i d_i' + d_i m_i' - d_i d_i')`.
    pub fn shifted(&self, shift: &[Vec<f64>], order: ReductionOrder) -> Result<Self> {
        let block = &self.blocks[0];
        let q = block.basis.len();
        if shift.len() != block.subject_first.len() || shift.iter().any(|d| d.len() != q) {
            return Err(MantraError::Validation(
                "a shift for another population or dimension than the statistics'".into(),
            ));
        }
        let mut total = Accumulator::vector(order, q);
        let mut correction = Accumulator::matrix(order, q, q);
        let mut subject_first = Vec::with_capacity(shift.len());
        for (i, (m, d)) in block.subject_first.iter().zip(shift).enumerate() {
            let weight = block.unit_weights.get(i).copied();
            let moved: Vec<f64> = d.iter().map(|d| weight.map_or(*d, |p| p * d)).collect();
            total.add(&moved);
            correction.add(&shift_correction(m, d, weight));
            subject_first.push(m.iter().zip(&moved).map(|(a, b)| a - b).collect());
        }
        let (total, correction) = (total.finish(), correction.finish());
        Ok(Self {
            blocks: vec![BlockStatistics {
                basis: block.basis.clone(),
                first: block.first.iter().zip(&total).map(|(a, b)| a - b).collect(),
                second: (0..q)
                    .map(|r| {
                        (0..q)
                            .map(|c| block.second[r][c] - correction[r][c])
                            .collect()
                    })
                    .collect(),
                subject_first,
                unit_weights: block.unit_weights.clone(),
            }],
            subjects: self.subjects,
        })
    }

    /// `S <- (1 - gamma) S + gamma S_new` in `new`'s basis: the stochastic-approximation step of
    /// SAEM (#54). The iterative two-stage stage replaces its statistics outright and never calls
    /// it.
    pub fn blend(&mut self, new: &Self, gamma: f64) -> Result<()> {
        if !(0.0..=1.0).contains(&gamma) {
            return Err(MantraError::Validation(format!(
                "a stochastic-approximation step of {gamma} is outside [0, 1]"
            )));
        }
        if self.subjects != new.subjects
            || self.blocks[0].unit_weights.len() != new.blocks[0].unit_weights.len()
        {
            return Err(MantraError::Validation(
                "statistics over different subject counts cannot be blended".into(),
            ));
        }
        let mut rebased = self.rebased(&new.blocks[0].basis)?;
        let (old, fresh) = (&mut rebased.blocks[0], &new.blocks[0]);
        let old_values = old.first.iter_mut().chain(old.unit_weights.iter_mut());
        for (a, b) in old_values.zip(fresh.first.iter().chain(&fresh.unit_weights)) {
            *a = (1.0 - gamma) * *a + gamma * b;
        }
        for (row, fresh_row) in old
            .second
            .iter_mut()
            .chain(old.subject_first.iter_mut())
            .zip(fresh.second.iter().chain(&fresh.subject_first))
        {
            for (a, b) in row.iter_mut().zip(fresh_row) {
                *a = (1.0 - gamma) * *a + gamma * b;
            }
        }
        *self = rebased;
        Ok(())
    }
}
