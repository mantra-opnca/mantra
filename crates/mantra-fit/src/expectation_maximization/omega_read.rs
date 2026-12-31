//! Omega's M-step where an expression reads a free cell of it (issues #97, #494).
//!
//! With the effects given, the records of such a plan still depend on Omega, so the closed form's
//! second moments are not the maximizer: they answer for the effects' law alone. The surrogate then
//! moves Omega's chart coordinates itself, with every other free coordinate beside them, on
//!
//! ```text
//! Q(psi, c) = sum_i sum_s w_is nll_obs,i(eta_is; psi, Omega(c))
//!             + N [ ln|L(c)| + 1/2 tr(Omega(c)^-1 S) ],
//! ```
//!
//! `S` the average second moment of the effects about the closed form's means, the one its own
//! update is the maximizer of. The effects are held, as they are for every coordinate the
//! surrogate moves. The records' derivatives come from the plan with each cell read promoted to a
//! fixed coordinate, folded onto the covariance chart ([`OmegaCellFold`]).

#![allow(clippy::needless_range_loop)]

use mantra_information::{OmegaCellFold, OmegaPrecomputedDerivatives};
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

use super::surrogate::{SurrogateBlock, SurrogateCoordinate, SurrogateValue};

/// The effects' second moments an E-step left, for a surrogate that moves Omega.
#[derive(Debug, Clone, PartialEq)]
pub struct OmegaMoments {
    /// The factor the moments are whitened by, the E-step's Omega's.
    pub(crate) basis: Vec<Vec<f64>>,
    /// `L^-1 S L^-T`, averaged over the subjects.
    pub(crate) second: Vec<Vec<f64>>,
    pub(crate) subjects: f64,
}

/// The moments where `plan` reads a free cell of Omega; none where the closed form answers.
pub(crate) fn moments_of(
    plan: &ExecutableModelPlan,
    basis: &[Vec<f64>],
    second: &[Vec<f64>],
    subjects: f64,
) -> Option<OmegaMoments> {
    (!plan.free_omega_cell_reads().is_empty()).then(|| OmegaMoments {
        basis: basis.to_vec(),
        second: second.to_vec(),
        subjects,
    })
}

/// Omega's chart coordinates as the surrogate's, each under its row's effect.
pub(crate) fn coordinates(plan: &ExecutableModelPlan) -> Vec<SurrogateCoordinate> {
    let free = plan.omega_free_indices();
    plan.omega_free_coordinate_entries()
        .into_iter()
        .enumerate()
        .map(|(position, (row, _))| SurrogateCoordinate {
            id: plan.eta_ids[free[row]].clone(),
            block: SurrogateBlock::Omega,
            free_position: position,
            joint: None,
        })
        .collect()
}

/// What one evaluation differentiates: the plan with its cells promoted, and the fold back.
pub(crate) struct OmegaRead<'a> {
    pub(crate) fold: OmegaCellFold,
    derivatives: OmegaPrecomputedDerivatives,
    moments: &'a OmegaMoments,
}

impl<'a> OmegaRead<'a> {
    pub(crate) fn at(plan: &ExecutableModelPlan, moments: &'a OmegaMoments) -> Result<Self> {
        let derivatives = OmegaPrecomputedDerivatives::for_omega(plan)?;
        let fold = OmegaCellFold::new(plan, &derivatives)?.ok_or_else(|| {
            MantraError::Validation("a surrogate over Omega on a plan that reads none".into())
        })?;
        Ok(Self {
            fold,
            derivatives,
            moments,
        })
    }

    /// The promoted plan's joint positions that `Q` moves: the free fixed effects, the cells, the
    /// free residual parameters of `plan`, the plan before the promotion.
    pub(crate) fn joint(&self, plan: &ExecutableModelPlan) -> Vec<usize> {
        let p = plan.fixed_parameter_ids.len();
        let cells = self.fold.cell_count();
        let mut joint = plan.free_fixed_indices();
        joint.extend(p..p + cells);
        let residual = plan.free_residual_indices();
        joint.extend(residual.into_iter().map(|index| p + cells + index));
        joint
    }

    /// `Q` over `[fixed; residual; omega]` from the records' term over [`Self::joint`].
    pub(crate) fn finish(&self, records: SurrogateValue) -> Result<SurrogateValue> {
        let m = self.derivatives.m;
        let n = records.gradient.len() + m;
        let mut gradient = records.gradient;
        gradient.resize(n, 0.0);
        let mut hessian = records.hessian;
        for row in &mut hessian {
            row.resize(n, 0.0);
        }
        hessian.resize(n, vec![0.0; n]);
        let mut hessian = self.fold.fold_hessian(&gradient, &hessian)?;
        let mut gradient = self.fold.fold_vector(&gradient)?;
        let (value, by_omega, curvature) = self.effects()?;
        let start = gradient.len() - m;
        for a in 0..m {
            gradient[start + a] += by_omega[a];
            for b in 0..m {
                hessian[start + a][start + b] += curvature[a][b];
            }
        }
        Ok(SurrogateValue {
            value: records.value + value,
            gradient,
            hessian,
        })
    }

    /// `N [ln|L| + 1/2 tr(Omega^-1 S)]` with its derivatives over the chart, in the basis where the
    /// present Omega is the identity.
    fn effects(&self) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
        let whitening = self.derivatives.whitening()?;
        let lower = &whitening.lower;
        let q = lower.len();
        let m = self.derivatives.m;
        let n = self.moments.subjects;
        // `W = L^-1 B`, both lower triangular, and `Z = W S_w W'`.
        let mut moved = vec![vec![0.0; q]; q];
        for j in 0..q {
            let column: Vec<f64> = (0..q).map(|i| self.moments.basis[i][j]).collect();
            let solved = mantra_engine::solve_cholesky_forward_substitution(lower, &column)?;
            for i in 0..q {
                moved[i][j] = solved[i];
            }
        }
        let z = super::m_step::congruence(&moved, &self.moments.second);
        let with = |matrix: &[Vec<f64>]| -> f64 {
            (0..q)
                .map(|i| (0..q).map(|j| matrix[i][j] * z[i][j]).sum::<f64>())
                .sum()
        };
        let trace: f64 = (0..q).map(|i| z[i][i]).sum();
        let (log_determinant, by_chart, curvature) =
            self.derivatives.half_prior_log_determinant()?;
        // The first and second derivatives of `Omega^-1` over the chart, in this basis.
        let d1 = &whitening.derivatives.d1_omega_inv;
        let d2 = whitening.derivatives.d2_omega_inv();
        let value = n * (log_determinant + 0.5 * trace);
        let gradient = (0..m)
            .map(|c| n * (by_chart[c] + 0.5 * with(&d1[c])))
            .collect();
        let hessian = (0..m)
            .map(|c| {
                (0..m)
                    .map(|e| n * (curvature[c][e] + 0.5 * with(&d2[c][e])))
                    .collect()
            })
            .collect();
        Ok((value, gradient, hessian))
    }
}
