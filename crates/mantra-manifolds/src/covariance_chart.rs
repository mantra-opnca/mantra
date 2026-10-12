//! The points of a plan's covariance charts (issue #278).
//!
//! Each prior covariance of a plan (Omega, Pi, Rho, a group tier's `Sigma_group`) is fitted on the
//! log-Cholesky chart of its free sub-block. The point of that chart is the matrix **with the
//! factor the plan carries for it** (`ExecutableModelPlan::omega_lower` and its siblings): the
//! factor the covariance was declared by where it was, which is what a chart move writes, and the
//! factor of the matrix otherwise. A point made from the matrix alone would factor it again, and
//! for a covariance with a small pivot that is a different factor, or none.

use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

use crate::SpdPoint;

/// The chart points of a plan's prior covariances.
pub trait CovarianceChart {
    /// Omega, whole.
    fn omega_chart_point(&self) -> Result<SpdPoint>;
    /// Omega's free sub-block (`free_omega_matrix`): the chart the fitters move on.
    fn free_omega_chart_point(&self) -> Result<SpdPoint>;
    /// The occasion block's Pi, whole; an error for a plan with no occasion block.
    fn pi_chart_point(&self) -> Result<SpdPoint>;
    /// Pi's free sub-block (`free_pi_matrix`).
    fn free_pi_chart_point(&self) -> Result<SpdPoint>;
    /// The period block's Rho, whole; an error for a plan with no period block.
    fn rho_chart_point(&self) -> Result<SpdPoint>;
    /// Rho's free sub-block (`free_rho_matrix`).
    fn free_rho_chart_point(&self) -> Result<SpdPoint>;
    /// Group tier `tier`'s `Sigma_group`.
    fn sigma_group_chart_point(&self, tier: usize) -> Result<SpdPoint>;
}

impl CovarianceChart for ExecutableModelPlan {
    fn omega_chart_point(&self) -> Result<SpdPoint> {
        SpdPoint::from_matrix_and_lower(self.omega.clone(), self.omega_lower()?.to_vec())
    }

    fn free_omega_chart_point(&self) -> Result<SpdPoint> {
        SpdPoint::from_matrix_and_lower(self.free_omega_matrix(), self.free_omega_lower()?.to_vec())
    }

    fn pi_chart_point(&self) -> Result<SpdPoint> {
        let lower = self.pi_lower()?.to_vec();
        let block = self
            .occasion_block
            .as_ref()
            .ok_or_else(|| MantraError::Validation("plan has no occasion-level block".into()))?;
        SpdPoint::from_matrix_and_lower(block.pi.clone(), lower)
    }

    fn free_pi_chart_point(&self) -> Result<SpdPoint> {
        SpdPoint::from_matrix_and_lower(self.free_pi_matrix(), self.free_pi_lower()?.to_vec())
    }

    fn rho_chart_point(&self) -> Result<SpdPoint> {
        let lower = self.rho_lower()?.to_vec();
        let block = self
            .period_block
            .as_ref()
            .ok_or_else(|| MantraError::Validation("plan has no period-level block".into()))?;
        SpdPoint::from_matrix_and_lower(block.rho.clone(), lower)
    }

    fn free_rho_chart_point(&self) -> Result<SpdPoint> {
        SpdPoint::from_matrix_and_lower(self.free_rho_matrix(), self.free_rho_lower()?.to_vec())
    }

    fn sigma_group_chart_point(&self, tier: usize) -> Result<SpdPoint> {
        let lower = self.sigma_group_lower(tier)?.to_vec();
        SpdPoint::from_matrix_and_lower(self.group_chain[tier].sigma_group.clone(), lower)
    }
}
