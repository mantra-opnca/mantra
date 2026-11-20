//! The points of a plan's covariance charts (issue #278).
//!
//! Each prior covariance of a plan (Omega, Pi, Rho, a group tier's `Sigma_group`) is fitted on the
//! log-Cholesky chart of its free sub-block. The point of that chart is the matrix **with the
//! factor the plan carries for it** (`ExecutableModelPlan::omega_lower` and its siblings): the
//! factor the covariance was declared by where it was, which is what a chart move writes, and the
//! factor of the matrix otherwise. A point made from the matrix alone would factor it again, and
//! for a covariance with a small pivot that is a different factor, or none.

use std::sync::Arc;

use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

use crate::{CholeskyPattern, HeldCell, SpdPoint};

/// The chart structure of Omega's free sub-block under a declared block-diagonal structure
/// (issue #34); `None` where that sub-block is dense and holds no cell.
pub fn free_omega_pattern(plan: &ExecutableModelPlan) -> Result<Option<Arc<CholeskyPattern>>> {
    let structure = plan
        .free_omega_structure()
        .map(|groups| CholeskyPattern::block_diagonal(plan.omega_free_dimension(), &groups))
        .transpose()?;
    with_held_cells(
        structure,
        plan.omega_free_dimension(),
        plan.free_omega_held_cells(),
    )
}

/// The chart structure of Pi's free sub-block (issue #325): `None` where it holds no cell, a dense
/// pattern with the held cells otherwise.
pub fn free_pi_pattern(plan: &ExecutableModelPlan) -> Result<Option<Arc<CholeskyPattern>>> {
    with_held_cells(None, plan.pi_free_dimension(), plan.free_pi_held_cells())
}

/// The chart structure of Rho's free sub-block, as [`free_pi_pattern`].
pub fn free_rho_pattern(plan: &ExecutableModelPlan) -> Result<Option<Arc<CholeskyPattern>>> {
    with_held_cells(None, plan.rho_free_dimension(), plan.free_rho_held_cells())
}

/// The chart structure of group tier `tier`'s free sub-block, as [`free_pi_pattern`] (issue #325).
pub fn free_group_pattern(
    plan: &ExecutableModelPlan,
    tier: usize,
) -> Result<Option<Arc<CholeskyPattern>>> {
    with_held_cells(
        None,
        plan.group_free_dimension(tier),
        plan.free_group_held_cells(tier),
    )
}

/// `structure` with the held interior cells (issue #209) riding on it: dense where nothing else is
/// structured, the structure's own otherwise.
fn with_held_cells(
    structure: Option<CholeskyPattern>,
    dimension: usize,
    cells: Vec<mantra_model::held::CompiledHeldCell>,
) -> Result<Option<Arc<CholeskyPattern>>> {
    if cells.is_empty() {
        return Ok(structure.map(Arc::new));
    }
    let pattern = structure.unwrap_or_else(|| CholeskyPattern::dense(dimension));
    let cells: Vec<HeldCell> = cells
        .into_iter()
        .map(|cell| {
            if cell.correlation {
                HeldCell::correlation(cell.i, cell.j, cell.value)
            } else {
                HeldCell::covariance(cell.i, cell.j, cell.value)
            }
        })
        .collect();
    pattern.with_held_cells(&cells).map(Arc::new).map(Some)
}

/// The chart structure of the whole of Omega (issue #34); `None` where Omega is dense.
pub fn omega_pattern(plan: &ExecutableModelPlan) -> Result<Option<Arc<CholeskyPattern>>> {
    let Some(group_of) = plan.omega_structure.as_ref() else {
        return Ok(None);
    };
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut labels: Vec<usize> = Vec::new();
    for (index, group) in group_of.iter().enumerate() {
        match labels.iter().position(|label| label == group) {
            Some(position) => groups[position].push(index),
            None => {
                labels.push(*group);
                groups.push(vec![index]);
            }
        }
    }
    if groups.len() < 2 {
        return Ok(None);
    }
    CholeskyPattern::block_diagonal(group_of.len(), &groups)
        .map(Arc::new)
        .map(Some)
}

fn patterned(point: SpdPoint, pattern: Option<Arc<CholeskyPattern>>) -> Result<SpdPoint> {
    match pattern {
        Some(pattern) => point.with_pattern(pattern),
        None => Ok(point),
    }
}

/// The chart points of a plan's prior covariances.
pub trait CovarianceChart {
    /// Omega, whole, on the chart of its declared structure (issue #34).
    fn omega_chart_point(&self) -> Result<SpdPoint>;
    /// Omega's free sub-block (`free_omega_matrix`): the chart the fitters move on. Under a
    /// declared block-diagonal structure the point carries its pattern (issue #34), so its
    /// coordinates are the free ones only.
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
    /// Group tier `tier`'s free sub-block of `Sigma_group` (`free_group_matrix`), the chart the
    /// group fitters move on (issue #325).
    fn free_group_chart_point(&self, tier: usize) -> Result<SpdPoint>;

    /// The plan at log-Cholesky `coordinates` of Omega's free sub-block: the inverse of
    /// `free_omega_chart_point().coordinates()`. The factor the coordinates name is handed to the
    /// plan (`ExecutableModelPlan::with_free_omega_factor`), never recovered from its product.
    fn with_free_omega_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan>;
    /// The factor log-Cholesky `coordinates` of Omega's free sub-block name, as
    /// [`Self::with_free_omega_coordinates`] hands it to the plan; `None` where every effect is
    /// held and there is no chart.
    fn free_omega_lower_at(&self, coordinates: &[f64]) -> Result<Option<Vec<Vec<f64>>>>;
    /// The same for Pi's free sub-block.
    fn with_free_pi_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan>;
    /// The same for Rho's free sub-block.
    fn with_free_rho_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan>;
    /// The same for group tier `tier`'s free sub-block of `Sigma_group` (issue #325).
    fn with_free_group_coordinates(
        &self,
        tier: usize,
        coordinates: &[f64],
    ) -> Result<ExecutableModelPlan>;
    /// The same for group tier `tier`'s `Sigma_group`.
    fn with_sigma_group_coordinates(
        &self,
        tier: usize,
        coordinates: &[f64],
    ) -> Result<ExecutableModelPlan>;
}

impl CovarianceChart for ExecutableModelPlan {
    fn omega_chart_point(&self) -> Result<SpdPoint> {
        patterned(
            SpdPoint::from_matrix_and_lower(self.omega.clone(), self.omega_lower()?.to_vec())?,
            omega_pattern(self)?,
        )
    }

    fn free_omega_chart_point(&self) -> Result<SpdPoint> {
        patterned(
            SpdPoint::from_matrix_and_lower(
                self.free_omega_matrix(),
                self.free_omega_lower()?.to_vec(),
            )?,
            free_omega_pattern(self)?,
        )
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
        patterned(
            SpdPoint::from_matrix_and_lower(self.free_pi_matrix(), self.free_pi_lower()?.to_vec())?,
            free_pi_pattern(self)?,
        )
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
        patterned(
            SpdPoint::from_matrix_and_lower(
                self.free_rho_matrix(),
                self.free_rho_lower()?.to_vec(),
            )?,
            free_rho_pattern(self)?,
        )
    }

    fn sigma_group_chart_point(&self, tier: usize) -> Result<SpdPoint> {
        let lower = self.sigma_group_lower(tier)?.to_vec();
        SpdPoint::from_matrix_and_lower(self.group_chain[tier].sigma_group.clone(), lower)
    }

    fn free_group_chart_point(&self, tier: usize) -> Result<SpdPoint> {
        patterned(
            SpdPoint::from_matrix_and_lower(
                self.free_group_matrix(tier),
                self.free_group_lower(tier)?,
            )?,
            free_group_pattern(self, tier)?,
        )
    }

    fn with_free_group_coordinates(
        &self,
        tier: usize,
        coordinates: &[f64],
    ) -> Result<ExecutableModelPlan> {
        if coordinates.is_empty() && self.group_free_dimension(tier) == 0 {
            return Ok(self.clone());
        }
        let point = match free_group_pattern(self, tier)? {
            Some(pattern) => SpdPoint::from_pattern_coordinates(&pattern, coordinates)?,
            None => SpdPoint::from_coordinates(self.group_free_dimension(tier), coordinates)?,
        };
        self.with_free_group_factor(tier, point.lower())
    }

    fn with_free_omega_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan> {
        // Every effect held (issue #325): there is no chart to move on, and the plan stays.
        match self.free_omega_lower_at(coordinates)? {
            Some(lower) => self.with_free_omega_factor(&lower),
            None => Ok(self.clone()),
        }
    }

    fn free_omega_lower_at(&self, coordinates: &[f64]) -> Result<Option<Vec<Vec<f64>>>> {
        if coordinates.is_empty() && self.omega_free_dimension() == 0 {
            return Ok(None);
        }
        let point = match free_omega_pattern(self)? {
            Some(pattern) => SpdPoint::from_pattern_coordinates(&pattern, coordinates)?,
            None => SpdPoint::from_coordinates(self.omega_free_dimension(), coordinates)?,
        };
        Ok(Some(point.lower().to_vec()))
    }

    fn with_free_pi_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan> {
        if coordinates.is_empty() && self.pi_free_dimension() == 0 {
            return Ok(self.clone());
        }
        let point = match free_pi_pattern(self)? {
            Some(pattern) => SpdPoint::from_pattern_coordinates(&pattern, coordinates)?,
            None => SpdPoint::from_coordinates(self.pi_free_dimension(), coordinates)?,
        };
        self.with_free_pi_factor(point.lower())
    }

    fn with_free_rho_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan> {
        if coordinates.is_empty() && self.rho_free_dimension() == 0 {
            return Ok(self.clone());
        }
        let point = match free_rho_pattern(self)? {
            Some(pattern) => SpdPoint::from_pattern_coordinates(&pattern, coordinates)?,
            None => SpdPoint::from_coordinates(self.rho_free_dimension(), coordinates)?,
        };
        self.with_free_rho_factor(point.lower())
    }

    fn with_sigma_group_coordinates(
        &self,
        tier: usize,
        coordinates: &[f64],
    ) -> Result<ExecutableModelPlan> {
        let dimension = self
            .group_chain
            .get(tier)
            .ok_or_else(|| MantraError::Validation(format!("the plan has no group tier {tier}")))?
            .group_effect_ids
            .len();
        let point = SpdPoint::from_coordinates(dimension, coordinates)?;
        self.with_sigma_group_tier_factor(tier, point.lower())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn single_level_plan() -> ExecutableModelPlan {
        mantra_model::load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap()
    }

    #[test]
    fn a_plan_without_occasion_or_group_levels_keeps_itself_and_names_a_missing_tier() {
        let plan = single_level_plan();
        assert_eq!(plan.pi_free_dimension(), 0);
        assert_eq!(plan.rho_free_dimension(), 0);
        // No Pi or Rho coordinates to write: the plan is returned as it is.
        let kept = plan.with_free_pi_coordinates(&[]).unwrap();
        assert_eq!(kept.omega, plan.omega);
        let kept = plan.with_free_rho_coordinates(&[]).unwrap();
        assert_eq!(kept.omega, plan.omega);
        let error = plan.with_sigma_group_coordinates(0, &[0.0]).unwrap_err();
        assert!(error.to_string().contains("no group tier 0"), "{error}");
    }
}
