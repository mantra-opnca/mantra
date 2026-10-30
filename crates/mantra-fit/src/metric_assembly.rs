//! How a metric is put together from per-block matrices and made positive definite (issue #231):
//! one checked block placement and one relative-ridge Cholesky, used by the fit-time metrics, the
//! uncertainty metric fields and the SIR proposal. Each caller keeps its own ridge schedule and
//! its own error.

use mantra_model::cholesky;

/// The block-diagonal matrix with `blocks` on its diagonal, in order; every cross block is zero.
pub(crate) fn place_blocks<B: AsRef<[Vec<f64>]>>(blocks: &[B]) -> Vec<Vec<f64>> {
    let dimension: usize = blocks.iter().map(|block| block.as_ref().len()).sum();
    let mut result = vec![vec![0.0; dimension]; dimension];
    let mut offset = 0;
    for block in blocks {
        let block = block.as_ref();
        for i in 0..block.len() {
            debug_assert_eq!(block[i].len(), block.len(), "a metric block is square");
            for j in 0..block.len() {
                result[offset + i][offset + j] = block[i][j];
            }
        }
        offset += block.len();
    }
    result
}

/// Loads the diagonal with `ridge` relative to each entry's own magnitude, floored so a zero
/// entry is still lifted: `a_ii += ridge * max(|a_ii|, floors[i])`. A floor is a number in the
/// units of its entry: for a metric, one unit of information in the coordinate's own chart unit
/// (`chart_units::information_floors`, issue #278).
pub(crate) fn add_relative_ridge(values: &mut [Vec<f64>], ridge: f64, floors: &[f64]) {
    debug_assert_eq!(values.len(), floors.len(), "one ridge floor per coordinate");
    for (i, row) in values.iter_mut().enumerate() {
        row[i] += ridge * row[i].abs().max(floors[i]);
    }
}

/// The ridges a factorization is attempted at, each applied to the unregularized matrix.
pub(crate) struct RidgeSchedule {
    /// The first attempt's ridge.
    pub(crate) initial: f64,
    /// The second attempt's ridge when it is not `initial * multiplier` (a schedule whose first
    /// attempt is unregularized has nothing to multiply).
    pub(crate) second: Option<f64>,
    pub(crate) multiplier: f64,
    pub(crate) attempts: usize,
}

impl RidgeSchedule {
    /// The fit-time metrics: `metric_ridge`, then ten times more on each of four retries.
    pub(crate) fn fit_metric(metric_ridge: f64) -> Self {
        Self {
            initial: metric_ridge,
            second: None,
            multiplier: 10.0,
            attempts: 5,
        }
    }
}

type Matrix = Vec<Vec<f64>>;

/// The first ridge of `schedule` at which `matrix` factorizes: the regularized matrix and its
/// lower Cholesky factor, or `None` when every attempt fails. `floors` are those of
/// [`add_relative_ridge`].
pub(crate) fn ridge_cholesky(
    matrix: &[Vec<f64>],
    schedule: &RidgeSchedule,
    floors: &[f64],
) -> Option<(Matrix, Matrix)> {
    ridge_cholesky_at(matrix, schedule, floors).map(|(regularized, lower, _)| (regularized, lower))
}

/// [`ridge_cholesky`] with the ridge that factored.
pub(crate) fn ridge_cholesky_at(
    matrix: &[Vec<f64>],
    schedule: &RidgeSchedule,
    floors: &[f64],
) -> Option<(Matrix, Matrix, f64)> {
    let mut ridge = schedule.initial;
    for attempt in 0..schedule.attempts {
        let mut regularized = matrix.to_vec();
        add_relative_ridge(&mut regularized, ridge, floors);
        if let Ok(lower) = cholesky(&regularized) {
            return Some((regularized, lower, ridge));
        }
        ridge = match (attempt, schedule.second) {
            (0, Some(second)) => second,
            _ => ridge * schedule.multiplier,
        };
    }
    None
}

/// The last steps of every structured fit's metric (issues #202, #278, #314): the population
/// prior's metric at `point` (its order is the metric's), the refusal of a real-domain fixed
/// coordinate the metric carries no information on, and the fit ridge schedule in each
/// coordinate's own chart unit. Returns the regularized metric and its Cholesky factor; `what`
/// names the metric in the error a factorization that never succeeds gives.
pub(crate) fn factor_fit_metric(
    mut metric: Matrix,
    units: &[crate::chart_units::ChartUnit],
    model: &mantra_model::ExecutableModelPlan,
    prior: Option<(&crate::population_prior::BoundPopulationPrior, &[f64])>,
    metric_ridge: f64,
    what: &str,
) -> mantra_types::Result<(Matrix, Matrix)> {
    // A population prior's positive semidefinite metric (issue #202), before an uninformed
    // coordinate is refused: the prior informs it.
    if let Some((prior, point)) = prior {
        prior.add_metric(point, &mut metric)?;
    }
    crate::chart_units::require_informed_own_entries(
        &metric,
        units,
        &model.free_fixed_coordinate_labels(),
        "fixed-effect metric",
    )?;
    let floors = crate::chart_units::metric_floors(units, metric.len())?;
    ridge_cholesky(&metric, &RidgeSchedule::fit_metric(metric_ridge), &floors).ok_or_else(|| {
        mantra_types::MantraError::Numerical(format!("failed to Cholesky factorize the {what}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_land_on_the_diagonal_in_order_with_zero_cross_blocks() {
        let placed = place_blocks(&[vec![vec![1.0, 2.0], vec![3.0, 4.0]], vec![vec![5.0]]]);
        assert_eq!(
            placed,
            vec![
                vec![1.0, 2.0, 0.0],
                vec![3.0, 4.0, 0.0],
                vec![0.0, 0.0, 5.0]
            ]
        );
        assert!(place_blocks::<Vec<Vec<f64>>>(&[]).is_empty());
    }

    /// A singular matrix factorizes at the first ridge that lifts it, the regularized matrix
    /// returned is the one factorized, and a schedule that never lifts it reports failure.
    #[test]
    fn the_schedule_escalates_until_the_matrix_factorizes() {
        let singular = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        let schedule = RidgeSchedule {
            initial: 0.0,
            second: Some(1e-6),
            multiplier: 10.0,
            attempts: 3,
        };
        let unit = [1.0, 1.0];
        let (regularized, lower) = ridge_cholesky(&singular, &schedule, &unit).unwrap();
        assert_eq!(regularized[0][0], 1.0 + 1e-6);
        assert_eq!(regularized[0][1], 1.0);
        let rebuilt = lower[1][0] * lower[1][0] + lower[1][1] * lower[1][1];
        assert!((rebuilt - regularized[1][1]).abs() < 1e-12);

        let never = RidgeSchedule {
            attempts: 1,
            ..schedule
        };
        assert!(ridge_cholesky(&singular, &never, &unit).is_none());

        let indefinite = vec![vec![-1.0]];
        assert!(ridge_cholesky(&indefinite, &RidgeSchedule::fit_metric(1e-6), &[1.0]).is_none());

        // Issue #278: the floor is in the entry's own units. A coordinate whose unit is `2^-20`
        // has a unit of information of `2^40`, and its zero entry is lifted by that much of the
        // ridge; a coordinate with no unit of its own is not lifted at all.
        let zero = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
        let mut lifted = zero.clone();
        add_relative_ridge(&mut lifted, 1e-6, &[2f64.powi(40), 0.0]);
        assert_eq!(lifted[0][0], 1e-6 * 2f64.powi(40));
        assert_eq!(lifted[1][1], 0.0);
    }
}
