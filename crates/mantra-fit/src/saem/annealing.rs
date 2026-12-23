//! The burn-in's simulated annealing: a floor under each variance of an M-step's Omega.

use super::SaemAnnealing;
use mantra_model::ExecutableModelPlan;

/// Raises, in the M-step's free Omega factor, every variance below `annealing.factor` times its
/// value in `model` to that floor, and returns how many were raised. A raised effect's row of the
/// factor is scaled, which leaves every correlation and every structural zero as the M-step found
/// it, and the factor a factor. An effect in `unmoved` was given its floor by the closed form,
/// from a moment of exactly zero that no scale could raise, and is counted with the rest.
pub(super) fn raise_variances(
    annealing: &SaemAnnealing,
    model: &ExecutableModelPlan,
    omega: &[Vec<f64>],
    unmoved: &[usize],
    free_factor: &mut [Vec<f64>],
) -> usize {
    let mut raised = 0;
    for (i, (row, effect)) in free_factor
        .iter_mut()
        .zip(model.omega_free_indices())
        .enumerate()
    {
        let present: f64 = omega[effect].iter().map(|v| v * v).sum();
        let proposed: f64 = row.iter().map(|v| v * v).sum();
        let floor = annealing.factor * present;
        if proposed < floor && proposed > 0.0 {
            let scale = (floor / proposed).sqrt();
            row.iter_mut().for_each(|v| *v *= scale);
            raised += 1;
        } else if unmoved.contains(&i) {
            raised += 1;
        }
    }
    raised
}
