//! The implicit-function-theorem elimination of one Laplace block's latent vector, in the basis
//! where the latent prior is the identity (issue #280).
//!
//! A Laplace block (a subject's `[eta; kappa..; period..]`, a group's `[kappa_g; eta_1..]`, ...)
//! has the conditional objective `Q(theta, x) = obs(theta, x) + prior(x; Sigma(theta))` and
//! contributes `Q(theta, x_hat(theta))` to the population objective. Its theta gradient is the
//! partial one (envelope theorem) and its theta Hessian is
//! `Q_tt - Q_tx Q_xx^-1 Q_xt`. Every closure that eliminates a latent vector does this, and each
//! used to do it in the latent basis: `Q_xx = A + Sigma^-1`, cross blocks and prior derivatives
//! through `Sigma^-1` and `Sigma^-1 (dSigma) Sigma^-1`, and a damping fallback whose floor is the
//! size of `Sigma^-1`'s off-diagonal entries.
//!
//! With `x = L z`, `Sigma = L L^T` and `L` held at the current point, the same quantities are
//! `Q_zz = I + L^T A L`, the observation cross block contracted with `L` on its latent side, and
//! the prior's chart derivatives those of `Sigma~(theta) = L^-1 Sigma(theta) L^-T`, the identity
//! at the current point (`OmegaPrecomputedDerivatives::whitening`). It is a change of basis, not
//! of parameterization: the theta gradient and Hessian are the same numbers.

use mantra_engine::prior_whitening::PriorWhitening;
use mantra_engine::solve_cholesky;
use mantra_model::cholesky_with_damping_floor;
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

use crate::occasion_population_closure::add_spd_prior_block;
use crate::perturbed_plans::LogdetDifferences;
use crate::population_conditional_nll_closure::OmegaPrecomputedDerivatives;
use crate::zero_matrix;

/// What one Laplace block's closure says of how its terms were reached (issue #276). Both are
/// zero, and not written, for a block whose searches converged and whose Hessian the
/// elimination factored as it stands.
///
/// The block's Laplace term itself is never read from a shifted factor: a block whose Hessian
/// has no Cholesky factor where its search ended fails its closure by name
/// (`mantra_engine`'s `no_laplace_term`). What is left to report is the single-level closure's
/// case (issue #143): the elimination's own factor of a Hessian the engine did factor.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct BlockRegularization {
    /// The shift the factorization that eliminates the latent vector needed
    /// ([`eliminate_latent`]), in the basis where the block's priors are the identity: where it
    /// is positive `conditional_gradient` and `conditional_hessian` (and an inexact-inner
    /// correction or a directional log-determinant contraction read from the same factor) are
    /// those of the shifted block. The engine has factored the same Hessian undamped in its
    /// search's coordinates by then, so this is rounding at a Hessian on the edge of having a
    /// factor, not an indefinite one.
    #[serde(default, skip_serializing_if = "mantra_types::omit::zero")]
    pub latent_hessian_damping: f64,
    /// How many of the mode searches re-solved for the log-determinant differences behind
    /// `logdet_gradient` did not converge.
    #[serde(default, skip_serializing_if = "mantra_types::omit::none")]
    pub logdet_gradient_unconverged: usize,
}

impl BlockRegularization {
    pub(crate) fn new(elimination: &LatentElimination, logdet_gradient: LogdetDifferences) -> Self {
        Self {
            latent_hessian_damping: elimination.damping,
            logdet_gradient_unconverged: logdet_gradient.unconverged,
        }
    }

    /// Nothing to report: the factor was the matrix's own and every re-solve converged.
    pub fn is_none(&self) -> bool {
        *self == Self::default()
    }
}

/// The chart of one block of the latent prior: the covariance's derivatives with respect to its
/// own coordinates, and where those coordinates start in theta.
pub(crate) struct LatentPriorChart<'a> {
    pub precomputed: &'a OmegaPrecomputedDerivatives,
    pub theta_offset: usize,
}

/// A latent vector eliminated at its mode.
pub(crate) struct LatentElimination {
    /// `dQ/dtheta` at the mode, the latent vector held: the profiled objective's exact gradient.
    pub gradient: Vec<f64>,
    /// `Q_tt - Q_tx Q_xx^-1 Q_xt`, symmetrized: the profiled objective's exact Hessian.
    pub hessian: Vec<Vec<f64>>,
    /// `d(x_hat)/d(theta)` in the latent basis, `[latent][theta]`.
    pub latent_theta_sensitivity: Vec<Vec<f64>>,
    /// `Q_tz`, `[theta][whitened latent]`.
    pub whitened_cross: Vec<Vec<f64>>,
    /// Cholesky factor of `Q_zz + damping·I`.
    pub whitened_lower: Vec<Vec<f64>>,
    /// The damping that factor needed, in the whitened basis; `0.0` when `Q_zz` is positive
    /// definite.
    pub damping: f64,
    /// `d(0.5 ln|Sigma|)/dtheta` of the block's whole prior, in closed form: zero outside the
    /// covariance coordinates.
    ///
    /// The Laplace term is `0.5 ln|H| = 0.5 ln|W| - 0.5 ln|Sigma|` with `W = Q_zz`. A closure
    /// that takes its log-determinant gradient by finite differences differences `0.5 ln|W|`
    /// alone and subtracts this ([`Self::half_logdet_gradient`]): the covariance of a perturbed
    /// plan is factored again from a matrix, and near a singular one its `ln|Sigma|` is good to
    /// `eps |Sigma| / lambda_min` only, which the difference would divide by its step.
    pub half_prior_logdet_gradient: Vec<f64>,
}

impl LatentElimination {
    /// `-Q_tz Q_zz^-1 g_z` for a whitened latent gradient `g_z`: what an unconverged inner search
    /// adds to the theta gradient (the joint Newton step, eliminated).
    pub fn inexact_inner_correction(&self, whitened_gradient: &[f64]) -> Result<Vec<f64>> {
        let solved = solve_cholesky(&self.whitened_lower, whitened_gradient)?;
        Ok(self
            .whitened_cross
            .iter()
            .map(|row| -row.iter().zip(&solved).map(|(c, s)| c * s).sum::<f64>())
            .collect())
    }

    /// The gradient of `0.5 ln|H|` from a finite-difference gradient of `0.5 ln|W|`, in place.
    pub fn half_logdet_gradient(&self, half_whitened_logdet_gradient: &mut [f64]) {
        for (value, prior) in half_whitened_logdet_gradient
            .iter_mut()
            .zip(&self.half_prior_logdet_gradient)
        {
            *value -= prior;
        }
    }

    /// `tr(Q_xx^-1 D)` for a symmetric latent-basis `D`, as `tr(Q_zz^-1 L^T D L)`.
    pub fn inverse_trace(
        &self,
        whitening: &PriorWhitening,
        latent_matrix: &[Vec<f64>],
    ) -> Result<f64> {
        let mut trace = 0.0;
        for (k, row) in whitening.curvature(latent_matrix).iter().enumerate() {
            trace += solve_cholesky(&self.whitened_lower, row)?[k];
        }
        Ok(trace)
    }
}

/// Eliminates the latent vector of a block whose observation term has the joint gradient and
/// Hessian `observation_gradient`, `observation_hessian` over `[theta_prefix; latent]`
/// (`theta_prefix` fixed and residual coordinates, then the latent vector in the latent basis) at
/// the mode `whitening.latent(z)`. `charts` gives each block of `whitening` its covariance
/// coordinates, in the same order; theta has `theta_dim` coordinates in all.
#[allow(clippy::needless_range_loop)]
pub(crate) fn eliminate_latent(
    theta_prefix: usize,
    theta_dim: usize,
    observation_gradient: &[f64],
    observation_hessian: &[Vec<f64>],
    whitening: &PriorWhitening,
    z: &[f64],
    charts: &[LatentPriorChart<'_>],
) -> Result<LatentElimination> {
    let n_x = whitening.dimension();
    if charts.len() != whitening.blocks().len() || z.len() != n_x {
        return Err(MantraError::Validation(format!(
            "latent elimination: {} prior charts for {} prior blocks, a mode of dimension {} for \
             a latent vector of {n_x}",
            charts.len(),
            whitening.blocks().len(),
            z.len()
        )));
    }
    let mut gradient = vec![0.0; theta_dim];
    let mut hessian = zero_matrix(theta_dim);
    let mut cross = vec![vec![0.0; n_x]; theta_dim];
    // The prior's term at `z = 0` is `0.5 ln|Sigma|` alone: its gradient, block by block.
    let mut half_prior_logdet_gradient = vec![0.0; theta_dim];
    let (mut unused_cross, mut unused_hessian) =
        (vec![vec![0.0; n_x]; theta_dim], zero_matrix(theta_dim));
    for i in 0..theta_prefix {
        gradient[i] = observation_gradient[i];
        hessian[i][..theta_prefix].copy_from_slice(&observation_hessian[i][..theta_prefix]);
        cross[i] = whitening.covector(&observation_hessian[i][theta_prefix..theta_prefix + n_x]);
    }
    for (block, chart) in whitening.blocks().iter().zip(charts) {
        let whitened = chart.precomputed.whitening()?;
        // The chart's derivatives are those of `L^-1 Sigma L^-T` for its own factor of `Sigma`:
        // it must be the factor the latent vector was whitened with.
        if whitened.lower != block.covariance_lower {
            return Err(MantraError::Validation(
                "latent elimination: a prior block's chart was built for another covariance \
                 factor than the latent vector is whitened by"
                    .into(),
            ));
        }
        let slots: Vec<usize> = (block.offset..block.offset + block.dimension()).collect();
        add_spd_prior_block(
            &z[block.offset..block.offset + block.dimension()],
            &whitened.derivatives.omega,
            &whitened.derivatives,
            chart.theta_offset,
            &slots,
            &mut gradient,
            &mut cross,
            &mut hessian,
        )?;
        add_spd_prior_block(
            &vec![0.0; block.dimension()],
            &whitened.derivatives.omega,
            &whitened.derivatives,
            chart.theta_offset,
            &slots,
            &mut half_prior_logdet_gradient,
            &mut unused_cross,
            &mut unused_hessian,
        )?;
    }

    // `Q_zz = I + L^T A L`.
    let observation_latent: Vec<Vec<f64>> = (0..n_x)
        .map(|i| observation_hessian[theta_prefix + i][theta_prefix..theta_prefix + n_x].to_vec())
        .collect();
    let mut whitened_hessian = whitening.curvature(&observation_latent);
    for (i, row) in whitened_hessian.iter_mut().enumerate() {
        row[i] += 1.0;
    }
    let mut damping = 0.0_f64;
    let whitened_lower = cholesky_with_damping_floor(&whitened_hessian, &mut damping)?;

    let mut whitened_sensitivity = vec![vec![0.0; theta_dim]; n_x];
    let mut latent_theta_sensitivity = vec![vec![0.0; theta_dim]; n_x];
    for c in 0..theta_dim {
        let solved: Vec<f64> = solve_cholesky(&whitened_lower, &cross[c])?
            .into_iter()
            .map(|value| -value)
            .collect();
        let in_latent_basis = whitening.latent(&solved);
        for k in 0..n_x {
            whitened_sensitivity[k][c] = solved[k];
            latent_theta_sensitivity[k][c] = in_latent_basis[k];
        }
    }
    let mut total = zero_matrix(theta_dim);
    for c in 0..theta_dim {
        for e in 0..theta_dim {
            let mut value = hessian[c][e];
            for k in 0..n_x {
                value += cross[c][k] * whitened_sensitivity[k][e];
            }
            total[c][e] = value;
        }
    }
    for c in 0..theta_dim {
        for e in (c + 1)..theta_dim {
            let averaged = 0.5 * (total[c][e] + total[e][c]);
            total[c][e] = averaged;
            total[e][c] = averaged;
        }
    }
    Ok(LatentElimination {
        gradient,
        hessian: total,
        latent_theta_sensitivity,
        whitened_cross: cross,
        whitened_lower,
        damping,
        half_prior_logdet_gradient,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_engine::prior_whitened_curvature::PriorBlock;

    /// One latent coordinate with a unit prior and an observation term whose latent curvature is
    /// `a`: `Q_zz = 1 + a`.
    fn eliminate(a: f64) -> LatentElimination {
        let precomputed = OmegaPrecomputedDerivatives::new(&[vec![1.0]]).unwrap();
        let whitening = PriorWhitening::new(
            vec![PriorBlock {
                offset: 0,
                covariance_lower: vec![vec![1.0]],
            }],
            1,
        )
        .unwrap();
        eliminate_latent(
            0,
            precomputed.m,
            &[0.4],
            &[vec![a]],
            &whitening,
            &[0.3],
            &[LatentPriorChart {
                precomputed: &precomputed,
                theta_offset: 0,
            }],
        )
        .unwrap()
    }

    /// Issue #276: a block's closure carries the shift its elimination needed. With a latent
    /// curvature of -2 the whitened Hessian is -1, the factor is of the matrix shifted to the
    /// schedule's first rung (1, plus its margin), and the record says so beside the count of
    /// re-solves that stopped short; with a curvature of +2 the factor is the matrix's own and
    /// there is nothing to write.
    #[test]
    fn a_blocks_record_carries_the_shift_its_elimination_needed() {
        let shifted = eliminate(-2.0);
        assert_eq!(
            shifted.damping,
            1.0 + mantra_model::DAMPING_FLOOR_MARGIN,
            "the Gershgorin floor of [[-1]]"
        );
        let record = BlockRegularization::new(&shifted, LogdetDifferences { unconverged: 2 });
        assert_eq!(
            record,
            BlockRegularization {
                latent_hessian_damping: shifted.damping,
                logdet_gradient_unconverged: 2,
            }
        );
        assert!(!record.is_none());

        let exact = eliminate(2.0);
        assert_eq!(exact.damping, 0.0);
        let record = BlockRegularization::new(&exact, LogdetDifferences::default());
        assert!(record.is_none());
        assert_eq!(serde_json::to_string(&record).unwrap(), "{}");
        // Either alone is written alone.
        let stopped = BlockRegularization::new(&exact, LogdetDifferences { unconverged: 1 });
        assert_eq!(
            serde_json::to_string(&stopped).unwrap(),
            r#"{"logdet_gradient_unconverged":1}"#
        );
    }
}
