//! The posteriors' latent basis against the plan's prior factor (issue #494).
//!
//! A posterior is of `w` with `eta = B(c) w`, `B B^T = Omega`. Where no covariance is shared by
//! `same`, `B` is the plan's factor `L` and `w` is the whitened vector `z = L^-1 eta` every other
//! stage reads. A replica's rows sit in columns of their own, so `B` has more columns than rows and
//! `w = Q z` plus a part `B` does not write to, with `Q = B^T L^-T`. `Q^T Q = I` because
//! `B B^T = L L^T`: the prior is `N(0, I)` in either, and the unwritten part keeps it.

use mantra_information::MovingBasis;
use mantra_model::ExecutableModelPlan;
use mantra_types::Result;

type Matrix = Vec<Vec<f64>>;

/// `B` at a plan's point, and `Q` where `B` is not the plan's own factor.
pub(super) struct LatentBasis {
    pub(super) factor: Matrix,
    rotation: Option<Matrix>,
}

fn transposed(a: &[Vec<f64>]) -> Matrix {
    (0..a.first().map_or(0, Vec::len))
        .map(|j| a.iter().map(|row| row[j]).collect())
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `M v`.
fn times(m: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    m.iter().map(|row| dot(row, v)).collect()
}

/// The mean `M m` and the covariance `M S M^T`.
pub(super) fn mapped(m: &[Vec<f64>], mean: &[f64], covariance: &[Vec<f64>]) -> (Vec<f64>, Matrix) {
    let half: Matrix = m.iter().map(|row| times(covariance, row)).collect();
    let covariance = m
        .iter()
        .map(|row| half.iter().map(|h| dot(row, h)).collect())
        .collect();
    (times(m, mean), covariance)
}

impl LatentBasis {
    pub(super) fn of(plan: &ExecutableModelPlan) -> Result<Self> {
        let basis = MovingBasis::for_omega(plan)?;
        let rotation = if basis.has_replicas() {
            let q = basis.factor().len();
            let columns = (0..q)
                .map(|j| {
                    let unit: Vec<f64> = (0..q).map(|i| f64::from(i == j)).collect();
                    basis.latent_mode(&unit)
                })
                .collect::<Result<Matrix>>()?;
            Some(transposed(&columns))
        } else {
            None
        };
        Ok(Self {
            factor: basis.factor().to_vec(),
            rotation,
        })
    }

    /// A Gaussian of `z` as one of `w`: `N(Q m, Q S Q^T + I - Q Q^T)`, the directions `B` does not
    /// write to at their prior.
    pub(super) fn moving_of_whitened(
        &self,
        mean: &[f64],
        covariance: &[Vec<f64>],
    ) -> (Vec<f64>, Matrix) {
        let Some(q) = &self.rotation else {
            return (mean.to_vec(), covariance.to_vec());
        };
        let (mean, mut out) = mapped(q, mean, covariance);
        for (i, row) in out.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value += f64::from(i == j) - dot(&q[i], &q[j]);
            }
        }
        (mean, out)
    }

    /// The marginal of a Gaussian of `w` on `z = Q^T w`.
    pub(super) fn whitened_of_moving(
        &self,
        mean: &[f64],
        covariance: &[Vec<f64>],
    ) -> (Vec<f64>, Matrix) {
        match &self.rotation {
            Some(q) => mapped(&transposed(q), mean, covariance),
            None => (mean.to_vec(), covariance.to_vec()),
        }
    }
}
