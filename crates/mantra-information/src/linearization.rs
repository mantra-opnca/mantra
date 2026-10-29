//! The one builder of a subject's linearized Gaussian marginal (issue #222).
//!
//! Linearizing the observation model in the random effects at a point `eta_0` gives, over a
//! subject's included records, the Gaussian law
//!
//! ```text
//! y ~ N(f(theta, eta_0) - J eta_0, V),   V = J P J^T + diag(r),   J = d f / d eta at eta_0
//! ```
//!
//! with `P` the prior covariance of the latent vector. Three readers assemble `V`, and every one of
//! them goes through [`linearized_covariance`]:
//!
//! - the first-order objectives' differentiated law (`first_order_marginal::subject_law`, read by
//!   `FirstOrderGaussianContinuous` and `FirstOrderConditionalGaussianContinuous`),
//! - the first-order marginal law of the design and screening code
//!   (`first_order_marginal::first_order_marginal_law`),
//! - the Omega and residual expected-information blocks of a fit's metric
//!   (`subject_linearization` in this crate).
//!
//! Each caller declares *where* it linearizes ([`LinearizationPoint`]) and *which* residual term
//! sits on the diagonal ([`ResidualTerm`]). The two residual terms are different quantities and
//! neither is read for the other (decided under issue #49, kept under issue #222): the observation
//! variance `Var(y | mu)` is the variance of the law, and the working variance
//! `1 / fisher_weight` is the inverse of the record's expected information in its prediction. They
//! agree for an additive residual and differ wherever the variance depends on the mean
//! (proportional, combined, power, SD-additive combined): there the Fisher weight carries the
//! variance's own information `1/2 (V'/V)^2` as well. A law's density reads the first; a metric
//! block, which wants information rather than a density, reads the second.
//!
//! The occasion-level analogue for the kappa effects alone is `mantra_engine::linearized_kappa`,
//! which linearizes inside the engine's own search and keeps its own point enum.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::first_order_marginal::Real;

/// Where a linearized law is taken in the random effects.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LinearizationPoint {
    /// `eta_0 = 0`: the first-order (FO) law.
    #[default]
    Zero,
    /// `eta_0 = eta_hat`, the subject's exact conditional mode: the first-order conditional law.
    ConditionalMode,
}

impl LinearizationPoint {
    pub fn is_zero(&self) -> bool {
        *self == Self::Zero
    }

    /// How a declaration states the point.
    pub fn description(self) -> &'static str {
        match self {
            Self::Zero => "eta = 0",
            Self::ConditionalMode => {
                "eta = eta_hat, the subject's exact conditional mode (the LaplaceContinuous mode \
                 search), differentiated through its dependence on the population parameters"
            }
        }
    }
}

/// The residual term on the diagonal of a linearized covariance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidualTerm {
    /// The observation variance `Var(y | mu)` of the record's error model: a law's variance.
    ObservationVariance,
    /// `1 / fisher_weight`: the inverse of the record's expected information in its prediction,
    /// the variance a metric block works in.
    WorkingVariance,
}

/// `V = J P J^T + diag(residual)`, symmetric by construction: each lower entry is summed over
/// `(a, b)` in that order, skipping a Jacobian entry that is exactly zero (its terms are zeros, so
/// the skip changes no bit), and mirrored into the upper triangle.
pub(crate) fn linearized_covariance<S: Real>(
    jacobian: &[Vec<S>],
    prior: &[Vec<f64>],
    residual: &[S],
) -> Vec<Vec<S>> {
    linearized_covariance_blocks(jacobian, &[(0, prior)], residual)
}

/// [`linearized_covariance`] with a block-diagonal `P`, each `(offset, block)` the prior of the
/// latent coordinates from `offset` (issue #315: `blockdiag(Omega, Pi x K, Rho x M)` of an
/// occasion-level plan), summed block by block in order; one block at offset zero is
/// `linearized_covariance`'s arithmetic, bit for bit.
#[allow(clippy::needless_range_loop)]
pub(crate) fn linearized_covariance_blocks<S: Real>(
    jacobian: &[Vec<S>],
    blocks: &[(usize, &[Vec<f64>])],
    residual: &[S],
) -> Vec<Vec<S>> {
    let n = residual.len();
    let zero = S::constant(0.0);
    let mut covariance = vec![vec![zero; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut value = zero;
            for (offset, prior) in blocks {
                let q = prior.len();
                for a in 0..q {
                    if jacobian[i][offset + a].is_exact_zero() {
                        continue;
                    }
                    for b in 0..q {
                        value = value
                            + jacobian[i][offset + a]
                                * S::constant(prior[a][b])
                                * jacobian[j][offset + b];
                    }
                }
            }
            covariance[i][j] = value;
            covariance[j][i] = value;
        }
        covariance[i][i] = covariance[i][i] + residual[i];
    }
    covariance
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The builder is the assembly every reader made before it was shared: the plain double sum
    /// per lower entry, mirrored, with the residual added last.
    #[test]
    fn the_builder_is_the_plain_double_sum_bit_for_bit() {
        let jacobian = vec![
            vec![0.3, -1.7, 0.0],
            vec![0.0, 2.25, 1e-9],
            vec![-4.1, 0.5, 0.125],
        ];
        let prior = vec![
            vec![0.09, 0.012, -0.003],
            vec![0.012, 0.16, 0.02],
            vec![-0.003, 0.02, 0.04],
        ];
        let residual = vec![0.01, 0.2, 3.0];
        let built = linearized_covariance(&jacobian, &prior, &residual);
        for i in 0..3 {
            for j in 0..=i {
                let mut value = 0.0;
                for k in 0..3 {
                    for l in 0..3 {
                        value += jacobian[i][k] * prior[k][l] * jacobian[j][l];
                    }
                }
                if i == j {
                    value += residual[i];
                }
                assert_eq!(built[i][j].to_bits(), value.to_bits(), "[{i}][{j}]");
                assert_eq!(built[j][i].to_bits(), value.to_bits(), "[{j}][{i}]");
            }
        }
    }
}
