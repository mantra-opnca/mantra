//! The Cholesky whitening behind CWRES and NPDE.

use mantra_types::{MantraError, Result};

use crate::{cholesky, solve_cholesky_forward_substitution};

/// The Cholesky whitening `r -> L^{-1} r` of a covariance `V = L L^T`, factored on the correlation
/// scale: `V = S C S` with `S = diag(sqrt(V_ii))` and `C = L_c L_c^T`, so `L = S L_c` and
/// `L^{-1} r = L_c^{-1} (S^{-1} r)`. That is the vector the Cholesky factor of `V` itself gives;
/// factoring `C` makes it, and the positive-definiteness test, independent of the units of the
/// data.
///
/// Nothing is added to `V` (issue #277: CWRES used to add an absolute `1e-12` to every diagonal and
/// NPDE `1e-10`, which replaced the answer on small-scale data and turned a singular covariance
/// into a number). A covariance that is not positive definite to working precision is an error
/// for the caller to report as an unavailable residual. The test is on the pivots of `C`, each the
/// fraction of a record's variance not explained by the records before it: at or below
/// [`Self::MIN_PIVOT`] the pivot's own rounding error (about `1e-15`) leaves the whitened vector
/// fewer than about five correct digits, and a pivot that is zero in exact arithmetic can round
/// to either side of any smaller threshold.
pub(super) struct CovarianceWhitening {
    standard_deviations: Vec<f64>,
    correlation_lower: Vec<Vec<f64>>,
}

impl CovarianceWhitening {
    /// A demand for digits on top of `mantra_model::cholesky`'s own test, which is the same
    /// quantity (a pivot as a fraction of its diagonal entry, here one) against
    /// `CHOLESKY_RELATIVE_PIVOT_FLOOR` (issue #278).
    const MIN_PIVOT: f64 = 1e-10;
    const _STRICTER_THAN_THE_FACTORIZATION: () =
        assert!(Self::MIN_PIVOT > mantra_model::CHOLESKY_RELATIVE_PIVOT_FLOOR);

    pub(super) fn new(covariance: &[Vec<f64>], name: &str) -> Result<Self> {
        let n = covariance.len();
        let mut standard_deviations = Vec::with_capacity(n);
        for (i, row) in covariance.iter().enumerate() {
            let variance = row[i];
            if !variance.is_finite() || variance <= 0.0 {
                return Err(MantraError::Numerical(format!(
                    "{name} is not positive definite: variance {variance:e} at observation {i}"
                )));
            }
            standard_deviations.push(variance.sqrt());
        }
        let correlation: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if i == j {
                            1.0
                        } else {
                            covariance[i][j] / (standard_deviations[i] * standard_deviations[j])
                        }
                    })
                    .collect()
            })
            .collect();
        let not_positive_definite = || {
            MantraError::Numerical(format!(
                "{name} is not positive definite to working precision"
            ))
        };
        let correlation_lower = cholesky(&correlation).map_err(|_| not_positive_definite())?;
        if (0..n).any(|i| correlation_lower[i][i].powi(2) <= Self::MIN_PIVOT) {
            return Err(not_positive_definite());
        }
        Ok(Self {
            standard_deviations,
            correlation_lower,
        })
    }

    pub(super) fn whiten(&self, vector: &[f64]) -> Result<Vec<f64>> {
        let scaled: Vec<f64> = vector
            .iter()
            .zip(&self.standard_deviations)
            .map(|(value, sd)| value / sd)
            .collect();
        solve_cholesky_forward_substitution(&self.correlation_lower, &scaled)
    }
}

/// Solves $V = L L^T$ where $V = J \Omega J^T + \Sigma$, and computes $\text{CWRES} = L^{-1} r$.
/// An error means `V` is not positive definite to working precision.
#[allow(clippy::needless_range_loop)]
pub(super) fn compute_cwres_vector(
    y_observed: &[f64],
    ipred_observed: &[f64],
    sensitivities_observed: &[Vec<f64>],
    eta_hat: &[f64],
    omega: &[Vec<f64>],
    residual_variances: &[f64],
) -> Result<Vec<f64>> {
    let n = y_observed.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let q = eta_hat.len();

    // r = y - IPRED + J * eta_hat
    let mut r = vec![0.0; n];
    for i in 0..n {
        let mut j_eta = 0.0;
        for k in 0..q {
            j_eta += sensitivities_observed[i][k] * eta_hat[k];
        }
        r[i] = y_observed[i] - ipred_observed[i] + j_eta;
    }

    // V = J * Omega * J^T + Sigma
    let mut v = vec![vec![0.0; n]; n];
    // intermediate: JO = J * Omega (shape n x q)
    let mut jo = vec![vec![0.0; q]; n];
    for i in 0..n {
        for k in 0..q {
            let mut sum = 0.0;
            for l in 0..q {
                sum += sensitivities_observed[i][l] * omega[l][k];
            }
            jo[i][k] = sum;
        }
    }

    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for k in 0..q {
                sum += jo[i][k] * sensitivities_observed[j][k];
            }
            if i == j {
                sum += residual_variances[i];
            }
            v[i][j] = sum;
        }
    }

    // CWRES = L^{-1} r. Nothing is added to V: a V that cannot be factored is the caller's to
    // report, not a number.
    CovarianceWhitening::new(&v, "V = J Omega J^T + Sigma")?.whiten(&r)
}
