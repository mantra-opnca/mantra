//! An independent oracle for the score test of issue #85, on a model linear in its single random
//! effect with normal residuals, where the Laplace objective is the exact marginal likelihood.
//!
//! Per this crate's "types, not algorithms" contract, nothing here is production's: the marginal
//! negative log-likelihood is carried through dense order-3 [`Jet3`] derivatives by an unpivoted
//! symmetric elimination of the marginal covariance `diag(s) + omega^2 z z^T` (production
//! evaluates the Laplace closure at the conditional mode by the implicit function theorem), and
//! the statistic is formed as the difference of two full quadratic forms by Gauss-Jordan
//! inversion,
//!
//! $$
//! T = s^\top H^{-1} s - s_\lambda^\top H_{\lambda\lambda}^{-1} s_\lambda ,
//! $$
//!
//! with the efficient information read as the inverse of the tested block of `H^-1` (production
//! forms the Schur complement and the efficient score by Cholesky solves).

use crate::jet::Jet3;
use mantra_types::math;

/// One subject of the linear-Gaussian model: `y_j = mean_j + z_j eta + eps_j`,
/// `eta ~ N(0, latent_variance)`, `eps_j ~ N(0, residual_variance_j)`, every quantity a jet in the
/// model's coordinates.
pub struct ReferenceGaussianSubject {
    pub y: Vec<f64>,
    pub mean: Vec<Jet3>,
    pub residual_variance: Vec<Jet3>,
    pub z: Vec<Jet3>,
    pub latent_variance: Jet3,
}

/// The subject's exact marginal negative log-likelihood as a jet.
pub fn reference_gaussian_marginal_nll_jet(subject: &ReferenceGaussianSubject) -> Jet3 {
    let n = subject.y.len();
    let m = subject.latent_variance.m;
    let mut covariance: Vec<Vec<Jet3>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let shared = subject.z[i]
                        .mul(&subject.z[j])
                        .mul(&subject.latent_variance);
                    if i == j {
                        shared.add(&subject.residual_variance[i])
                    } else {
                        shared
                    }
                })
                .collect()
        })
        .collect();
    let mut rhs: Vec<Jet3> = (0..n)
        .map(|j| subject.mean[j].neg().add_constant(subject.y[j]))
        .collect();
    let mut log_det = Jet3::constant(m, 0.0);
    let mut quadratic = Jet3::constant(m, 0.0);
    for column in 0..n {
        let pivot = covariance[column][column].clone();
        log_det = log_det.add(&pivot.ln());
        quadratic = quadratic.add(&rhs[column].mul(&rhs[column]).div(&pivot));
        for row in column + 1..n {
            let factor = covariance[row][column].div(&pivot);
            let (upper, lower) = covariance.split_at_mut(row);
            for (target, source) in lower[0][column..].iter_mut().zip(&upper[column][column..]) {
                *target = target.sub(&factor.mul(source));
            }
            let update = factor.mul(&rhs[column]);
            rhs[row] = rhs[row].sub(&update);
        }
    }
    log_det
        .add(&quadratic)
        .scale(0.5)
        .add_constant(0.5 * n as f64 * math::ln(2.0 * std::f64::consts::PI))
}

/// The population's exact marginal negative log-likelihood as a jet.
pub fn reference_gaussian_population_nll_jet(subjects: &[ReferenceGaussianSubject]) -> Jet3 {
    let m = subjects[0].latent_variance.m;
    subjects
        .iter()
        .fold(Jet3::constant(m, 0.0), |total, subject| {
            total.add(&reference_gaussian_marginal_nll_jet(subject))
        })
}

/// Gauss-Jordan inverse with partial pivoting; `None` when a pivot vanishes.
fn inverse(matrix: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = matrix.len();
    let mut work: Vec<Vec<f64>> = matrix
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut extended = row.clone();
            extended.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            extended
        })
        .collect();
    for column in 0..n {
        let pivot =
            (column..n).max_by(|&a, &b| work[a][column].abs().total_cmp(&work[b][column].abs()))?;
        if work[pivot][column] == 0.0 {
            return None;
        }
        work.swap(column, pivot);
        let diagonal = work[column][column];
        for value in work[column].iter_mut() {
            *value /= diagonal;
        }
        let pivot_row = work[column].clone();
        for (row, values) in work.iter_mut().enumerate() {
            if row != column {
                let factor = values[column];
                for (value, source) in values.iter_mut().zip(&pivot_row) {
                    *value -= factor * source;
                }
            }
        }
    }
    Some(work.into_iter().map(|row| row[n..].to_vec()).collect())
}

fn quadratic(inverse: &[Vec<f64>], vector: &[f64]) -> f64 {
    vector
        .iter()
        .enumerate()
        .map(|(i, a)| {
            a * inverse[i]
                .iter()
                .zip(vector)
                .map(|(b, c)| b * c)
                .sum::<f64>()
        })
        .sum()
}

/// The oracle's score test of `tested` from the score `s = -grad NLL` and the information `h`:
/// `(T, I_eff)`.
pub fn reference_score_test(
    score: &[f64],
    information: &[Vec<f64>],
    tested: &[usize],
) -> Option<(f64, Vec<Vec<f64>>)> {
    let n = score.len();
    let nuisance: Vec<usize> = (0..n).filter(|i| !tested.contains(i)).collect();
    let full_inverse = inverse(information)?;
    let mut statistic = quadratic(&full_inverse, score);
    if !nuisance.is_empty() {
        let block: Vec<Vec<f64>> = nuisance
            .iter()
            .map(|&i| nuisance.iter().map(|&j| information[i][j]).collect())
            .collect();
        let nuisance_score: Vec<f64> = nuisance.iter().map(|&i| score[i]).collect();
        statistic -= quadratic(&inverse(&block)?, &nuisance_score);
    }
    let tested_block: Vec<Vec<f64>> = tested
        .iter()
        .map(|&i| tested.iter().map(|&j| full_inverse[i][j]).collect())
        .collect();
    Some((statistic, inverse(&tested_block)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::marginal_likelihood::reference_gaussian_marginal_loglik;

    #[test]
    fn the_jet_marginal_matches_the_pivoted_elimination_and_its_own_differences() {
        // Coordinates (mu, ln sigma, ln omega); y = mu * t + t * eta + eps.
        let times = [0.5, 1.0, 2.5, 4.0];
        let y = [1.1, 2.3, 4.2, 7.9];
        let at = |x: [f64; 3]| {
            let mu = Jet3::variable(3, 0, x[0]);
            let sigma = Jet3::variable(3, 1, x[1]).exp();
            let omega = Jet3::variable(3, 2, x[2]).exp();
            ReferenceGaussianSubject {
                y: y.to_vec(),
                mean: times.iter().map(|&t| mu.scale(t)).collect(),
                residual_variance: times.iter().map(|_| sigma.mul(&sigma)).collect(),
                z: times.iter().map(|&t| Jet3::constant(3, t)).collect(),
                latent_variance: omega.mul(&omega),
            }
        };
        let x = [1.7, -0.4, -0.9];
        let jet = reference_gaussian_marginal_nll_jet(&at(x));
        let s2 = math::exp(2.0 * x[1]);
        let o2 = math::exp(2.0 * x[2]);
        let direct = -reference_gaussian_marginal_loglik(
            &y,
            &times.map(|t| x[0] * t),
            &[s2; 4],
            &times.iter().map(|&t| vec![t]).collect::<Vec<_>>(),
            &[vec![o2]],
        );
        assert!((jet.v - direct).abs() < 1e-12, "{} {direct}", jet.v);
        let step = 1e-5;
        for k in 0..3 {
            let mut plus = x;
            let mut minus = x;
            plus[k] += step;
            minus[k] -= step;
            let difference = (reference_gaussian_marginal_nll_jet(&at(plus)).g[k]
                - reference_gaussian_marginal_nll_jet(&at(minus)).g[k])
                / (2.0 * step);
            assert!((jet.h_at(k, k) - difference).abs() < 1e-6 * (1.0 + difference.abs()));
        }
    }

    #[test]
    fn the_statistic_is_the_efficient_quadratic_form() {
        // With no nuisance coordinate the statistic is s' H^-1 s; with a nuisance coordinate
        // along which the score lies entirely, it is zero.
        let h = vec![vec![2.0, 0.6], vec![0.6, 1.0]];
        let (t, i_eff) = reference_score_test(&[0.6, 1.0], &h, &[0]).unwrap();
        // s = H e_1 (the second column), so the efficient score is zero.
        assert!(t.abs() < 1e-14);
        assert!((i_eff[0][0] - (2.0 - 0.36)).abs() < 1e-14);
        let (t, _) = reference_score_test(&[1.0, 0.0], &h, &[0, 1]).unwrap();
        assert!((t - 1.0 / (2.0 - 0.36)).abs() < 1e-14);
    }
}
