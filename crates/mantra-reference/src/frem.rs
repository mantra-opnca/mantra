//! Independent oracles for the full random-effects model (FREM, issue #212).
//!
//! Production scores a subject's observed baseline covariates as a Gaussian term given the
//! response random effects, read off the joint factor's covariate rows, and finds the conditional
//! effects and remaining variability of a covariate subset from that factor. Nothing here does
//! either: the joint likelihood is the density of the stacked vector `(y_i, z_iO)` with its whole
//! covariance formed and eliminated by [`reference_gaussian_marginal_loglik`] (no Schur
//! complement, no Laplace term), and a subset's coefficients come from Goodnight's sweep operator
//! on the joint covariance, never a factor of it.

use mantra_types::math;

use crate::marginal_likelihood::reference_gaussian_marginal_loglik;

/// The fixed transform a covariate enters its Gaussian coordinates through:
/// `z = c - reference` or `z = ln(c / reference)`, for `c` in the model's declared unit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReferenceCovariateTransform {
    Identity { reference: f64 },
    Log { reference: f64 },
}

impl ReferenceCovariateTransform {
    pub fn coordinate(self, value: f64) -> f64 {
        match self {
            Self::Identity { reference } => value - reference,
            Self::Log { reference } => math::ln(value / reference),
        }
    }

    pub fn value(self, coordinate: f64) -> f64 {
        match self {
            Self::Identity { reference } => coordinate + reference,
            Self::Log { reference } => reference * math::exp(coordinate),
        }
    }

    /// `ln |dz/dc|` at `c`.
    pub fn log_jacobian(self, value: f64) -> f64 {
        match self {
            Self::Identity { .. } => 0.0,
            Self::Log { .. } => -math::ln(value),
        }
    }
}

/// One subject of a model whose responses are linear in the response random effects:
/// `y = mean + loading eta + eps`, `eps ~ N(0, diag(residual_variance))`, with the subject's
/// covariate values `covariates[k]` (`None` where missing) in the model's declared unit, each
/// recorded in a unit `unit_scale[k]` times the declared one (`c_declared = scale * c_recorded`).
pub struct ReferenceFremSubject<'a> {
    pub y: &'a [f64],
    pub mean: &'a [f64],
    pub residual_variance: &'a [f64],
    /// `loading[i][j] = d y_i / d eta_j`, over the response random effects only.
    pub loading: &'a [Vec<f64>],
    pub covariates: &'a [Option<f64>],
    pub unit_scale: &'a [f64],
}

/// The exact joint log-density `ln p(y_i, c_iO)` of a linear-Gaussian FREM subject, with the
/// joint covariance `omega` over `(eta, z)` (response effects first, then one coordinate per
/// covariate) and covariate means `mu`: the stacked vector `(y, z_O)` is Gaussian with mean
/// `(mean, mu_O)` and covariance `Z G Z'` plus the residual variance on the response rows (the
/// covariate rows load their own coordinate with zero residual), and the density of the recorded
/// covariate values adds each one's transform Jacobian and unit scale.
pub fn reference_frem_subject_loglik(
    subject: &ReferenceFremSubject<'_>,
    omega: &[Vec<f64>],
    mu: &[f64],
    transforms: &[ReferenceCovariateTransform],
) -> f64 {
    let covariates = mu.len();
    let latent = omega.len();
    let responses = latent - covariates;
    assert!(transforms.len() == covariates && subject.covariates.len() == covariates);
    let mut y = subject.y.to_vec();
    let mut mean = subject.mean.to_vec();
    let mut residual = subject.residual_variance.to_vec();
    let mut loading: Vec<Vec<f64>> = subject
        .loading
        .iter()
        .map(|row| {
            assert_eq!(row.len(), responses);
            let mut row = row.clone();
            row.resize(latent, 0.0);
            row
        })
        .collect();
    let mut log_jacobian = 0.0;
    for (k, value) in subject.covariates.iter().enumerate() {
        let Some(recorded) = value else { continue };
        let declared = subject.unit_scale[k] * recorded;
        y.push(transforms[k].coordinate(declared));
        mean.push(mu[k]);
        residual.push(0.0);
        let mut row = vec![0.0; latent];
        row[responses + k] = 1.0;
        loading.push(row);
        // `dz/dc_recorded = dz/dc_declared * scale`.
        log_jacobian += transforms[k].log_jacobian(declared) + math::ln(subject.unit_scale[k]);
    }
    if y.is_empty() {
        return 0.0;
    }
    reference_gaussian_marginal_loglik(&y, &mean, &residual, &loading, omega) + log_jacobian
}

/// One cell of a categorical FREM cell table (issue #302): its level of each categorical
/// covariate, its probability, and the means of the response effects and the covariate
/// coordinates in it, relative to the reference cell.
pub struct ReferenceFremCell<'a> {
    pub levels: &'a [usize],
    pub probability: f64,
    pub eta_shift: &'a [f64],
    pub z_shift: &'a [f64],
}

/// The exact joint log-density `ln p(y_i, c_iO, k_iO)` of a linear-Gaussian FREM subject with
/// categorical covariates under the general location model: the finite sum over the cells the
/// subject's observed categories (`categories[j]`, `None` where missing) allow, of the cell's
/// probability times the stacked Gaussian density of `(y, z_O)` whose mean the cell shifts,
/// `loading delta^eta` on the responses and `delta^z` on the covariate coordinates. Each term is
/// [`reference_frem_subject_loglik`] at the shifted means, so nothing here changes a variable or
/// reads a mixture's posterior.
pub fn reference_frem_categorical_subject_loglik(
    subject: &ReferenceFremSubject<'_>,
    categories: &[Option<usize>],
    cells: &[ReferenceFremCell<'_>],
    omega: &[Vec<f64>],
    mu: &[f64],
    transforms: &[ReferenceCovariateTransform],
) -> f64 {
    let terms: Vec<f64> = cells
        .iter()
        .filter(|cell| {
            categories
                .iter()
                .zip(cell.levels)
                .all(|(observed, level)| observed.is_none_or(|observed| observed == *level))
        })
        .map(|cell| {
            let mean: Vec<f64> = subject
                .mean
                .iter()
                .zip(subject.loading)
                .map(|(mean, row)| {
                    mean + row
                        .iter()
                        .zip(cell.eta_shift)
                        .map(|(l, d)| l * d)
                        .sum::<f64>()
                })
                .collect();
            let shifted_mu: Vec<f64> = mu.iter().zip(cell.z_shift).map(|(m, d)| m + d).collect();
            let shifted = ReferenceFremSubject {
                y: subject.y,
                mean: &mean,
                residual_variance: subject.residual_variance,
                loading: subject.loading,
                covariates: subject.covariates,
                unit_scale: subject.unit_scale,
            };
            math::ln(cell.probability)
                + reference_frem_subject_loglik(&shifted, omega, &shifted_mu, transforms)
        })
        .collect();
    assert!(
        !terms.is_empty(),
        "no cell is compatible with the subject's categories"
    );
    let max = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    max + math::ln(terms.iter().map(|t| math::exp(t - max)).sum::<f64>())
}

/// `P(X <= h, Y <= k)` for a standard bivariate normal of correlation `rho` (`|rho| < 1`), by
/// adaptive Simpson quadrature of `int_{-inf}^h phi(x) Phi((k - rho x) / sqrt(1 - rho^2)) dx`
/// with [`crate::likelihood::reference_normal_cdf`]: no Plackett integral, no fixed nodes (issue
/// #302's oracle for the bivariate ordinal rectangle).
pub fn reference_bivariate_normal_cdf(h: f64, k: f64, rho: f64) -> f64 {
    assert!(rho.abs() < 1.0);
    let r = (1.0 - rho * rho).sqrt();
    let phi = |x: f64| math::exp(-0.5 * x * x) / (2.0 * std::f64::consts::PI).sqrt();
    let f = |x: f64| phi(x) * crate::likelihood::reference_normal_cdf((k - rho * x) / r);
    let lower = -40.0_f64;
    if h <= lower {
        return 0.0;
    }
    fn simpson(a: f64, b: f64, fa: f64, fm: f64, fb: f64) -> f64 {
        (b - a) / 6.0 * (fa + 4.0 * fm + fb)
    }
    #[allow(clippy::too_many_arguments)]
    fn adaptive<F: Fn(f64) -> f64>(
        f: &F,
        a: f64,
        b: f64,
        fa: f64,
        fm: f64,
        fb: f64,
        whole: f64,
        tolerance: f64,
        depth: usize,
    ) -> f64 {
        let m = 0.5 * (a + b);
        let (lm, rm) = (0.5 * (a + m), 0.5 * (m + b));
        let (flm, frm) = (f(lm), f(rm));
        let left = simpson(a, m, fa, flm, fm);
        let right = simpson(m, b, fm, frm, fb);
        if depth == 0 || (left + right - whole).abs() <= 15.0 * tolerance {
            return left + right + (left + right - whole) / 15.0;
        }
        adaptive(f, a, m, fa, flm, fm, left, tolerance / 2.0, depth - 1)
            + adaptive(f, m, b, fm, frm, fb, right, tolerance / 2.0, depth - 1)
    }
    // Pieces of unit width keep every one smooth enough for the error estimate.
    let mut total = 0.0;
    let mut a = lower;
    while a < h {
        let b = (a + 1.0).min(h);
        let (fa, fm, fb) = (f(a), f(0.5 * (a + b)), f(b));
        let whole = simpson(a, b, fa, fm, fb);
        total += adaptive(&f, a, b, fa, fm, fb, whole, 1e-15, 40);
        a = b;
    }
    total
}

/// The probability that a Gaussian vector of mean `mean` and covariance `covariance` (one or
/// two coordinates) lies in the rectangle of `bounds` (`None` where infinite), by
/// [`crate::likelihood::reference_normal_cdf`] and [`reference_bivariate_normal_cdf`].
pub fn reference_rectangle_probability(
    mean: &[f64],
    covariance: &[Vec<f64>],
    bounds: &[(Option<f64>, Option<f64>)],
) -> f64 {
    let cdf = crate::likelihood::reference_normal_cdf;
    let sds: Vec<f64> = (0..mean.len()).map(|i| covariance[i][i].sqrt()).collect();
    let standard = |i: usize, bound: Option<f64>, upper: bool| match bound {
        Some(b) => (b - mean[i]) / sds[i],
        None if upper => f64::INFINITY,
        None => f64::NEG_INFINITY,
    };
    match mean.len() {
        1 => {
            let (a, b) = (
                standard(0, bounds[0].0, false),
                standard(0, bounds[0].1, true),
            );
            let at = |x: f64| {
                if x.is_infinite() {
                    if x > 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    cdf(x)
                }
            };
            at(b) - at(a)
        }
        2 => {
            let rho = covariance[0][1] / (sds[0] * sds[1]);
            let corner = |h: f64, k: f64| -> f64 {
                match (h.is_infinite(), k.is_infinite()) {
                    _ if h == f64::NEG_INFINITY || k == f64::NEG_INFINITY => 0.0,
                    (true, true) => 1.0,
                    (true, false) => cdf(k),
                    (false, true) => cdf(h),
                    (false, false) => reference_bivariate_normal_cdf(h, k, rho),
                }
            };
            let (a1, b1) = (
                standard(0, bounds[0].0, false),
                standard(0, bounds[0].1, true),
            );
            let (a2, b2) = (
                standard(1, bounds[1].0, false),
                standard(1, bounds[1].1, true),
            );
            corner(b1, b2) - corner(a1, b2) - corner(b1, a2) + corner(a1, a2)
        }
        n => panic!("{n} latent coordinates"),
    }
}

/// The conditional law of the coordinates `targets` of a Gaussian vector of mean `mean` and
/// covariance `covariance` given the coordinates `given` at `values`, by Gauss-Jordan
/// elimination of the given block.
pub fn reference_gaussian_conditional(
    mean: &[f64],
    covariance: &[Vec<f64>],
    given: &[usize],
    values: &[f64],
    targets: &[usize],
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = given.len();
    // The inverse of the given block, by Gauss-Jordan.
    let mut augmented: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut row: Vec<f64> = given.iter().map(|&b| covariance[given[i]][b]).collect();
            row.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            row
        })
        .collect();
    for c in 0..n {
        let pivot = (c..n)
            .max_by(|&a, &b| augmented[a][c].abs().total_cmp(&augmented[b][c].abs()))
            .expect("a pivot row");
        augmented.swap(c, pivot);
        let value = augmented[c][c];
        for x in augmented[c].iter_mut() {
            *x /= value;
        }
        for r in 0..n {
            if r != c {
                let factor = augmented[r][c];
                let pivot_row = augmented[c].clone();
                for (x, p) in augmented[r].iter_mut().zip(pivot_row) {
                    *x -= factor * p;
                }
            }
        }
    }
    let inverse: Vec<Vec<f64>> = augmented.iter().map(|row| row[n..].to_vec()).collect();
    let cross: Vec<Vec<f64>> = targets
        .iter()
        .map(|&t| given.iter().map(|&g| covariance[t][g]).collect())
        .collect();
    let weights: Vec<Vec<f64>> = cross
        .iter()
        .map(|row| {
            (0..n)
                .map(|j| (0..n).map(|i| row[i] * inverse[i][j]).sum())
                .collect()
        })
        .collect();
    let conditional_mean: Vec<f64> = targets
        .iter()
        .zip(&weights)
        .map(|(&t, w)| {
            mean[t]
                + w.iter()
                    .zip(given)
                    .zip(values)
                    .map(|((w, &g), v)| w * (v - mean[g]))
                    .sum::<f64>()
        })
        .collect();
    let conditional_covariance: Vec<Vec<f64>> = targets
        .iter()
        .enumerate()
        .map(|(a, &ta)| {
            targets
                .iter()
                .map(|&tb| {
                    covariance[ta][tb]
                        - (0..n)
                            .map(|i| weights[a][i] * covariance[given[i]][tb])
                            .sum::<f64>()
                })
                .collect()
        })
        .collect();
    (conditional_mean, conditional_covariance)
}

/// An interval `(lower, upper]`, a bound `None` where infinite.
pub type Interval = (Option<f64>, Option<f64>);

/// The exact joint log-density `ln p(y_i, c_iO, k_iO)` of a linear-Gaussian FREM subject with
/// ordinal covariates under the latent threshold model (issue #302): `omega` is the joint
/// covariance over `(eta, z, l)`, the response effects, the continuous coordinates (means `mu`)
/// and the ordinal covariates' latent coordinates (mean zero); `ordinal` is each observed ordinal
/// covariate's latent index (into the latent coordinates) and its interval. The stacked vector
/// `(y, z_O, l_R)` is Gaussian, so the density is that of `(y, z_O)` times the probability of
/// `l_R`'s rectangle given `(y, z_O)`: exact, no Laplace term.
pub fn reference_frem_ordinal_subject_loglik(
    subject: &ReferenceFremSubject<'_>,
    omega: &[Vec<f64>],
    mu: &[f64],
    transforms: &[ReferenceCovariateTransform],
    latent_count: usize,
    ordinal: &[(usize, Interval)],
) -> f64 {
    let continuous = mu.len();
    let responses = omega.len() - continuous - latent_count;
    // The stacked vector: responses, observed continuous coordinates, then the ordinal latents.
    let mut loadings: Vec<Vec<f64>> = subject
        .loading
        .iter()
        .map(|row| {
            let mut row = row.clone();
            row.resize(omega.len(), 0.0);
            row
        })
        .collect();
    let mut mean: Vec<f64> = subject.mean.to_vec();
    let mut values: Vec<f64> = subject.y.to_vec();
    let mut residual: Vec<f64> = subject.residual_variance.to_vec();
    let mut log_jacobian = 0.0;
    for (k, value) in subject.covariates.iter().enumerate() {
        let Some(recorded) = value else { continue };
        let declared = subject.unit_scale[k] * recorded;
        let mut row = vec![0.0; omega.len()];
        row[responses + k] = 1.0;
        loadings.push(row);
        mean.push(mu[k]);
        values.push(transforms[k].coordinate(declared));
        residual.push(0.0);
        log_jacobian += transforms[k].log_jacobian(declared) + math::ln(subject.unit_scale[k]);
    }
    let given: Vec<usize> = (0..values.len()).collect();
    let mut targets = Vec::new();
    for &(latent, _) in ordinal {
        let mut row = vec![0.0; omega.len()];
        row[responses + continuous + latent] = 1.0;
        targets.push(loadings.len());
        loadings.push(row);
        mean.push(0.0);
        residual.push(0.0);
    }
    let n = loadings.len();
    let covariance: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let mut value = 0.0;
                    for a in 0..omega.len() {
                        for b in 0..omega.len() {
                            value += loadings[i][a] * omega[a][b] * loadings[j][b];
                        }
                    }
                    if i == j {
                        value += residual[i];
                    }
                    value
                })
                .collect()
        })
        .collect();
    let gaussian = if values.is_empty() {
        0.0
    } else {
        // `ln phi(values; mean, covariance)` over the given block, by its own elimination.
        let block: Vec<Vec<f64>> = given
            .iter()
            .map(|&a| given.iter().map(|&b| covariance[a][b]).collect())
            .collect();
        let lower = cholesky(&block);
        let centred: Vec<f64> = given.iter().map(|&a| values[a] - mean[a]).collect();
        let mut solved = vec![0.0; centred.len()];
        for i in 0..centred.len() {
            let partial: f64 = (0..i).map(|j| lower[i][j] * solved[j]).sum();
            solved[i] = (centred[i] - partial) / lower[i][i];
        }
        -0.5 * solved.iter().map(|v| v * v).sum::<f64>()
            - (0..lower.len()).map(|i| math::ln(lower[i][i])).sum::<f64>()
            - 0.5 * centred.len() as f64 * math::ln(2.0 * std::f64::consts::PI)
    };
    let (conditional_mean, conditional_covariance) =
        reference_gaussian_conditional(&mean, &covariance, &given, &values, &targets);
    if ordinal.is_empty() {
        return gaussian + log_jacobian;
    }
    let bounds: Vec<(Option<f64>, Option<f64>)> = ordinal.iter().map(|&(_, b)| b).collect();
    gaussian
        + log_jacobian
        + math::ln(reference_rectangle_probability(
            &conditional_mean,
            &conditional_covariance,
            &bounds,
        ))
}

/// The lower Cholesky factor of a positive definite matrix, by the textbook recurrence.
pub(crate) fn cholesky(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = matrix.len();
    let mut lower = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let partial: f64 = (0..j).map(|c| lower[i][c] * lower[j][c]).sum();
            lower[i][j] = if i == j {
                (matrix[i][i] - partial).sqrt()
            } else {
                (matrix[i][j] - partial) / lower[j][j]
            };
        }
    }
    lower
}

/// Goodnight's sweep of a symmetric matrix on pivot `k`.
pub(crate) fn sweep(matrix: &mut [Vec<f64>], k: usize) {
    let n = matrix.len();
    let pivot = matrix[k][k];
    assert!(pivot != 0.0, "sweep on a zero pivot");
    for i in 0..n {
        for j in 0..n {
            if i != k && j != k {
                matrix[i][j] -= matrix[i][k] * matrix[k][j] / pivot;
            }
        }
    }
    for (i, row) in matrix.iter_mut().enumerate() {
        if i != k {
            row[k] /= pivot;
        }
    }
    for (i, value) in matrix[k].iter_mut().enumerate() {
        if i != k {
            *value /= pivot;
        }
    }
    matrix[k][k] = -1.0 / pivot;
}

/// The conditional coefficients `B_S = Omega_eta,S Omega_SS^-1` and remaining covariance
/// `V_S = Omega_eta,eta - Omega_eta,S Omega_SS^-1 Omega_S,eta` of the response effects (the first
/// `responses` rows of `omega`) given the covariate coordinates `subset` (indices into the
/// covariates, `0..omega.len() - responses`), by sweeping the joint covariance on the subset's
/// pivots. Sweeping a symmetric matrix on `S` leaves `Omega_RR - Omega_RS Omega_SS^-1 Omega_SR`
/// in the unswept block and `Omega_RS Omega_SS^-1` in the cross block.
pub fn reference_frem_conditional_moments(
    omega: &[Vec<f64>],
    responses: usize,
    subset: &[usize],
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut swept = omega.to_vec();
    for &k in subset {
        sweep(&mut swept, responses + k);
    }
    let coefficients = (0..responses)
        .map(|r| subset.iter().map(|&k| swept[r][responses + k]).collect())
        .collect();
    let remaining = (0..responses)
        .map(|r| (0..responses).map(|c| swept[r][c]).collect())
        .collect();
    (coefficients, remaining)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joint() -> Vec<Vec<f64>> {
        // (eta_CL, eta_V, z_WT, z_AGE), positive definite.
        vec![
            vec![0.09, 0.03, 0.020, -0.4],
            vec![0.03, 0.04, 0.012, 0.1],
            vec![0.020, 0.012, 0.04, 0.6],
            vec![-0.4, 0.1, 0.6, 25.0],
        ]
    }

    fn invert(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
        // Gauss-Jordan, only for checking the sweep in tests.
        let n = matrix.len();
        let mut a: Vec<Vec<f64>> = matrix
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let mut row = row.clone();
                row.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
                row
            })
            .collect();
        for c in 0..n {
            let p = (c..n)
                .max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))
                .unwrap();
            a.swap(c, p);
            let d = a[c][c];
            for v in a[c].iter_mut() {
                *v /= d;
            }
            for r in 0..n {
                if r != c {
                    let f = a[r][c];
                    let pivot_row = a[c].clone();
                    for (v, s) in a[r].iter_mut().zip(&pivot_row) {
                        *v -= f * s;
                    }
                }
            }
        }
        a.into_iter().map(|row| row[n..].to_vec()).collect()
    }

    #[test]
    fn sweep_matches_the_closed_form_regression_for_each_subset() {
        let omega = joint();
        for subset in [vec![], vec![0], vec![1], vec![0, 1], vec![1, 0]] {
            let (b, v) = reference_frem_conditional_moments(&omega, 2, &subset);
            let s: Vec<Vec<f64>> = subset
                .iter()
                .map(|&a| subset.iter().map(|&c| omega[2 + a][2 + c]).collect())
                .collect();
            let s_inverse = invert(&s);
            for r in 0..2 {
                let expected: Vec<f64> = (0..subset.len())
                    .map(|j| {
                        (0..subset.len())
                            .map(|a| omega[r][2 + subset[a]] * s_inverse[a][j])
                            .sum()
                    })
                    .collect();
                for (got, want) in b[r].iter().zip(&expected) {
                    assert!((got - want).abs() < 1e-14, "{subset:?} {got} {want}");
                }
                for c in 0..2 {
                    let reduction: f64 = (0..subset.len())
                        .map(|j| expected[j] * omega[2 + subset[j]][c])
                        .sum();
                    let want = omega[r][c] - reduction;
                    assert!((v[r][c] - want).abs() < 1e-14, "{subset:?} V {r}{c}");
                }
            }
        }
    }

    #[test]
    fn sweep_matches_a_monte_carlo_regression_within_its_standard_error() {
        // Draw (eta, z) from the joint by a Cholesky written out here, regress eta_CL on (z_WT,
        // z_AGE) by least squares, and compare with the sweep's coefficients.
        let omega = joint();
        let n = omega.len();
        let mut lower = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let s: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
                lower[i][j] = if i == j {
                    (omega[i][i] - s).sqrt()
                } else {
                    (omega[i][j] - s) / lower[j][j]
                };
            }
        }
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut normal = || {
            let (a, b) = (uniform().max(1e-300), uniform());
            (-2.0 * math::ln(a)).sqrt() * math::cos(2.0 * std::f64::consts::PI * b)
        };
        let draws = 400_000;
        let (mut xtx, mut xty) = ([[0.0; 2]; 2], [0.0; 2]);
        let mut residual_sq = 0.0;
        let mut samples = Vec::with_capacity(draws);
        for _ in 0..draws {
            let u: Vec<f64> = (0..n).map(|_| normal()).collect();
            let x: Vec<f64> = (0..n)
                .map(|i| (0..=i).map(|j| lower[i][j] * u[j]).sum())
                .collect();
            for a in 0..2 {
                xty[a] += x[2 + a] * x[0];
                for c in 0..2 {
                    xtx[a][c] += x[2 + a] * x[2 + c];
                }
            }
            samples.push(x);
        }
        let det = xtx[0][0] * xtx[1][1] - xtx[0][1] * xtx[1][0];
        let beta = [
            (xtx[1][1] * xty[0] - xtx[0][1] * xty[1]) / det,
            (xtx[0][0] * xty[1] - xtx[1][0] * xty[0]) / det,
        ];
        for x in &samples {
            let fitted = beta[0] * x[2] + beta[1] * x[3];
            residual_sq += (x[0] - fitted).powi(2);
        }
        let (b, v) = reference_frem_conditional_moments(&omega, 2, &[0, 1]);
        let sigma_sq = residual_sq / draws as f64;
        assert!((sigma_sq - v[0][0]).abs() < 4.0 * v[0][0] * (2.0 / draws as f64).sqrt());
        let inverse_diagonal = [xtx[1][1] / det, xtx[0][0] / det];
        for a in 0..2 {
            let standard_error = (sigma_sq * inverse_diagonal[a]).sqrt();
            assert!(
                (beta[a] - b[0][a]).abs() < 4.0 * standard_error,
                "coefficient {a}: {} vs {} (se {standard_error})",
                beta[a],
                b[0][a]
            );
        }
    }

    /// Composite Simpson over `[a, b]`.
    fn simpson<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, n: usize) -> f64 {
        let h = (b - a) / n as f64;
        let mut sum = f(a) + f(b);
        for i in 1..n {
            sum += f(a + i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        sum * h / 3.0
    }

    #[test]
    fn a_covariate_only_subject_density_integrates_to_one_under_both_transforms() {
        // No responses: the subject's density is the covariate's own, in the recorded unit.
        let omega = vec![vec![0.04]];
        for (transform, scale, lo, hi) in [
            (
                ReferenceCovariateTransform::Identity { reference: 70.0 },
                1.0,
                68.4,
                71.8,
            ),
            (
                ReferenceCovariateTransform::Log { reference: 70.0 },
                1.0,
                20.0,
                250.0,
            ),
            // Recorded in grams: the density is per gram.
            (
                ReferenceCovariateTransform::Log { reference: 70.0 },
                1e-3,
                2.0e4,
                2.5e5,
            ),
        ] {
            let mu = [match transform {
                ReferenceCovariateTransform::Identity { .. } => 0.1,
                ReferenceCovariateTransform::Log { .. } => 0.05,
            }];
            let density = |c: f64| {
                let covariates = [Some(c)];
                let subject = ReferenceFremSubject {
                    y: &[],
                    mean: &[],
                    residual_variance: &[],
                    loading: &[],
                    covariates: &covariates,
                    unit_scale: &[scale],
                };
                math::exp(reference_frem_subject_loglik(
                    &subject,
                    &omega,
                    &mu,
                    &[transform],
                ))
            };
            let mass = simpson(density, lo, hi, 20_000);
            assert!(
                (mass - 1.0).abs() < 1e-6,
                "{transform:?} scale {scale}: {mass}"
            );
        }
    }

    #[test]
    fn an_all_missing_subject_is_its_response_marginal_and_a_missing_covariate_is_marginalized() {
        let omega = joint();
        let mu = [0.0, 40.0];
        let transforms = [
            ReferenceCovariateTransform::Log { reference: 70.0 },
            ReferenceCovariateTransform::Identity { reference: 0.0 },
        ];
        let y = [1.2, 0.7];
        let mean = [1.0, 0.9];
        let residual = [0.01, 0.02];
        let loading = vec![vec![1.0, 0.0], vec![0.5, 1.0]];
        let subject = |covariates: &[Option<f64>]| {
            reference_frem_subject_loglik(
                &ReferenceFremSubject {
                    y: &y,
                    mean: &mean,
                    residual_variance: &residual,
                    loading: &loading,
                    covariates,
                    unit_scale: &[1.0, 1.0],
                },
                &omega,
                &mu,
                &transforms,
            )
        };
        let response_only = reference_gaussian_marginal_loglik(
            &y,
            &mean,
            &residual,
            &loading,
            &[omega[0][..2].to_vec(), omega[1][..2].to_vec()],
        );
        assert!((subject(&[None, None]) - response_only).abs() < 1e-13);
        // Integrating the observed AGE out of the two-covariate density recovers the WT-only one.
        let wt_only = subject(&[Some(80.0), None]);
        let marginal = simpson(
            |age| math::exp(subject(&[Some(80.0), Some(age)])),
            40.0 - 12.0 * 5.0,
            40.0 + 12.0 * 5.0,
            4_000,
        );
        assert!(
            (math::ln(marginal) - wt_only).abs() < 1e-8,
            "{} {wt_only}",
            math::ln(marginal)
        );
    }
}
