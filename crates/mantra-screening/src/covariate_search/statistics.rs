//! The statistical steps of the sample-based searches (COSSAC, SAMBA), shared by every backend:
//! least squares of a per-subject value on design columns, the F test of added columns, and the
//! Gaussian linear model's penalized criterion.
//!
//! One test covers the cases the methods name. Of one continuous column against the intercept
//! alone it is the Pearson correlation test (`F = t^2`, `t = r sqrt((N - 2) / (1 - r^2))` on
//! `N - 2` degrees of freedom); of a categorical covariate's treatment contrasts it is the
//! one-way analysis of variance; of a group's columns against the other included columns it is
//! the regression coefficient's `t` test (one column) or its partial `F` test.

use mantra_model::special::regularized_incomplete_beta;

/// A least-squares fit with an intercept.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearFit {
    /// Intercept first, then one per column.
    pub coefficients: Vec<f64>,
    pub residual_sum_of_squares: f64,
    /// Observations less coefficients.
    pub residual_df: usize,
}

/// Least squares of `y` on an intercept and `columns` (each of `y`'s length), by the normal
/// equations' Cholesky factor; none where the columns are collinear or leave no residual degree
/// of freedom.
pub fn least_squares(y: &[f64], columns: &[&[f64]]) -> Option<LinearFit> {
    let n = y.len();
    let k = columns.len() + 1;
    if n <= k || columns.iter().any(|column| column.len() != n) {
        return None;
    }
    // Centred columns, so the normal equations are those of the slopes alone.
    let mean = |v: &[f64]| v.iter().sum::<f64>() / n as f64;
    let y_mean = mean(y);
    let means: Vec<f64> = columns.iter().map(|column| mean(column)).collect();
    let centred = |j: usize, i: usize| columns[j][i] - means[j];
    let total: f64 = y.iter().map(|v| (v - y_mean).powi(2)).sum();
    if columns.is_empty() {
        return Some(LinearFit {
            coefficients: vec![y_mean],
            residual_sum_of_squares: total,
            residual_df: n - 1,
        });
    }
    let p = columns.len();
    let gram: Vec<Vec<f64>> = (0..p)
        .map(|a| {
            (0..p)
                .map(|b| (0..n).map(|i| centred(a, i) * centred(b, i)).sum())
                .collect()
        })
        .collect();
    let moment: Vec<f64> = (0..p)
        .map(|a| (0..n).map(|i| centred(a, i) * (y[i] - y_mean)).sum())
        .collect();
    let lower = mantra_model::cholesky(&gram).ok()?;
    let slopes = mantra_engine::solve_cholesky(&lower, &moment).ok()?;
    let explained: f64 = slopes.iter().zip(&moment).map(|(b, m)| b * m).sum();
    let intercept = y_mean - slopes.iter().zip(&means).map(|(b, m)| b * m).sum::<f64>();
    let mut coefficients = vec![intercept];
    coefficients.extend(slopes);
    Some(LinearFit {
        coefficients,
        residual_sum_of_squares: (total - explained).max(0.0),
        residual_df: n - k,
    })
}

/// The upper tail of the F distribution on `(d1, d2)` degrees of freedom.
pub fn f_tail(f: f64, d1: usize, d2: usize) -> f64 {
    if f.is_nan() || f <= 0.0 {
        return 1.0;
    }
    if f.is_infinite() {
        return 0.0;
    }
    let (d1, d2) = (d1 as f64, d2 as f64);
    regularized_incomplete_beta(d2 / (d2 + d1 * f), 0.5 * d2, 0.5 * d1)
}

/// The F test of `added` columns beside `held` ones.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AddedColumnsTest {
    pub statistic: f64,
    pub df: (usize, usize),
    pub p_value: f64,
}

/// Tests `added` against the model with `held` alone; none where either regression has no fit.
pub fn added_columns_test(
    y: &[f64],
    held: &[&[f64]],
    added: &[&[f64]],
) -> Option<AddedColumnsTest> {
    let without = least_squares(y, held)?;
    let mut all: Vec<&[f64]> = held.to_vec();
    all.extend_from_slice(added);
    let with = least_squares(y, &all)?;
    let d1 = added.len();
    let d2 = with.residual_df;
    if d1 == 0 || d2 == 0 {
        return None;
    }
    let gained = (without.residual_sum_of_squares - with.residual_sum_of_squares).max(0.0);
    let statistic = if with.residual_sum_of_squares > 0.0 {
        (gained / d1 as f64) / (with.residual_sum_of_squares / d2 as f64)
    } else if gained > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    Some(AddedColumnsTest {
        statistic,
        df: (d1, d2),
        p_value: f_tail(statistic, d1, d2),
    })
}

/// `-2 ln L` of the Gaussian linear model at its maximum, up to a constant of `n`, plus
/// `penalty` per slope: `n ln(RSS / n) + penalty k`.
pub fn gaussian_criterion(fit: &LinearFit, n: usize, slopes: usize, penalty: f64) -> f64 {
    let n = n as f64;
    n * mantra_types::math::ln((fit.residual_sum_of_squares / n).max(f64::MIN_POSITIVE))
        + penalty * slopes as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tolerance: f64) {
        assert!(
            (a - b).abs() <= tolerance * (1.0 + b.abs()),
            "{a} against {b}"
        );
    }

    const X: [f64; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    const Y: [f64; 8] = [2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1];

    /// One column against the intercept is the Pearson correlation test: `F = t^2` with
    /// `t = r sqrt((N - 2) / (1 - r^2))`, computed here from the correlation itself.
    #[test]
    fn one_column_is_the_pearson_correlation_test() {
        let noisy: Vec<f64> = Y
            .iter()
            .enumerate()
            .map(|(i, y)| y + if i % 2 == 0 { 1.5 } else { -1.5 })
            .collect();
        let n = X.len() as f64;
        let (mx, my) = (X.iter().sum::<f64>() / n, noisy.iter().sum::<f64>() / n);
        let sxy: f64 = X.iter().zip(&noisy).map(|(x, y)| (x - mx) * (y - my)).sum();
        let sxx: f64 = X.iter().map(|x| (x - mx).powi(2)).sum();
        let syy: f64 = noisy.iter().map(|y| (y - my).powi(2)).sum();
        let r = sxy / (sxx * syy).sqrt();
        let t = r * ((n - 2.0) / (1.0 - r * r)).sqrt();
        let test = added_columns_test(&noisy, &[], &[&X]).unwrap();
        close(test.statistic, t * t, 1e-10);
        assert_eq!(test.df, (1, 6));
        // scipy.stats.pearsonr on these numbers.
        close(r, 0.943_249_287_218_880_5, 1e-12);
        close(test.p_value, 4.377_067_452_023_226_5e-4, 1e-9);
    }

    /// Treatment contrasts of a three-level factor are the one-way analysis of variance.
    #[test]
    fn contrasts_are_the_one_way_analysis_of_variance() {
        let groups = [0, 0, 0, 1, 1, 1, 2, 2];
        let y = [1.0, 2.0, 1.5, 3.0, 3.5, 2.5, 6.0, 5.0];
        let b: Vec<f64> = groups.iter().map(|&g| f64::from(g == 1)).collect();
        let c: Vec<f64> = groups.iter().map(|&g| f64::from(g == 2)).collect();
        let test = added_columns_test(&y, &[], &[&b, &c]).unwrap();
        // scipy.stats.f_oneway([1, 2, 1.5], [3, 3.5, 2.5], [6, 5]).
        close(test.statistic, 32.031_25, 1e-10);
        close(test.p_value, 1.410_325_220_720_755_3e-3, 1e-9);
        assert_eq!(test.df, (2, 5));
    }

    /// A column beside a held one is the coefficient's t test in the two-column regression.
    #[test]
    fn a_column_beside_another_is_its_partial_test() {
        let z = [0.5, -1.0, 0.3, 1.2, -0.7, 0.1, 0.9, -0.4];
        let y: Vec<f64> = X
            .iter()
            .zip(&z)
            .map(|(x, z)| 1.0 + 2.0 * x + 0.5 * z)
            .collect();
        let noisy: Vec<f64> = y
            .iter()
            .enumerate()
            .map(|(i, v)| v + [0.2, -0.1, 0.05, -0.15, 0.1, -0.05, 0.12, -0.17][i])
            .collect();
        let fit = least_squares(&noisy, &[&X, &z]).unwrap();
        // The normal equations solved: the residuals are orthogonal to every column.
        for column in [&X[..], &z[..]] {
            let dot: f64 = (0..8)
                .map(|i| {
                    (noisy[i]
                        - fit.coefficients[0]
                        - fit.coefficients[1] * X[i]
                        - fit.coefficients[2] * z[i])
                        * column[i]
                })
                .sum();
            assert!(dot.abs() < 1e-9, "{dot}");
        }
        let test = added_columns_test(&noisy, &[&X], &[&z]).unwrap();
        assert_eq!(test.df, (1, 5));
        assert!(test.p_value < 0.01 && test.statistic > 16.0);
        // A collinear column has no fit; the criterion charges each slope its penalty.
        let doubled: Vec<f64> = X.iter().map(|x| 2.0 * x).collect();
        assert!(least_squares(&noisy, &[&X, &doubled]).is_none());
        let none = least_squares(&noisy, &[]).unwrap();
        assert!(gaussian_criterion(&fit, 8, 2, 2.0) < gaussian_criterion(&none, 8, 0, 2.0));
        close(
            gaussian_criterion(&fit, 8, 2, 3.0) - gaussian_criterion(&fit, 8, 2, 1.0),
            4.0,
            1e-12,
        );
        assert_eq!(f_tail(0.0, 1, 5), 1.0);
    }
}
