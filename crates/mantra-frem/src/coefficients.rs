//! The conditional-coefficient arithmetic of a joint Gaussian of response effects and covariate
//! coordinates (`docs/frem.md`, "`frem report`"): for a subset `S` of the covariates,
//! `B_S = Omega_eta,S Omega_SS^-1` and the remaining covariance
//! `V_S = Omega_eta,eta - B_S Omega_S,eta`. One function, generic over the number type, read by
//! the native report (duals at a fit's coordinates) and by any other holder of a joint covariance
//! (PostRe's bank reading of FREM, `mantra-postre`).

// The factor and its solves index several rows by one counter, as the report's code did.
#![allow(clippy::needless_range_loop)]

use mantra_model::DualNumber;
use mantra_types::Result;

/// A generic lower Cholesky factor of a small symmetric matrix.
pub fn cholesky_generic<T: DualNumber>(matrix: &[Vec<T>]) -> Result<Vec<Vec<T>>> {
    let n = matrix.len();
    let dimension = matrix.first().map_or(0, |row| row[0].dimension());
    let mut lower: Vec<Vec<T>> = (0..n)
        .map(|_| (0..n).map(|_| T::constant(0.0, dimension)).collect())
        .collect();
    for i in 0..n {
        for j in 0..=i {
            let mut value = matrix[i][j].clone();
            for c in 0..j {
                value = value.subtract(&lower[i][c].multiply(&lower[j][c]));
            }
            lower[i][j] = if i == j {
                value.sqrt()?
            } else {
                value.divide(&lower[j][j])
            };
        }
    }
    Ok(lower)
}

/// `x` with `L L' x = y`.
pub fn solve_generic<T: DualNumber>(lower: &[Vec<T>], y: &[T]) -> Vec<T> {
    let n = y.len();
    let mut forward: Vec<T> = Vec::with_capacity(n);
    for i in 0..n {
        let mut value = y[i].clone();
        for (c, f) in forward.iter().enumerate() {
            value = value.subtract(&lower[i][c].multiply(f));
        }
        forward.push(value.divide(&lower[i][i]));
    }
    let mut x: Vec<T> = forward.clone();
    for i in (0..n).rev() {
        let mut value = forward[i].clone();
        for c in i + 1..n {
            value = value.subtract(&lower[c][i].multiply(&x[c]));
        }
        x[i] = value.divide(&lower[i][i]);
    }
    x
}

/// A subset's conditional coefficients and what variance they leave.
#[derive(Debug, Clone, PartialEq)]
pub struct ConditionalCoefficients<T> {
    /// `B_S`: one row per response effect, one column per covariate of the subset, in its order.
    pub coefficients: Vec<Vec<T>>,
    /// `V_S`, the response effects' covariance given the subset.
    pub remaining: Vec<Vec<T>>,
}

/// `B_S` and `V_S` from the joint covariance `omega(a, b)` over `q` response effects followed by
/// the covariate coordinates, for the covariates `subset` (indices among the covariates).
pub fn conditional_coefficients<T: DualNumber>(
    omega: &dyn Fn(usize, usize) -> T,
    q: usize,
    subset: &[usize],
) -> Result<ConditionalCoefficients<T>> {
    let coefficients: Vec<Vec<T>> = if subset.is_empty() {
        vec![Vec::new(); q]
    } else {
        let omega_ss: Vec<Vec<T>> = subset
            .iter()
            .map(|&a| subset.iter().map(|&b| omega(q + a, q + b)).collect())
            .collect();
        // `B_S` row r = solve(Omega_SS, Omega_Sr)'.
        let lower = cholesky_generic(&omega_ss)?;
        (0..q)
            .map(|r| {
                let column: Vec<T> = subset.iter().map(|&a| omega(q + a, r)).collect();
                solve_generic(&lower, &column)
            })
            .collect()
    };
    let remaining = (0..q)
        .map(|a| {
            (0..q)
                .map(|b| {
                    let mut value = omega(a, b);
                    for (position, &c) in subset.iter().enumerate() {
                        value =
                            value.subtract(&coefficients[a][position].multiply(&omega(q + c, b)));
                    }
                    value
                })
                .collect()
        })
        .collect();
    Ok(ConditionalCoefficients {
        coefficients,
        remaining,
    })
}

/// The same from a plain joint covariance matrix.
pub fn conditional_coefficients_of(
    joint: &[Vec<f64>],
    q: usize,
    subset: &[usize],
) -> Result<ConditionalCoefficients<f64>> {
    use mantra_model::ForwardValue;
    let plain = |rows: Vec<Vec<ForwardValue>>| -> Vec<Vec<f64>> {
        rows.into_iter()
            .map(|row| row.into_iter().map(|v| v.value).collect())
            .collect()
    };
    let conditional = conditional_coefficients(
        &|a, b| ForwardValue {
            value: joint[a][b],
            derivatives: Vec::new(),
        },
        q,
        subset,
    )?;
    Ok(ConditionalCoefficients {
        coefficients: plain(conditional.coefficients),
        remaining: plain(conditional.remaining),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against the two-covariate closed form: `B = Omega_eS Omega_SS^-1` by Cramer's rule, and
    /// the remaining variance `Omega_ee - B Omega_Se`.
    #[test]
    fn a_two_covariate_subset_matches_its_closed_form() {
        let joint = vec![
            vec![0.30, 0.06, 0.10],
            vec![0.06, 0.50, 0.12],
            vec![0.10, 0.12, 0.80],
        ];
        let both = conditional_coefficients_of(&joint, 1, &[0, 1]).unwrap();
        let det = 0.50 * 0.80 - 0.12 * 0.12;
        let b = [
            (0.06 * 0.80 - 0.10 * 0.12) / det,
            (0.10 * 0.50 - 0.06 * 0.12) / det,
        ];
        assert!((both.coefficients[0][0] - b[0]).abs() < 1e-15);
        assert!((both.coefficients[0][1] - b[1]).abs() < 1e-15);
        let left = 0.30 - b[0] * 0.06 - b[1] * 0.10;
        assert!((both.remaining[0][0] - left).abs() < 1e-15);
        // One covariate alone: the simple regression slope; none: the marginal variance.
        let second = conditional_coefficients_of(&joint, 1, &[1]).unwrap();
        assert!((second.coefficients[0][0] - 0.10 / 0.80).abs() < 1e-15);
        let none = conditional_coefficients_of(&joint, 1, &[]).unwrap();
        assert!(none.coefficients[0].is_empty() && none.remaining[0][0] == 0.30);
    }
}
