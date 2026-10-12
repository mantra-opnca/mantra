//! The random-effect basis in which `Omega` is the identity at the current point (issue #280).
//!
//! With `Omega = L L^T` and `eta = L z`, the eta prior is `0.5 z'z` plus a term that does not
//! depend on `z`, and the conditional Hessian is `I + L^T A L` for the observation term's eta
//! Hessian `A`. Every quantity the Laplace closure contracts over the eta index — the conditional
//! Hessian and its inverse, the derivatives of `Omega^-1`, the mode sensitivity — is of order one
//! there, however small `Omega`'s smallest eigenvalue is. In the eta basis the same quantities are
//! reached through `Omega^-1` and `Omega^-1 J Omega^-1`, whose entries are of order `1 / lambda_min`
//! and `1 / lambda_min^2`, and the closure's results were differences of them: the analytic
//! gradient in the Omega coordinates lost accuracy as `1 / lambda_min^2`.
//!
//! This is a change of basis, not of parameterization: `L` is held at the current point, so the
//! derivatives with respect to `theta` are the same numbers in either basis and only the linear
//! algebra over the eta index moves. The closure's formulas are unchanged; they are given
//!
//! - the joint derivative tensors with every eta slot contracted with `L` ([`whiten_jet`]),
//! - `z = L^-1 eta` in place of `eta`,
//! - the chart derivatives of `Omega~(theta) = L^-1 Omega(theta) L^-T`, which is the identity at
//!   the current point (`OmegaPrecomputedDerivatives::whitening`),
//!
//! and their eta-indexed results are mapped back with `L`.

use mantra_engine::solve_cholesky_forward_substitution;
use mantra_model::HigherOrderDual;
use mantra_types::Result;

/// `L^-1 v`: a vector of the eta basis in the whitened one (`z` from `eta`).
pub(crate) fn whiten_vector(lower: &[Vec<f64>], vector: &[f64]) -> Result<Vec<f64>> {
    solve_cholesky_forward_substitution(lower, vector)
}

/// `L z`: a vector of the whitened basis in the eta one.
/// The mode `eta` in the basis where Omega is the identity: the coordinates the search left it
/// in where its evaluation carried them (`SubjectEvaluation::eta_whitened`, issue #278), and
/// `L^-1 eta` otherwise. A latent vector cannot hold them along a direction whose pivot is small
/// (`L^-1 eta` returns such a coordinate to `eps |eta| / p`), so the second is the fallback for a
/// mode that arrives as a latent vector alone.
pub(crate) fn whitened_mode(
    lower: &[Vec<f64>],
    eta: &[f64],
    from_search: Option<&[f64]>,
) -> Result<Vec<f64>> {
    match from_search {
        Some(z) if z.len() == eta.len() => Ok(z.to_vec()),
        _ => whiten_vector(lower, eta),
    }
}

pub(crate) fn unwhiten_vector(lower: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
    (0..lower.len())
        .map(|i| (0..=i).map(|j| lower[i][j] * vector[j]).sum())
        .collect()
}

/// `L^T g`: a derivative with respect to eta as one with respect to `z`.
pub(crate) fn whiten_covector(lower: &[Vec<f64>], covector: &[f64]) -> Vec<f64> {
    let q = lower.len();
    (0..q)
        .map(|k| (k..q).map(|i| lower[i][k] * covector[i]).sum())
        .collect()
}

/// `L^-1 M L^-T` for a symmetric `M`: a derivative of `Omega` as one of
/// `Omega~ = L^-1 Omega L^-T`. Two triangular solves per column, so a pivot of `L` that has
/// collapsed scales the entries it belongs to and no others.
#[allow(clippy::needless_range_loop)]
pub(crate) fn whiten_covariance_derivative(
    lower: &[Vec<f64>],
    matrix: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    let q = lower.len();
    // Y = L^-1 M, column by column.
    let mut left = vec![vec![0.0; q]; q];
    for column in 0..q {
        let rhs: Vec<f64> = (0..q).map(|row| matrix[row][column]).collect();
        for (row, value) in solve_cholesky_forward_substitution(lower, &rhs)?
            .into_iter()
            .enumerate()
        {
            left[row][column] = value;
        }
    }
    // Y L^-T, row by row: each row of the result is L^-1 applied to that row of Y.
    let mut out = Vec::with_capacity(q);
    for row in &left {
        out.push(solve_cholesky_forward_substitution(lower, row)?);
    }
    for i in 0..q {
        for j in (i + 1)..q {
            let average = 0.5 * (out[i][j] + out[j][i]);
            out[i][j] = average;
            out[j][i] = average;
        }
    }
    Ok(out)
}

/// Contracts each mode of a dense order-`order` array over `q` indices with `L`:
/// `out[k_1..k_m] = sum_i L[i_1][k_1] .. L[i_m][k_m] in[i_1..i_m]`.
fn contract_modes(lower: &[Vec<f64>], order: usize, mut dense: Vec<f64>) -> Vec<f64> {
    let q = lower.len();
    for mode in 0..order {
        let stride = q.pow((order - 1 - mode) as u32);
        let mut next = vec![0.0; dense.len()];
        for (offset, slot) in next.iter_mut().enumerate() {
            let k = (offset / stride) % q;
            let base = offset - k * stride;
            *slot = (k..q).map(|i| lower[i][k] * dense[base + i * stride]).sum();
        }
        dense = next;
    }
    dense
}

/// Applies the eta-slot contraction to every retained slot of one packed symmetric tensor of
/// order `N` over `[theta (theta_count); eta (q)]`. A slot's theta indices are untouched, so its
/// theta-degree is too, and every slot the contraction reads is retained when the slot it writes
/// is.
fn whiten_packed<const N: usize>(
    theta_count: usize,
    lower: &[Vec<f64>],
    retains: impl Fn([usize; N]) -> bool,
    get: impl Fn([usize; N]) -> f64,
    mut set: impl FnMut([usize; N], f64),
) {
    let q = lower.len();
    // Every non-decreasing tuple of theta indices of length `degree`, for each degree that
    // leaves at least one eta slot.
    for degree in 0..N {
        if degree > 0 && theta_count == 0 {
            break;
        }
        let eta_order = N - degree;
        let mut prefix = vec![0usize; degree];
        'prefixes: loop {
            let slot_of = |eta: &[usize]| -> [usize; N] {
                let mut slot = [0usize; N];
                slot[..degree].copy_from_slice(&prefix);
                for (position, &k) in eta.iter().enumerate() {
                    slot[degree + position] = theta_count + k;
                }
                slot
            };
            if retains(slot_of(&vec![0; eta_order])) {
                let size = q.pow(eta_order as u32);
                let digits = |mut offset: usize| -> Vec<usize> {
                    let mut out = vec![0usize; eta_order];
                    for position in (0..eta_order).rev() {
                        out[position] = offset % q;
                        offset /= q;
                    }
                    out
                };
                let dense: Vec<f64> = (0..size)
                    .map(|offset| get(slot_of(&digits(offset))))
                    .collect();
                let contracted = contract_modes(lower, eta_order, dense);
                for (offset, value) in contracted.into_iter().enumerate() {
                    let eta = digits(offset);
                    if eta.windows(2).all(|pair| pair[0] <= pair[1]) {
                        set(slot_of(&eta), value);
                    }
                }
            }
            // The next non-decreasing prefix over `0..theta_count`.
            let mut position = degree;
            loop {
                if position == 0 {
                    break 'prefixes;
                }
                position -= 1;
                if prefix[position] + 1 < theta_count {
                    let value = prefix[position] + 1;
                    for later in prefix.iter_mut().skip(position) {
                        *later = value;
                    }
                    break;
                }
            }
        }
    }
}

/// A joint derivative over `[theta (theta_count); eta (q)]` with every eta slot contracted with
/// `L`: the derivative of the same function with respect to `[theta; z]` at `eta = L z`, `L` held
/// fixed. `value` and the all-theta slots are unchanged.
pub(crate) fn whiten_jet(
    jet: &HigherOrderDual,
    theta_count: usize,
    lower: &[Vec<f64>],
) -> HigherOrderDual {
    let q = lower.len();
    let n = theta_count + q;
    let mut out = jet.clone();
    let eta_gradient = whiten_covector(lower, &jet.d1[theta_count..n]);
    out.d1[theta_count..n].copy_from_slice(&eta_gradient);
    // d2: the theta-eta block times L on the eta side, the eta-eta block as L^T (.) L.
    for row in 0..theta_count {
        let contracted = whiten_covector(lower, &jet.d2[row][theta_count..n]);
        for (k, value) in contracted.into_iter().enumerate() {
            out.d2[row][theta_count + k] = value;
            out.d2[theta_count + k][row] = value;
        }
    }
    let eta_eta: Vec<f64> = (0..q * q)
        .map(|offset| jet.d2[theta_count + offset / q][theta_count + offset % q])
        .collect();
    for (offset, value) in contract_modes(lower, 2, eta_eta).into_iter().enumerate() {
        out.d2[theta_count + offset / q][theta_count + offset % q] = value;
    }
    if jet.max_order >= 3 && jet.d3.dim() == n {
        let source = &jet.d3;
        let target = &mut out.d3;
        whiten_packed::<3>(
            theta_count,
            lower,
            |slot| source.retains(slot),
            |slot| source[slot],
            |slot, value| target[slot] = value,
        );
    }
    if jet.max_order >= 4 && jet.d4.dim() == n {
        let source = &jet.d4;
        let target = &mut out.d4;
        whiten_packed::<4>(
            theta_count,
            lower,
            |slot| source.retains(slot),
            |slot| source[slot],
            |slot, value| target[slot] = value,
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::{DualNumber, GradingPolicy, HigherOrderDual};

    /// A jet of `f(theta, eta) = exp(a.theta + b.eta) + (c.eta)^4` seeded densely, whitened, must
    /// equal the jet of `g(theta, z) = f(theta, L z)` seeded in `z`: the contraction is the chain
    /// rule through a linear map.
    #[test]
    fn whitened_jet_is_the_jet_in_the_whitened_coordinates() {
        let theta_count = 2;
        let q = 3;
        let n = theta_count + q;
        let lower = vec![
            vec![0.7, 0.0, 0.0],
            vec![-0.2, 1e-3, 0.0],
            vec![0.4, 0.3, 1e-6],
        ];
        let point = [0.3, -0.4, 0.2, -0.1, 0.5];
        let weights = [0.6, -0.3, 0.8, 0.5, -0.7];
        let quartic = [0.0, 0.0, 0.9, -0.4, 0.3];
        // `f` evaluated on coordinates given as linear combinations `rows` of the seeded axes.
        let evaluate = |rows: &[Vec<f64>], policy: GradingPolicy, order: u8| {
            let coordinate = |index: usize| {
                let mut value = HigherOrderDual::constant_through_order_graded(
                    point[index],
                    n,
                    order,
                    theta_count,
                    policy,
                );
                for (axis, &weight) in rows[index].iter().enumerate() {
                    if weight != 0.0 {
                        value.d1[axis] = weight;
                    }
                }
                value
            };
            let mut linear =
                HigherOrderDual::constant_through_order_graded(0.0, n, order, theta_count, policy);
            let mut direction = linear.clone();
            for index in 0..n {
                let x = coordinate(index);
                linear = linear.add(&x.scale(weights[index]));
                direction = direction.add(&x.scale(quartic[index]));
            }
            let square = direction.multiply(&direction);
            linear.exp().add(&square.multiply(&square))
        };
        let identity: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
            .collect();
        let mut through_l = identity.clone();
        for i in 0..q {
            for j in 0..q {
                through_l[theta_count + i][theta_count + j] = lower[i][j];
            }
        }
        for (policy, order) in [
            (GradingPolicy::Dense, 4u8),
            (GradingPolicy::Hessian, 4),
            (GradingPolicy::Gradient, 3),
        ] {
            let whitened = whiten_jet(&evaluate(&identity, policy, order), theta_count, &lower);
            let direct = evaluate(&through_l, policy, order);
            let close = |a: f64, b: f64, what: &str| {
                assert!(
                    (a - b).abs() <= 1e-12 * (1.0 + a.abs().max(b.abs())),
                    "{policy:?} {what}: whitened {a} against direct {b}"
                );
            };
            for i in 0..n {
                close(whitened.d1[i], direct.d1[i], "d1");
                for j in 0..n {
                    close(whitened.d2[i][j], direct.d2[i][j], "d2");
                    for k in 0..n {
                        if direct.d3.retains([i, j, k]) {
                            close(whitened.d3[[i, j, k]], direct.d3[[i, j, k]], "d3");
                        }
                        if order >= 4 {
                            for l in 0..n {
                                if direct.d4.retains([i, j, k, l]) {
                                    close(whitened.d4[[i, j, k, l]], direct.d4[[i, j, k, l]], "d4");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn whitened_covariance_derivative_keeps_a_collapsed_pivot_exact() {
        let lower = vec![vec![0.5, 0.0], vec![0.1, 1e-9]];
        // d(L L^T)/d(log L_11) = L_11 (e_1 l_1^T + l_1 e_1^T) with l_1 the second column of L.
        let pivot = lower[1][1];
        let derivative = vec![vec![0.0, 0.0], vec![0.0, 2.0 * pivot * pivot]];
        let whitened = whiten_covariance_derivative(&lower, &derivative).unwrap();
        assert!((whitened[1][1] - 2.0).abs() < 1e-12, "{whitened:?}");
        assert!(whitened[0][0].abs() < 1e-12 && whitened[0][1].abs() < 1e-12);
        let z = whiten_vector(&lower, &[0.2, 0.04 + 3e-9]).unwrap();
        let back = unwhiten_vector(&lower, &z);
        assert!((back[0] - 0.2).abs() < 1e-15 && (back[1] - (0.04 + 3e-9)).abs() < 1e-15);
        // L^T g for g = (1.5, -0.25).
        let covector = whiten_covector(&lower, &[1.5, -0.25]);
        assert!((covector[0] - (0.5 * 1.5 - 0.1 * 0.25)).abs() < 1e-15);
        assert!((covector[1] + 0.25e-9).abs() < 1e-24);
    }
}
