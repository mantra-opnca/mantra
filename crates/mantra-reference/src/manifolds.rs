//! Independent reference oracles for manifold coordinate charts, Jacobians,
//! Hessians, and retractions.
//!
//! Evaluates coordinate mappings and derivatives via clean-room central finite differences
//! without sharing any algebraic formulas with `mantra-manifolds`.

use mantra_types::math;
type Result<T> = std::result::Result<T, String>;

/// Clean-room reconstruction of ordered sampling times from unconstrained coordinates
/// without depending on `mantra-manifolds::OrderedSimplexPoint`.
pub fn reference_ordered_simplex_times(
    count: usize,
    max_time: f64,
    coordinates: &[f64],
) -> Result<Vec<f64>> {
    if coordinates.len() != count || count == 0 || max_time <= 0.0 {
        return Err("invalid inputs for ordered simplex".into());
    }

    let mut max_c = 0.0_f64;
    for &c in coordinates {
        if c > max_c {
            max_c = c;
        }
    }

    let mut exp_vals = Vec::with_capacity(count + 1);
    let mut sum_exp = 0.0;
    for &c in coordinates {
        let e = math::exp(c - max_c);
        exp_vals.push(e);
        sum_exp += e;
    }
    // reference baseline at 0.0
    let e_ref = math::exp(-max_c);
    exp_vals.push(e_ref);
    sum_exp += e_ref;

    let mut times = Vec::with_capacity(count);
    let mut cumsum = 0.0;
    for e in &exp_vals[..count] {
        cumsum += (e / sum_exp) * max_time;
        times.push(cumsum);
    }

    Ok(times)
}

/// Independent central finite-difference coordinate Jacobian of ordered simplex times:
/// `J_{kj} = \partial t_k / \partial \xi_j` ($K \times K$).
pub fn reference_ordered_simplex_jacobian_fd(
    count: usize,
    max_time: f64,
    coordinates: &[f64],
    h: f64,
) -> Result<Vec<Vec<f64>>> {
    let k = count;
    let mut jac = vec![vec![0.0; k]; k];

    for j in 0..k {
        let mut coords_plus = coordinates.to_vec();
        let mut coords_minus = coordinates.to_vec();
        coords_plus[j] += h;
        coords_minus[j] -= h;

        let t_plus = reference_ordered_simplex_times(count, max_time, &coords_plus)?;
        let t_minus = reference_ordered_simplex_times(count, max_time, &coords_minus)?;

        for row in 0..k {
            jac[row][j] = (t_plus[row] - t_minus[row]) / (2.0 * h);
        }
    }

    Ok(jac)
}

/// Independent central finite-difference coordinate Hessian of ordered simplex times:
/// returns $K$ matrices of size $K \times K$, where matrix $k$ is $\partial^2 t_k / \partial \xi_j \partial \xi_l$.
pub fn reference_ordered_simplex_hessian_fd(
    count: usize,
    max_time: f64,
    coordinates: &[f64],
    h: f64,
) -> Result<Vec<Vec<Vec<f64>>>> {
    let k = count;
    let base_t = reference_ordered_simplex_times(count, max_time, coordinates)?;
    let mut hessians = vec![vec![vec![0.0; k]; k]; k];

    for j in 0..k {
        // Diagonal d²t_k / dξ_j²
        let mut plus = coordinates.to_vec();
        let mut minus = coordinates.to_vec();
        plus[j] += h;
        minus[j] -= h;
        let t_plus = reference_ordered_simplex_times(count, max_time, &plus)?;
        let t_minus = reference_ordered_simplex_times(count, max_time, &minus)?;

        for row in 0..k {
            let val = (t_plus[row] - 2.0 * base_t[row] + t_minus[row]) / (h * h);
            hessians[row][j][j] = val;
        }

        // Off-diagonal d²t_k / dξ_j dξ_l
        for l in 0..j {
            let mut pp = coordinates.to_vec();
            let mut pm = coordinates.to_vec();
            let mut mp = coordinates.to_vec();
            let mut mm = coordinates.to_vec();

            pp[j] += h;
            pp[l] += h;

            pm[j] += h;
            pm[l] -= h;

            mp[j] -= h;
            mp[l] += h;

            mm[j] -= h;
            mm[l] -= h;

            let t_pp = reference_ordered_simplex_times(count, max_time, &pp)?;
            let t_pm = reference_ordered_simplex_times(count, max_time, &pm)?;
            let t_mp = reference_ordered_simplex_times(count, max_time, &mp)?;
            let t_mm = reference_ordered_simplex_times(count, max_time, &mm)?;

            for row in 0..k {
                let val = (t_pp[row] - t_pm[row] - t_mp[row] + t_mm[row]) / (4.0 * h * h);
                hessians[row][j][l] = val;
                hessians[row][l][j] = val;
            }
        }
    }

    Ok(hessians)
}

/// Clean-room reconstruction of probability simplex from coordinates.
pub fn reference_probability_simplex_probs(count: usize, coordinates: &[f64]) -> Result<Vec<f64>> {
    if coordinates.len() != count - 1 || count < 2 {
        return Err("invalid probability coordinates".into());
    }

    let mut max_c = 0.0_f64;
    for &c in coordinates {
        if c > max_c {
            max_c = c;
        }
    }

    let mut exp_vals = Vec::with_capacity(count);
    let mut sum_exp = 0.0;
    for &c in coordinates {
        let e = math::exp(c - max_c);
        exp_vals.push(e);
        sum_exp += e;
    }
    let e_ref = math::exp(-max_c);
    exp_vals.push(e_ref);
    sum_exp += e_ref;

    Ok(exp_vals.into_iter().map(|e| e / sum_exp).collect())
}

/// Independent central finite-difference coordinate Jacobian of probability simplex:
/// $J_{ij} = \partial p_i / \partial \xi_j$ ($K \times (K-1)$).
pub fn reference_probability_simplex_jacobian_fd(
    count: usize,
    coordinates: &[f64],
    h: f64,
) -> Result<Vec<Vec<f64>>> {
    let k = count;
    let m = count - 1;
    let mut jac = vec![vec![0.0; m]; k];

    for j in 0..m {
        let mut plus = coordinates.to_vec();
        let mut minus = coordinates.to_vec();
        plus[j] += h;
        minus[j] -= h;

        let p_plus = reference_probability_simplex_probs(count, &plus)?;
        let p_minus = reference_probability_simplex_probs(count, &minus)?;

        for row in 0..k {
            jac[row][j] = (p_plus[row] - p_minus[row]) / (2.0 * h);
        }
    }

    Ok(jac)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn reference_ordered_simplex_reconstruction_and_jacobian() {
        let coords = [0.2, -0.5, 1.1];
        let max_time = 10.0;
        let times = reference_ordered_simplex_times(3, max_time, &coords).unwrap();
        assert_eq!(times.len(), 3);
        assert!(times[0] > 0.0);
        assert!(times[0] < times[1]);
        assert!(times[1] < times[2]);
        assert!(times[2] < max_time);

        let jac = reference_ordered_simplex_jacobian_fd(3, max_time, &coords, 1e-6).unwrap();
        assert_eq!(jac.len(), 3);
        assert_eq!(jac[0].len(), 3);

        let hess = reference_ordered_simplex_hessian_fd(3, max_time, &coords, 1e-4).unwrap();
        assert_eq!(hess.len(), 3);
        for row in 0..3 {
            for j in 0..3 {
                for l in 0..3 {
                    assert!((hess[row][j][l] - hess[row][l][j]).abs() < 1e-8);
                }
            }
        }
    }

    #[test]
    fn reference_probability_simplex_reconstruction_and_jacobian() {
        let coords = [0.5, -1.0];
        let probs = reference_probability_simplex_probs(3, &coords).unwrap();
        assert_eq!(probs.len(), 3);
        for &p in &probs {
            assert!(p > 0.0 && p < 1.0);
        }
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);

        let jac = reference_probability_simplex_jacobian_fd(3, &coords, 1e-6).unwrap();
        assert_eq!(jac.len(), 3);
        assert_eq!(jac[0].len(), 2);
    }
}
