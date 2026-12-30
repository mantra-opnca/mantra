//! Independent closed-form reference functions used only by validation.

use mantra_types::math;
pub mod aggregation;
pub mod agq;
pub mod causal_er;
pub mod composite_score;
pub mod covariate_search;
pub mod dae;
pub mod dde;
pub mod derived_events;
pub mod diagnostics;
pub mod discrimination;
pub mod distributions;
pub mod effect_discovery;
pub mod em;
pub mod frem;
pub mod frem_geometry;
pub mod frem_trajectory;
pub mod generic_ode_transit;
pub mod geometric_distance;
pub mod gp_flow;
pub mod jet;
pub mod likelihood;
pub mod lower_laplace;
pub mod manifolds;
pub mod marginal_information;
pub mod marginal_likelihood;
pub mod mie_be;
pub mod model_averaging;
pub mod model_events;
pub mod networks;
pub mod nonlinear_ode;
pub mod nonparametric;
pub mod ode;
pub mod optimizers;
pub mod parameter_domains;
pub mod pareto;
pub mod pde;
pub mod population_prior;
pub mod population_reduction;
pub mod postre;
pub mod prior_moment;
pub mod reported_information;
pub mod saem;
pub mod score_test;
pub mod sde;
pub mod steady_state;
pub mod transit_absorption;
pub mod variability;
pub mod zero_order_elimination;

pub use manifolds::*;
pub use transit_absorption::*;

pub fn one_compartment_iv_bolus(dose: f64, cl: f64, v: f64, time: f64) -> f64 {
    dose / v * math::exp(-cl / v * time)
}

pub fn one_compartment_oral(dose: f64, cl: f64, v: f64, ka: f64, time: f64) -> f64 {
    let k = cl / v;
    if (ka - k).abs() < 1e-10 {
        dose / v * ka * time * math::exp(-k * time)
    } else {
        dose / v * ka / (ka - k) * (math::exp(-k * time) - math::exp(-ka * time))
    }
}

/// Independent closed-form eigenvalues for a real symmetric 2x2 matrix.
pub fn symmetric_2x2_eigenvalues(a: f64, b: f64, d: f64) -> [f64; 2] {
    let center = 0.5 * (a + d);
    let radius = (0.25 * (a - d).powi(2) + b.powi(2)).sqrt();
    [center + radius, center - radius]
}

/// Independent central-difference gradient and Hessian oracle for an arbitrary scalar objective,
/// supplied as a closure so this crate never needs to depend on `mantra-engine`/`mantra-model`
/// types (per this crate's "only types, not algorithms" contract) — a caller (e.g.
/// `mantra-engine`'s own tests) supplies `|eta| conditional_nll(model, subject, eta)` or similar.
/// Used to validate exact analytic-derivative production paths (e.g.
/// `mantra_engine::conditional_nll_gradient_hessian`) against an algorithmically independent
/// oracle — central differences vs. chain-rule assembly are different algorithms from the start.
pub fn finite_difference_gradient_hessian<F>(
    x: &[f64],
    step: f64,
    f: &F,
) -> std::result::Result<(Vec<f64>, Vec<Vec<f64>>), String>
where
    F: Fn(&[f64]) -> std::result::Result<f64, String>,
{
    let n = x.len();
    let center = f(x)?;
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    for i in 0..n {
        let h = step * x[i].abs().max(1.0);
        let mut plus = x.to_vec();
        let mut minus = x.to_vec();
        plus[i] += h;
        minus[i] -= h;
        let fp = f(&plus)?;
        let fm = f(&minus)?;
        gradient[i] = (fp - fm) / (2.0 * h);
        hessian[i][i] = (fp - 2.0 * center + fm) / (h * h);
        for j in 0..i {
            let hj = step * x[j].abs().max(1.0);
            let mut pp = x.to_vec();
            let mut pm = x.to_vec();
            let mut mp = x.to_vec();
            let mut mm = x.to_vec();
            pp[i] += h;
            pp[j] += hj;
            pm[i] += h;
            pm[j] -= hj;
            mp[i] -= h;
            mp[j] += hj;
            mm[i] -= h;
            mm[j] -= hj;
            let value = (f(&pp)? - f(&pm)? - f(&mp)? + f(&mm)?) / (4.0 * h * hj);
            hessian[i][j] = value;
            hessian[j][i] = value;
        }
    }
    Ok((gradient, hessian))
}

/// Independent central-difference gradient-only oracle, matching `finite_difference_gradient_hessian`'s
/// closure/error contract.
pub fn finite_difference_gradient<F>(
    x: &[f64],
    step: f64,
    f: &F,
) -> std::result::Result<Vec<f64>, String>
where
    F: Fn(&[f64]) -> std::result::Result<f64, String>,
{
    let n = x.len();
    let mut gradient = vec![0.0; n];
    for i in 0..n {
        let h = step * x[i].abs().max(1.0);
        let mut plus = x.to_vec();
        let mut minus = x.to_vec();
        plus[i] += h;
        minus[i] -= h;
        gradient[i] = (f(&plus)? - f(&minus)?) / (2.0 * h);
    }
    Ok(gradient)
}

/// Independent finite-difference reference for the Jacobian from row-major log-Cholesky
/// coordinates to the row-major natural lower triangle of `Omega = L L^T`.
///
/// This intentionally reconstructs and multiplies `L` locally rather than sharing the
/// production transformation in `mantra-manifolds`.
pub fn finite_difference_log_cholesky_omega_jacobian(
    dimension: usize,
    coordinates: &[f64],
    step: f64,
) -> std::result::Result<Vec<Vec<f64>>, String> {
    let expected = dimension * (dimension + 1) / 2;
    if dimension == 0 || coordinates.len() != expected || !step.is_finite() || step <= 0.0 {
        return Err("invalid log-Cholesky finite-difference request".into());
    }
    if coordinates.iter().any(|value| !value.is_finite()) {
        return Err("log-Cholesky coordinates must be finite".into());
    }

    let mut jacobian = vec![vec![0.0; expected]; expected];
    for column in 0..expected {
        let mut plus = coordinates.to_vec();
        let mut minus = coordinates.to_vec();
        plus[column] += step;
        minus[column] -= step;
        let plus_values = reference_omega_lower_triangle(dimension, &plus);
        let minus_values = reference_omega_lower_triangle(dimension, &minus);
        for row in 0..expected {
            jacobian[row][column] = (plus_values[row] - minus_values[row]) / (2.0 * step);
        }
    }
    Ok(jacobian)
}

fn reference_omega_lower_triangle(dimension: usize, coordinates: &[f64]) -> Vec<f64> {
    let mut lower = vec![vec![0.0; dimension]; dimension];
    let mut cursor = 0;
    for (i, row) in lower.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate().take(i + 1) {
            *entry = if i == j {
                math::exp(coordinates[cursor])
            } else {
                coordinates[cursor]
            };
            cursor += 1;
        }
    }
    let mut result = Vec::with_capacity(coordinates.len());
    for i in 0..dimension {
        for j in 0..=i {
            result.push((0..=j).map(|k| lower[i][k] * lower[j][k]).sum());
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn oral_is_zero_at_zero() {
        assert_eq!(one_compartment_oral(100.0, 4.0, 20.0, 1.2, 0.0), 0.0);
    }

    #[test]
    fn symmetric_eigenvalues_match_diagonal_case() {
        assert_eq!(symmetric_2x2_eigenvalues(5.0, 0.0, 2.0), [5.0, 2.0]);
    }

    /// f = 2 x0^2 + x0 x1 + 3 x1^2 has gradient (4 x0 + x1, x0 + 6 x1) and Hessian [[4, 1], [1, 6]],
    /// and central differences are exact on a quadratic up to rounding.
    fn quadratic(x: &[f64]) -> std::result::Result<f64, String> {
        Ok(2.0 * x[0] * x[0] + x[0] * x[1] + 3.0 * x[1] * x[1])
    }

    #[test]
    fn finite_difference_gradient_and_hessian_are_exact_for_a_quadratic() {
        let point = [0.5, -1.5];
        let (gradient, hessian) =
            finite_difference_gradient_hessian(&point, 1e-3, &quadratic).unwrap();
        assert!(
            (gradient[0] - (4.0 * 0.5 - 1.5)).abs() < 1e-8,
            "{gradient:?}"
        );
        assert!((gradient[1] - (0.5 - 9.0)).abs() < 1e-8, "{gradient:?}");
        let exact = [[4.0, 1.0], [1.0, 6.0]];
        for i in 0..2 {
            for j in 0..2 {
                assert!((hessian[i][j] - exact[i][j]).abs() < 1e-5, "{hessian:?}");
            }
        }
        assert_eq!(hessian[0][1], hessian[1][0]);
        let only = finite_difference_gradient(&point, 1e-3, &quadratic).unwrap();
        assert_eq!(only, gradient);
    }

    #[test]
    fn finite_difference_oracles_surface_the_objective_error() {
        let failing = |x: &[f64]| -> std::result::Result<f64, String> {
            if x[0] > 0.6 {
                Err("objective failed".into())
            } else {
                Ok(x[0])
            }
        };
        // The centre is fine but the forward point is not: the error is returned, not skipped.
        assert_eq!(
            finite_difference_gradient_hessian(&[0.6], 0.1, &failing).unwrap_err(),
            "objective failed"
        );
        assert_eq!(
            finite_difference_gradient(&[0.6], 0.1, &failing).unwrap_err(),
            "objective failed"
        );
    }

    #[test]
    fn log_cholesky_jacobian_equals_the_analytic_derivative_of_the_lower_triangle() {
        // L = [[e^a, 0], [b, e^c]]; Omega's lower triangle in row-major order is
        // (e^2a, b e^a, b^2 + e^2c). Columns of the Jacobian are d/da, d/db, d/dc.
        let (a, b, c) = (0.3f64, -0.7f64, 0.1f64);
        let jacobian = finite_difference_log_cholesky_omega_jacobian(2, &[a, b, c], 1e-5).unwrap();
        let exact = [
            [2.0 * math::exp(2.0 * a), 0.0, 0.0],
            [b * math::exp(a), math::exp(a), 0.0],
            [0.0, 2.0 * b, 2.0 * math::exp(2.0 * c)],
        ];
        for row in 0..3 {
            for column in 0..3 {
                assert!(
                    (jacobian[row][column] - exact[row][column]).abs() < 1e-8,
                    "({row}, {column}): {jacobian:?}"
                );
            }
        }
    }

    #[test]
    fn log_cholesky_jacobian_refuses_an_invalid_request() {
        let invalid = "invalid log-Cholesky finite-difference request".to_string();
        for (dimension, coordinates, step) in [
            (0usize, vec![], 1e-5),
            (2, vec![0.0, 0.0], 1e-5),
            (1, vec![0.0], 0.0),
            (1, vec![0.0], -1e-5),
            (1, vec![0.0], f64::NAN),
        ] {
            assert_eq!(
                finite_difference_log_cholesky_omega_jacobian(dimension, &coordinates, step),
                Err(invalid.clone())
            );
        }
        assert_eq!(
            finite_difference_log_cholesky_omega_jacobian(1, &[f64::INFINITY], 1e-5),
            Err("log-Cholesky coordinates must be finite".to_string())
        );
    }

    #[test]
    fn oral_closed_form_has_a_flip_flop_limit_and_the_iv_bolus_decays_exponentially() {
        // At ka = k the closed form is the limit D/V ka t e^{-kt}; the two branches agree across
        // the switch (|ka - k| < 1e-10) up to the cancellation the limit avoids.
        let (dose, cl, v, time) = (100.0, 4.0, 20.0, 3.0);
        let k = cl / v;
        let limit = one_compartment_oral(dose, cl, v, k, time);
        assert!((limit - dose / v * k * time * math::exp(-k * time)).abs() < 1e-15);
        let nearby = one_compartment_oral(dose, cl, v, k * (1.0 + 1e-6), time);
        assert!((nearby / limit - 1.0).abs() < 1e-5, "{nearby} vs {limit}");
        assert_eq!(one_compartment_iv_bolus(dose, cl, v, 0.0), dose / v);
        assert!(
            (one_compartment_iv_bolus(dose, cl, v, 5.0) - dose / v * math::exp(-1.0f64)).abs()
                < 1e-14
        );
    }
}
