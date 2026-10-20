//! Riemann, Ricci, scalar and sectional curvature of a declared metric field, and geodesic
//! paths that report their own validity.
//!
//! Convention (locked by the analytic fixtures below): with Levi-Civita coefficients
//! `Gamma^k_ij`,
//!
//! ```text
//! R^l_{ijk} = d_i Gamma^l_{jk} - d_j Gamma^l_{ik} + Gamma^m_{jk} Gamma^l_{im} - Gamma^m_{ik} Gamma^l_{jm}
//! ```
//!
//! so `R(d_i, d_j) d_k = R^l_{ijk} d_l`. Sectional curvature is
//! `K(u, v) = <R(u,v)v, u>_G / (<u,u><v,v> - <u,v>^2)`; the unit sphere has `K = +1`.
//! Ricci is `Ric_{ab} = R^l_{l b a}` and the scalar curvature is `tr(G^-1 Ric)` (`2K` in 2-D).
//! Christoffel coefficients are chart-dependent; only these contractions are intrinsic.
//!
//! The metric field is a caller-supplied closure; this module never decides what it means.

use crate::connection::{
    add_scaled, finite_difference_metric_jet, geodesic_rhs, levi_civita_connection, MetricTensor,
};
use crate::symmetric_eigenvalues;
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

/// Full curvature data at one point (`O(n^4)`; intended for tests and internal reduction).
#[derive(Debug, Clone, PartialEq)]
pub struct CurvatureAtPoint {
    pub metric: MetricTensor,
    /// `riemann[l][i][j][k] = R^l_{ijk}`.
    pub riemann: Vec<Vec<Vec<Vec<f64>>>>,
    pub ricci: Vec<Vec<f64>>,
    pub scalar: f64,
    /// Actual per-coordinate central-difference steps used for the outer (Gamma) derivative.
    pub coordinate_steps: Vec<f64>,
    /// Max |R^l_{ijk} + R^l_{jik}| (antisymmetry in the 2-form pair).
    pub antisymmetry_residual: f64,
    /// Max |R^l_{ijk} + R^l_{jki} + R^l_{kij}| (first Bianchi identity).
    pub bianchi_residual: f64,
}

#[allow(clippy::needless_range_loop)]
pub fn curvature_at<F>(coordinates: &[f64], step: f64, metric_at: &F) -> Result<CurvatureAtPoint>
where
    F: Fn(&[f64]) -> Result<MetricTensor>,
{
    if !step.is_finite() || step <= 0.0 {
        return Err(MantraError::Validation(
            "curvature derivative step must be finite and positive".into(),
        ));
    }
    let n = coordinates.len();
    let jet = finite_difference_metric_jet(coordinates, step, metric_at)?;
    let gamma = levi_civita_connection(&jet)?.coefficients;
    // d_a Gamma^k_ij by central differences of the connection itself.
    let mut dgamma = vec![vec![vec![vec![0.0; n]; n]; n]; n]; // [a][k][i][j]
    let mut steps = vec![0.0; n];
    for a in 0..n {
        let h = step * coordinates[a].abs().max(1.0);
        steps[a] = h;
        let mut plus = coordinates.to_vec();
        let mut minus = coordinates.to_vec();
        plus[a] += h;
        minus[a] -= h;
        let gp = levi_civita_connection(&finite_difference_metric_jet(&plus, step, metric_at)?)?;
        let gm = levi_civita_connection(&finite_difference_metric_jet(&minus, step, metric_at)?)?;
        for k in 0..n {
            for i in 0..n {
                for j in 0..n {
                    dgamma[a][k][i][j] =
                        (gp.coefficients[k][i][j] - gm.coefficients[k][i][j]) / (2.0 * h);
                }
            }
        }
    }
    let mut r = vec![vec![vec![vec![0.0; n]; n]; n]; n];
    for l in 0..n {
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let mut value = dgamma[i][l][j][k] - dgamma[j][l][i][k];
                    for m in 0..n {
                        value += gamma[m][j][k] * gamma[l][i][m] - gamma[m][i][k] * gamma[l][j][m];
                    }
                    r[l][i][j][k] = value;
                }
            }
        }
    }
    let mut ricci = vec![vec![0.0; n]; n];
    for a in 0..n {
        for b in 0..n {
            ricci[a][b] = (0..n).map(|l| r[l][l][b][a]).sum();
        }
    }
    // scalar = tr(G^-1 Ric): solve one column at a time (no explicit inverse).
    let mut scalar = 0.0;
    for b in 0..n {
        let column: Vec<f64> = (0..n).map(|a| ricci[a][b]).collect();
        scalar += jet.metric.inverse_action(&column)?[b];
    }
    let mut antisymmetry: f64 = 0.0;
    let mut bianchi: f64 = 0.0;
    for l in 0..n {
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    antisymmetry = antisymmetry.max((r[l][i][j][k] + r[l][j][i][k]).abs());
                    bianchi = bianchi.max((r[l][i][j][k] + r[l][j][k][i] + r[l][k][i][j]).abs());
                }
            }
        }
    }
    Ok(CurvatureAtPoint {
        metric: jet.metric,
        riemann: r,
        ricci,
        scalar,
        coordinate_steps: steps,
        antisymmetry_residual: antisymmetry,
        bianchi_residual: bianchi,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SectionalCurvature {
    pub value: f64,
    /// `<u,u><v,v> - <u,v>^2`; near zero means the plane is degenerate.
    pub denominator: f64,
}

/// Sectional curvature of the plane spanned by coordinate vectors `u`, `v`.
#[allow(clippy::needless_range_loop)]
pub fn sectional_curvature(
    point: &CurvatureAtPoint,
    u: &[f64],
    v: &[f64],
) -> Result<SectionalCurvature> {
    let n = point.metric.dimension();
    if u.len() != n || v.len() != n {
        return Err(MantraError::Validation(
            "sectional-curvature direction dimension mismatch".into(),
        ));
    }
    let g = point.metric.values();
    let dot = |a: &[f64], b: &[f64]| -> f64 {
        (0..n)
            .map(|i| (0..n).map(|j| g[i][j] * a[i] * b[j]).sum::<f64>())
            .sum()
    };
    let denominator = dot(u, u) * dot(v, v) - dot(u, v).powi(2);
    // w^l = R^l_{ijk} u^i v^j v^k = R(u,v)v
    let mut w = vec![0.0; n];
    for l in 0..n {
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    w[l] += point.riemann[l][i][j][k] * u[i] * v[j] * v[k];
                }
            }
        }
    }
    let numerator = dot(&w, u);
    if denominator.abs() <= 1e-14 * (dot(u, u) * dot(v, v)).max(f64::MIN_POSITIVE) {
        return Err(MantraError::Numerical(
            "sectional-curvature plane is degenerate".into(),
        ));
    }
    Ok(SectionalCurvature {
        value: numerator / denominator,
        denominator,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PathSample {
    pub time: f64,
    pub coordinates: Vec<f64>,
    pub velocity: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GeodesicTermination {
    Completed,
    /// The metric field failed (non-SPD, domain, subject failure...) at `coordinates`.
    MetricFailure {
        time: f64,
        coordinates: Vec<f64>,
        message: String,
    },
    NonFiniteState {
        time: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeodesicPath {
    pub requested_time: f64,
    pub achieved_time: f64,
    pub integration_steps: usize,
    pub steps_completed: usize,
    pub metric_derivative_step: f64,
    pub samples: Vec<PathSample>,
    pub endpoint: Vec<f64>,
    pub endpoint_velocity: Vec<f64>,
    /// `max_t |G(v,v)(t) - G(v,v)(0)| / G(v,v)(0)` over the step grid.
    pub max_norm_drift: f64,
    /// Smallest metric eigenvalue seen at any step-grid point (incl. the start).
    pub min_metric_eigenvalue: f64,
    pub termination: GeodesicTermination,
}

fn metric_norm2(g: &MetricTensor, v: &[f64]) -> f64 {
    let n = v.len();
    (0..n)
        .map(|i| (0..n).map(|j| g.values()[i][j] * v[i] * v[j]).sum::<f64>())
        .sum()
}

/// Fixed-step RK4 geodesic to affine time `total_time`, recording at most `max_samples` path
/// points (always including both ends). A metric failure mid-path ends the path with an explicit
/// termination reason and the last valid state; it never errors away the branch.
pub fn integrate_geodesic<F>(
    coordinates: &[f64],
    tangent: &[f64],
    total_time: f64,
    steps: usize,
    metric_derivative_step: f64,
    max_samples: usize,
    metric_at: &F,
) -> Result<GeodesicPath>
where
    F: Fn(&[f64]) -> Result<MetricTensor>,
{
    let n = coordinates.len();
    if n == 0
        || tangent.len() != n
        || steps == 0
        || max_samples < 2
        || !total_time.is_finite()
        || total_time <= 0.0
        || !metric_derivative_step.is_finite()
        || metric_derivative_step <= 0.0
        || coordinates.iter().chain(tangent).any(|x| !x.is_finite())
    {
        return Err(MantraError::Validation(
            "invalid geodesic path configuration or state".into(),
        ));
    }
    let g0 = metric_at(coordinates)?;
    let norm0 = metric_norm2(&g0, tangent);
    let mut min_eig = symmetric_eigenvalues(g0.values())?
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    let mut state: Vec<f64> = coordinates.iter().chain(tangent).copied().collect();
    let dt = total_time / steps as f64;
    let stride = steps.div_ceil(max_samples - 1).max(1);
    let mut samples = vec![PathSample {
        time: 0.0,
        coordinates: coordinates.to_vec(),
        velocity: tangent.to_vec(),
    }];
    let mut drift: f64 = 0.0;
    let mut completed = 0usize;
    let mut termination = GeodesicTermination::Completed;
    let h = metric_derivative_step;
    for step in 0..steps {
        let attempt: Result<Vec<f64>> = (|| {
            let k1 = geodesic_rhs(&state, n, h, metric_at)?;
            let k2 = geodesic_rhs(&add_scaled(&state, &k1, 0.5 * dt), n, h, metric_at)?;
            let k3 = geodesic_rhs(&add_scaled(&state, &k2, 0.5 * dt), n, h, metric_at)?;
            let k4 = geodesic_rhs(&add_scaled(&state, &k3, dt), n, h, metric_at)?;
            Ok((0..2 * n)
                .map(|i| state[i] + dt * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0)
                .collect())
        })();
        let time = (step + 1) as f64 * dt;
        let next = match attempt {
            Ok(next) => next,
            Err(error) => {
                termination = GeodesicTermination::MetricFailure {
                    time,
                    coordinates: state[..n].to_vec(),
                    message: error.to_string(),
                };
                break;
            }
        };
        if next.iter().any(|x| !x.is_finite()) {
            termination = GeodesicTermination::NonFiniteState { time };
            break;
        }
        // Validate the metric at the accepted grid point.
        match metric_at(&next[..n]) {
            Ok(g) => {
                let eig = symmetric_eigenvalues(g.values())?
                    .into_iter()
                    .fold(f64::INFINITY, f64::min);
                min_eig = min_eig.min(eig);
                drift = drift.max((metric_norm2(&g, &next[n..]) - norm0).abs() / norm0);
            }
            Err(error) => {
                termination = GeodesicTermination::MetricFailure {
                    time,
                    coordinates: next[..n].to_vec(),
                    message: error.to_string(),
                };
                break;
            }
        }
        state = next;
        completed = step + 1;
        if completed.is_multiple_of(stride) || completed == steps {
            samples.push(PathSample {
                time,
                coordinates: state[..n].to_vec(),
                velocity: state[n..].to_vec(),
            });
        }
    }
    Ok(GeodesicPath {
        requested_time: total_time,
        achieved_time: completed as f64 * dt,
        integration_steps: steps,
        steps_completed: completed,
        metric_derivative_step: h,
        samples,
        endpoint: state[..n].to_vec(),
        endpoint_velocity: state[n..].to_vec(),
        max_norm_drift: drift,
        min_metric_eigenvalue: min_eig,
        termination,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_types::math;

    fn m2(a: f64, b: f64, c: f64) -> Result<MetricTensor> {
        MetricTensor::new(vec![vec![a, b], vec![b, c]])
    }

    // Independent closed forms (no shared code with the numerical path).
    // Sphere, metric dtheta^2 + sin^2(theta) dphi^2, coords (theta, phi): K = +1.
    fn sphere(x: &[f64]) -> Result<MetricTensor> {
        m2(1.0, 0.0, math::sin(x[0]).powi(2))
    }
    // Hyperbolic upper half plane (dx^2+dy^2)/y^2: K = -1.
    fn hyperbolic(x: &[f64]) -> Result<MetricTensor> {
        m2(1.0 / (x[1] * x[1]), 0.0, 1.0 / (x[1] * x[1]))
    }
    // Flat plane in polar coordinates: Gamma != 0, K = 0.
    fn polar(x: &[f64]) -> Result<MetricTensor> {
        m2(1.0, 0.0, x[0] * x[0])
    }

    fn k_of(field: &dyn Fn(&[f64]) -> Result<MetricTensor>, x: &[f64], step: f64) -> (f64, f64) {
        let c = curvature_at(x, step, &|p: &[f64]| field(p)).unwrap();
        let s = sectional_curvature(&c, &[1.0, 0.0], &[0.0, 1.0]).unwrap();
        (s.value, c.scalar)
    }

    #[test]
    fn sphere_is_positive_and_hyperbolic_is_negative() {
        let (k, s) = k_of(&sphere, &[0.9, 0.3], 1e-3);
        assert!((k - 1.0).abs() < 1e-5, "{k}");
        assert!((s - 2.0).abs() < 1e-5, "{s}");
        let (k, s) = k_of(&hyperbolic, &[0.4, 1.3], 1e-3);
        assert!((k + 1.0).abs() < 1e-5, "{k}");
        assert!((s + 2.0).abs() < 1e-5, "{s}");
    }

    #[test]
    fn flat_polar_chart_has_connection_but_zero_curvature() {
        let x = [1.7, 0.2];
        let jet = finite_difference_metric_jet(&x, 1e-4, &polar).unwrap();
        let gamma = levi_civita_connection(&jet).unwrap();
        // Gamma^r_{phi phi} = -r.
        assert!((gamma.coefficients[0][1][1] + 1.7).abs() < 1e-6);
        let (k, s) = k_of(&polar, &x, 1e-3);
        assert!(k.abs() < 1e-5 && s.abs() < 1e-5, "{k} {s}");
    }

    #[test]
    fn constant_metric_and_one_dimension_are_flat() {
        let c = curvature_at(&[0.3, 0.1], 1e-3, &|_: &[f64]| m2(2.0, 0.3, 1.0)).unwrap();
        assert!(c.scalar.abs() < 1e-9);
        let c1 = curvature_at(&[0.2], 1e-3, &|x: &[f64]| {
            MetricTensor::new(vec![vec![math::exp(2.0 * x[0])]])
        })
        .unwrap();
        assert!(c1.scalar.abs() < 1e-9 && c1.riemann[0][0][0][0].abs() < 1e-9);
    }

    #[test]
    fn sphere_in_equivalent_chart_agrees() {
        // u = cos(theta): metric du^2/(1-u^2) + (1-u^2) dphi^2, same sphere.
        let chart = |x: &[f64]| m2(1.0 / (1.0 - x[0] * x[0]), 0.0, 1.0 - x[0] * x[0]);
        let (k, s) = k_of(&chart, &[0.4, 0.0], 1e-3);
        assert!((k - 1.0).abs() < 1e-4 && (s - 2.0).abs() < 1e-4, "{k} {s}");
    }

    #[test]
    fn identities_hold_and_curvature_is_not_a_frozen_metric_artifact() {
        let c = curvature_at(&[0.9, 0.3], 1e-3, &|x: &[f64]| sphere(x)).unwrap();
        assert!(c.scalar > 1.9); // a frozen anchor metric would report 0
        assert!(c.antisymmetry_residual < 1e-9 && c.bianchi_residual < 1e-6);
    }

    #[test]
    fn derivative_step_refinement_converges() {
        let e1 = (k_of(&sphere, &[0.9, 0.3], 1e-2).0 - 1.0).abs();
        let e2 = (k_of(&sphere, &[0.9, 0.3], 5e-3).0 - 1.0).abs();
        assert!(e2 < e1 / 2.0, "{e1} {e2}");
    }

    #[test]
    fn sphere_geodesic_follows_great_circle_with_conserved_norm() {
        // From the equator in the theta direction: theta(t) = pi/2 + t, phi constant.
        let p = integrate_geodesic(
            &[std::f64::consts::FRAC_PI_2, 0.0],
            &[1.0, 0.0],
            0.8,
            40,
            1e-4,
            9,
            &sphere,
        )
        .unwrap();
        assert_eq!(p.termination, GeodesicTermination::Completed);
        assert!((p.endpoint[0] - (std::f64::consts::FRAC_PI_2 + 0.8)).abs() < 1e-6);
        assert!(p.max_norm_drift < 1e-8);
        assert_eq!(p.samples.len(), 9);
        assert!(p.min_metric_eigenvalue > 0.0);
    }

    #[test]
    fn metric_failure_terminates_branch_with_last_valid_state() {
        let field = |x: &[f64]| {
            if x[0] > 0.3 {
                Err(MantraError::Numerical("left domain".into()))
            } else {
                m2(1.0, 0.0, 1.0)
            }
        };
        let p = integrate_geodesic(&[0.0, 0.0], &[1.0, 0.0], 1.0, 20, 1e-4, 5, &field).unwrap();
        assert!(matches!(
            p.termination,
            GeodesicTermination::MetricFailure { .. }
        ));
        assert!(p.achieved_time < 1.0 && p.endpoint[0] <= 0.3 + 1e-9);
    }
}
