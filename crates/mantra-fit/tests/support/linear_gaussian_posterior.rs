//! The linear-Gaussian model's posterior under a proper prior (issue #304): its population
//! marginal is exact in closed form (`y_i ~ N(D_i theta, D_i Omega D_i' + s^2 I)`), so an
//! independent random-walk Metropolis on that marginal, written here from the definitions (the
//! prior included, the inverse-Wishart's log-Cholesky Jacobian `2^q prod L_jj^(q-j+2)` by hand), is
//! the reference both posterior samplers are held to. Needs `linear_gaussian` as a sibling module.

#![allow(dead_code)]

use mantra_fit::population_prior::{PopulationPriorDocument, POPULATION_PRIOR_SCHEMA};
use mantra_reference::em::LinearGaussianSubject;
use mantra_types::math;
use serde_json::json;

use super::linear_gaussian::Normals;

/// A Student's t on `A` (not Gaussian on its chart), normals elsewhere, an inverse-Wishart on Omega.
pub fn prior() -> PopulationPriorDocument {
    serde_json::from_value(json!({"schema_version": POPULATION_PRIOR_SCHEMA, "factors": [
        {"kind": "scalar", "parameter": "A", "measure": "natural",
         "family": {"kind": "student_t", "nu": 4.0, "location": 8.0, "dispersion": {"scale": 3.0}}},
        {"kind": "scalar", "parameter": "B", "measure": "natural",
         "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": 2.0}}},
        {"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "natural",
         "family": {"kind": "lognormal", "mu": -1.0, "sigma": 1.0}},
        {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_A", "ETA_B"],
         "input": {"convention": "mode", "matrix": [[1.0, 0.0], [0.0, 0.05]], "df": 5.0}}
    ]}))
    .unwrap()
}

/// `-ln p(c | y)` up to a constant for `c = [A, B, ln s, ln L00, L10, ln L11]`: the exact
/// marginal likelihood of the linear-Gaussian model and the test's prior, by hand.
pub fn marginal_potential(c: &[f64], subjects: &[LinearGaussianSubject]) -> f64 {
    let (a, b, s) = (c[0], c[1], math::exp(c[2]));
    let l = [[math::exp(c[3]), 0.0], [c[4], math::exp(c[5])]];
    let omega = [
        [l[0][0] * l[0][0], l[0][0] * l[1][0]],
        [l[0][0] * l[1][0], l[1][0] * l[1][0] + l[1][1] * l[1][1]],
    ];
    let mut u = 0.0;
    for subject in subjects {
        let d = &subject.design;
        let m = d.len();
        let v: Vec<Vec<f64>> = (0..m)
            .map(|i| {
                (0..m)
                    .map(|j| {
                        let mut x = 0.0;
                        for p in 0..2 {
                            for q in 0..2 {
                                x += d[i][p] * omega[p][q] * d[j][q];
                            }
                        }
                        if i == j {
                            x += s * s;
                        }
                        x
                    })
                    .collect()
            })
            .collect();
        let Ok(factor) = mantra_model::cholesky(&v) else {
            return f64::INFINITY;
        };
        let r: Vec<f64> = (0..m)
            .map(|i| subject.y[i] - d[i][0] * a - d[i][1] * b)
            .collect();
        let mut x = vec![0.0; m];
        for i in 0..m {
            let t: f64 = (0..i).map(|k| factor[i][k] * x[k]).sum();
            x[i] = (r[i] - t) / factor[i][i];
        }
        u += (0..m).map(|i| math::ln(factor[i][i])).sum::<f64>()
            + 0.5 * x.iter().map(|v| v * v).sum::<f64>();
    }
    // A ~ t_4(8, 3), B ~ N(0, 2^2), SIGMA_ADD ~ lognormal(-1, 1) (natural: normal on ln s),
    // Omega ~ IW(5, Psi = (5 + 2 + 1) diag(1, 0.05)) natural, with the chart's Jacobian.
    let t = (a - 8.0) / 3.0;
    u += 2.5 * math::ln(1.0 + t * t / 4.0) + b * b / 8.0 + (c[2] + 1.0).powi(2) / 2.0;
    let det = omega[0][0] * omega[1][1] - omega[0][1] * omega[0][1];
    let trace = 8.0 * omega[1][1] / det + 0.4 * omega[0][0] / det;
    u + 4.0 * math::ln(det) + 0.5 * trace - (3.0 * c[3] + 2.0 * c[5])
}

/// Adaptive random-walk Metropolis on the marginal: a diagonal pilot, then the pilot's covariance
/// scaled by `2.38^2 / 6`, one chain per stream, near the posterior.
pub fn marginal_random_walk(
    subjects: &[LinearGaussianSubject],
    chains: usize,
) -> Vec<Vec<Vec<f64>>> {
    let start = [9.7, 0.47, -1.27, 0.12, 0.0, -1.64];
    (0..chains)
        .map(|k| {
            let mut normals = Normals(1000 + k as u64);
            let mut c = start.to_vec();
            c[0] += 0.05 * k as f64;
            let mut u = marginal_potential(&c, subjects);
            let mut pilot = Vec::new();
            let mut factor: Option<Vec<Vec<f64>>> = None;
            let mut kept = Vec::new();
            for iteration in 0..140_000 {
                let xi: Vec<f64> = (0..6).map(|_| normals.next()).collect();
                let step: Vec<f64> = match &factor {
                    None => xi.iter().map(|x| 0.02 * x).collect(),
                    Some(l) => (0..6)
                        .map(|i| (0..=i).map(|j| l[i][j] * xi[j]).sum::<f64>() * 2.38 / 6f64.sqrt())
                        .collect(),
                };
                let candidate: Vec<f64> = c.iter().zip(&step).map(|(a, b)| a + b).collect();
                let value = marginal_potential(&candidate, subjects);
                if math::ln(normals.uniform()) < u - value {
                    c = candidate;
                    u = value;
                }
                if iteration < 20_000 {
                    pilot.push(c.clone());
                } else if iteration == 20_000 {
                    let n = pilot.len() as f64;
                    let mean: Vec<f64> = (0..6)
                        .map(|i| pilot.iter().map(|p| p[i]).sum::<f64>() / n)
                        .collect();
                    let covariance: Vec<Vec<f64>> = (0..6)
                        .map(|i| {
                            (0..6)
                                .map(|j| {
                                    pilot
                                        .iter()
                                        .map(|p| (p[i] - mean[i]) * (p[j] - mean[j]))
                                        .sum::<f64>()
                                        / (n - 1.0)
                                })
                                .collect()
                        })
                        .collect();
                    factor = Some(mantra_model::cholesky(&covariance).unwrap());
                } else if iteration >= 40_000 {
                    kept.push(c.clone());
                }
            }
            kept
        })
        .collect()
}
