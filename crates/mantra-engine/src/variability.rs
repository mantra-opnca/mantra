//! Bounded parameter variability, conventional vs. geometry-first CV% reporting,
//! and transformation-invariant SHASH manifold diagnostics.
//!
//! # Scientific Foundations
//!
//! In pharmacometrics, between-subject variability (IIV) magnitude is conventionally
//! reported as CV% ($100 \times \sqrt{e^{\omega^2} - 1} \approx 100 \times \omega$ for log-normal parameters).
//!
//! For bounded parameters $P \in (L, U)$ (e.g. bioavailability $F \in (0, 1)$, receptor occupancy,
//! or bounded clearance/volume via [`ParameterDomain::Bounded`]), the natural-scale variance
//! $\mathrm{Var}(P)$ depends strongly on the typical value $P_{\mathrm{pop}}$, compressing to zero
//! near boundaries $L$ and $U$. Delta-method approximations break down for moderate-to-large $\omega$
//! and fail to capture boundary-induced skewness.
//!
//! Following Prybylski (2024) (*Clinical Pharmacokinetics*, doi:10.1007/s40262-023-01343-2; `pmxcv`),
//! this module provides:
//! 1. **Integration-based CV%**: exact natural-scale moments evaluated via Gauss-Hermite quadrature.
//! 2. **Delta-method CV%**: local mode-linearized approximation.
//! 3. **Intrinsic Riemannian Dispersion**: $\sigma_g = \omega$, the chart-invariant geodesic standard
//!    deviation on the parameter manifold.
//! 4. **IOV Variance Decomposition**: additive chart composition $\theta_{i,j} = \theta_{\mathrm{pop}} + \eta_i + \kappa_{i,j}$
//!    guaranteeing boundary preservation with exact law-of-total-variance decomposition.
//! 5. **Transformation-Invariant SHASH Diagnostics** (Jones & Pewsey 2009): Sinh-Arcsinh latent manifold
//!    deformation diagnostics $(\epsilon, \delta)$ and deviance testing against Gaussianity.

use mantra_model::ParameterDomain;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Pre-computed or dynamically generated Gauss-Hermite quadrature rule for standard normal integrals:
/// $$\int_{-\infty}^{\infty} f(z) \frac{1}{\sqrt{2\pi}} e^{-z^2/2} \, dz \approx \sum_{k=0}^{m-1} w_k f(z_k)$$
/// where $\sum_{k=0}^{m-1} w_k = 1.0$.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussHermiteRule {
    pub nodes: Vec<f64>,
    pub weights: Vec<f64>,
}

impl GaussHermiteRule {
    /// Constructs an order-$m$ Gauss-Hermite rule using the Golub-Welsch algorithm.
    #[allow(clippy::needless_range_loop)]
    pub fn new(order: usize) -> Self {
        if order == 0 {
            return Self {
                nodes: vec![0.0],
                weights: vec![1.0],
            };
        }

        // Hermite polynomial Jacobi matrix:
        // alpha_k = 0 for all k, beta_k = sqrt(k / 2) for k = 1..m-1.
        let mut d = vec![0.0; order];
        let mut e = vec![0.0; order];
        for k in 1..order {
            e[k] = ((k as f64) / 2.0).sqrt();
        }

        // Eigenvector matrix initialized to identity
        let mut z = vec![vec![0.0; order]; order];
        for i in 0..order {
            z[i][i] = 1.0;
        }

        // Symmetric tridiagonal QL algorithm with implicit shifts
        tql2(&mut d, &mut e, &mut z);

        // Sort eigenvalues and corresponding eigenvectors
        let mut order_indices: Vec<usize> = (0..order).collect();
        order_indices.sort_by(|&a, &b| d[a].partial_cmp(&d[b]).unwrap());

        let mut nodes = Vec::with_capacity(order);
        let mut weights = Vec::with_capacity(order);

        // Standard normal transformation: z_k = sqrt(2) * x_k, w_k = v_{k,0}^2
        let sqrt2 = std::f64::consts::SQRT_2;
        for &idx in &order_indices {
            nodes.push(sqrt2 * d[idx]);
            let w = z[0][idx] * z[0][idx];
            weights.push(w);
        }

        Self { nodes, weights }
    }

    /// Evaluates 1D integral $\mathbb{E}[f(Z)]$ where $Z \sim \mathcal{N}(0, 1)$.
    pub fn integrate<F: Fn(f64) -> f64>(&self, f: F) -> f64 {
        let mut sum = 0.0;
        for (node, weight) in self.nodes.iter().zip(&self.weights) {
            sum += weight * f(*node);
        }
        sum
    }

    /// Evaluates 2D integral $\mathbb{E}[f(Z_1, Z_2)]$ where $Z_1, Z_2 \stackrel{\mathrm{iid}}{\sim} \mathcal{N}(0, 1)$.
    pub fn integrate_2d<F: Fn(f64, f64) -> f64>(&self, f: F) -> f64 {
        let mut sum = 0.0;
        for (node1, weight1) in self.nodes.iter().zip(&self.weights) {
            for (node2, weight2) in self.nodes.iter().zip(&self.weights) {
                sum += weight1 * weight2 * f(*node1, *node2);
            }
        }
        sum
    }
}

/// Symmetric tridiagonal QL algorithm for computing eigenvalues and eigenvectors (Golub-Welsch).
#[allow(clippy::needless_range_loop)]
fn tql2(d: &mut [f64], e: &mut [f64], z: &mut [Vec<f64>]) {
    let n = d.len();
    if n <= 1 {
        return;
    }

    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() + dd == dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            if iter >= 60 {
                break;
            }
            iter += 1;

            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = (g * g + 1.0).sqrt();
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r.abs() } else { -r.abs() });

            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;

            for i in (l..m).rev() {
                let mut f = s * e[i];
                let b = c * e[i];
                r = (f * f + g * g).sqrt();
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;

                for k in 0..n {
                    f = z[k][i + 1];
                    z[k][i + 1] = s * z[k][i] + c * f;
                    z[k][i] = c * z[k][i] - s * f;
                }
            }
            if r == 0.0 && l < n - 1 {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
}

/// Declares provenance for a parameter variability report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VariabilityProvenance {
    pub chart: String,
    pub quadrature_method: String,
    pub quadrature_nodes: usize,
    pub literature_reference: String,
}

/// Comprehensive variability diagnostic for an individual random effect and its associated structural parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterVariabilityDiagnostic {
    pub parameter_id: String,
    pub eta_id: String,
    pub domain: ParameterDomain,
    pub typical_value: f64,
    pub omega: f64,
    pub intrinsic_riemannian_dispersion: f64,
    pub conventional_integration_cv_percent: f64,
    pub conventional_delta_cv_percent: f64,
    pub natural_mean: f64,
    pub natural_variance: f64,
    pub natural_standard_deviation: f64,
    pub provenance: VariabilityProvenance,
}

/// Computes parameter variability metrics (conventional integration-based CV%, delta-method CV%,
/// and intrinsic Riemannian dispersion) for a declared parameter domain.
pub fn compute_parameter_variability(
    parameter_id: &str,
    eta_id: &str,
    domain: &ParameterDomain,
    typical_value: f64,
    omega: f64,
    quadrature_order: usize,
) -> Result<ParameterVariabilityDiagnostic> {
    domain.validate_value(typical_value)?;
    if !omega.is_finite() || omega < 0.0 {
        return Err(MantraError::Validation(
            "omega variance parameter must be non-negative and finite".into(),
        ));
    }

    let rule = GaussHermiteRule::new(quadrature_order.max(16));
    let typical_coordinate = domain.to_coordinate(typical_value)?;

    // 1. Integration-based moments via Gauss-Hermite quadrature (Prybylski 2024 pmxcv)
    let mean = rule.integrate(|z| {
        let coord = typical_coordinate + omega * z;
        domain.from_coordinate(coord).unwrap_or(typical_value)
    });

    let mean_sq = rule.integrate(|z| {
        let coord = typical_coordinate + omega * z;
        let p = domain.from_coordinate(coord).unwrap_or(typical_value);
        p * p
    });

    let variance = (mean_sq - mean * mean).max(0.0);
    let standard_deviation = variance.sqrt();
    let conventional_integration_cv_percent = if mean > 1e-12 {
        100.0 * (standard_deviation / mean)
    } else {
        0.0
    };

    // 2. Linearized delta-method CV% at typical value
    let (d1, _, _, _) = domain.coordinate_derivatives(typical_value);
    let conventional_delta_cv_percent = if typical_value.abs() > 1e-12 {
        100.0 * (d1.abs() * omega / typical_value.abs())
    } else {
        0.0
    };

    // 3. Intrinsic Riemannian dispersion (scale- and transformation-invariant)
    let intrinsic_riemannian_dispersion = omega;

    let chart_name = match domain {
        ParameterDomain::Real => "identity_euclidean",
        ParameterDomain::Positive => "log_positive",
        ParameterDomain::Bounded { .. } => "scaled_logit",
        ParameterDomain::Nonnegative => "nonnegative",
    };

    let provenance = VariabilityProvenance {
        chart: chart_name.into(),
        quadrature_method: "Gauss-Hermite (Golub-Welsch)".into(),
        quadrature_nodes: rule.nodes.len(),
        literature_reference: "Prybylski (2024) Clin Pharmacokinet, doi:10.1007/s40262-023-01343-2"
            .into(),
    };

    Ok(ParameterVariabilityDiagnostic {
        parameter_id: parameter_id.into(),
        eta_id: eta_id.into(),
        domain: *domain,
        typical_value,
        omega,
        intrinsic_riemannian_dispersion,
        conventional_integration_cv_percent,
        conventional_delta_cv_percent,
        natural_mean: mean,
        natural_variance: variance,
        natural_standard_deviation: standard_deviation,
        provenance,
    })
}

/// Variance decomposition report for Inter-Occasion Variability (IOV) composing with IIV.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IovVarianceDecomposition {
    pub parameter_id: String,
    pub domain: ParameterDomain,
    pub typical_value: f64,
    pub omega_iiv: f64,
    pub pi_iov: f64,
    pub total_intrinsic_dispersion: f64,
    pub total_natural_variance: f64,
    pub iiv_natural_variance: f64,
    pub iov_natural_variance: f64,
    pub iiv_variance_fraction: f64,
    pub iov_variance_fraction: f64,
    pub total_integration_cv_percent: f64,
}

/// Computes IOV variance decomposition under bounded/unbounded charts via 2D Gauss-Hermite integration.
pub fn compute_iov_variance_decomposition(
    parameter_id: &str,
    domain: &ParameterDomain,
    typical_value: f64,
    omega_iiv: f64,
    pi_iov: f64,
    quadrature_order: usize,
) -> Result<IovVarianceDecomposition> {
    domain.validate_value(typical_value)?;
    if omega_iiv < 0.0 || pi_iov < 0.0 {
        return Err(MantraError::Validation(
            "IIV and IOV standard deviations must be non-negative".into(),
        ));
    }

    let rule = GaussHermiteRule::new(quadrature_order.max(16));
    let typical_coordinate = domain.to_coordinate(typical_value)?;

    // Evaluation map P(z_eta, z_kappa)
    let p_map = |z_eta: f64, z_kappa: f64| {
        let coord = typical_coordinate + omega_iiv * z_eta + pi_iov * z_kappa;
        domain.from_coordinate(coord).unwrap_or(typical_value)
    };

    // Overall mean and mean square
    let total_mean = rule.integrate_2d(p_map);
    let total_mean_sq = rule.integrate_2d(|z1, z2| {
        let p = p_map(z1, z2);
        p * p
    });
    let total_natural_variance = (total_mean_sq - total_mean * total_mean).max(0.0);

    // Law of total variance: Var(P) = Var_eta( E_kappa[P|eta] ) + E_eta[ Var_kappa(P|eta) ]
    let mut cond_means = Vec::with_capacity(rule.nodes.len());
    for &z_eta in &rule.nodes {
        let mut cond_mean = 0.0;
        for (&z_kappa, &w_kappa) in rule.nodes.iter().zip(&rule.weights) {
            cond_mean += w_kappa * p_map(z_eta, z_kappa);
        }
        cond_means.push(cond_mean);
    }

    // Var_eta( E_kappa[P|eta] )
    let mut cond_mean_sq = 0.0;
    for (cm, &w_eta) in cond_means.iter().zip(&rule.weights) {
        cond_mean_sq += w_eta * cm * cm;
    }
    let iiv_natural_variance = (cond_mean_sq - total_mean * total_mean).max(0.0);
    let iov_natural_variance = (total_natural_variance - iiv_natural_variance).max(0.0);

    let (iiv_variance_fraction, iov_variance_fraction) = if total_natural_variance > 1e-12 {
        (
            (iiv_natural_variance / total_natural_variance).clamp(0.0, 1.0),
            (iov_natural_variance / total_natural_variance).clamp(0.0, 1.0),
        )
    } else {
        (1.0, 0.0)
    };

    let total_sd = total_natural_variance.sqrt();
    let total_integration_cv_percent = if total_mean > 1e-12 {
        100.0 * (total_sd / total_mean)
    } else {
        0.0
    };

    let total_intrinsic_dispersion = (omega_iiv * omega_iiv + pi_iov * pi_iov).sqrt();

    Ok(IovVarianceDecomposition {
        parameter_id: parameter_id.into(),
        domain: *domain,
        typical_value,
        omega_iiv,
        pi_iov,
        total_intrinsic_dispersion,
        total_natural_variance,
        iiv_natural_variance,
        iov_natural_variance,
        iiv_variance_fraction,
        iov_variance_fraction,
        total_integration_cv_percent,
    })
}

/// Sinh-Arcsinh (SHASH) latent manifold deformation diagnostic for empirical Bayes estimates (EBEs).
///
/// Under the Jones & Pewsey (2009) formulation:
/// $$z_i = \sinh\left(\delta \operatorname{arcsinh}(r_i) - \epsilon\right)$$
/// where $r_i = (\hat{\eta}_i - \bar{\eta}) / s$ are standardized EBEs.
/// - $\epsilon$: measures directional asymmetry / skewness.
/// - $\delta$: measures tail heaviness / kurtosis ($\delta < 1$ heavy tails, $\delta > 1$ light tails, $\delta = 1$ Gaussian).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShashEbeDiagnostic {
    pub eta_id: String,
    pub subject_count: usize,
    pub sample_mean: f64,
    pub sample_sd: f64,
    pub sample_skewness: f64,
    pub sample_excess_kurtosis: f64,
    pub shash_epsilon: f64,
    pub shash_delta: f64,
    pub gaussian_nll: f64,
    pub shash_nll: f64,
    pub deviance: f64,
    pub p_value: f64,
    pub diagnostic_classification: String,
}

/// Evaluates empirical moments, fits SHASH parameters, and performs deviance test against Gaussianity.
pub fn evaluate_shash_diagnostics(eta_id: &str, etas: &[f64]) -> Result<ShashEbeDiagnostic> {
    let n = etas.len();
    if n < 3 {
        return Err(MantraError::Validation(
            "at least 3 subject EBEs are required to evaluate distribution diagnostics".into(),
        ));
    }

    let n_f = n as f64;
    let mean = etas.iter().sum::<f64>() / n_f;

    let var = if n > 1 {
        etas.iter().map(|&e| (e - mean).powi(2)).sum::<f64>() / (n_f - 1.0)
    } else {
        0.0
    };
    let sd = var.sqrt().max(1e-12);

    let mut m3 = 0.0;
    let mut m4 = 0.0;
    for &e in etas {
        let diff = e - mean;
        m3 += diff.powi(3);
        m4 += diff.powi(4);
    }
    m3 /= n_f;
    m4 /= n_f;

    let sample_skewness = m3 / sd.powi(3);
    let sample_excess_kurtosis = (m4 / sd.powi(4)) - 3.0;

    // Gaussian NLL
    let gaussian_nll = 0.5 * n_f * (2.0 * std::f64::consts::PI).ln() + n_f * sd.ln() + 0.5 * n_f;

    // Optimize (mu, sigma, epsilon, delta) to minimize SHASH NLL
    let shash_obj = |p: &[f64; 4]| -> f64 {
        let mu = p[0];
        let sigma = p[1];
        let eps = p[2];
        let del = p[3];
        if sigma <= 1e-6 || del <= 1e-4 {
            return 1e12;
        }
        let mut sum_terms = 0.0;
        for &e in etas {
            let r = (e - mu) / sigma;
            let asinh_r = r.asinh();
            let zi = (del * asinh_r - eps).sinh();
            let log_c = (1.0 + zi * zi).sqrt().ln();
            let log_denom = (1.0 + r * r).sqrt().ln();
            let log_jac = del.ln() + log_c - log_denom - sigma.ln();
            let log_phi = -0.5 * (2.0 * std::f64::consts::PI).ln() - 0.5 * zi * zi;
            sum_terms += log_phi + log_jac;
        }
        -sum_terms
    };

    // 4D Nelder-Mead simplex optimization around (mean, sd, 0.0, 1.0)
    let x0 = [mean, sd, 0.0, 1.0];
    let (best_p, shash_nll) = optimize_shash_4d(shash_obj, x0);
    let best_eps = best_p[2];
    let best_del = best_p[3];

    // Deviance statistic: D = 2 * (NLL_Gaussian - NLL_SHASH)
    let deviance = (2.0 * (gaussian_nll - shash_nll)).max(0.0);

    // p-value under Chi-square with 2 degrees of freedom: P(Chi^2_2 >= D) = exp(-D / 2)
    let p_value = (-0.5 * deviance).exp().clamp(0.0, 1.0);

    let diagnostic_classification = if p_value > 0.05 {
        "Gaussian consistent (no significant latent skewness or tail departure)".into()
    } else if best_eps.abs() > 0.25 && (best_del - 1.0).abs() < 0.25 {
        if best_eps > 0.0 {
            format!("Significant positive skewness (epsilon={best_eps:.2}) - consider asymmetric link or covariate omission")
        } else {
            format!("Significant negative skewness (epsilon={best_eps:.2}) - consider asymmetric link or covariate omission")
        }
    } else if best_del < 0.8 {
        format!("Significant heavy tails / outlier concentration (delta={best_del:.2}, deviance={deviance:.1})")
    } else if best_del > 1.25 {
        format!("Significant light tails / bounded concentration (delta={best_del:.2}, deviance={deviance:.1})")
    } else {
        format!(
            "Significant latent non-Gaussian deformation (deviance={deviance:.1}, p={p_value:.2e})"
        )
    };

    Ok(ShashEbeDiagnostic {
        eta_id: eta_id.into(),
        subject_count: n,
        sample_mean: mean,
        sample_sd: sd,
        sample_skewness,
        sample_excess_kurtosis,
        shash_epsilon: best_eps,
        shash_delta: best_del,
        gaussian_nll,
        shash_nll,
        deviance,
        p_value,
        diagnostic_classification,
    })
}

/// Robust 4D Nelder-Mead simplex search for SHASH parameters (mu, sigma, epsilon, delta).
#[allow(clippy::needless_range_loop)]
fn optimize_shash_4d<F: Fn(&[f64; 4]) -> f64>(f: F, x0: [f64; 4]) -> ([f64; 4], f64) {
    let mut simplex = Vec::with_capacity(5);
    simplex.push(x0);
    let deltas = [
        [0.2 * x0[1], 0.0, 0.0, 0.0],
        [0.0, 0.2 * x0[1], 0.0, 0.0],
        [0.0, 0.0, 0.3, 0.0],
        [0.0, 0.0, 0.0, 0.3],
    ];
    for d in &deltas {
        let mut pt = x0;
        for i in 0..4 {
            pt[i] += d[i];
        }
        if pt[1] < 1e-4 {
            pt[1] = 1e-4;
        }
        if pt[3] < 1e-4 {
            pt[3] = 1e-4;
        }
        simplex.push(pt);
    }
    let mut values: Vec<f64> = simplex.iter().map(&f).collect();

    const MAX_ITER: usize = 350;
    for _ in 0..MAX_ITER {
        let mut idx = [0, 1, 2, 3, 4];
        idx.sort_by(|&a, &b| values[a].partial_cmp(&values[b]).unwrap());
        let sorted_simplex: Vec<[f64; 4]> = idx.iter().map(|&i| simplex[i]).collect();
        let sorted_values: Vec<f64> = idx.iter().map(|&i| values[i]).collect();
        simplex = sorted_simplex;
        values = sorted_values;

        if (values[4] - values[0]).abs() < 1e-6 {
            break;
        }

        // Centroid of best 4 points
        let mut c = [0.0; 4];
        for i in 0..4 {
            for j in 0..4 {
                c[j] += simplex[i][j];
            }
        }
        for j in 0..4 {
            c[j] /= 4.0;
        }

        // Reflection
        let mut xr = [0.0; 4];
        for j in 0..4 {
            xr[j] = c[j] + 1.0 * (c[j] - simplex[4][j]);
        }
        if xr[1] < 1e-4 {
            xr[1] = 1e-4;
        }
        if xr[3] < 1e-4 {
            xr[3] = 1e-4;
        }
        let vr = f(&xr);

        if vr < values[3] && vr >= values[0] {
            simplex[4] = xr;
            values[4] = vr;
            continue;
        }

        if vr < values[0] {
            // Expansion
            let mut xe = [0.0; 4];
            for j in 0..4 {
                xe[j] = c[j] + 2.0 * (xr[j] - c[j]);
            }
            if xe[1] < 1e-4 {
                xe[1] = 1e-4;
            }
            if xe[3] < 1e-4 {
                xe[3] = 1e-4;
            }
            let ve = f(&xe);
            if ve < vr {
                simplex[4] = xe;
                values[4] = ve;
            } else {
                simplex[4] = xr;
                values[4] = vr;
            }
            continue;
        }

        // Contraction
        let mut xc = [0.0; 4];
        for j in 0..4 {
            xc[j] = c[j] + 0.5 * (simplex[4][j] - c[j]);
        }
        if xc[1] < 1e-4 {
            xc[1] = 1e-4;
        }
        if xc[3] < 1e-4 {
            xc[3] = 1e-4;
        }
        let vc = f(&xc);
        if vc < values[4] {
            simplex[4] = xc;
            values[4] = vc;
            continue;
        }

        // Shrink
        for i in 1..5 {
            for j in 0..4 {
                simplex[i][j] = 0.5 * (simplex[0][j] + simplex[i][j]);
            }
            if simplex[i][1] < 1e-4 {
                simplex[i][1] = 1e-4;
            }
            if simplex[i][3] < 1e-4 {
                simplex[i][3] = 1e-4;
            }
            values[i] = f(&simplex[i]);
        }
    }

    let mut idx = [0, 1, 2, 3, 4];
    idx.sort_by(|&a, &b| values[a].partial_cmp(&values[b]).unwrap());
    (simplex[idx[0]], values[idx[0]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gauss_hermite_moments() {
        let rule = GaussHermiteRule::new(32);
        let m0 = rule.integrate(|_| 1.0);
        assert!((m0 - 1.0).abs() < 1e-12, "0th moment must be 1.0");

        let m1 = rule.integrate(|z| z);
        assert!(m1.abs() < 1e-12, "1st moment must be 0.0");

        let m2 = rule.integrate(|z| z * z);
        assert!((m2 - 1.0).abs() < 1e-12, "2nd moment must be 1.0");

        let m4 = rule.integrate(|z| z.powi(4));
        assert!((m4 - 3.0).abs() < 1e-10, "4th moment must be 3.0");
    }

    #[test]
    fn test_lognormal_variability() {
        let domain = ParameterDomain::Positive;
        let diag = compute_parameter_variability("CL", "ETA_CL", &domain, 10.0, 0.3, 32).unwrap();
        // For log-normal: CV_exact = 100 * sqrt(exp(omega^2) - 1)
        let expected_cv = 100.0 * (0.3_f64.powi(2).exp() - 1.0).sqrt();
        assert!((diag.conventional_integration_cv_percent - expected_cv).abs() < 1e-4);
        assert_eq!(diag.intrinsic_riemannian_dispersion, 0.3);
    }

    #[test]
    fn test_bounded_variability_boundary_compression() {
        let domain = ParameterDomain::Bounded {
            lower: 0.0,
            upper: 1.0,
        };
        let diag_mid = compute_parameter_variability("F", "ETA_F", &domain, 0.5, 0.5, 32).unwrap();
        let diag_near_upper =
            compute_parameter_variability("F", "ETA_F", &domain, 0.95, 0.5, 32).unwrap();

        // Near boundary, natural CV% and variance must compress smoothly
        assert!(diag_near_upper.natural_standard_deviation < diag_mid.natural_standard_deviation);
        // Intrinsic dispersion remains constant
        assert_eq!(diag_mid.intrinsic_riemannian_dispersion, 0.5);
        assert_eq!(diag_near_upper.intrinsic_riemannian_dispersion, 0.5);
    }

    #[test]
    fn test_shash_detection() {
        // Gaussian sample: deviance should be small, p-value > 0.05
        let gaussian_etas = vec![-1.4, -0.9, -0.6, -0.3, -0.1, 0.0, 0.2, 0.4, 0.7, 1.1, 1.5];
        let diag_g = evaluate_shash_diagnostics("ETA_CL", &gaussian_etas).unwrap();
        assert!(diag_g.deviance < 6.0);

        // Skewed sample: all positive tail
        let skewed_etas = vec![
            -0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.2, 0.6, 1.2, 2.0, 3.2, 4.5,
        ];
        let diag_s = evaluate_shash_diagnostics("ETA_V", &skewed_etas).unwrap();
        assert!(diag_s.sample_skewness > 1.0);
        assert!(diag_s.shash_epsilon > 0.0);
    }
}
