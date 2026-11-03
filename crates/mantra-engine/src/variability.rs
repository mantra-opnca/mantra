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
//!    deformation diagnostics $(\epsilon, \delta)$ with a nuisance-adjusted Rao score gate and
//!    exact-derivative chart-respecting likelihood-ratio fit.
use mantra_types::math;

use mantra_model::{DualNumber, HigherOrderDual, ParameterDomain, RandomEffectTransform};
use mantra_types::{MantraError, Result, SemanticId};
use nalgebra::{SMatrix, SVector};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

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
    // A moment that overflows at a large Omega is not finite, which JSON writes as `null`: read
    // back as `NaN`, so a fit result carrying it round-trips (found under issue #225).
    #[serde(deserialize_with = "crate::diagnostics::number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub intrinsic_riemannian_dispersion: f64,
    #[serde(deserialize_with = "crate::diagnostics::number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub conventional_integration_cv_percent: f64,
    #[serde(deserialize_with = "crate::diagnostics::number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub conventional_delta_cv_percent: f64,
    #[serde(deserialize_with = "crate::diagnostics::number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub natural_mean: f64,
    #[serde(deserialize_with = "crate::diagnostics::number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub natural_variance: f64,
    #[serde(deserialize_with = "crate::diagnostics::number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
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
    declared_transform: Option<(&RandomEffectTransform, &BTreeMap<SemanticId, f64>)>,
) -> Result<ParameterVariabilityDiagnostic> {
    domain.validate_value(typical_value)?;
    if !omega.is_finite() || omega < 0.0 {
        return Err(MantraError::Validation(
            "omega variance parameter must be non-negative and finite".into(),
        ));
    }

    let rule = GaussHermiteRule::new(quadrature_order.max(16));
    let typical_coordinate = domain.to_coordinate(typical_value)?;

    // The raw latent bound to this eta has covariance `omega^2` (Omega's meaning is unchanged by
    // a declared transform, per docs/model-ir.md); a declared transform maps that raw latent
    // (`omega * z`, not `z` itself, and not `omega * transform(z)`) onto the value that actually
    // enters the individual-parameter expression. Falls back to the identity map (`omega * z`)
    // for every model without a declared transform on this effect — a provable bitwise no-op for
    // every pre-existing caller.
    let transformed_latent = |z: f64| -> f64 {
        let raw = omega * z;
        match declared_transform {
            Some((transform, fixed)) => {
                mantra_model::evaluate_random_effect_transform_value(transform, fixed, raw)
                    .unwrap_or(raw)
            }
            None => raw,
        }
    };

    // 1. Integration-based moments via Gauss-Hermite quadrature (Prybylski 2024 pmxcv)
    let mean = rule.integrate(|z| {
        let coord = typical_coordinate + transformed_latent(z);
        domain.from_coordinate(coord).unwrap_or(typical_value)
    });

    let mean_sq = rule.integrate(|z| {
        let coord = typical_coordinate + transformed_latent(z);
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

    // 2. Linearized delta-method CV% at typical value. The declared transform's local slope at
    // the raw latent's mode (z=0) replaces plain `omega` as the effective raw-coordinate
    // sensitivity to z when one is declared -- a central finite difference, not a chain-rule
    // dual-number derivative, since this whole statistic is already documented as a linearized
    // approximation (unlike `conventional_integration_cv_percent` above, which is exact).
    const DELTA_METHOD_STEP: f64 = 1e-6;
    let effective_omega = if declared_transform.is_some() {
        (transformed_latent(DELTA_METHOD_STEP) - transformed_latent(-DELTA_METHOD_STEP))
            / (2.0 * DELTA_METHOD_STEP)
    } else {
        omega
    };
    let (d1, _, _, _) = domain.coordinate_derivatives(typical_value);
    let conventional_delta_cv_percent = if typical_value.abs() > 1e-12 {
        100.0 * (d1.abs() * effective_omega.abs() / typical_value.abs())
    } else {
        0.0
    };

    // 3. Intrinsic Riemannian dispersion (scale- and transformation-invariant)
    let intrinsic_riemannian_dispersion = omega;

    let provenance = VariabilityProvenance {
        chart: domain.chart_name().into(),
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ShashDecisionTest {
    RaoScore,
    LikelihoodRatioAfterScoreGate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ShashOptimizationStatus {
    ScoreScreenedGaussian,
    TrustRegionNewtonConverged,
}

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
    /// The fitted SHASH location `mu` and scale `sigma` (`r = (eta - mu) / sigma`), where the
    /// SHASH fit ran (the score gate rejected the Gaussian null); absent where it was screened.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_location: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_scale: Option<f64>,
    pub gaussian_nll: f64,
    pub shash_nll: f64,
    /// Rao score statistic in the nuisance-adjusted $(\epsilon, \tau=\log\delta)$ block.
    pub score_statistic: f64,
    /// Upper-tail probability under the declared asymptotic $\chi^2_2$ score reference law.
    pub score_p_value: f64,
    /// Whether the score gate rejected the Gaussian null and triggered SHASH optimization.
    pub score_rejects_gaussian: bool,
    pub deviance: f64,
    /// Upper-tail probability under the declared asymptotic $\chi^2_2$ LRT reference law.
    pub p_value: f64,
    /// Test used for the reported diagnostic classification.
    pub decision_test: ShashDecisionTest,
    pub optimization_status: ShashOptimizationStatus,
    pub optimizer_iterations: usize,
    pub optimizer_evaluations: usize,
    /// Infinity norm of the exact chart gradient after each accepted Newton iterate.
    pub accepted_gradient_norms: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epsilon_standard_error: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_standard_error: Option<f64>,
    pub diagnostic_classification: String,
}

const SHASH_SCORE_THRESHOLD_95: f64 = 5.991_464_547_107_979;
// Per-observation nuisance-adjusted expected information at the Gaussian null. These constants
// are Gaussian expectations of the closed-form SHASH scores; the independent reference path
// recomputes the expectations by composite Simpson integration rather than sharing these values.
const SHASH_EFFICIENT_INFORMATION_EPSILON: f64 = 0.509_566_751_874_279;
const SHASH_EFFICIENT_INFORMATION_TAU: f64 = 0.226_655_521_746_538;

fn shash_score_at_gaussian_null(etas: &[f64], mean: f64, mle_sd: f64) -> (f64, f64, f64) {
    let mut score_epsilon = 0.0;
    let mut score_tau = 0.0;
    for &eta in etas {
        let r = (eta - mean) / mle_sd;
        let root = (1.0 + r * r).sqrt();
        let epsilon_contribution = r.powi(3) / root;
        score_epsilon += epsilon_contribution;
        score_tau += 1.0 - math::asinh(r) * epsilon_contribution;
    }
    let n = etas.len() as f64;
    let statistic = score_epsilon.powi(2) / (n * SHASH_EFFICIENT_INFORMATION_EPSILON)
        + score_tau.powi(2) / (n * SHASH_EFFICIENT_INFORMATION_TAU);
    (score_epsilon, score_tau, statistic.max(0.0))
}

fn dual_variable(value: f64, index: usize) -> HigherOrderDual {
    let mut variable = HigherOrderDual::constant_through_order(value, 4, 2);
    variable.d1[index] = 1.0;
    variable
}

fn dual_sinh(value: HigherOrderDual) -> HigherOrderDual {
    let negative = value.scale(-1.0);
    value
        .exp_owned()
        .subtract_owned(&negative.exp_owned())
        .scale_owned(0.5)
}

fn dual_cosh(value: HigherOrderDual) -> HigherOrderDual {
    let negative = value.scale(-1.0);
    value
        .exp_owned()
        .add_owned(&negative.exp_owned())
        .scale_owned(0.5)
}

fn dual_asinh(value: HigherOrderDual) -> Result<HigherOrderDual> {
    let one = HigherOrderDual::constant_through_order(1.0, 4, 2);
    let root = value.multiply(&value).add_owned(&one).sqrt_owned()?;
    value.add_owned(&root).log_owned()
}

/// The sinh-arcsinh density (Jones & Pewsey 2009) the diagnostic fits, at `x`:
/// `r = (x - location) / scale`, `u = delta asinh(r) - epsilon`,
/// `f = delta cosh(u) exp(-sinh(u)^2 / 2) / (scale sqrt(2 pi (1 + r^2)))`, the exponential of
/// minus one observation's term of the objective [`evaluate_shash_diagnostics`] minimizes. For a
/// reader that draws a reported fit; with `epsilon = 0` and `delta = 1` it is the normal density.
pub fn shash_density(x: f64, location: f64, scale: f64, epsilon: f64, delta: f64) -> f64 {
    let r = (x - location) / scale;
    let u = delta * math::asinh(r) - epsilon;
    let s = math::sinh(u);
    delta * math::cosh(u) * math::exp(-0.5 * s * s)
        / (scale * (2.0 * std::f64::consts::PI * (1.0 + r * r)).sqrt())
}

/// Exact SHASH negative log likelihood, gradient, and Hessian on
/// $(\mu, \zeta=\log\sigma, \epsilon, \tau=\log\delta)$.
fn shash_chart_objective(xi: &[f64; 4], etas: &[f64]) -> Result<(f64, [f64; 4], [[f64; 4]; 4])> {
    let mu = dual_variable(xi[0], 0);
    let zeta = dual_variable(xi[1], 1);
    let epsilon = dual_variable(xi[2], 2);
    let tau = dual_variable(xi[3], 3);
    let sigma = zeta.exp();
    let delta = tau.exp();
    let constant =
        HigherOrderDual::constant_through_order(0.5 * math::ln(2.0 * std::f64::consts::PI), 4, 2);
    let one = HigherOrderDual::constant_through_order(1.0, 4, 2);
    let mut total = HigherOrderDual::constant_through_order(0.0, 4, 2);
    for &eta in etas {
        let observation = HigherOrderDual::constant_through_order(eta, 4, 2);
        let r = observation.subtract(&mu).divide_owned(&sigma);
        let asinh_r = dual_asinh(r.clone())?;
        let u = delta.multiply(&asinh_r).subtract_owned(&epsilon);
        let transformed = dual_sinh(u.clone());
        let log_cosh = dual_cosh(u).log_owned()?;
        let log_denom = r.multiply(&r).add_owned(&one).log_owned()?.scale_owned(0.5);
        let term = constant
            .clone()
            .add_owned(&zeta)
            .subtract_owned(&tau)
            .subtract_owned(&log_cosh)
            .add_owned(&log_denom)
            .add_owned(&transformed.multiply(&transformed).scale_owned(0.5));
        total = total.add_owned(&term);
    }
    if !total.is_finite() {
        return Err(MantraError::Numerical(
            "non-finite SHASH objective or exact derivatives".into(),
        ));
    }
    let gradient = std::array::from_fn(|i| total.d1[i]);
    let hessian = std::array::from_fn(|i| std::array::from_fn(|j| total.d2[i][j]));
    Ok((total.value, gradient, hessian))
}

#[derive(Debug)]
struct ShashNewtonResult {
    xi: [f64; 4],
    nll: f64,
    hessian: [[f64; 4]; 4],
    iterations: usize,
    evaluations: usize,
    accepted_gradient_norms: Vec<f64>,
}

fn optimize_shash_trust_region(x0: [f64; 4], etas: &[f64]) -> Result<ShashNewtonResult> {
    const MAX_ITERATIONS: usize = 60;
    const MEAN_GRADIENT_TOLERANCE: f64 = 5e-9;
    let mut xi = x0;
    let mut radius = 1.0_f64;
    let mut evaluations = 0;
    let mut accepted_gradient_norms = Vec::new();

    for iteration in 0..=MAX_ITERATIONS {
        let (nll, gradient, hessian) = shash_chart_objective(&xi, etas)?;
        evaluations += 1;
        let gradient_norm = gradient.iter().map(|v| v.abs()).fold(0.0, f64::max);
        if accepted_gradient_norms.last().copied() != Some(gradient_norm) {
            accepted_gradient_norms.push(gradient_norm);
        }
        if gradient_norm <= MEAN_GRADIENT_TOLERANCE * etas.len() as f64 {
            return Ok(ShashNewtonResult {
                xi,
                nll,
                hessian,
                iterations: iteration,
                evaluations,
                accepted_gradient_norms,
            });
        }
        if iteration == MAX_ITERATIONS {
            break;
        }

        let scale = [math::exp(xi[1]).max(1e-8), 1.0, 1.0, 1.0];
        let gradient_scaled = SVector::<f64, 4>::from_fn(|i, _| gradient[i] * scale[i]);
        let hessian_scaled = SMatrix::<f64, 4, 4>::from_fn(|i, j| {
            0.5 * (hessian[i][j] + hessian[j][i]) * scale[i] * scale[j]
        });

        let mut damping = 0.0_f64;
        let mut accepted = None;
        for _ in 0..24 {
            let regularized = hessian_scaled + SMatrix::<f64, 4, 4>::identity() * damping;
            if let Some(cholesky) = regularized.cholesky() {
                let mut step_scaled = cholesky.solve(&(-gradient_scaled));
                let norm = step_scaled.norm();
                if norm > radius {
                    step_scaled *= radius / norm;
                }
                let step = SVector::<f64, 4>::from_fn(|i, _| step_scaled[i] * scale[i]);
                let trial = std::array::from_fn(|i| xi[i] + step[i]);
                if let Ok((trial_nll, _, _)) = shash_chart_objective(&trial, etas) {
                    evaluations += 1;
                    let predicted = -gradient_scaled.dot(&step_scaled)
                        - 0.5 * step_scaled.dot(&(hessian_scaled * step_scaled));
                    let actual = nll - trial_nll;
                    if actual > 0.0 && predicted > 0.0 {
                        let ratio = actual / predicted;
                        if ratio > 0.1 {
                            accepted = Some((trial, ratio, step_scaled.norm()));
                            break;
                        }
                    }
                }
            }
            damping = if damping == 0.0 { 1e-6 } else { damping * 10.0 };
        }

        let Some((trial, ratio, step_norm)) = accepted else {
            radius *= 0.25;
            if radius < 1e-10 {
                return Err(MantraError::Numerical(format!(
                    "SHASH trust-region Newton stalled after {iteration} iterations \
                     (chart gradient infinity norm {gradient_norm:.3e})"
                )));
            }
            continue;
        };
        xi = trial;
        if ratio > 0.75 && step_norm > 0.8 * radius {
            radius = (2.0 * radius).min(8.0);
        } else if ratio < 0.25 {
            radius *= 0.25;
        }
    }
    Err(MantraError::Numerical(format!(
        "SHASH trust-region Newton did not converge in {MAX_ITERATIONS} iterations"
    )))
}

/// Evaluates empirical moments and applies a declared two-stage Gaussianity diagnostic:
/// a nuisance-adjusted Rao score gate followed, only when rejected, by a chart-respecting SHASH
/// maximum-likelihood fit and likelihood-ratio test.
pub fn evaluate_shash_diagnostics(eta_id: &str, etas: &[f64]) -> Result<ShashEbeDiagnostic> {
    let n = etas.len();
    if n < 3 {
        return Err(MantraError::Validation(
            "at least 3 subject EBEs are required to evaluate distribution diagnostics".into(),
        ));
    }

    let n_f = n as f64;
    let mean = etas.iter().sum::<f64>() / n_f;
    if !mean.is_finite() || etas.iter().any(|value| !value.is_finite()) {
        return Err(MantraError::Validation(
            "SHASH diagnostics require finite EBEs".into(),
        ));
    }

    let sum_squared = etas.iter().map(|&e| (e - mean).powi(2)).sum::<f64>();
    if !sum_squared.is_finite() || sum_squared <= 0.0 {
        return Err(MantraError::Validation(
            "SHASH diagnostics require nonzero finite EBE variance".into(),
        ));
    }
    let var = sum_squared / (n_f - 1.0);
    let sd = var.sqrt().max(1e-12);
    let mle_sd = (sum_squared / n_f).sqrt().max(1e-12);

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

    let gaussian_nll =
        0.5 * n_f * (math::ln(2.0 * std::f64::consts::PI) + 1.0) + n_f * math::ln(mle_sd);
    let (_, _, score_statistic) = shash_score_at_gaussian_null(etas, mean, mle_sd);
    let score_p_value = math::exp(-0.5 * score_statistic).clamp(0.0, 1.0);
    let score_rejects_gaussian = score_statistic > SHASH_SCORE_THRESHOLD_95;

    let mut location_scale = None;
    let (best_eps, best_del, shash_nll, iterations, evaluations, gradient_norms, eps_se, del_se) =
        if score_rejects_gaussian {
            let fitted = optimize_shash_trust_region([mean, math::ln(mle_sd), 0.0, 0.0], etas)?;
            let hessian = SMatrix::<f64, 4, 4>::from_fn(|i, j| fitted.hessian[i][j]);
            let covariance = hessian
                .cholesky()
                .map(|factor| factor.inverse())
                .ok_or_else(|| {
                    MantraError::Numerical(
                        "converged SHASH observed chart Hessian is not positive definite; standard errors unavailable"
                            .into(),
                    )
                })?;
            if covariance[(2, 2)] <= 0.0 || covariance[(3, 3)] <= 0.0 {
                return Err(MantraError::Numerical(
                    "converged SHASH observed chart Hessian gives non-positive deformation variance"
                        .into(),
                ));
            }
            let delta = math::exp(fitted.xi[3]);
            location_scale = Some((fitted.xi[0], math::exp(fitted.xi[1])));
            (
                fitted.xi[2],
                delta,
                fitted.nll,
                fitted.iterations,
                fitted.evaluations,
                fitted.accepted_gradient_norms,
                Some(covariance[(2, 2)].sqrt()),
                Some(delta * covariance[(3, 3)].sqrt()),
            )
        } else {
            (0.0, 1.0, gaussian_nll, 0, 0, Vec::new(), None, None)
        };

    // Deviance statistic: D = 2 * (NLL_Gaussian - NLL_SHASH)
    let deviance = (2.0 * (gaussian_nll - shash_nll)).max(0.0);

    // p-value under Chi-square with 2 degrees of freedom: P(Chi^2_2 >= D) = exp(-D / 2)
    let p_value = math::exp(-0.5 * deviance).clamp(0.0, 1.0);

    let decision_p_value = if score_rejects_gaussian {
        p_value
    } else {
        score_p_value
    };
    let diagnostic_classification = if decision_p_value > 0.05 {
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
        shash_location: location_scale.map(|(mu, _)| mu),
        shash_scale: location_scale.map(|(_, sigma)| sigma),
        gaussian_nll,
        shash_nll,
        score_statistic,
        score_p_value,
        score_rejects_gaussian,
        deviance,
        p_value,
        decision_test: if score_rejects_gaussian {
            ShashDecisionTest::LikelihoodRatioAfterScoreGate
        } else {
            ShashDecisionTest::RaoScore
        },
        optimization_status: if score_rejects_gaussian {
            ShashOptimizationStatus::TrustRegionNewtonConverged
        } else {
            ShashOptimizationStatus::ScoreScreenedGaussian
        },
        optimizer_iterations: iterations,
        optimizer_evaluations: evaluations,
        accepted_gradient_norms: gradient_norms,
        epsilon_standard_error: eps_se,
        delta_standard_error: del_se,
        diagnostic_classification,
    })
}

#[cfg(test)]
mod tests {

    #[test]
    fn the_exported_density_is_the_exponential_of_the_fitted_objectives_term() {
        let (mu, sigma, eps, delta) = (0.2_f64, 0.7_f64, 0.4_f64, 0.8_f64);
        for x in [-1.3, 0.0, 0.25, 2.1] {
            let (nll, _, _) =
                shash_chart_objective(&[mu, math::ln(sigma), eps, math::ln(delta)], &[x]).unwrap();
            let density = shash_density(x, mu, sigma, eps, delta);
            assert!(
                (density - math::exp(-nll)).abs() < 1e-14 * density.max(1.0),
                "{x}"
            );
        }
    }

    use super::*;

    /// A moment that overflows at a large Omega (`exp` of a variance in the hundreds) is written
    /// as `null` and read back as `NaN`: the fit result that carries it reads back (issue #225).
    #[test]
    fn a_diagnostic_whose_moment_overflowed_round_trips() {
        let mut diagnostic = compute_parameter_variability(
            "CL",
            "ETA_CL",
            &ParameterDomain::Positive,
            10.0,
            0.3,
            32,
            None,
        )
        .unwrap();
        diagnostic.natural_mean = f64::INFINITY;
        let json = serde_json::to_string(&diagnostic).unwrap();
        assert!(json.contains("\"natural_mean\":null"), "{json}");
        let back: ParameterVariabilityDiagnostic = serde_json::from_str(&json).unwrap();
        assert!(back.natural_mean.is_nan());
        assert_eq!(back.natural_variance, diagnostic.natural_variance);
    }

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
        let diag =
            compute_parameter_variability("CL", "ETA_CL", &domain, 10.0, 0.3, 32, None).unwrap();
        // For log-normal: CV_exact = 100 * sqrt(exp(omega^2) - 1)
        let expected_cv = 100.0 * (math::exp(0.3_f64.powi(2)) - 1.0).sqrt();
        assert!((diag.conventional_integration_cv_percent - expected_cv).abs() < 1e-4);
        assert_eq!(diag.intrinsic_riemannian_dispersion, 0.3);
    }

    #[test]
    fn test_declared_transform_at_neutral_parameters_is_bitwise_identity_no_op() {
        // SHASH at epsilon=0, delta=1 (mu/sigma defaulted) reduces exactly to `z`
        // (`sinh(asinh(z)+0)/1 = z`) -- issue #110's transform-declared reporting path must be a
        // provable bitwise no-op in this case, exactly like every other zero-cost grammar
        // addition this project has landed (`same`, `iov_lumped`, etc.).
        let domain = ParameterDomain::Positive;
        let fixed: BTreeMap<SemanticId, f64> = [
            (SemanticId("EPS".into()), 0.0),
            (SemanticId("DELTA".into()), 1.0),
        ]
        .into_iter()
        .collect();
        let identity_shash = RandomEffectTransform::Shash {
            epsilon: SemanticId("EPS".into()),
            delta: SemanticId("DELTA".into()),
            mu: None,
            sigma: None,
        };

        let without_transform =
            compute_parameter_variability("CL", "ETA_CL", &domain, 10.0, 0.3, 32, None).unwrap();
        let with_neutral_transform = compute_parameter_variability(
            "CL",
            "ETA_CL",
            &domain,
            10.0,
            0.3,
            32,
            Some((&identity_shash, &fixed)),
        )
        .unwrap();

        assert_eq!(
            without_transform.natural_mean,
            with_neutral_transform.natural_mean
        );
        assert_eq!(
            without_transform.natural_standard_deviation,
            with_neutral_transform.natural_standard_deviation
        );
        assert_eq!(
            without_transform.conventional_delta_cv_percent,
            with_neutral_transform.conventional_delta_cv_percent
        );
    }

    #[test]
    fn test_declared_shash_transform_shifts_natural_mean_via_median_shift() {
        // The bounded_variability precedent (issue #69) this fix mirrors: a declared transform
        // must change the *reported* CV%/mean, not just the raw eta the compiler differentiates
        // through -- otherwise `compute_parameter_variability` silently reports the untransformed
        // distribution's moments for a model that no longer has that distribution. With a nonzero
        // `epsilon`, SHASH's `sinh(epsilon/delta)` median shift moves the natural-scale mean well
        // away from the plain log-normal value at the same omega.
        let domain = ParameterDomain::Positive;
        let fixed: BTreeMap<SemanticId, f64> = [
            (SemanticId("EPS".into()), 1.0),
            (SemanticId("DELTA".into()), 1.0),
        ]
        .into_iter()
        .collect();
        let shifted_shash = RandomEffectTransform::Shash {
            epsilon: SemanticId("EPS".into()),
            delta: SemanticId("DELTA".into()),
            mu: None,
            sigma: None,
        };

        let without_transform =
            compute_parameter_variability("CL", "ETA_CL", &domain, 10.0, 0.3, 32, None).unwrap();
        let with_shifted_transform = compute_parameter_variability(
            "CL",
            "ETA_CL",
            &domain,
            10.0,
            0.3,
            32,
            Some((&shifted_shash, &fixed)),
        )
        .unwrap();

        // sinh(1.0) > 0, so the transformed raw latent skews positive at every z -- the reported
        // natural mean must shift upward accordingly, by well more than quadrature noise.
        assert!(
            with_shifted_transform.natural_mean > without_transform.natural_mean + 0.5,
            "declared epsilon=1.0 SHASH transform should shift the reported natural mean \
             upward relative to the untransformed case (without: {}, with: {})",
            without_transform.natural_mean,
            with_shifted_transform.natural_mean
        );
    }

    #[test]
    fn test_bounded_variability_boundary_compression() {
        let domain = ParameterDomain::Bounded {
            lower: 0.0,
            upper: 1.0,
        };
        let diag_mid =
            compute_parameter_variability("F", "ETA_F", &domain, 0.5, 0.5, 32, None).unwrap();
        let diag_near_upper =
            compute_parameter_variability("F", "ETA_F", &domain, 0.95, 0.5, 32, None).unwrap();

        // Near boundary, natural CV% and variance must compress smoothly
        assert!(diag_near_upper.natural_standard_deviation < diag_mid.natural_standard_deviation);
        // Intrinsic dispersion remains constant
        assert_eq!(diag_mid.intrinsic_riemannian_dispersion, 0.5);
        assert_eq!(diag_near_upper.intrinsic_riemannian_dispersion, 0.5);
    }

    #[test]
    fn variability_provenance_chart_matches_domain_chart_name() {
        let cases = [
            (ParameterDomain::Real, 0.5),
            (ParameterDomain::Positive, 0.5),
            (
                ParameterDomain::Bounded {
                    lower: 0.0,
                    upper: 1.0,
                },
                0.5,
            ),
            (ParameterDomain::Nonnegative, 0.5),
            (ParameterDomain::GreaterThan { lower: 0.0 }, 0.5),
        ];
        for (domain, typical) in cases {
            let diagnostic =
                compute_parameter_variability("P", "ETA_P", &domain, typical, 0.3, 32, None)
                    .unwrap();
            assert_eq!(diagnostic.provenance.chart, domain.chart_name());
        }
    }

    #[test]
    fn test_shash_detection() {
        // Gaussian sample terminates at the exact null without iterative optimization.
        let gaussian_etas = vec![-1.4, -0.9, -0.6, -0.3, -0.1, 0.0, 0.2, 0.4, 0.7, 1.1, 1.5];
        let diag_g = evaluate_shash_diagnostics("ETA_CL", &gaussian_etas).unwrap();
        assert!(!diag_g.score_rejects_gaussian);
        assert_eq!(diag_g.optimizer_iterations, 0);
        assert_eq!(diag_g.shash_epsilon, 0.0);
        assert_eq!(diag_g.shash_delta, 1.0);
        assert_eq!(diag_g.deviance, 0.0);

        let mut state = 987654321_u64;
        let mut skewed_etas = Vec::with_capacity(250);
        for _ in 0..250 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u1 = ((state >> 11) as f64 / (1u64 << 53) as f64).clamp(1e-12, 1.0 - 1e-12);
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u2 = ((state >> 11) as f64 / (1u64 << 53) as f64).clamp(1e-12, 1.0 - 1e-12);
            let z = (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2);
            skewed_etas.push(math::sinh(math::asinh(z) + 0.5));
        }
        let diag_s = evaluate_shash_diagnostics("ETA_V", &skewed_etas).unwrap();
        assert!(diag_s.sample_skewness > 0.5);
        assert!(diag_s.score_rejects_gaussian);
        assert!(diag_s.shash_epsilon > 0.0);
        assert!(diag_s.optimizer_iterations > 0);
        assert!(diag_s.epsilon_standard_error.is_some());
        assert!(diag_s.delta_standard_error.is_some());
    }

    #[test]
    fn shash_rejects_nonfinite_and_zero_variance_samples() {
        assert!(evaluate_shash_diagnostics("ETA", &[1.0, 1.0, 1.0]).is_err());
        assert!(evaluate_shash_diagnostics("ETA", &[0.0, f64::NAN, 1.0]).is_err());
    }

    #[test]
    fn shash_exact_chart_derivatives_match_central_differences() {
        let etas = [-1.3, -0.7, -0.1, 0.2, 0.8, 1.9];
        let xi = [0.11, -0.22, 0.17, -0.09];
        let (_, gradient, hessian) = shash_chart_objective(&xi, &etas).unwrap();
        let gradient_step = 1e-5;
        let hessian_step = 1e-4;
        for i in 0..4 {
            let mut plus = xi;
            let mut minus = xi;
            plus[i] += gradient_step;
            minus[i] -= gradient_step;
            let fp = shash_chart_objective(&plus, &etas).unwrap().0;
            let fm = shash_chart_objective(&minus, &etas).unwrap().0;
            let finite_gradient = (fp - fm) / (2.0 * gradient_step);
            assert!((gradient[i] - finite_gradient).abs() < 1e-7);
            for j in 0..4 {
                if i == j {
                    plus = xi;
                    minus = xi;
                    plus[i] += hessian_step;
                    minus[i] -= hessian_step;
                    let fp = shash_chart_objective(&plus, &etas).unwrap().0;
                    let fm = shash_chart_objective(&minus, &etas).unwrap().0;
                    let center = shash_chart_objective(&xi, &etas).unwrap().0;
                    let finite_hessian = (fp - 2.0 * center + fm) / hessian_step.powi(2);
                    assert!(
                        (hessian[i][i] - finite_hessian).abs() < 2e-5,
                        "diagonal ({i},{i}): exact={}, finite={finite_hessian}",
                        hessian[i][i]
                    );
                    continue;
                }
                let mut pp = xi;
                let mut pm = xi;
                let mut mp = xi;
                let mut mm = xi;
                pp[i] += hessian_step;
                pp[j] += hessian_step;
                pm[i] += hessian_step;
                pm[j] -= hessian_step;
                mp[i] -= hessian_step;
                mp[j] += hessian_step;
                mm[i] -= hessian_step;
                mm[j] -= hessian_step;
                let finite_hessian = (shash_chart_objective(&pp, &etas).unwrap().0
                    - shash_chart_objective(&pm, &etas).unwrap().0
                    - shash_chart_objective(&mp, &etas).unwrap().0
                    + shash_chart_objective(&mm, &etas).unwrap().0)
                    / (4.0 * hessian_step * hessian_step);
                assert!(
                    (hessian[i][j] - finite_hessian).abs() < 2e-5,
                    "off-diagonal ({i},{j}): exact={}, finite={finite_hessian}",
                    hessian[i][j]
                );
            }
        }
    }
}
