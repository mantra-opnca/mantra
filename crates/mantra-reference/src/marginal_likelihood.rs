//! Independent oracles for the population marginal likelihood
//! $\int p(y_i \mid \eta) \, p(\eta) \, d\eta$, used only to audit the Laplace approximation's
//! error for low-dimensional (at most 2 random effects) calibration-ladder tiers (issue #10).
//! Full importance-sampling/quadrature audits of Laplace-pullback metrics at arbitrary
//! dimension are issue #53 / G3 scope, not this module's.
//!
//! Per this crate's "types, not algorithms" contract: the 1D/2D oracles below reuse
//! [`crate::variability::reference_simpson_normal_expectation_on_interval`] (composite Simpson's
//! rule) as their numerical primitive — a different algorithm from both production's Laplace
//! closure and `mantra-engine::variability::GaussHermiteRule`'s Golub-Welsch adaptive Gauss-Hermite
//! quadrature.
//!
//! **Windowing (issue #133 follow-up).** A fixed grid spanning the full `[-truncation,
//! truncation]` *prior*-scale domain (this module's original design) silently fails whenever the
//! data likelihood is much more informative than the prior: a tight residual scale can put nearly
//! all of a subject's posterior mass into a `z`-window a few hundredths of a prior standard
//! deviation wide, which a handful of evenly spaced panels over the full domain simply never
//! samples — the integral silently evaluates to (close to) zero instead of erroring, so this
//! failure mode is invisible without an independent check like
//! `marginal_loglik_1d_stays_finite_when_the_mode_is_far_from_zero`'s narrow-posterior regression
//! test. `golden_section_minimize`/`adaptive_window` below locate each subject's own conditional
//! mode (via the alternating 1D golden-section search this crate's module doc already commits to
//! for the SHASH fit, `reference_fit_shash_golden_section`) and size a quadrature window from a
//! finite-difference curvature estimate there, falling back to the full prior-scale domain when
//! curvature is not usable (a flat/ridge-like direction, where a wide window is the conservative
//! choice) — so the window degrades gracefully rather than needing the caller to already know how
//! informative the data is relative to the prior.

use crate::variability::reference_simpson_normal_expectation_on_interval;

/// Golden-section search (this crate's established alternative to production's trust-region
/// Newton fit — see `reference_fit_shash_golden_section`) for an approximate minimizer of `g` on
/// `[lo, hi]`. Returns `(z*, g(z*))`.
fn golden_section_minimize<F: Fn(f64) -> f64>(
    g: &F,
    mut lo: f64,
    mut hi: f64,
    iterations: usize,
) -> (f64, f64) {
    let golden_ratio = 0.618033988749895;
    let mut c = hi - golden_ratio * (hi - lo);
    let mut d = lo + golden_ratio * (hi - lo);
    let mut g_c = g(c);
    let mut g_d = g(d);
    for _ in 0..iterations {
        if g_c < g_d {
            hi = d;
            d = c;
            g_d = g_c;
            c = hi - golden_ratio * (hi - lo);
            g_c = g(c);
        } else {
            lo = c;
            c = d;
            g_c = g_d;
            d = lo + golden_ratio * (hi - lo);
            g_d = g(d);
        }
    }
    let z = 0.5 * (lo + hi);
    let g_z = g(z);
    if g_z <= g_c && g_z <= g_d {
        (z, g_z)
    } else if g_c <= g_d {
        (c, g_c)
    } else {
        (d, g_d)
    }
}

/// Sizes a quadrature window `[lo, hi]` around `mode` from a finite-difference curvature estimate
/// of `g` there: `half_width = clamp(spread / sqrt(curvature), min_half_width, truncation)`, wide
/// enough to hold the effective support of `exp(-(g(z) - g(mode)))` under a standard-normal
/// weight for any curvature this module's callers exercise. Falls back to the full `[-truncation,
/// truncation]` domain — centered at zero, **not** at `mode` — whenever the curvature estimate
/// isn't usable (non-finite or non-positive: a flat or ridge-like direction, or one where `mode`
/// itself is not meaningfully determined, e.g. a degenerate random-effect dimension the caller's
/// data does not actually depend on). Centering the fallback at zero rather than at `mode` matters
/// precisely because `mode` is not meaningful in that case — golden-section search on a flat
/// function can drift to either bracket endpoint with no relation to where the standard-normal
/// weight's mass actually is.
fn adaptive_window<F: Fn(f64) -> f64>(
    g: &F,
    mode: f64,
    g_mode: f64,
    truncation: f64,
) -> (f64, f64) {
    let h = (truncation * 1e-4).max(1e-2);
    let curvature = (g(mode + h) - 2.0 * g_mode + g(mode - h)) / (h * h);

    if !(curvature.is_finite() && curvature > 0.0) {
        return (-truncation, truncation);
    }

    // 12 posterior standard deviations comfortably covers the mass a double-precision exponential
    // can register (the shifted integrand is <= 1 at the mode and decays like a squared-exponential
    // tail); never narrower than a fixed floor in case the curvature estimate undershoots the
    // window a genuinely peaked subject needs, and never wider than the caller's own truncation.
    let half_width = (12.0 / curvature.sqrt()).clamp(0.25, truncation);
    let lo = (mode - half_width).max(-truncation);
    let hi = (mode + half_width).min(truncation);
    (lo, hi)
}

/// Tier 0's exact closed form for the normal-normal random-intercept model
/// $y_{ij} = \theta + \eta_i + \varepsilon_{ij}$, $\eta_i \sim \mathcal{N}(0, \omega^2)$,
/// $\varepsilon_{ij} \sim \mathcal{N}(0, \sigma^2)$ iid. Marginalizing $\eta_i$ analytically gives
/// $y_i \sim \mathcal{N}(\theta \mathbf{1}, \sigma^2 I + \omega^2 J)$ (compound symmetry), whose
/// inverse and determinant have a closed form via the Sherman-Morrison / matrix-determinant
/// lemma. Returns the subject's marginal log-likelihood $\log p(y_i)$.
///
/// Independent of `mantra-engine`'s Cholesky-based eta-prior/observation-likelihood evaluation
/// path — this is a direct multivariate-normal closed form, not a re-derivation of the Laplace
/// closure being audited.
pub fn reference_normal_intercept_marginal_loglik(
    y: &[f64],
    theta: f64,
    omega: f64,
    sigma: f64,
) -> f64 {
    let n = y.len() as f64;
    let omega_sq = omega * omega;
    let sigma_sq = sigma * sigma;

    let deviations: Vec<f64> = y.iter().map(|value| value - theta).collect();
    let sum_sq: f64 = deviations.iter().map(|d| d * d).sum();
    let sum: f64 = deviations.iter().sum();

    let denominator = sigma_sq + n * omega_sq;
    let quadratic_form = (sum_sq - (omega_sq / denominator) * sum * sum) / sigma_sq;
    let log_det = (n - 1.0) * sigma_sq.ln() + denominator.ln();

    -0.5 * n * (2.0 * std::f64::consts::PI).ln() - 0.5 * log_det - 0.5 * quadratic_form
}

/// Numerically stable `log(E_z[exp(-g(z))])` for `z ~ N(0, 1)`, via Simpson's rule under a
/// standard-normal weight, windowed around `g`'s own located minimizer for both numerical
/// stability (the shift) and actual quadrature accuracy (the window) — see this module's doc for
/// why a fixed full-domain grid at the prior's own scale silently under-samples whenever the data
/// likelihood is much tighter than the prior.
fn log_expectation_of_negated<F: Fn(f64) -> f64>(g: F, truncation: f64, intervals: usize) -> f64 {
    let (mode, baseline) = golden_section_minimize(&g, -truncation, truncation, 60);
    let (lo, hi) = adaptive_window(&g, mode, baseline, truncation);
    let shifted_expectation = reference_simpson_normal_expectation_on_interval(
        |z| (-(g(z) - baseline)).exp(),
        lo,
        hi,
        intervals,
    );
    -baseline + shifted_expectation.ln()
}

/// Single-random-effect adaptive-quadrature oracle for the subject marginal log-likelihood
/// $\log \int p(y_i \mid \eta) \, \mathcal{N}(\eta; 0, \omega^2) \, d\eta$, via the change of
/// variables $\eta = \omega z$, $z \sim \mathcal{N}(0, 1)$ (the $\omega$ Jacobian cancels exactly
/// against the change-of-variables density, leaving a plain standard-normal expectation).
///
/// `data_conditional_nll` **must** be the data-only term $-\log p(y_i \mid \eta)$ (e.g.
/// `mantra_engine::observation_nll(&mantra_engine::simulate_subject(model, subject, &[eta])?,
/// &model.residual)?`) — **never** `mantra_engine::conditional_nll`, which already folds in the
/// eta-prior term; using it here would double-count the prior.
///
/// `truncation` is the half-width (in standard-normal units) of the integration domain and
/// `intervals` the Simpson panel count; both should comfortably exceed the posterior's effective
/// support (e.g. `truncation = 8.0`, `intervals = 128` for a well-identified subject).
pub fn reference_marginal_loglik_1d<F: Fn(f64) -> f64>(
    data_conditional_nll: F,
    omega: f64,
    truncation: f64,
    intervals: usize,
) -> f64 {
    log_expectation_of_negated(|z| data_conditional_nll(omega * z), truncation, intervals)
}

/// Two-(possibly correlated)-random-effect adaptive-quadrature oracle, for Tier 2/6's correlated
/// or paired-eta scenarios. `omega_chol` is the lower-triangular Cholesky factor `L` of the 2x2
/// Omega block, so `eta = L * z` for `z = (z1, z2) ~ N(0, I)` — as in the 1D case, the Jacobian
/// of this change of variables cancels exactly against the multivariate-normal density, leaving
/// a plain bivariate-standard-normal expectation (computed by nesting the 1D Simpson oracle,
/// i.e. Fubini's theorem applied to the two independent standard-normal coordinates).
///
/// `data_conditional_nll` must be the data-only term $-\log p(y_i \mid \eta_1, \eta_2)$, with the
/// same double-counting caveat as [`reference_marginal_loglik_1d`].
pub fn reference_marginal_loglik_2d<F: Fn(f64, f64) -> f64>(
    data_conditional_nll: F,
    omega_chol: [[f64; 2]; 2],
    truncation: f64,
    intervals: usize,
) -> f64 {
    let eta = |z1: f64, z2: f64| -> (f64, f64) {
        let eta1 = omega_chol[0][0] * z1;
        let eta2 = omega_chol[1][0] * z1 + omega_chol[1][1] * z2;
        (eta1, eta2)
    };
    let g = |z1: f64, z2: f64| {
        let (eta1, eta2) = eta(z1, z2);
        data_conditional_nll(eta1, eta2)
    };

    // Joint-mode location by alternating 1D golden-section search (this crate's established
    // pattern — see `reference_fit_shash_golden_section`): a diagonal, not jointly optimal,
    // approximation to the true 2D minimizer, but enough to center and size each axis's own
    // quadrature window — see this module's doc for why a fixed full-domain grid silently
    // under-samples a tight posterior instead of erroring.
    let mut z1 = 0.0;
    let mut z2 = 0.0;
    let mut baseline = g(z1, z2);
    for _ in 0..6 {
        let (new_z1, _) = golden_section_minimize(&|z| g(z, z2), -truncation, truncation, 40);
        z1 = new_z1;
        let (new_z2, new_baseline) =
            golden_section_minimize(&|z| g(z1, z), -truncation, truncation, 40);
        z2 = new_z2;
        baseline = new_baseline;
    }

    let (z1_lo, z1_hi) = adaptive_window(&|z| g(z, z2), z1, baseline, truncation);
    let (z2_lo, z2_hi) = adaptive_window(&|z| g(z1, z), z2, baseline, truncation);

    let shifted_expectation = reference_simpson_normal_expectation_on_interval(
        |z1| {
            reference_simpson_normal_expectation_on_interval(
                |z2| (-(g(z1, z2) - baseline)).exp(),
                z2_lo,
                z2_hi,
                intervals,
            )
        },
        z1_lo,
        z1_hi,
        intervals,
    );

    -baseline + shifted_expectation.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_intercept_closed_form_matches_direct_multivariate_normal_density() {
        // n=2 case: covariance is [[sigma^2+omega^2, omega^2], [omega^2, sigma^2+omega^2]].
        // Compute the reference density directly via its 2x2 inverse/determinant and compare.
        let theta = 3.0;
        let omega = 1.5;
        let sigma = 0.8;
        let y = [4.2, 2.1];

        let omega_sq = omega * omega;
        let sigma_sq = sigma * sigma;
        let a = sigma_sq + omega_sq;
        let b = omega_sq;
        let det: f64 = a * a - b * b;
        let inv_a = a / det;
        let inv_b = -b / det;

        let d0 = y[0] - theta;
        let d1 = y[1] - theta;
        let quadratic_form = inv_a * d0 * d0 + 2.0 * inv_b * d0 * d1 + inv_a * d1 * d1;
        let expected =
            -0.5 * 2.0 * (2.0 * std::f64::consts::PI).ln() - 0.5 * det.ln() - 0.5 * quadratic_form;

        let actual = reference_normal_intercept_marginal_loglik(&y, theta, omega, sigma);
        assert!(
            (actual - expected).abs() < 1e-10,
            "actual={actual}, expected={expected}"
        );
    }

    #[test]
    fn marginal_loglik_1d_matches_closed_form_for_a_normal_intercept_subject() {
        // For the same normal-normal model, the "data_conditional_nll" for a subject observed
        // once is exactly the additive-normal NLL of a single observation given eta.
        let theta = 3.0;
        let omega = 1.5;
        let sigma = 0.8;
        let y0 = 4.2;

        let data_conditional_nll = |eta: f64| {
            let mean = theta + eta;
            let resid = y0 - mean;
            0.5 * (resid * resid) / (sigma * sigma)
                + 0.5 * (2.0 * std::f64::consts::PI * sigma * sigma).ln()
        };

        let quadrature = reference_marginal_loglik_1d(data_conditional_nll, omega, 10.0, 400);
        let closed_form = reference_normal_intercept_marginal_loglik(&[y0], theta, omega, sigma);

        assert!(
            (quadrature - closed_form).abs() < 1e-6,
            "quadrature={quadrature}, closed_form={closed_form}"
        );
    }

    #[test]
    fn marginal_loglik_1d_stays_finite_when_the_mode_is_far_from_zero() {
        // Regression test for a numerical-stability bug found while diagnosing #113: shifting by
        // `g(0.0)` alone (instead of an approximate minimum over the integration domain) overflows
        // `exp(-(g(z) - g(0.0)))` whenever the true conditional mode is far from z=0 with a tight
        // residual scale — exactly the situation auditing an under-converged population fit can
        // produce. theta=0, sigma=0.1, y0=5.0 puts the mode near z=5 (omega=1.0) while
        // g(0.0) - g(mode) is ~1250 — comfortably past `exp`'s ~709 overflow threshold under the
        // old baseline choice, while still leaving the posterior peak (width ~sigma/omega=0.1)
        // well resolved at this test's grid spacing (truncation/intervals = 16/800 = 0.02).
        let theta = 0.0;
        let omega = 1.0;
        let sigma = 0.1;
        let y0 = 5.0;

        let data_conditional_nll = |eta: f64| {
            let resid = y0 - (theta + eta);
            0.5 * (resid * resid) / (sigma * sigma)
                + 0.5 * (2.0 * std::f64::consts::PI * sigma * sigma).ln()
        };

        let quadrature = reference_marginal_loglik_1d(data_conditional_nll, omega, 8.0, 800);
        let closed_form = reference_normal_intercept_marginal_loglik(&[y0], theta, omega, sigma);

        assert!(quadrature.is_finite(), "quadrature={quadrature}");
        assert!(
            (quadrature - closed_form).abs() < 1e-3,
            "quadrature={quadrature}, closed_form={closed_form}"
        );
    }

    #[test]
    fn marginal_loglik_1d_resolves_a_narrow_off_center_posterior_at_production_interval_count() {
        // Regression test for issue #133's follow-up: this module's original grid evenly spaced
        // `intervals` panels across the *full* `[-truncation, truncation]` prior-scale domain, so
        // at the calibration-ladder harness's own production settings (`truncation = 6.0,
        // intervals = 16`, panel width 0.75 prior standard deviations) a posterior narrower than
        // that spacing was essentially invisible — not merely imprecise, but silently wrong by
        // orders of magnitude, with no error raised. theta=0, sigma=0.02 puts the posterior width
        // in z-units at sigma/omega = 0.01 (75x narrower than the old panel spacing); omega=2.0
        // places the mode at z=2.5, comfortably off both zero and any old fixed grid node.
        let theta = 0.0;
        let omega = 2.0;
        let sigma = 0.02;
        let y0 = 5.0;

        let data_conditional_nll = |eta: f64| {
            let resid = y0 - (theta + eta);
            0.5 * (resid * resid) / (sigma * sigma)
                + 0.5 * (2.0 * std::f64::consts::PI * sigma * sigma).ln()
        };

        // The exact production call signature (`subject_marginal_loglik_1d` in
        // `crates/mantra-fit/examples/calibration_ladder.rs`), not a specially generous grid. At
        // only 16 panels this audit-level oracle is not expected to match the closed form to high
        // precision (a few tenths of a nat of residual Simpson error is normal at this panel
        // count) — the point of this test is that it lands within a fraction of a nat instead of
        // the old fixed (unwindowed) full-`[-6, 6]`-domain grid's answer on this exact
        // construction: -312.96 against a true -4.74, a >308-nat error (reproduced by hand while
        // writing this test), because 16 evenly spaced panels 0.75 prior-SD apart almost entirely
        // miss a posterior only 0.01 prior-SD wide.
        let quadrature = reference_marginal_loglik_1d(data_conditional_nll, omega, 6.0, 16);
        let closed_form = reference_normal_intercept_marginal_loglik(&[y0], theta, omega, sigma);

        assert!(
            (quadrature - closed_form).abs() < 0.5,
            "quadrature={quadrature}, closed_form={closed_form}"
        );
    }

    #[test]
    fn marginal_loglik_2d_matches_1d_when_second_dimension_is_degenerate() {
        // omega_chol with a zero second row collapses eta2 to 0 deterministically, so the 2D
        // oracle should reduce to the 1D oracle applied to eta1 alone.
        let theta = 1.0;
        let omega = 0.6;
        let sigma = 0.4;
        let y0 = 1.3;

        let data_conditional_nll_1d = |eta: f64| {
            let resid = y0 - (theta + eta);
            0.5 * (resid * resid) / (sigma * sigma)
        };
        let data_conditional_nll_2d = |eta1: f64, _eta2: f64| data_conditional_nll_1d(eta1);

        let one_d = reference_marginal_loglik_1d(data_conditional_nll_1d, omega, 8.0, 128);
        let two_d = reference_marginal_loglik_2d(
            data_conditional_nll_2d,
            [[omega, 0.0], [0.0, 1.0]],
            8.0,
            128,
        );

        assert!((one_d - two_d).abs() < 1e-6, "one_d={one_d}, two_d={two_d}");
    }

    #[test]
    fn marginal_loglik_2d_resolves_a_narrow_off_center_posterior_at_production_interval_count() {
        // 2D counterpart of `marginal_loglik_1d_resolves_a_narrow_off_center_posterior_...`, at
        // the exact production call signature (`subject_marginal_loglik_2d`, `truncation = 6.0,
        // intervals = 16`) Tier 1/2 use. A diagonal `omega_chol` (uncorrelated eta1/eta2) makes
        // the true marginal factor exactly into the sum of two independent 1D log-expectations
        // (Fubini), so a high-resolution pair of `reference_marginal_loglik_1d` calls is an exact
        // ground truth to compare the 2D oracle's production-scale answer against — not a
        // reimplementation of the 2D oracle itself.
        let omega1 = 2.0;
        let omega2 = 1.5;
        let sigma1 = 0.02;
        let sigma2 = 0.03;
        let y1 = 5.0;
        let y2 = -3.0;

        let nll1 = |eta1: f64| 0.5 * (y1 - eta1).powi(2) / (sigma1 * sigma1);
        let nll2 = |eta2: f64| 0.5 * (y2 - eta2).powi(2) / (sigma2 * sigma2);
        let data_conditional_nll_2d = |eta1: f64, eta2: f64| nll1(eta1) + nll2(eta2);

        let two_d = reference_marginal_loglik_2d(
            data_conditional_nll_2d,
            [[omega1, 0.0], [0.0, omega2]],
            6.0,
            16,
        );
        let expected = reference_marginal_loglik_1d(nll1, omega1, 6.0, 4096)
            + reference_marginal_loglik_1d(nll2, omega2, 6.0, 4096);

        // Same audit-level precision expectation as the 1D test above (residual Simpson error at
        // 16 panels, not a claim of near-machine-precision agreement).
        assert!(
            (two_d - expected).abs() < 1.0,
            "two_d={two_d}, expected={expected}"
        );
    }
}
