//! Independent oracles for the population marginal likelihood
//! $\int p(y_i \mid \eta) \, p(\eta) \, d\eta$, used only to audit the Laplace approximation's
//! error for low-dimensional (at most 2 random effects) calibration-ladder tiers (issue #10), and
//! (the 3D oracle) issue #52 Stage 2's IOV latent-treatment audits over one eta and two kappa.
//! The marginal's score and observed information, by quadrature and by importance sampling over a
//! latent vector of any length, are [`crate::marginal_information`]'s (issue #53).
//!
//! Per this crate's "types, not algorithms" contract: the 1D/2D/3D oracles below reuse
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
//!
//! **Tail check (issue #265).** A curvature window is only as good as the posterior is Gaussian. A
//! weakly identified posterior — one whose data likelihood saturates away from the mode, as when an
//! elimination rate goes to zero — has a plateau tail the window never covers, and widening
//! `truncation` does not help because the window is sized from the mode's curvature. Each axis
//! therefore also probes the mass outside its window ([`axis_segments`]) and, when it is not
//! negligible, integrates the excluded tails with their own panels. A well-identified subject takes
//! the unchanged single-window path. The probe is mode-centred and one-dimensional per axis, so a
//! separate narrow secondary mode off the slice through the mode is still not found.
use mantra_types::math;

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

/// Scan resolution of the tail probe: points per excluded side (the window itself gets twice as
/// many) for [`axis_segments`].
const TAIL_SCAN_POINTS: usize = 64;

/// Excluded-to-window mass ratio above which [`axis_segments`] integrates the excluded tails. A
/// relative mass error of this size moves the log-marginal by about as many nats, far below any
/// audit this oracle supports; a Gaussian posterior's tails beyond `adaptive_window`'s 12 standard
/// deviations are ~1e-30 of the window mass, so a well-identified subject never trips it.
const TAIL_RELATIVE_TOLERANCE: f64 = 1e-9;

/// Coarse trapezoid estimate of `∫ phi(z) exp(-(g(z) - baseline)) dz` over `[lo, hi]` — a probe of
/// where the posterior mass is, not a quadrature that is ever reported. A non-finite `g` (other than
/// `+inf`, which is zero mass) propagates as `NaN`, which [`axis_segments`] reads as "not negligible".
fn weighted_mass_estimate<F: Fn(f64) -> f64>(
    g: &F,
    baseline: f64,
    lo: f64,
    hi: f64,
    points: usize,
) -> f64 {
    if hi <= lo {
        return 0.0;
    }
    let h = (hi - lo) / points as f64;
    let node = |i: usize| {
        let z = lo + i as f64 * h;
        math::exp(-(g(z) - baseline)) * crate::variability::reference_normal_pdf(z)
    };
    let interior: f64 = (1..points).map(node).sum();
    h * (0.5 * (node(0) + node(points)) + interior)
}

/// Integration segments along one axis: the curvature `window` alone when the posterior's mass
/// outside it is negligible, otherwise the window plus the two excluded tails of `[-truncation,
/// truncation]`, each integrated with its own panels.
///
/// The curvature window (`adaptive_window`, `marginal_windows_3d`) is exact for a near-Gaussian
/// posterior and silently misses a *plateau tail* — a weakly identified posterior whose data
/// likelihood saturates away from the mode (an elimination rate going to zero), where the mass
/// beyond `mode ± 12/sqrt(curvature)` is not small (issue #265). `slice` is the objective along
/// this axis through the located mode, so the probe is one-dimensional at any dimension. The
/// segmentation keeps the narrow main peak on its fine window while giving a broad tail panels of
/// its own. Documented limit: a separate *narrow* secondary mode outside the window and off the slice
/// is not found; this is a mode-centred audit, not a global integrator.
fn axis_segments<F: Fn(f64) -> f64>(
    slice: &F,
    baseline: f64,
    window: (f64, f64),
    truncation: f64,
) -> Vec<(f64, f64)> {
    let (lo, hi) = window;
    let inside = weighted_mass_estimate(slice, baseline, lo, hi, 2 * TAIL_SCAN_POINTS);
    let outside = weighted_mass_estimate(slice, baseline, -truncation, lo, TAIL_SCAN_POINTS)
        + weighted_mass_estimate(slice, baseline, hi, truncation, TAIL_SCAN_POINTS);
    if outside <= TAIL_RELATIVE_TOLERANCE * inside {
        return vec![window];
    }
    [(-truncation, lo), (lo, hi), (hi, truncation)]
        .into_iter()
        .filter(|&(a, b)| b > a)
        .collect()
}

/// `∫ f(z) phi(z) dz` over the union of `segments`, composite Simpson with `intervals` panels each.
fn integrate_segments<F: Fn(f64) -> f64>(f: F, segments: &[(f64, f64)], intervals: usize) -> f64 {
    segments
        .iter()
        .map(|&(lo, hi)| reference_simpson_normal_expectation_on_interval(&f, lo, hi, intervals))
        .sum()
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
    let log_det = (n - 1.0) * math::ln(sigma_sq) + math::ln(denominator);

    -0.5 * n * math::ln(2.0 * std::f64::consts::PI) - 0.5 * log_det - 0.5 * quadratic_form
}

/// Exact marginal log-likelihood of a model linear in its latent vector with independent normal
/// residuals, $y \sim \mathcal{N}(m, \operatorname{diag}(s) + Z G Z^\top)$: the exact control for
/// issue #52's variance-component evidence, where a model linear in eta and kappa makes Laplace
/// exact. `z[i][j]` is `∂y_i/∂latent_j`, `g` the latent covariance and `residual_variance[i]` the
/// residual variance of record `i`.
///
/// Independent of `mantra-engine`'s Cholesky-based Laplace path: the covariance is factored by
/// Gaussian elimination with partial pivoting, which never assumes positive definiteness and
/// returns `NaN` when a pivot vanishes.
pub fn reference_gaussian_marginal_loglik(
    y: &[f64],
    mean: &[f64],
    residual_variance: &[f64],
    z: &[Vec<f64>],
    g: &[Vec<f64>],
) -> f64 {
    let n = y.len();
    assert!(mean.len() == n && residual_variance.len() == n && z.len() == n);
    let latent = g.len();
    let mut matrix: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let mut value = 0.0;
                    for a in 0..latent {
                        for b in 0..latent {
                            value += z[i][a] * g[a][b] * z[j][b];
                        }
                    }
                    if i == j {
                        value + residual_variance[i]
                    } else {
                        value
                    }
                })
                .collect()
        })
        .collect();
    let mut rhs: Vec<f64> = y.iter().zip(mean).map(|(yi, mi)| yi - mi).collect();
    let deviations = rhs.clone();
    let mut log_det = 0.0;
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&a, &b| matrix[a][column].abs().total_cmp(&matrix[b][column].abs()))
            .unwrap();
        if matrix[pivot][column] == 0.0 {
            return f64::NAN;
        }
        matrix.swap(column, pivot);
        rhs.swap(column, pivot);
        let diagonal = matrix[column][column];
        // A row swap flips the determinant's sign; the covariance's determinant is positive, so
        // only the magnitudes enter the log.
        log_det += math::ln(diagonal.abs());
        for row in column + 1..n {
            let factor = matrix[row][column] / diagonal;
            if factor != 0.0 {
                let (upper, lower) = matrix.split_at_mut(row);
                for (target, source) in lower[0][column..].iter_mut().zip(&upper[column][column..])
                {
                    *target -= factor * source;
                }
                rhs[row] -= factor * rhs[column];
            }
        }
    }
    let mut solution = vec![0.0; n];
    for row in (0..n).rev() {
        let tail: f64 = (row + 1..n).map(|k| matrix[row][k] * solution[k]).sum();
        solution[row] = (rhs[row] - tail) / matrix[row][row];
    }
    let quadratic_form: f64 = deviations.iter().zip(&solution).map(|(d, s)| d * s).sum();
    -0.5 * n as f64 * math::ln(2.0 * std::f64::consts::PI) - 0.5 * log_det - 0.5 * quadratic_form
}

/// Numerically stable `log(E_z[exp(-g(z))])` for `z ~ N(0, 1)`, via Simpson's rule under a
/// standard-normal weight, windowed around `g`'s own located minimizer for both numerical
/// stability (the shift) and actual quadrature accuracy (the window) — see this module's doc for
/// why a fixed full-domain grid at the prior's own scale silently under-samples whenever the data
/// likelihood is much tighter than the prior.
fn log_expectation_of_negated<F: Fn(f64) -> f64>(g: F, truncation: f64, intervals: usize) -> f64 {
    let (mode, baseline) = golden_section_minimize(&g, -truncation, truncation, 60);
    let window = adaptive_window(&g, mode, baseline, truncation);
    let segments = axis_segments(&g, baseline, window, truncation);
    let shifted_expectation =
        integrate_segments(|z| math::exp(-(g(z) - baseline)), &segments, intervals);
    -baseline + math::ln(shifted_expectation)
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

    let slice1 = |z: f64| g(z, z2);
    let slice2 = |z: f64| g(z1, z);
    let segments1 = axis_segments(
        &slice1,
        baseline,
        adaptive_window(&slice1, z1, baseline, truncation),
        truncation,
    );
    let segments2 = axis_segments(
        &slice2,
        baseline,
        adaptive_window(&slice2, z2, baseline, truncation),
        truncation,
    );

    let shifted_expectation = integrate_segments(
        |z1| {
            integrate_segments(
                |z2| math::exp(-(g(z1, z2) - baseline)),
                &segments2,
                intervals,
            )
        },
        &segments1,
        intervals,
    );

    -baseline + math::ln(shifted_expectation)
}

/// Per-axis quadrature windows for [`reference_marginal_loglik_3d`], centred on the located mode
/// and sized from a finite-difference Hessian's inverse diagonal (the posterior's marginal
/// variances under a local Gaussian approximation). Falls back to the full `[-truncation,
/// truncation]` domain on every axis when that Hessian is not positive definite.
fn marginal_windows_3d<F: Fn(f64, f64, f64) -> f64>(
    g: &F,
    mode: [f64; 3],
    g_mode: f64,
    truncation: f64,
) -> [(f64, f64); 3] {
    let h = (truncation * 1e-4).max(1e-2);
    let at = |offsets: [f64; 3]| {
        g(
            mode[0] + offsets[0],
            mode[1] + offsets[1],
            mode[2] + offsets[2],
        )
    };
    let mut hessian = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        let mut plus = [0.0; 3];
        plus[i] = h;
        let mut minus = [0.0; 3];
        minus[i] = -h;
        hessian[i][i] = (at(plus) - 2.0 * g_mode + at(minus)) / (h * h);
        for j in (i + 1)..3 {
            let mut pp = [0.0; 3];
            pp[i] = h;
            pp[j] = h;
            let mut pm = pp;
            pm[j] = -h;
            let mut mp = pp;
            mp[i] = -h;
            let mut mm = [0.0; 3];
            mm[i] = -h;
            mm[j] = -h;
            let value = (at(pp) - at(pm) - at(mp) + at(mm)) / (4.0 * h * h);
            hessian[i][j] = value;
            hessian[j][i] = value;
        }
    }
    let full = [(-truncation, truncation); 3];
    // Explicit 3x3 inverse via cofactors (no shared linear-algebra dependency with production).
    let m = &hessian;
    let cofactor =
        |r0: usize, r1: usize, c0: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    let det = m[0][0] * cofactor(1, 2, 1, 2) - m[0][1] * cofactor(1, 2, 0, 2)
        + m[0][2] * cofactor(1, 2, 0, 1);
    let inverse_diagonal = [
        cofactor(1, 2, 1, 2) / det,
        cofactor(0, 2, 0, 2) / det,
        cofactor(0, 1, 0, 1) / det,
    ];
    let leading_minors_positive = m[0][0] > 0.0 && cofactor(0, 1, 0, 1) > 0.0 && det > 0.0;
    if !(det.is_finite() && leading_minors_positive) {
        return full;
    }
    let mut windows = full;
    for axis in 0..3 {
        let variance = inverse_diagonal[axis];
        if !(variance.is_finite() && variance > 0.0) {
            return full;
        }
        let half_width = (12.0 * variance.sqrt()).clamp(0.25, truncation);
        windows[axis] = (
            (mode[axis] - half_width).max(-truncation),
            (mode[axis] + half_width).min(truncation),
        );
    }
    windows
}

/// Three-random-effect counterpart of [`reference_marginal_loglik_2d`] (issue #52 Stage 2): the
/// smallest oracle that covers one subject-level eta plus two occasion-level kappa groups, which is
/// the smallest design where a Stage 2 latent-treatment approximation (shrinking, washout
/// truncation, linearization) can be audited against something other than another Laplace
/// evaluation. `latent_chol` is the lower-triangular Cholesky factor `L` of the 3x3 prior
/// covariance, `latent = L z` for `z ~ N(0, I_3)`; the three standard-normal coordinates are
/// integrated by nesting the same windowed Simpson primitive three deep (Fubini), after the same
/// alternating golden-section centring the 2D oracle uses.
///
/// `data_conditional_nll` must be the data-only term, with the same double-counting caveat as
/// [`reference_marginal_loglik_1d`]. Cost is `(intervals + 1)^3` evaluations.
pub fn reference_marginal_loglik_3d<F: Fn(f64, f64, f64) -> f64>(
    data_conditional_nll: F,
    latent_chol: [[f64; 3]; 3],
    truncation: f64,
    intervals: usize,
) -> f64 {
    let g = |z1: f64, z2: f64, z3: f64| {
        let l = &latent_chol;
        data_conditional_nll(
            l[0][0] * z1,
            l[1][0] * z1 + l[1][1] * z2,
            l[2][0] * z1 + l[2][1] * z2 + l[2][2] * z3,
        )
    };

    let mut z = [0.0_f64; 3];
    let mut baseline = g(z[0], z[1], z[2]);
    // Alternating coordinate search converges slowly along a correlated ridge (e.g. an eta and a
    // kappa that enter a prediction through the same sum), so sweep more than the 2D oracle does.
    for _ in 0..40 {
        z[0] = golden_section_minimize(&|v| g(v, z[1], z[2]), -truncation, truncation, 40).0;
        z[1] = golden_section_minimize(&|v| g(z[0], v, z[2]), -truncation, truncation, 40).0;
        let (new_z3, new_baseline) =
            golden_section_minimize(&|v| g(z[0], z[1], v), -truncation, truncation, 40);
        z[2] = new_z3;
        baseline = new_baseline;
    }

    // Size each axis's window from the posterior's *marginal* spread `sqrt((H⁻¹)_ii)`, not the
    // conditional `1/sqrt(H_ii)` the 1D/2D oracles use: for a strongly correlated posterior the
    // conditional width along an axis is much narrower than the range the other coordinates'
    // mass actually sweeps that axis through, and a conditional-width window silently truncates it.
    let windows = marginal_windows_3d(&g, z, baseline, truncation);
    let slice1 = |v: f64| g(v, z[1], z[2]);
    let slice2 = |v: f64| g(z[0], v, z[2]);
    let slice3 = |v: f64| g(z[0], z[1], v);
    let segments1 = axis_segments(&slice1, baseline, windows[0], truncation);
    let segments2 = axis_segments(&slice2, baseline, windows[1], truncation);
    let segments3 = axis_segments(&slice3, baseline, windows[2], truncation);

    let shifted_expectation = integrate_segments(
        |z1| {
            integrate_segments(
                |z2| {
                    integrate_segments(
                        |z3| math::exp(-(g(z1, z2, z3) - baseline)),
                        &segments3,
                        intervals,
                    )
                },
                &segments2,
                intervals,
            )
        },
        &segments1,
        intervals,
    );

    -baseline + math::ln(shifted_expectation)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A random intercept is `Z = 1`, `G = ω²`: the elimination must reproduce the compound-symmetry
    /// closed form (a wrong log-determinant or a dropped off-diagonal term fails this).
    #[test]
    fn gaussian_marginal_matches_the_normal_intercept_closed_form() {
        let y = [1.3, 0.2, -0.7, 2.1, 0.9];
        let (theta, omega, sigma) = (0.4, 0.8, 0.5);
        let z: Vec<Vec<f64>> = y.iter().map(|_| vec![1.0]).collect();
        let value = reference_gaussian_marginal_loglik(
            &y,
            &[theta; 5],
            &[sigma * sigma; 5],
            &z,
            &[vec![omega * omega]],
        );
        let expected = reference_normal_intercept_marginal_loglik(&y, theta, omega, sigma);
        assert!((value - expected).abs() < 1e-12, "{value} vs {expected}");
    }

    /// A two-latent design with a slope, occasion-style columns and a correlated `G`, checked
    /// against the bivariate normal density written out by hand for n = 2.
    #[test]
    fn gaussian_marginal_matches_a_hand_expanded_bivariate_density() {
        let y = [0.9, 2.4];
        let mean = [1.0, 2.0];
        let residual = [0.04, 0.09];
        let z = vec![vec![1.0, 0.5], vec![2.0, 0.0]];
        let g = vec![vec![0.25, 0.05], vec![0.05, 0.16]];
        let entry = |i: usize, j: usize| -> f64 {
            let mut value = 0.0;
            for a in 0..2 {
                for b in 0..2 {
                    value += z[i][a] * g[a][b] * z[j][b];
                }
            }
            value + if i == j { residual[i] } else { 0.0 }
        };
        let (v00, v01, v11) = (entry(0, 0), entry(0, 1), entry(1, 1));
        let det = v00 * v11 - v01 * v01;
        let (d0, d1) = (y[0] - mean[0], y[1] - mean[1]);
        let quadratic = (v11 * d0 * d0 - 2.0 * v01 * d0 * d1 + v00 * d1 * d1) / det;
        let expected =
            -math::ln(2.0 * std::f64::consts::PI) - 0.5 * math::ln(det) - 0.5 * quadratic;
        let value = reference_gaussian_marginal_loglik(&y, &mean, &residual, &z, &g);
        assert!((value - expected).abs() < 1e-12, "{value} vs {expected}");
    }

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
        let expected = -0.5 * 2.0 * math::ln(2.0 * std::f64::consts::PI)
            - 0.5 * math::ln(det)
            - 0.5 * quadratic_form;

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
                + 0.5 * math::ln(2.0 * std::f64::consts::PI * sigma * sigma)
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
                + 0.5 * math::ln(2.0 * std::f64::consts::PI * sigma * sigma)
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
                + 0.5 * math::ln(2.0 * std::f64::consts::PI * sigma * sigma)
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

    #[test]
    fn marginal_loglik_3d_matches_2d_plus_1d_when_the_third_axis_is_independent() {
        let (omega1, omega2, omega3, rho): (f64, f64, f64, f64) = (0.6, 0.4, 0.5, 0.3);
        let sigma = 0.4;
        let (y1, y2, y3) = (1.3, -0.4, 0.7);
        let nll12 =
            |a: f64, b: f64| 0.5 * ((y1 - a - b).powi(2) + (y2 - b).powi(2)) / (sigma * sigma);
        let nll3 = |c: f64| 0.5 * (y3 - c).powi(2) / (sigma * sigma);
        // Correlated (eta1, eta2) block, independent eta3.
        let l21 = rho * omega2;
        let l22 = omega2 * (1.0 - rho * rho).sqrt();
        let three_d = reference_marginal_loglik_3d(
            |a, b, c| nll12(a, b) + nll3(c),
            [[omega1, 0.0, 0.0], [l21, l22, 0.0], [0.0, 0.0, omega3]],
            8.0,
            64,
        );
        let expected = reference_marginal_loglik_2d(nll12, [[omega1, 0.0], [l21, l22]], 8.0, 256)
            + reference_marginal_loglik_1d(nll3, omega3, 8.0, 1024);
        assert!(
            (three_d - expected).abs() < 1e-5,
            "three_d={three_d}, expected={expected}"
        );
    }

    #[test]
    fn marginal_loglik_3d_matches_a_closed_form_correlated_linear_gaussian_model() {
        // y1 = e1 + e2 + eps1, y2 = e1 + e3 + eps2 with a fully correlated 3x3 latent covariance
        // S = L Lᵀ: y ~ N(0, A S Aᵀ + sigma² I), A = [[1,1,0],[1,0,1]]. A direct 2x2 Gaussian
        // density, not a quadrature of any kind.
        let l = [[0.5, 0.0, 0.0], [0.2, 0.4, 0.0], [-0.1, 0.15, 0.3]];
        let sigma: f64 = 0.25;
        let (y1, y2) = (0.8, -0.3);
        let mut s = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] = (0..3).map(|k| l[i][k] * l[j][k]).sum();
            }
        }
        let a = [[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]];
        let mut c = [[0.0; 2]; 2];
        for p in 0..2 {
            for q in 0..2 {
                let mut value = 0.0;
                for i in 0..3 {
                    for j in 0..3 {
                        value += a[p][i] * s[i][j] * a[q][j];
                    }
                }
                c[p][q] = value + if p == q { sigma * sigma } else { 0.0 };
            }
        }
        let det = c[0][0] * c[1][1] - c[0][1] * c[1][0];
        let quadratic = (c[1][1] * y1 * y1 - 2.0 * c[0][1] * y1 * y2 + c[0][0] * y2 * y2) / det;
        let closed_form =
            -math::ln(2.0 * std::f64::consts::PI) - 0.5 * math::ln(det) - 0.5 * quadratic;

        let data_nll = |e1: f64, e2: f64, e3: f64| {
            let r1 = y1 - e1 - e2;
            let r2 = y2 - e1 - e3;
            0.5 * (r1 * r1 + r2 * r2) / (sigma * sigma)
                + math::ln(2.0 * std::f64::consts::PI * sigma * sigma)
        };
        let three_d = reference_marginal_loglik_3d(data_nll, l, 8.0, 96);
        assert!(
            (three_d - closed_form).abs() < 1e-4,
            "three_d={three_d}, closed_form={closed_form}"
        );
    }

    /// Brute-force `log ∫ exp(-g(z)) phi(z) dz` over `[-9, 9]` on a dense grid, with no window and no
    /// mode location: the truth the windowed oracle is judged against.
    fn brute_force_log_marginal(g: impl Fn(f64) -> f64, panels: usize) -> f64 {
        let minimum = (0..=2000)
            .map(|i| g(-9.0 + 18.0 * i as f64 / 2000.0))
            .fold(f64::INFINITY, f64::min);
        let integral = reference_simpson_normal_expectation_on_interval(
            |z| math::exp(-(g(z) - minimum)),
            -9.0,
            9.0,
            panels,
        );
        -minimum + math::ln(integral)
    }

    /// The pre-#265 oracle, kept here only as the control that proves the regression tests below
    /// target the defect: one curvature window per axis, no tail check.
    fn curvature_window_only_1d(g: impl Fn(f64) -> f64, truncation: f64, intervals: usize) -> f64 {
        let (mode, baseline) = golden_section_minimize(&g, -truncation, truncation, 60);
        let (lo, hi) = adaptive_window(&g, mode, baseline, truncation);
        let shifted = reference_simpson_normal_expectation_on_interval(
            |z| math::exp(-(g(z) - baseline)),
            lo,
            hi,
            intervals,
        );
        -baseline + math::ln(shifted)
    }

    /// One-compartment IV bolus with `k = k0 exp(eta)` and sparse, noisy observations: as eta goes to
    /// minus infinity the elimination rate goes to zero, the predictions saturate at the dose
    /// concentration, and the data likelihood flattens into a plateau the posterior carries mass on.
    fn weakly_identified_nll(eta: f64) -> f64 {
        let (concentration, k0, sigma) = (100.0_f64, 0.01_f64, 25.0_f64);
        let observations = [(2.0_f64, 90.0_f64), (8.0, 70.0)];
        observations
            .iter()
            .map(|&(t, y)| {
                let prediction = concentration * math::exp(-k0 * math::exp(eta) * t);
                0.5 * ((y - prediction) / sigma).powi(2)
            })
            .sum()
    }

    #[test]
    fn marginal_loglik_1d_integrates_the_plateau_tail_of_a_weakly_identified_posterior() {
        // omega = 12 (log-rate SD) makes the posterior in z-units narrow (a ~0.1 wide peak) beside a
        // plateau carrying a large share of the prior mass: curvature-window-only is 0.37 nats off.
        let omega = 12.0;
        let g = |z: f64| weakly_identified_nll(omega * z);
        let truth = brute_force_log_marginal(g, 200_000);
        let doubled = brute_force_log_marginal(g, 400_000);
        assert!((truth - doubled).abs() < 1e-8, "truth not converged");

        // The control: the curvature window alone misses the tail by a clearly visible amount.
        let windowed_only = curvature_window_only_1d(g, 9.0, 600);
        assert!(
            (windowed_only - truth).abs() > 0.1,
            "control no longer exhibits the defect: windowed={windowed_only}, truth={truth}"
        );

        let oracle = reference_marginal_loglik_1d(weakly_identified_nll, omega, 9.0, 600);
        assert!(
            (oracle - truth).abs() < 1e-4,
            "oracle={oracle}, truth={truth}, windowed_only={windowed_only}"
        );
    }

    #[test]
    fn marginal_loglik_2d_integrates_the_plateau_tail_of_a_weakly_identified_axis() {
        // A weakly identified axis beside a well identified Gaussian one, uncorrelated, so the exact
        // 2D marginal is the sum of the two 1D marginals (Fubini).
        let (omega1, omega2, sigma2, y2) = (12.0_f64, 0.8_f64, 0.4_f64, 0.5_f64);
        let nll2 = |eta: f64| 0.5 * ((y2 - eta) / sigma2).powi(2);
        let truth = brute_force_log_marginal(|z| weakly_identified_nll(omega1 * z), 200_000)
            + brute_force_log_marginal(|z| nll2(omega2 * z), 200_000);
        let oracle = reference_marginal_loglik_2d(
            |a, b| weakly_identified_nll(a) + nll2(b),
            [[omega1, 0.0], [0.0, omega2]],
            9.0,
            400,
        );
        assert!(
            (oracle - truth).abs() < 1e-3,
            "oracle={oracle}, truth={truth}"
        );
    }

    #[test]
    fn a_well_identified_axis_keeps_the_single_curvature_window() {
        // The tail probe must not fire for a Gaussian posterior (its tails are ~1e-30 of the mass),
        // so the segmentation is the one window and the result is unchanged.
        let g = |z: f64| 0.5 * ((1.3 - 0.6 * z) / 0.4).powi(2);
        let (mode, baseline) = golden_section_minimize(&g, -8.0, 8.0, 60);
        let window = adaptive_window(&g, mode, baseline, 8.0);
        assert_eq!(axis_segments(&g, baseline, window, 8.0), vec![window]);
    }
}
