//! Independent reference implementations for Erlang and Savic transit absorption kinetics.
//!
//! Provides two algorithmically independent oracles:
//! 1. `transit_absorption_matrix_exponential`: An explicit $(N + p)$-compartment linear ODE state
//!    space solved via matrix exponential (scaling and squaring) for integer $N$.
//! 2. `transit_absorption_quadrature`: An adaptive Simpson quadrature oracle evaluating the exact
//!    convolution integral $\int_0^t \tau^{N-1} e^{-(k_{\mathrm{tr}} - \mu_j)\tau} d\tau$ for arbitrary
//!    continuous $N > 0$.
//!
//! Neither oracle shares code or series formulations with `mantra-engine`'s positive-term series kernel.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::excessive_precision
)]
use mantra_types::math;

use std::f64::consts::PI;

/// Independent Lanczos approximation for $\ln \Gamma(x)$ ($x > 0$).
pub fn independent_lgamma(x: f64) -> f64 {
    if x <= 0.0 {
        return f64::NAN;
    }
    // Lanczos g=7 coefficients (Spouge/Lanczos formula)
    const COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.138571095831171815,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * math::ln(2.0 * PI) + (z + 0.5) * math::ln(t) - t + math::ln(sum)
}

/// Recursive adaptive Simpson quadrature over $[a, b]$.
pub fn adaptive_simpson<F: Fn(f64) -> f64>(
    f: &F,
    a: f64,
    b: f64,
    eps: f64,
    max_depth: usize,
) -> f64 {
    let c = 0.5 * (a + b);
    let fa = f(a);
    let fb = f(b);
    let fc = f(c);
    let s = (b - a) / 6.0 * (fa + 4.0 * fc + fb);
    adaptive_simpson_step(f, a, b, fa, fb, fc, s, eps, max_depth)
}

fn adaptive_simpson_step<F: Fn(f64) -> f64>(
    f: &F,
    a: f64,
    b: f64,
    fa: f64,
    fb: f64,
    fc: f64,
    s: f64,
    eps: f64,
    depth: usize,
) -> f64 {
    let d = 0.5 * (a + c_mid(a, b));
    let e = 0.5 * (c_mid(a, b) + b);
    let fd = f(d);
    let fe = f(e);
    let h = b - a;
    let sl = h / 12.0 * (fa + 4.0 * fd + fc);
    let sr = h / 12.0 * (fc + 4.0 * fe + fb);
    let s2 = sl + sr;
    if depth == 0 || (s2 - s).abs() <= 15.0 * eps {
        s2 + (s2 - s) / 15.0
    } else {
        adaptive_simpson_step(f, a, c_mid(a, b), fa, fc, fd, sl, eps / 2.0, depth - 1)
            + adaptive_simpson_step(f, c_mid(a, b), b, fc, fb, fe, sr, eps / 2.0, depth - 1)
    }
}

#[inline]
fn c_mid(a: f64, b: f64) -> f64 {
    0.5 * (a + b)
}

/// Computes eigenvalues and central-compartment Sylvester projector weights for mammillary disposition.
///
/// Returns `Vec<(c_j, mu_j)>` where the central impulse response is $h_1(t) = \sum_j c_j e^{-\mu_j t}$.
pub fn mammillary_central_spectral_decomposition(
    cl: f64,
    v1: f64,
    peripherals: &[(f64, f64)],
) -> Vec<(f64, f64)> {
    let k10 = cl / v1;
    if peripherals.is_empty() {
        return vec![(1.0, k10)];
    }
    if peripherals.len() == 1 {
        let (q1, v2) = peripherals[0];
        let k12 = q1 / v1;
        let k21 = q1 / v2;
        let s = k10 + k12 + k21;
        let p = k10 * k21;
        let disc = (s * s - 4.0 * p).max(0.0).sqrt();
        let mu1 = 0.5 * (s + disc);
        let mu2 = 0.5 * (s - disc);
        let diff = mu1 - mu2;
        if diff.abs() < 1e-15 {
            return vec![(1.0, mu1)];
        }
        let c1 = ((k10 + k12) - mu2) / diff;
        let c2 = (mu1 - (k10 + k12)) / diff;
        return vec![(c1, mu1), (c2, mu2)];
    }

    // General p-peripheral case via diagonally symmetrized Jacobi algorithm
    let n_comp = 1 + peripherals.len();
    let mut k = vec![vec![0.0; n_comp]; n_comp];
    let mut sum_k1j = k10;
    for (idx, &(q, v_p)) in peripherals.iter().enumerate() {
        let k1p = q / v1;
        let kp1 = q / v_p;
        sum_k1j += k1p;
        k[0][1 + idx] = kp1;
        k[1 + idx][0] = k1p;
        k[1 + idx][1 + idx] = -kp1;
    }
    k[0][0] = -sum_k1j;

    let mut volumes = vec![v1];
    for &(_, v_p) in peripherals {
        volumes.push(v_p);
    }
    // `D^-1 K D` with `D = diag(sqrt(V))` is symmetric: `K[0][p] sqrt(V_p / V_1)` and
    // `K[p][0] sqrt(V_1 / V_p)` are both `Q_p / sqrt(V_1 V_p)`. (The ratio was inverted before
    // issue #275, which made this matrix asymmetric and the branch wrong for unequal volumes.)
    let mut s_mat = vec![vec![0.0; n_comp]; n_comp];
    for i in 0..n_comp {
        for j in 0..n_comp {
            s_mat[i][j] = k[i][j] * (volumes[j] / volumes[i]).sqrt();
        }
    }
    let mut a = vec![vec![0.0; n_comp]; n_comp];
    for i in 0..n_comp {
        for j in 0..n_comp {
            a[i][j] = -s_mat[i][j];
        }
    }
    let mut v = vec![vec![0.0; n_comp]; n_comp];
    for i in 0..n_comp {
        v[i][i] = 1.0;
    }
    // Largest-pivot Jacobi to a tolerance relative to the matrix, with a size-derived cap that is
    // an explicit failure (issue #275: this used to stop after 100 rotations at an absolute
    // tolerance and use whatever diagonal it had).
    let scale = a
        .iter()
        .flatten()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    let tolerance = 1e-14 * scale;
    let max_rotations = 100 * n_comp * n_comp;
    let mut rotations = 0usize;
    loop {
        let mut max_off = 0.0;
        let mut p_idx = 0;
        let mut q_idx = 1;
        for i in 0..n_comp {
            for j in (i + 1)..n_comp {
                if a[i][j].abs() > max_off {
                    max_off = a[i][j].abs();
                    p_idx = i;
                    q_idx = j;
                }
            }
        }
        if max_off <= tolerance {
            break;
        }
        assert!(
            rotations < max_rotations,
            "mammillary spectral decomposition: {n_comp}x{n_comp} rate matrix not diagonal after \
{max_rotations} Jacobi rotations (largest off-diagonal entry {max_off:e})"
        );
        rotations += 1;
        let diff = a[q_idx][q_idx] - a[p_idx][p_idx];
        let t = if diff.abs() < 1e-30 {
            1.0
        } else {
            let theta = diff / (2.0 * a[p_idx][q_idx]);
            let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
            sign / (theta.abs() + (1.0 + theta * theta).sqrt())
        };
        let cos = 1.0 / (1.0 + t * t).sqrt();
        let sin = t * cos;
        let tau = sin / (1.0 + cos);

        let apq = a[p_idx][q_idx];
        a[p_idx][q_idx] = 0.0;
        a[q_idx][p_idx] = 0.0;
        a[p_idx][p_idx] -= t * apq;
        a[q_idx][q_idx] += t * apq;

        for r in 0..n_comp {
            if r != p_idx && r != q_idx {
                let arp = a[r][p_idx];
                let arq = a[r][q_idx];
                a[r][p_idx] = arp - sin * (arq + tau * arp);
                a[p_idx][r] = a[r][p_idx];
                a[r][q_idx] = arq + sin * (arp - tau * arq);
                a[q_idx][r] = a[r][q_idx];
            }
        }
        for r in 0..n_comp {
            let vrp = v[r][p_idx];
            let vrq = v[r][q_idx];
            v[r][p_idx] = vrp - sin * (vrq + tau * vrp);
            v[r][q_idx] = vrq + sin * (vrp - tau * vrq);
        }
    }

    let mut result = Vec::with_capacity(n_comp);
    for j in 0..n_comp {
        let mu_j = a[j][j];
        let c_j = v[0][j] * v[0][j];
        result.push((c_j, mu_j));
    }
    result
}

/// Independent continuous-N transit absorption prediction using adaptive Simpson quadrature.
///
/// Evaluates the exact convolution integral:
/// $$C(t) = \frac{D \cdot F}{V_c} \frac{k_{\mathrm{tr}}^N}{\Gamma(N)} \sum_{j=1}^p c_j e^{-\mu_j t} \int_0^t \tau^{N-1} e^{-(k_{\mathrm{tr}} - \mu_j)\tau} d\tau$$
pub fn transit_absorption_quadrature(
    dose: f64,
    bioavailability: Option<f64>,
    ktr: f64,
    n: f64,
    cl: f64,
    v1: f64,
    peripherals: &[(f64, f64)],
    t: f64,
) -> f64 {
    if t <= 0.0 || dose <= 0.0 {
        return 0.0;
    }
    let f_bio = bioavailability.unwrap_or(1.0);
    let modes = mammillary_central_spectral_decomposition(cl, v1, peripherals);
    let ln_gamma_n = independent_lgamma(n);
    let log_prefactor = n * math::ln(ktr) - ln_gamma_n;
    let prefactor = math::exp(log_prefactor);

    let mut central_amount = 0.0;
    for (c_j, mu_j) in modes {
        let delta = ktr - mu_j;
        let integrand = |tau: f64| {
            if tau <= 0.0 {
                0.0
            } else {
                math::powf(tau, n - 1.0) * math::exp(-delta * tau)
            }
        };
        let b = if delta > 0.0 {
            t.min((n + 40.0) / delta)
        } else {
            t
        };
        let integral = adaptive_simpson(&integrand, 0.0, b, 1e-14, 50);
        let mode_val = c_j * math::exp(-mu_j * t) * integral;
        central_amount += mode_val;
    }

    dose * f_bio * prefactor * central_amount / v1
}

/// Independent matrix exponential calculator via scaling and squaring.
pub fn matrix_exponential(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut norm = 0.0;
    for j in 0..n {
        let mut col_sum = 0.0;
        for i in 0..n {
            col_sum += a[i][j].abs();
        }
        if col_sum > norm {
            norm = col_sum;
        }
    }
    let mut m = 0;
    let mut scaled_norm = norm;
    while scaled_norm > 0.5 {
        scaled_norm *= 0.5;
        m += 1;
    }
    let factor = 0.5_f64.powi(m);
    let mut a_scaled = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            a_scaled[i][j] = a[i][j] * factor;
        }
    }

    let mut exp_a = vec![vec![0.0; n]; n];
    for i in 0..n {
        exp_a[i][i] = 1.0;
    }
    let mut term = exp_a.clone();
    for k in 1..=20 {
        let mut next_term = vec![vec![0.0; n]; n];
        for i in 0..n {
            for l in 0..n {
                let term_il = term[i][l];
                if term_il != 0.0 {
                    for j in 0..n {
                        next_term[i][j] += term_il * a_scaled[l][j];
                    }
                }
            }
        }
        for i in 0..n {
            for j in 0..n {
                next_term[i][j] /= k as f64;
                exp_a[i][j] += next_term[i][j];
            }
        }
        term = next_term;
    }

    for _ in 0..m {
        let mut squared = vec![vec![0.0; n]; n];
        for i in 0..n {
            for k in 0..n {
                let aik = exp_a[i][k];
                if aik != 0.0 {
                    for j in 0..n {
                        squared[i][j] += aik * exp_a[k][j];
                    }
                }
            }
        }
        exp_a = squared;
    }
    exp_a
}

/// Independent integer-N Erlang transit absorption prediction via full matrix exponential ODE chain.
///
/// State vector:
/// $x = [A_{\mathrm{tr}, 1}, \dots, A_{\mathrm{tr}, N}, A_c, A_{p, 1}, \dots]^T$
///
/// Dimensions: $N + 1 + \text{peripherals.len()}$.
pub fn transit_absorption_matrix_exponential(
    dose: f64,
    bioavailability: Option<f64>,
    ktr: f64,
    n_int: usize,
    cl: f64,
    v1: f64,
    peripherals: &[(f64, f64)],
    t: f64,
) -> f64 {
    if t <= 0.0 || dose <= 0.0 || n_int == 0 {
        return 0.0;
    }
    let f_bio = bioavailability.unwrap_or(1.0);
    let total_comp = n_int + 1 + peripherals.len();
    let mut k_mat = vec![vec![0.0; total_comp]; total_comp];

    // Transit chain: dA_1/dt = -ktr A_1; dA_k/dt = ktr A_{k-1} - ktr A_k
    for k in 0..n_int {
        k_mat[k][k] = -ktr;
        if k > 0 {
            k_mat[k][k - 1] = ktr;
        }
    }

    // Central compartment index is n_int
    let central_idx = n_int;
    // Input into central from last transit compartment: +ktr A_{n_int-1}
    k_mat[central_idx][n_int - 1] = ktr;

    // Elimination and peripheral transfers
    let k10 = cl / v1;
    let mut sum_k1j = k10;
    for (p_idx, &(q_p, v_p)) in peripherals.iter().enumerate() {
        let periph_idx = central_idx + 1 + p_idx;
        let k1p = q_p / v1;
        let kp1 = q_p / v_p;
        sum_k1j += k1p;
        k_mat[central_idx][periph_idx] = kp1;
        k_mat[periph_idx][central_idx] = k1p;
        k_mat[periph_idx][periph_idx] = -kp1;
    }
    k_mat[central_idx][central_idx] = -sum_k1j;

    let mut k_t = vec![vec![0.0; total_comp]; total_comp];
    for i in 0..total_comp {
        for j in 0..total_comp {
            k_t[i][j] = k_mat[i][j] * t;
        }
    }

    let exp_k_t = matrix_exponential(&k_t);
    let dose_amount = dose * f_bio;
    let central_amount = exp_k_t[central_idx][0] * dose_amount;

    central_amount / v1
}

/// Independent multi-dose transit absorption prediction via superposition of quadrature evaluations.
pub fn transit_absorption_multi_dose_quadrature(
    doses: &[(f64, f64)], // (time, amount)
    bioavailability: Option<f64>,
    ktr: f64,
    n: f64,
    cl: f64,
    v1: f64,
    peripherals: &[(f64, f64)],
    t: f64,
) -> f64 {
    let mut total = 0.0;
    for &(t_dose, amount) in doses {
        if t >= t_dose {
            total += transit_absorption_quadrature(
                amount,
                bioavailability,
                ktr,
                n,
                cl,
                v1,
                peripherals,
                t - t_dose,
            );
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The general branch (two or more peripherals) against quantities that do not come from an
    /// eigensolver: every rate `mu_j` is a root of the mammillary secular equation
    /// `k10 + sum k1p - mu - sum k1p kp1 / (kp1 - mu) = 0`, and its weight is the residue
    /// `c_j = 1 / (1 + sum k1p kp1 / (kp1 - mu_j)^2)` of the central transfer function. Twelve
    /// compartments is past what the old 100-rotation cap could diagonalize (issue #275); a hundred
    /// is there to show the budget grows with the matrix.
    #[test]
    fn mammillary_spectral_decomposition_satisfies_the_secular_equation() {
        for peripheral_count in [2usize, 3, 11, 99] {
            let cl = 4.0;
            let v1 = 20.0;
            let peripherals: Vec<(f64, f64)> = (0..peripheral_count)
                .map(|p| (0.6 + 0.45 * p as f64, 8.0 + 13.0 * ((p * 7) % 11) as f64))
                .collect();
            let k10 = cl / v1;
            let k1p: Vec<f64> = peripherals.iter().map(|(q, _)| q / v1).collect();
            let kp1: Vec<f64> = peripherals.iter().map(|(q, v)| q / v).collect();
            let central_exit: f64 = k10 + k1p.iter().sum::<f64>();

            let modes = mammillary_central_spectral_decomposition(cl, v1, &peripherals);
            assert_eq!(modes.len(), peripheral_count + 1);
            for &(c, mu) in &modes {
                let secular: f64 = central_exit
                    - mu
                    - k1p
                        .iter()
                        .zip(&kp1)
                        .map(|(a, b)| a * b / (b - mu))
                        .sum::<f64>();
                let slope: f64 = 1.0
                    + k1p
                        .iter()
                        .zip(&kp1)
                        .map(|(a, b)| a * b / (b - mu).powi(2))
                        .sum::<f64>();
                // `secular / slope` is the Newton correction to `mu`: its distance from the root.
                assert!(
                    (secular / slope).abs() < 1e-11 * mu.abs().max(1e-3),
                    "{peripheral_count} peripherals: mu={mu:e} is {:e} from a root",
                    secular / slope
                );
                assert!(
                    (c - 1.0 / slope).abs() < 1e-9,
                    "{peripheral_count} peripherals: weight {c:e} vs residue {:e}",
                    1.0 / slope
                );
            }
            let weight_sum: f64 = modes.iter().map(|(c, _)| c).sum();
            let rate_sum: f64 = modes.iter().map(|(_, mu)| mu).sum();
            let initial_slope: f64 = modes.iter().map(|(c, mu)| c * mu).sum();
            assert!((weight_sum - 1.0).abs() < 1e-12);
            assert!((rate_sum - (central_exit + kp1.iter().sum::<f64>())).abs() < 1e-11);
            assert!((initial_slope - central_exit).abs() < 1e-11);
        }
    }

    #[test]
    fn matrix_exponential_and_quadrature_agree_for_integer_n() {
        let dose = 100.0;
        let bio = Some(0.9);
        let ktr = 1.2;
        let cl = 4.0;
        let v1 = 20.0;

        // Test 1-compartment, N = 1, 2, 3 across several time points
        for n in [1, 2, 3] {
            for &t in &[0.1, 0.5, 1.0, 2.5, 5.0, 10.0] {
                let c_expm =
                    transit_absorption_matrix_exponential(dose, bio, ktr, n, cl, v1, &[], t);
                let c_quad =
                    transit_absorption_quadrature(dose, bio, ktr, n as f64, cl, v1, &[], t);
                let diff = (c_expm - c_quad).abs();
                let rel = diff / c_expm.max(1e-12);
                assert!(
                    rel < 1e-8,
                    "N={n}, t={t}: expm={c_expm}, quad={c_quad}, rel_diff={rel}"
                );
            }
        }

        // Test 2-compartment (central + 1 peripheral), N = 2, 3
        let peripherals = vec![(2.0, 50.0)];
        for n in [2, 3] {
            for &t in &[0.2, 1.0, 3.0, 8.0] {
                let c_expm = transit_absorption_matrix_exponential(
                    dose,
                    bio,
                    ktr,
                    n,
                    cl,
                    v1,
                    &peripherals,
                    t,
                );
                let c_quad = transit_absorption_quadrature(
                    dose,
                    bio,
                    ktr,
                    n as f64,
                    cl,
                    v1,
                    &peripherals,
                    t,
                );
                let diff = (c_expm - c_quad).abs();
                let rel = diff / c_expm.max(1e-12);
                assert!(
                    rel < 1e-8,
                    "2-comp N={n}, t={t}: expm={c_expm}, quad={c_quad}, rel_diff={rel}"
                );
            }
        }
    }

    #[test]
    fn multi_dose_superposition_matches_single_dose_identity() {
        let doses = vec![(0.0, 50.0), (0.0, 50.0)];
        let c_multi =
            transit_absorption_multi_dose_quadrature(&doses, None, 1.5, 2.5, 5.0, 25.0, &[], 2.0);
        let c_single = transit_absorption_quadrature(100.0, None, 1.5, 2.5, 5.0, 25.0, &[], 2.0);
        assert!((c_multi - c_single).abs() < 1e-12);
    }
}
