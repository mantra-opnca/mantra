//! Independent reference algorithms and analytical oracles for optimization.
//!
//! Per MANTRA's scientific invariants, these reference implementations share types with
//! production but NO algorithms or code. They serve as independent ground-truth oracles:
//! 1. Exact quadratic inverse Hessian recovery (Nocedal & Wright Theorem 6.1: on a quadratic
//!    surface $f(x) = \frac{1}{2} x^T A x - b^T x$ with $A \succ 0$, BFGS with exact line search
//!    recovers $H_d = A^{-1}$ in $d$ steps).
//! 2. Nocedal (1980) L-BFGS two-loop recursion vs. explicit unrolled dense BFGS matrix operator.
//! 3. Powell (1978) damping modification under adversarial non-convex curvature ($s^T y \le 0$).
//! 4. Riemannian isometric vector transport ($\langle \mathcal{T}(u), \mathcal{T}(v) \rangle_{G_{k+1}} = \langle u, v \rangle_{G_k}$)
//!    and Riemannian secant satisfaction ($\mathcal{H}_{k+1} \bar{y}_k = s_k$).

#![allow(clippy::needless_range_loop)]

/// Evaluates a quadratic objective $f(x) = \frac{1}{2} x^T A x - b^T x$.
pub fn quadratic_objective(a: &[Vec<f64>], b: &[f64], x: &[f64]) -> f64 {
    let d = x.len();
    let mut ax = vec![0.0; d];
    for i in 0..d {
        ax[i] = (0..d).map(|j| a[i][j] * x[j]).sum::<f64>();
    }
    let half_x_ax = 0.5 * (0..d).map(|i| x[i] * ax[i]).sum::<f64>();
    let bx = (0..d).map(|i| b[i] * x[i]).sum::<f64>();
    half_x_ax - bx
}

/// Evaluates the gradient of a quadratic objective: $\nabla f(x) = A x - b$.
pub fn quadratic_gradient(a: &[Vec<f64>], b: &[f64], x: &[f64]) -> Vec<f64> {
    let d = x.len();
    let mut grad = vec![0.0; d];
    for i in 0..d {
        let ax_i = (0..d).map(|j| a[i][j] * x[j]).sum::<f64>();
        grad[i] = ax_i - b[i];
    }
    grad
}

/// Solves exact line search for quadratic along direction $p$:
/// $\alpha = -\frac{g^T p}{p^T A p}$.
pub fn quadratic_exact_step(a: &[Vec<f64>], g: &[f64], p: &[f64]) -> f64 {
    let d = p.len();
    let g_dot_p = (0..d).map(|i| g[i] * p[i]).sum::<f64>();
    let mut ap = vec![0.0; d];
    for i in 0..d {
        ap[i] = (0..d).map(|j| a[i][j] * p[j]).sum::<f64>();
    }
    let p_ap = (0..d).map(|i| p[i] * ap[i]).sum::<f64>();
    -g_dot_p / p_ap
}

/// Independent reference BFGS implementation for quadratic problems.
/// Returns $(x_k, H_k)$ after $max\_iters$.
pub fn reference_quadratic_bfgs(
    a: &[Vec<f64>],
    b: &[f64],
    x0: &[f64],
    max_iters: usize,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let d = x0.len();
    let mut x = x0.to_vec();
    let mut h = vec![vec![0.0; d]; d];
    for i in 0..d {
        h[i][i] = 1.0;
    }

    for _ in 0..max_iters {
        let g = quadratic_gradient(a, b, &x);
        let g_norm_sq = (0..d).map(|i| g[i] * g[i]).sum::<f64>();
        if g_norm_sq < 1e-24 {
            break;
        }

        // Search direction p = -H g
        let mut p = vec![0.0; d];
        for i in 0..d {
            p[i] = -(0..d).map(|j| h[i][j] * g[j]).sum::<f64>();
        }

        // Exact line search
        let alpha = quadratic_exact_step(a, &g, &p);
        let s: Vec<f64> = p.iter().map(|&pi| alpha * pi).collect();
        let next_x: Vec<f64> = x.iter().zip(&s).map(|(&xi, &si)| xi + si).collect();
        let next_g = quadratic_gradient(a, b, &next_x);
        let y: Vec<f64> = next_g.iter().zip(&g).map(|(&ng, &gi)| ng - gi).collect();

        let s_dot_y = (0..d).map(|i| s[i] * y[i]).sum::<f64>();
        if s_dot_y > 1e-15 {
            let rho = 1.0 / s_dot_y;
            // H_{k+1} = (I - rho s y^T) H (I - rho y s^T) + rho s s^T
            let mut v = vec![vec![0.0; d]; d];
            for i in 0..d {
                for j in 0..d {
                    let delta_ij = if i == j { 1.0 } else { 0.0 };
                    v[i][j] = delta_ij - rho * s[i] * y[j];
                }
            }
            // vh = V * H
            let mut vh = vec![vec![0.0; d]; d];
            for i in 0..d {
                for j in 0..d {
                    vh[i][j] = (0..d).map(|k| v[i][k] * h[k][j]).sum::<f64>();
                }
            }
            // next_h = vh * V^T + rho * s * s^T
            let mut next_h = vec![vec![0.0; d]; d];
            for i in 0..d {
                for j in 0..d {
                    let term1 = (0..d).map(|k| vh[i][k] * v[j][k]).sum::<f64>();
                    let term2 = rho * s[i] * s[j];
                    next_h[i][j] = term1 + term2;
                }
            }
            h = next_h;
        }

        x = next_x;
    }

    (x, h)
}

/// Independent unrolled dense BFGS operator for a sequence of secant pairs $\{(s_j, y_j)\}$.
/// Starting from initial matrix $H_0 = \gamma I$, explicitly forms the product:
/// $H_m = \left(\prod_{j=m-1}^0 V_j\right) H_0 \left(\prod_{j=0}^{m-1} V_j^T\right) + \sum_{j=0}^{m-1} \dots$
pub fn reference_dense_bfgs_unroll(
    history_s: &[Vec<f64>],
    history_y: &[Vec<f64>],
    gamma: f64,
) -> Vec<Vec<f64>> {
    assert_eq!(history_s.len(), history_y.len());
    let m = history_s.len();
    if m == 0 {
        return vec![];
    }
    let d = history_s[0].len();
    let mut h = vec![vec![0.0; d]; d];
    for i in 0..d {
        h[i][i] = gamma;
    }

    for (s, y) in history_s.iter().zip(history_y) {
        let s_dot_y = (0..d).map(|i| s[i] * y[i]).sum::<f64>();
        if s_dot_y <= 1e-15 {
            continue;
        }
        let rho = 1.0 / s_dot_y;
        let mut next_h = vec![vec![0.0; d]; d];
        for i in 0..d {
            for j in 0..d {
                let hy_i = (0..d).map(|k| h[i][k] * y[k]).sum::<f64>();
                let yh_j = (0..d).map(|k| y[k] * h[k][j]).sum::<f64>();
                let yhy = (0..d)
                    .map(|k| y[k] * (0..d).map(|l| h[k][l] * y[l]).sum::<f64>())
                    .sum::<f64>();
                next_h[i][j] = h[i][j] - rho * (s[i] * yh_j + hy_i * s[j])
                    + rho * rho * (s_dot_y + yhy) * s[i] * s[j];
            }
        }
        h = next_h;
    }

    h
}

/// Independent reference implementation of Powell (1978) damping.
/// Given step $s$, gradient difference $y$, and inverse Hessian approximation $H$ (or $B = H^{-1}$):
/// Returns damped vector $\bar{y}$ and curvature $s^T \bar{y}$.
pub fn reference_powell_damped_vector(
    s: &[f64],
    y: &[f64],
    b_matrix: &[Vec<f64>],
) -> (Vec<f64>, f64) {
    let d = s.len();
    let s_dot_y = (0..d).map(|i| s[i] * y[i]).sum::<f64>();

    // s^T B s
    let mut bs = vec![0.0; d];
    for i in 0..d {
        bs[i] = (0..d).map(|j| b_matrix[i][j] * s[j]).sum::<f64>();
    }
    let s_bs = (0..d).map(|i| s[i] * bs[i]).sum::<f64>();

    if s_bs > 0.0 && s_dot_y < 0.2 * s_bs {
        let theta = (0.8 * s_bs) / (s_bs - s_dot_y);
        let y_bar: Vec<f64> = (0..d)
            .map(|i| theta * y[i] + (1.0 - theta) * bs[i])
            .collect();
        let s_ybar = (0..d).map(|i| s[i] * y_bar[i]).sum::<f64>();
        (y_bar, s_ybar)
    } else {
        (y.to_vec(), s_dot_y)
    }
}

/// Computes the difference $|\langle \mathcal{T}(u), \mathcal{T}(v) \rangle_{G_{k+1}} - \langle u, v \rangle_{G_k}|$
/// for isometric vector transport $\mathcal{T}(v) = L_{next}^{-T} L_k^T v$.
pub fn verify_riemannian_isometry(
    lower_k: &[Vec<f64>],
    lower_next: &[Vec<f64>],
    u: &[f64],
    v: &[f64],
) -> f64 {
    let d = u.len();

    // <u, v>_{G_k} = u^T L_k L_k^T v = (L_k^T u)^T (L_k^T v)
    let mut lk_t_u = vec![0.0; d];
    let mut lk_t_v = vec![0.0; d];
    for i in 0..d {
        lk_t_u[i] = (i..d).map(|j| lower_k[j][i] * u[j]).sum::<f64>();
        lk_t_v[i] = (i..d).map(|j| lower_k[j][i] * v[j]).sum::<f64>();
    }
    let inner_k = (0..d).map(|i| lk_t_u[i] * lk_t_v[i]).sum::<f64>();

    // Transport u and v: T(u) solves L_{next}^T T(u) = L_k^T u
    let mut tu = vec![0.0; d];
    let mut tv = vec![0.0; d];
    for i in (0..d).rev() {
        tu[i] = (lk_t_u[i] - (i + 1..d).map(|j| lower_next[j][i] * tu[j]).sum::<f64>())
            / lower_next[i][i];
        tv[i] = (lk_t_v[i] - (i + 1..d).map(|j| lower_next[j][i] * tv[j]).sum::<f64>())
            / lower_next[i][i];
    }

    // <T(u), T(v)>_{G_{next}} = (L_{next}^T tu)^T (L_{next}^T tv)
    let mut lnext_t_tu = vec![0.0; d];
    let mut lnext_t_tv = vec![0.0; d];
    for i in 0..d {
        lnext_t_tu[i] = (i..d).map(|j| lower_next[j][i] * tu[j]).sum::<f64>();
        lnext_t_tv[i] = (i..d).map(|j| lower_next[j][i] * tv[j]).sum::<f64>();
    }
    let inner_next = (0..d).map(|i| lnext_t_tu[i] * lnext_t_tv[i]).sum::<f64>();

    (inner_next - inner_k).abs()
}

/// Solves linear system $M x = b$ for small square matrix $M$ via Gaussian elimination.
fn reference_solve_system(m: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = m.len();
    let mut aug: Vec<Vec<f64>> = m
        .iter()
        .zip(b)
        .map(|(row, &rhs)| {
            let mut r = row.clone();
            r.push(rhs);
            r
        })
        .collect();

    for col in 0..n {
        let mut max_row = col;
        let mut max_val = aug[col][col].abs();
        for row in (col + 1)..n {
            if aug[row][col].abs() > max_val {
                max_val = aug[row][col].abs();
                max_row = row;
            }
        }
        aug.swap(col, max_row);
        let pivot = aug[col][col];
        for j in col..=n {
            aug[col][j] /= pivot;
        }
        for row in 0..n {
            if row != col {
                let factor = aug[row][col];
                for j in col..=n {
                    let val = aug[col][j];
                    aug[row][j] -= factor * val;
                }
            }
        }
    }

    (0..n).map(|i| aug[i][n]).collect()
}

/// Independent reference Steihaug-Toint truncated conjugate gradient (tCG) algorithm
/// for the trust-region subproblem on tangent space $T_x \mathcal{M}$ endowed with metric $G$:
/// $\min_{\|\eta\|_G \le \Delta} \frac{1}{2} \eta^T A \eta + g^T \eta$.
///
/// Returns $(\eta, \text{hit\_boundary}, \text{iterations})$.
pub fn reference_steihaug_toint_tcg(
    a: &[Vec<f64>],
    g: &[f64],
    g_metric: &[Vec<f64>],
    delta: f64,
    tolerance: f64,
) -> (Vec<f64>, bool, usize) {
    let d = g.len();
    let mut eta = vec![0.0; d];

    // Riemannian gradient r_0 = G^{-1} g
    let mut r = reference_solve_system(g_metric, g);
    let mut p: Vec<f64> = r.iter().map(|&ri| -ri).collect();

    // Inner product <u, v>_G = u^T G v
    let inner_g = |u: &[f64], v: &[f64]| -> f64 {
        let mut sum = 0.0;
        for i in 0..d {
            let mut gv_i = 0.0;
            for j in 0..d {
                gv_i += g_metric[i][j] * v[j];
            }
            sum += u[i] * gv_i;
        }
        sum
    };

    let mut r_dot_r = inner_g(&r, &r);
    if r_dot_r.sqrt() < tolerance {
        return (eta, false, 0);
    }

    for iter in 0..d {
        // Curvature kappa = p^T A p
        let mut ap = vec![0.0; d];
        for i in 0..d {
            ap[i] = (0..d).map(|j| a[i][j] * p[j]).sum::<f64>();
        }
        let kappa = (0..d).map(|i| p[i] * ap[i]).sum::<f64>();

        if kappa <= 0.0 {
            // Negative or zero curvature: find boundary intersection tau > 0 such that ||eta + tau p||_G = delta
            let p_dot_p = inner_g(&p, &p);
            let eta_dot_p = inner_g(&eta, &p);
            let eta_dot_eta = inner_g(&eta, &eta);
            let c = eta_dot_eta - delta * delta;
            let disc = (eta_dot_p * eta_dot_p - p_dot_p * c).max(0.0);
            let tau = (-eta_dot_p + disc.sqrt()) / p_dot_p;
            for i in 0..d {
                eta[i] += tau * p[i];
            }
            return (eta, true, iter + 1);
        }

        let alpha = r_dot_r / kappa;
        let mut next_eta = eta.clone();
        for i in 0..d {
            next_eta[i] += alpha * p[i];
        }

        let next_eta_norm_sq = inner_g(&next_eta, &next_eta);
        if next_eta_norm_sq >= delta * delta {
            // Crossed trust region boundary: find tau > 0
            let p_dot_p = inner_g(&p, &p);
            let eta_dot_p = inner_g(&eta, &p);
            let eta_dot_eta = inner_g(&eta, &eta);
            let c = eta_dot_eta - delta * delta;
            let disc = (eta_dot_p * eta_dot_p - p_dot_p * c).max(0.0);
            let tau = (-eta_dot_p + disc.sqrt()) / p_dot_p;
            for i in 0..d {
                eta[i] += tau * p[i];
            }
            return (eta, true, iter + 1);
        }

        eta = next_eta;

        // Riemannian operator action: H[p] = G^{-1} A p
        let h_p = reference_solve_system(g_metric, &ap);
        for i in 0..d {
            r[i] += alpha * h_p[i];
        }

        let next_r_dot_r = inner_g(&r, &r);
        if next_r_dot_r.sqrt() < tolerance {
            return (eta, false, iter + 1);
        }

        let beta = next_r_dot_r / r_dot_r;
        for i in 0..d {
            p[i] = -r[i] + beta * p[i];
        }
        r_dot_r = next_r_dot_r;
    }

    (eta, false, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nocedal_wright_theorem_6_1_exact_quadratic_inverse_hessian_recovery() {
        // Known positive definite 3x3 matrix A
        let a = vec![
            vec![4.0, 1.0, 0.5],
            vec![1.0, 3.0, 0.2],
            vec![0.5, 0.2, 2.0],
        ];
        let b = vec![1.0, 2.0, 3.0];
        let x0 = vec![0.0, 0.0, 0.0];

        // In 3 steps, BFGS on a 3-dim quadratic MUST recover A^{-1} exactly
        let (x_opt, h_opt) = reference_quadratic_bfgs(&a, &b, &x0, 3);

        // Check that H_3 * A = I
        for i in 0..3 {
            for j in 0..3 {
                let ha_ij = (0..3).map(|k| h_opt[i][k] * a[k][j]).sum::<f64>();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (ha_ij - expected).abs() < 1e-12,
                    "H * A at ({i}, {j}) was {ha_ij}, expected {expected}"
                );
            }
        }

        // Check that x_opt satisfies A * x = b
        let grad = quadratic_gradient(&a, &b, &x_opt);
        let grad_norm = (0..3).map(|i| grad[i] * grad[i]).sum::<f64>().sqrt();
        assert!(
            grad_norm < 1e-12,
            "residual gradient norm was {grad_norm}, expected < 1e-12"
        );
    }

    #[test]
    fn powell_damping_guarantees_positive_curvature_under_adversarial_secant_pair() {
        let s = vec![1.0, -0.5, 0.5];
        let b = vec![
            vec![2.0, 0.0, 0.0],
            vec![0.0, 2.0, 0.0],
            vec![0.0, 0.0, 2.0],
        ];

        // Adversarial gradient difference that opposes s: s^T y < 0 (strongly non-convex)
        let y_neg = vec![-2.0, 1.0, -1.0];
        let s_dot_y_neg = (0..3).map(|i| s[i] * y_neg[i]).sum::<f64>();
        assert!(s_dot_y_neg < 0.0, "s^T y should be negative");

        let (y_bar, s_dot_ybar) = reference_powell_damped_vector(&s, &y_neg, &b);

        // s^T B s
        let s_bs = (0..3)
            .map(|i| s[i] * (0..3).map(|j| b[i][j] * s[j]).sum::<f64>())
            .sum::<f64>();

        assert!(
            s_dot_ybar >= 0.2 * s_bs - 1e-14,
            "damped curvature {s_dot_ybar} must be >= 0.2 * s^T B s ({})",
            0.2 * s_bs
        );
        assert!(
            s_dot_ybar > 0.0,
            "damped curvature must be strictly positive"
        );

        // Verify y_bar is consistent
        let calculated_s_ybar = (0..3).map(|i| s[i] * y_bar[i]).sum::<f64>();
        assert!((calculated_s_ybar - s_dot_ybar).abs() < 1e-14);
    }

    #[test]
    fn riemannian_vector_transport_preserves_inner_product_to_machine_precision() {
        // Two distinct positive-definite metric matrices G_k and G_{next}
        let lower_k = vec![
            vec![1.5, 0.0, 0.0],
            vec![0.3, 2.0, 0.0],
            vec![-0.2, 0.4, 1.2],
        ];
        let lower_next = vec![
            vec![1.1, 0.0, 0.0],
            vec![-0.5, 1.7, 0.0],
            vec![0.6, -0.1, 1.9],
        ];

        let u = vec![1.2, -0.7, 0.4];
        let v = vec![-0.3, 0.9, -1.1];

        let isometry_error = verify_riemannian_isometry(&lower_k, &lower_next, &u, &v);
        assert!(
            isometry_error < 1e-14,
            "Riemannian isometry error was {isometry_error}, expected < 1e-14"
        );
    }

    #[test]
    fn steihaug_toint_reaches_exact_boundary_under_negative_curvature() {
        // Indefinite matrix A with a negative eigenvalue
        let a = vec![
            vec![-2.0, 0.5, 0.0],
            vec![0.5, 3.0, 0.2],
            vec![0.0, 0.2, 1.5],
        ];
        let g = vec![1.0, -0.5, 0.8];
        let g_metric = vec![
            vec![2.0, 0.3, 0.1],
            vec![0.3, 1.5, 0.0],
            vec![0.1, 0.0, 2.5],
        ];
        let delta = 0.75;

        let (eta, hit_boundary, iters) =
            reference_steihaug_toint_tcg(&a, &g, &g_metric, delta, 1e-10);

        assert!(hit_boundary, "must terminate on trust-region boundary");
        assert!(iters >= 1);

        // Verify ||eta||_G == delta to machine precision
        let d = eta.len();
        let norm_g = (0..d)
            .map(|i| eta[i] * (0..d).map(|j| g_metric[i][j] * eta[j]).sum::<f64>())
            .sum::<f64>()
            .sqrt();
        assert!(
            (norm_g - delta).abs() < 1e-14,
            "norm under G was {norm_g}, expected delta {delta} (diff: {})",
            (norm_g - delta).abs()
        );

        // Verify model reduction is positive: m(0) - m(eta) = -g^T eta - 1/2 eta^T A eta > 0
        let g_eta: f64 = (0..d).map(|i| g[i] * eta[i]).sum();
        let eta_a_eta: f64 = (0..d)
            .map(|i| eta[i] * (0..d).map(|j| a[i][j] * eta[j]).sum::<f64>())
            .sum();
        let pred_reduction = -g_eta - 0.5 * eta_a_eta;
        assert!(
            pred_reduction > 0.0,
            "predicted reduction must be positive, got {pred_reduction}"
        );
    }

    #[test]
    fn steihaug_toint_recovers_unconstrained_newton_step_when_radius_is_large() {
        // Positive-definite matrix A
        let a = vec![
            vec![4.0, 1.0, 0.5],
            vec![1.0, 3.0, 0.2],
            vec![0.5, 0.2, 2.0],
        ];
        let g = vec![2.0, -1.0, 3.0];
        let g_metric = vec![
            vec![1.5, 0.2, 0.0],
            vec![0.2, 2.0, 0.1],
            vec![0.0, 0.1, 1.8],
        ];
        let delta = 100.0; // Large radius, unconstrained solution will be inside

        let (eta, hit_boundary, _) = reference_steihaug_toint_tcg(&a, &g, &g_metric, delta, 1e-12);

        assert!(
            !hit_boundary,
            "unconstrained solution should not hit boundary"
        );

        // Exact unconstrained Newton step is -A^{-1} g, so A * eta + g == 0
        let d = eta.len();
        for i in 0..d {
            let a_eta_i: f64 = (0..d).map(|j| a[i][j] * eta[j]).sum();
            let res = a_eta_i + g[i];
            assert!(
                res.abs() < 1e-11,
                "residual at coordinate {i} was {res}, expected < 1e-11"
            );
        }
    }

    #[test]
    fn steihaug_toint_reaches_exact_boundary_when_step_exceeds_radius() {
        let a = vec![
            vec![4.0, 1.0, 0.5],
            vec![1.0, 3.0, 0.2],
            vec![0.5, 0.2, 2.0],
        ];
        let g = vec![10.0, -5.0, 8.0];
        let g_metric = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        let delta = 0.5; // Small radius

        let (eta, hit_boundary, _) = reference_steihaug_toint_tcg(&a, &g, &g_metric, delta, 1e-12);

        assert!(hit_boundary, "small radius must hit boundary");

        let d = eta.len();
        let norm_g = (0..d)
            .map(|i| eta[i] * (0..d).map(|j| g_metric[i][j] * eta[j]).sum::<f64>())
            .sum::<f64>()
            .sqrt();
        assert!(
            (norm_g - delta).abs() < 1e-14,
            "norm under G was {norm_g}, expected delta {delta}"
        );
    }
}
