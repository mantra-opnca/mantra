//! The implicit-adjoint `LaplaceContinuous` gradient under the factored joint pass (issue #434).
//!
//! The adjoint gradient is the total derivative over `x = [theta; c]` of the frozen functional
//! `F = g + 1/2 <H^-1, g_ww> - lambda' g_w` at the mode, with `H^-1` and `lambda` held: `g` the
//! observation term at `eta = B(c) w` and `H = B' g_eta_eta B + I`. It reads the observation
//! term's third derivatives only contracted with fixed weights: `Abar = B H^-1 B'` on two random
//! effect indices and `mu = B lambda` on one. The direct realization forms the whole third-order
//! joint derivative and composes it through the moving basis; under the factored pass the term is
//! `g = L(u(z))` with `L` the records summed over `u = [v; s]` and `u` the individual values and
//! residual parameters as jets over `z = [fixed; residual; eta]`
//! (`mantra_engine::factored_joint::JointFactors`), so the contractions are taken in `u`, whose
//! width is the kernel's values and the residual parameters, and the joint third-order
//! derivative is never formed. With `P = J_eta Abar J_eta'` and `kappa_i = <Abar, u_i,eta eta>`,
//! `S = <Abar, g_eta eta> = <P, L_uu> + L_u . kappa`, and its gradient over `z` is
//! `J_z' (L_uuu[P] + L_uu kappa) + 2 sum_ia u_i,a z (L_uu J_eta Abar)_ia
//!  + sum_i L_i <Abar, u_i,eta eta z>`.
//!
//! The derivative is the direct realization's to rounding, not its bits: a fit under it is a fit
//! under the declared factored pass, which records it. Straight-line dense work over fixed shapes,
//! with no decision on a value.

use mantra_engine::factored_joint::JointFactors;
use mantra_engine::prior_whitening::inverse_from_cholesky;
use mantra_engine::solve_cholesky;
use mantra_model::HigherOrderDual;
use mantra_types::{MantraError, Result};

use crate::moving_basis::MovingBasis;

/// One subject's adjoint gradient over `[free theta; chart]`, split as the adjoint gradient is.
pub(crate) struct FactoredAdjointGradient {
    /// `g_x + 1/2 tr(H^-1 dH/dx)`: the mode held fixed.
    pub stop_gradient: Vec<f64>,
    /// `-lambda' d g_w / dx`: the mode's own correction.
    pub ebe_sensitivity_correction: Vec<f64>,
    /// `B lambda`, the adjoint in the eta basis.
    pub mu: Vec<f64>,
    pub adjoint_solve_relative_residual: f64,
    pub eta_hessian_damping: f64,
}

/// The derivatives of the factors that the contractions read, dense, from the jets.
struct Factors {
    /// `L_u`, `L_uu`, `L_uuu` over the active coordinates of `u`.
    l1: Vec<f64>,
    l2: Vec<Vec<f64>>,
    l3: Vec<f64>,
    /// `u_i,z` for each active `i`.
    j: Vec<Vec<f64>>,
    /// `u_i,a z`: random effect `a`, any `z`, flattened `a * n + z`.
    u2: Vec<Vec<f64>>,
    /// `u_i,a b z`: random effects `a`, `b`, any `z`, flattened `(a * q + b) * n + z`.
    u3: Vec<Vec<f64>>,
}

/// An entry of `jet`'s third-order tensor the contraction needs, refused by name where the
/// tensor does not carry it (a grading that dropped it), never read as zero.
fn third(jet: &HigherOrderDual, index: [usize; 3]) -> Result<f64> {
    if jet.max_order >= 3 && jet.d3.dim() == jet.d1.len() && jet.d3.retains(index) {
        Ok(jet.d3[index])
    } else {
        Err(MantraError::Validation(
            "the factored adjoint gradient needs a third-order slot with at most one fixed or \
             residual index of every individual value's joint jet"
                .into(),
        ))
    }
}

fn factors(joint: &JointFactors, theta_count: usize) -> Result<(Factors, usize)> {
    let outer = &joint.outer;
    let inner = &joint.inner;
    let width = inner.len();
    if outer.d1.len() != width || outer.max_order < 3 || outer.d3.dim() != width {
        return Err(MantraError::Validation(
            "the factored adjoint gradient needs the records' third-order jet over every \
             coordinate of `u`"
                .into(),
        ));
    }
    let n = inner.first().map_or(0, |jet| jet.d1.len());
    if n < theta_count || inner.iter().any(|jet| jet.d1.len() != n) {
        return Err(MantraError::Validation(
            "every individual value's joint jet must be over `[fixed; residual; eta]`".into(),
        ));
    }
    let q = n - theta_count;
    // A coordinate of `u` no joint coordinate reaches (a literal) is in no term, as in
    // `HigherOrderDual::compose_through`.
    let active: Vec<usize> = (0..width)
        .filter(|&i| {
            let jet = &inner[i];
            jet.d1.iter().any(|&entry| entry != 0.0)
                || (0..n).any(|a| (a..n).any(|b| jet.d2.get(a, b) != 0.0))
                || jet.d3.as_packed_slice().iter().any(|&entry| entry != 0.0)
        })
        .collect();
    let u = active.len();
    let l1 = active.iter().map(|&i| outer.d1[i]).collect();
    let l2 = active
        .iter()
        .map(|&i| active.iter().map(|&j| outer.d2.get(i, j)).collect())
        .collect();
    let mut l3 = vec![0.0; u * u * u];
    for (x, &i) in active.iter().enumerate() {
        for (y, &j) in active.iter().enumerate() {
            for (z, &k) in active.iter().enumerate() {
                l3[(x * u + y) * u + z] = outer.d3[[i, j, k]];
            }
        }
    }
    let eta = |a: usize| theta_count + a;
    let mut j = Vec::with_capacity(u);
    let mut u2 = Vec::with_capacity(u);
    let mut u3 = Vec::with_capacity(u);
    for &i in &active {
        let jet = &inner[i];
        j.push(jet.d1.clone());
        let mut second = vec![0.0; q * n];
        let mut third_entries = vec![0.0; q * q * n];
        for a in 0..q {
            for z in 0..n {
                second[a * n + z] = jet.d2.get(eta(a), z);
            }
            for b in a..q {
                for z in 0..n {
                    let entry = third(jet, [eta(a), eta(b), z])?;
                    third_entries[(a * q + b) * n + z] = entry;
                    third_entries[(b * q + a) * n + z] = entry;
                }
            }
        }
        u2.push(second);
        u3.push(third_entries);
    }
    Ok((
        Factors {
            l1,
            l2,
            l3,
            j,
            u2,
            u3,
        },
        n,
    ))
}

/// The subject's adjoint gradient from the factored pass's `joint` factors at the mode `w` (in
/// `basis`'s latent coordinates), over the free fixed and residual coordinates at
/// `free_positions` (positions in `[fixed; residual]`, `theta_count` of them) and then `basis`'s
/// chart coordinates.
#[allow(clippy::needless_range_loop)]
pub(crate) fn factored_adjoint_gradient(
    joint: &JointFactors,
    theta_count: usize,
    free_positions: &[usize],
    basis: &MovingBasis,
    w: &[f64],
) -> Result<FactoredAdjointGradient> {
    let (f, n) = factors(joint, theta_count)?;
    let q = n - theta_count;
    let b = basis.factor();
    let k = basis.latent_dimension();
    if b.len() != q || w.len() != k {
        return Err(MantraError::Validation(
            "the moving basis does not match the factored pass's random effects".into(),
        ));
    }
    let u = f.l1.len();
    let eta = |a: usize| theta_count + a;

    // The observation term's gradient over `z` and its random-effect Hessian `G`.
    let gradient: Vec<f64> = (0..n)
        .map(|z| (0..u).map(|i| f.l1[i] * f.j[i][z]).sum())
        .collect();
    let l2_j_eta: Vec<Vec<f64>> = (0..u)
        .map(|i| {
            (0..q)
                .map(|a| (0..u).map(|m| f.l2[i][m] * f.j[m][eta(a)]).sum())
                .collect()
        })
        .collect();
    let mut g = vec![vec![0.0; q]; q];
    for a in 0..q {
        for c in 0..q {
            let mut entry = 0.0;
            for i in 0..u {
                entry += f.j[i][eta(a)] * l2_j_eta[i][c] + f.l1[i] * f.u2[i][a * n + eta(c)];
            }
            g[a][c] = entry;
        }
    }
    for a in 0..q {
        for c in (a + 1)..q {
            let averaged = 0.5 * (g[a][c] + g[c][a]);
            g[a][c] = averaged;
            g[c][a] = averaged;
        }
    }

    // `H = B' G B + I`, its factor and inverse, and `Abar = B H^-1 B'`.
    let g_b: Vec<Vec<f64>> = (0..q)
        .map(|a| {
            (0..k)
                .map(|col| (0..q).map(|c| g[a][c] * b[c][col]).sum())
                .collect()
        })
        .collect();
    let h: Vec<Vec<f64>> = (0..k)
        .map(|row| {
            (0..k)
                .map(|col| {
                    let entry: f64 = (0..q).map(|a| b[a][row] * g_b[a][col]).sum();
                    entry + if row == col { 1.0 } else { 0.0 }
                })
                .collect()
        })
        .collect();
    let mut eta_hessian_damping = 0.0_f64;
    let h_lower = mantra_model::cholesky_with_damping_floor(&h, &mut eta_hessian_damping)?;
    let h_inverse = inverse_from_cholesky(&h_lower)?;
    let b_h_inverse: Vec<Vec<f64>> = (0..q)
        .map(|a| {
            (0..k)
                .map(|col| (0..k).map(|l| b[a][l] * h_inverse[l][col]).sum())
                .collect()
        })
        .collect();
    let a_bar: Vec<Vec<f64>> = (0..q)
        .map(|a| {
            (0..q)
                .map(|c| (0..k).map(|l| b_h_inverse[a][l] * b[c][l]).sum())
                .collect()
        })
        .collect();

    // `S = <Abar, G>` and its gradient over `z`.
    let w_abar: Vec<Vec<f64>> = (0..u)
        .map(|i| {
            (0..q)
                .map(|a| (0..q).map(|c| a_bar[a][c] * f.j[i][eta(c)]).sum())
                .collect()
        })
        .collect();
    let kappa: Vec<f64> = (0..u)
        .map(|i| {
            let mut sum = 0.0;
            for a in 0..q {
                for c in 0..q {
                    sum += a_bar[a][c] * f.u2[i][a * n + eta(c)];
                }
            }
            sum
        })
        .collect();
    let p: Vec<Vec<f64>> = (0..u)
        .map(|i| {
            (0..u)
                .map(|m| (0..q).map(|a| f.j[i][eta(a)] * w_abar[m][a]).sum())
                .collect()
        })
        .collect();
    let y: Vec<Vec<f64>> = (0..u)
        .map(|i| {
            (0..q)
                .map(|a| (0..u).map(|m| f.l2[i][m] * w_abar[m][a]).sum())
                .collect()
        })
        .collect();
    let t: Vec<f64> = (0..u)
        .map(|l| {
            let mut sum = 0.0;
            for i in 0..u {
                for m in 0..u {
                    sum += f.l3[(i * u + m) * u + l] * p[i][m];
                }
                sum += f.l2[i][l] * kappa[i];
            }
            sum
        })
        .collect();
    let s_gradient: Vec<f64> = (0..n)
        .map(|z| {
            let mut sum = 0.0;
            for i in 0..u {
                sum += t[i] * f.j[i][z];
                let mut mixed = 0.0;
                let mut third_order = 0.0;
                for a in 0..q {
                    mixed += f.u2[i][a * n + z] * y[i][a];
                    for c in 0..q {
                        third_order += a_bar[a][c] * f.u3[i][(a * q + c) * n + z];
                    }
                }
                sum += 2.0 * mixed + f.l1[i] * third_order;
            }
            sum
        })
        .collect();

    // The adjoint: `lambda = H^-1 (1/2 B' S_eta)`, `mu = B lambda`.
    let phi: Vec<f64> = (0..k)
        .map(|col| 0.5 * (0..q).map(|a| b[a][col] * s_gradient[eta(a)]).sum::<f64>())
        .collect();
    let lambda = solve_cholesky(&h_lower, &phi)?;
    let mut residual_sq = 0.0;
    let mut rhs_sq = 0.0;
    for row in 0..k {
        let lhs: f64 = (0..k).map(|col| h[row][col] * lambda[col]).sum();
        residual_sq += (lhs - phi[row]).powi(2);
        rhs_sq += phi[row].powi(2);
    }
    let adjoint_solve_relative_residual = residual_sq.sqrt() / rhs_sq.sqrt().max(1.0);
    let mu = basis.eta(&lambda);

    // `g_z eta mu` over every `z`: the mode's correction on the fixed and residual coordinates,
    // and `G mu` on the random effects.
    let j_mu: Vec<f64> = (0..u)
        .map(|i| (0..q).map(|a| f.j[i][eta(a)] * mu[a]).sum())
        .collect();
    let l2_j_mu: Vec<f64> = (0..u)
        .map(|i| (0..u).map(|m| f.l2[i][m] * j_mu[m]).sum())
        .collect();
    let mixed_mu: Vec<f64> = (0..n)
        .map(|z| {
            let mut sum = 0.0;
            for i in 0..u {
                sum += f.j[i][z] * l2_j_mu[i];
                let along: f64 = (0..q).map(|a| f.u2[i][a * n + z] * mu[a]).sum();
                sum += f.l1[i] * along;
            }
            sum
        })
        .collect();

    let mut stop_gradient: Vec<f64> = free_positions
        .iter()
        .map(|&z| gradient[z] + 0.5 * s_gradient[z])
        .collect();
    let mut ebe_sensitivity_correction: Vec<f64> =
        free_positions.iter().map(|&z| -mixed_mu[z]).collect();
    // The chart: `<N, dB/dc>` with `N = (g_eta + 1/2 S_eta) w' + G B H^-1` for the mode held,
    // and `-(G mu) w' - g_eta lambda'` for its correction.
    let stop_chart: Vec<Vec<f64>> = (0..q)
        .map(|a| {
            let v = gradient[eta(a)] + 0.5 * s_gradient[eta(a)];
            (0..k)
                .map(|col| v * w[col] + (0..q).map(|c| g[a][c] * b_h_inverse[c][col]).sum::<f64>())
                .collect()
        })
        .collect();
    let correction_chart: Vec<Vec<f64>> = (0..q)
        .map(|a| {
            (0..k)
                .map(|col| -mixed_mu[eta(a)] * w[col] - gradient[eta(a)] * lambda[col])
                .collect()
        })
        .collect();
    stop_gradient.extend(basis.contract_chart_derivative(&stop_chart)?);
    ebe_sensitivity_correction.extend(basis.contract_chart_derivative(&correction_chart)?);
    Ok(FactoredAdjointGradient {
        stop_gradient,
        ebe_sensitivity_correction,
        mu,
        adjoint_solve_relative_residual,
        eta_hessian_damping,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A jet over `n` coordinates through `order` with every derivative zero.
    fn constant(value: f64, n: usize, order: u8) -> HigherOrderDual {
        HigherOrderDual::constant_through_order(value, n, order)
    }

    /// The refusal's message, or a panic naming what was returned instead.
    fn refusal<T>(result: Result<T>) -> String {
        match result {
            Err(MantraError::Validation(message)) => message,
            Err(other) => panic!("another error: {other}"),
            Ok(_) => panic!("accepted"),
        }
    }

    /// A pass whose factors lack what the contractions read is refused by name, never read as
    /// zeros: the records' jet below third order or over another width, joint jets over other
    /// widths or fewer coordinates than the fixed and residual ones, and a value whose joint jet
    /// carries no third-order slot. A well-formed pass is accepted (the control), and a moving
    /// basis over another number of random effects is refused.
    #[test]
    fn factors_without_the_slots_the_contractions_read_are_refused_by_name() {
        let pass =
            |outer: HigherOrderDual, inner: Vec<HigherOrderDual>| JointFactors { outer, inner };
        let records = "the records' third-order jet";
        let joint = "over `[fixed; residual; eta]`";
        let slot = "a third-order slot";
        let mut second_order = constant(0.0, 3, 2);
        second_order.d1[0] = 1.0;
        let cases = [
            (
                pass(constant(1.0, 2, 2), vec![constant(0.0, 3, 3); 2]),
                1,
                records,
            ),
            (
                pass(constant(1.0, 3, 3), vec![constant(0.0, 3, 3); 2]),
                1,
                records,
            ),
            (
                pass(
                    constant(1.0, 2, 3),
                    vec![constant(0.0, 3, 3), constant(0.0, 4, 3)],
                ),
                1,
                joint,
            ),
            (
                pass(constant(1.0, 2, 3), vec![constant(0.0, 3, 3); 2]),
                4,
                joint,
            ),
            (pass(constant(1.0, 2, 3), vec![second_order; 2]), 1, slot),
        ];
        for (index, (factored, theta_count, expected)) in cases.iter().enumerate() {
            let message = refusal(factors(factored, *theta_count));
            assert!(message.contains(expected), "case {index}: {message}");
        }
        let well_formed = pass(constant(1.0, 2, 3), vec![constant(0.0, 3, 3); 2]);
        let Ok((_, n)) = factors(&well_formed, 1) else {
            panic!("a well-formed pass is refused");
        };
        assert_eq!(n, 3);

        let basis = MovingBasis::of_factor(&[vec![1.0]]);
        let message = refusal(factored_adjoint_gradient(
            &well_formed,
            1,
            &[0],
            &basis,
            &[0.0],
        ));
        assert!(message.contains("does not match"), "{message}");
    }
}
