//! Exact gradient of the adaptive Gauss-Hermite population objective (issue #252).
//!
//! The objective (see `mantra_model::quadrature`) is, per subject,
//!
//! ```text
//! NLL = 1/2 ln|H| - q/2 ln(2 pi) - LSE_k g_k,      g_k = ln p_k + |x_k|^2 - Q(eta_k; theta)
//! eta_k = eta_hat(theta) + L(theta) z_k,           L L^T = Sigma = H(theta)^-1
//! ```
//!
//! The nodes move with `theta` through the conditional mode **and** through the Hessian scale, and
//! off-mode nodes have `Q_eta != 0`, so neither response may be dropped. For an outer direction
//! `c`, with `w = softmax(g)`,
//!
//! ```text
//! dNLL/dtheta_c = 1/2 tr(Sigma dH_c) + sum_k w_k [ Q_theta_c(eta_k) + Q_eta(eta_k) . d eta_k/d theta_c ]
//! d eta_k/d theta_c = S[:, c] + dL_c z_k,          S = d eta_hat / d theta = -H^-1 Q_eta_theta
//! dH_c   = Q_eta_eta_theta_c + sum_m Q_eta_eta_eta_m S[m][c]
//! dSigma = -Sigma dH Sigma,                        dL = L Phi(L^-1 dSigma L^-T)
//! ```
//!
//! `Phi` keeps the strict lower triangle and halves the diagonal. Every ingredient but the node
//! blocks is one the exact `LaplaceContinuous` closure already builds (`S` and `H` from the
//! implicit-function-theorem closure, `dH_c` from the third-order jet at the mode), so no new
//! derivative order is needed, and with one node (`z = 0`, `p = 1`, `Q_eta = 0` at the mode) the
//! formula is the Laplace closure's own envelope gradient.
//!
//! Nodes are streamed through an online log-sum-exp whose payload is the per-node total derivative
//! `D_c Q_k`, so no node state, jet or gradient is retained after it is folded in. Within a
//! subject, nodes are visited in fixed lexicographic order; subjects are reduced in canonical
//! (sorted) order, so the result is bitwise identical across thread counts.

// Dense `q x q` index algebra (Cholesky differentials, trace contractions) reads clearer indexed,
// matching the rest of this crate's closure code.
#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::{
    conditional_nll_joint_third_order_derivatives, reject_adaptive_quadrature_scope,
    solve_cholesky, SubjectModeCache,
};
use mantra_model::{
    cholesky, AgqRule, ExecutableModelPlan, GradingPolicy, MarginalApproximationDeclaration,
    OnlineLogSumExp, QuadratureGrid, RuntimePolicy,
};
use mantra_types::{MantraError, Result, SubjectId};
use rayon::prelude::*;

use crate::population_conditional_nll_closure::{
    all_subjects_failed_error, free_theta_prefix_positions, reject_omega_cell_reads,
    subject_implicit_function_theorem_closure_with_precomputed_cached, subject_joint_blocks_at,
    theta_parameter_names, OmegaPrecomputedDerivatives, PopulationGradientDecomposition,
    PopulationGradientKind, PopulationGradientVector, SubjectGradientContribution,
    SubjectSensitivityMap,
};

/// `(1, k)` entry map of a lower-triangular `Phi`: strict lower triangle kept, diagonal halved,
/// upper triangle zero. `L Phi(L^-1 dSigma L^-T)` is the exact differential of the lower Cholesky
/// factor `L` of `Sigma` in the symmetric direction `dSigma`.
fn phi(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let q = matrix.len();
    (0..q)
        .map(|i| {
            (0..q)
                .map(|j| match i.cmp(&j) {
                    std::cmp::Ordering::Greater => matrix[i][j],
                    std::cmp::Ordering::Equal => 0.5 * matrix[i][i],
                    std::cmp::Ordering::Less => 0.0,
                })
                .collect()
        })
        .collect()
}

fn mat_mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (n, k, m) = (a.len(), b.len(), b.first().map_or(0, Vec::len));
    (0..n)
        .map(|i| {
            (0..m)
                .map(|j| (0..k).map(|l| a[i][l] * b[l][j]).sum())
                .collect()
        })
        .collect()
}

fn transpose(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (n, m) = (a.len(), a.first().map_or(0, Vec::len));
    (0..m).map(|j| (0..n).map(|i| a[i][j]).collect()).collect()
}

/// Inverse of a lower-triangular matrix by forward substitution.
fn lower_inverse(lower: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let q = lower.len();
    let mut inverse = vec![vec![0.0; q]; q];
    for col in 0..q {
        for row in col..q {
            let rhs = if row == col { 1.0 } else { 0.0 };
            let s: f64 = (col..row).map(|k| lower[row][k] * inverse[k][col]).sum();
            inverse[row][col] = (rhs - s) / lower[row][row];
        }
    }
    inverse
}

/// Exact differential of the lower Cholesky factor: `dL = L Phi(L^-1 dSigma L^-T)`.
pub(crate) fn cholesky_differential(
    lower: &[Vec<f64>],
    lower_inv: &[Vec<f64>],
    d_sigma: &[Vec<f64>],
) -> Vec<Vec<f64>> {
    let inner = mat_mul(&mat_mul(lower_inv, d_sigma), &transpose(lower_inv));
    mat_mul(lower, &phi(&inner))
}

/// `Sigma = H^-1` from `H`'s lower Cholesky factor, symmetrized against rounding.
fn inverse_spd(h_lower: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let q = h_lower.len();
    let mut columns = Vec::with_capacity(q);
    for a in 0..q {
        let mut basis = vec![0.0; q];
        basis[a] = 1.0;
        columns.push(solve_cholesky(h_lower, &basis)?);
    }
    Ok((0..q)
        .map(|i| {
            (0..q)
                .map(|j| 0.5 * (columns[j][i] + columns[i][j]))
                .collect()
        })
        .collect())
}

/// One subject's adaptive Gauss-Hermite marginal term and its exact `theta`-gradient.
pub struct SubjectAgqClosure {
    pub eta_hat: Vec<f64>,
    /// The subject's AGQ term `1/2 ln|H| - q/2 ln 2 pi - LSE_k g_k`.
    pub marginal_nll: f64,
    /// `d marginal_nll / d theta`, `[free fixed_log; free residual_log; omega_log_cholesky]`.
    pub gradient: Vec<f64>,
    /// `d eta_hat / d theta`, `q x theta_dim`.
    pub eta_theta_sensitivity: Vec<Vec<f64>>,
    /// The conditional-mode search converged (the envelope assumption behind `S` holds).
    pub converged: bool,
    pub nodes: usize,
}

/// The subject closure at a planned grid. The mode, `S`, `H` and `h_lower` come from the exact
/// implicit-function-theorem closure the Laplace gradient uses; a damped (regularized) anchor
/// Hessian is refused, because damping would silently change the approximation.
pub fn subject_agq_closure_cached(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    grid: &QuadratureGrid,
    rule: &AgqRule,
    cache: Option<&SubjectModeCache>,
) -> Result<SubjectAgqClosure> {
    let base = subject_implicit_function_theorem_closure_with_precomputed_cached(
        model,
        subject,
        policy,
        precomputed,
        cache,
    )?;
    if base.eta_hessian_damping > 0.0 {
        return Err(MantraError::Numerical(format!(
            "AdaptiveGaussHermiteContinuous needs the exact undamped conditional Hessian, but \
             subject {} is not numerically positive definite without damping {} (a regularized \
             Hessian would define a different, separately named approximation)",
            subject.subject.0, base.eta_hessian_damping
        )));
    }
    let bound;
    let model =
        if let Some(plan) = mantra_engine::covariates::bind_subject_covariates(model, subject)? {
            bound = plan;
            &bound
        } else {
            model
        };
    let eta_hat = base.eta_hat.clone();
    let q = eta_hat.len();
    let p_full = model.fixed_parameter_ids.len();
    let r_full = model.residual_parameter_ids().len();
    let free_positions = free_theta_prefix_positions(model);
    let free_len = free_positions.len();
    let theta_dim = free_len + precomputed.m;
    let eta_pos = |k: usize| p_full + r_full + k;
    let sensitivity = &base.eta_theta_sensitivity;

    // `dH/dtheta_c` total derivative along the mode path, from the third-order jet at the mode.
    let higher = conditional_nll_joint_third_order_derivatives(
        model,
        subject,
        &eta_hat,
        GradingPolicy::Gradient,
        policy.generic_ode_solver,
    )?;
    let d_h: Vec<Vec<Vec<f64>>> = (0..theta_dim)
        .map(|c| {
            let mut matrix = vec![vec![0.0; q]; q];
            for k in 0..q {
                for l in 0..=k {
                    let direct = if c < free_len {
                        higher.d3[[eta_pos(k), eta_pos(l), free_positions[c]]]
                    } else {
                        precomputed.d1_omega_inv[c - free_len][k][l]
                    };
                    let chain: f64 = (0..q)
                        .map(|m| {
                            higher.d3[[eta_pos(k), eta_pos(l), eta_pos(m)]] * sensitivity[m][c]
                        })
                        .sum();
                    matrix[k][l] = direct + chain;
                    matrix[l][k] = direct + chain;
                }
            }
            matrix
        })
        .collect();

    let sigma = inverse_spd(&base.h_lower)?;
    let l = cholesky(&sigma).map_err(|error| {
        MantraError::Numerical(format!(
            "lower Cholesky factor of the inverse conditional Hessian of subject {}: {error}",
            subject.subject.0
        ))
    })?;
    let l_inv = lower_inverse(&l);
    let d_l: Vec<Vec<Vec<f64>>> = d_h
        .iter()
        .map(|dh| {
            let neg = mat_mul(&mat_mul(&sigma, dh), &sigma)
                .into_iter()
                .map(|row| row.into_iter().map(|v| -v).collect::<Vec<f64>>())
                .collect::<Vec<_>>();
            cholesky_differential(&l, &l_inv, &neg)
        })
        .collect();
    let half_logdet: f64 = (0..q).map(|i| base.h_lower[i][i].ln()).sum();
    let half_logdet_gradient: Vec<f64> = d_h
        .iter()
        .map(|dh| {
            let mut trace = 0.0;
            for k in 0..q {
                for m in 0..q {
                    trace += sigma[k][m] * dh[m][k];
                }
            }
            0.5 * trace
        })
        .collect();

    let mut lse = OnlineLogSumExp::new(theta_dim);
    let mut nodes = 0usize;
    let mut payload = vec![0.0; theta_dim];
    for point in grid.points(std::sync::Arc::new(rule.clone())) {
        let eta_k: Vec<f64> = (0..q)
            .map(|i| eta_hat[i] + (0..=i).map(|j| l[i][j] * point.z[j]).sum::<f64>())
            .collect();
        let blocks = subject_joint_blocks_at(
            model,
            subject,
            &eta_k,
            precomputed,
            policy.generic_ode_solver,
        )?;
        if !blocks.conditional_nll.is_finite() {
            return Err(MantraError::Numerical(format!(
                "non-finite conditional objective at quadrature node {} {:?} of subject {}",
                point.ordinal, point.index, subject.subject.0
            )));
        }
        for c in 0..theta_dim {
            // d eta_k / d theta_c = S[:, c] + dL_c z_k
            let mut total = blocks.theta_gradient[c];
            for a in 0..q {
                let moved =
                    sensitivity[a][c] + (0..=a).map(|b| d_l[c][a][b] * point.z[b]).sum::<f64>();
                total += blocks.eta_gradient[a] * moved;
            }
            payload[c] = total;
        }
        lse.push(
            point.ln_weight + point.x_norm_sq - blocks.conditional_nll,
            &payload,
        );
        nodes += 1;
    }
    let weighted = lse.weighted_mean();
    let gradient: Vec<f64> = (0..theta_dim)
        .map(|c| half_logdet_gradient[c] + weighted[c])
        .collect();
    Ok(SubjectAgqClosure {
        eta_hat,
        marginal_nll: half_logdet
            - 0.5 * q as f64 * (2.0 * std::f64::consts::PI).ln()
            - lse.log_sum_exp(),
        gradient,
        eta_theta_sensitivity: base.eta_theta_sensitivity,
        converged: base.converged,
        nodes,
    })
}

/// The population gradient of the adaptive Gauss-Hermite objective, with the declaration of the
/// approximation it differentiates and the subjects whose mode did not converge or which failed.
pub struct PopulationAgqGradient {
    pub gradient: PopulationGradientDecomposition,
    /// The objective value this gradient differentiates (`sum_i marginal_nll_i`).
    pub objective: f64,
    pub declaration: MarginalApproximationDeclaration,
    pub sensitivities: SubjectSensitivityMap,
    pub unconverged_subjects: Vec<SubjectId>,
    pub failed_subjects: Vec<SubjectId>,
}

/// Exact gradient of the population objective `sum_i marginal_nll_i` under an
/// `nodes_per_dimension`-node adaptive Gauss-Hermite grid. `nodes_per_dimension = 1` reproduces the
/// `LaplaceContinuous` closure gradient exactly (callers route a one-node *request* to the Laplace
/// path; this function accepts it so the identity is testable).
pub fn population_agq_nll_gradient_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    nodes_per_dimension: usize,
    cache: Option<&SubjectModeCache>,
) -> Result<PopulationAgqGradient> {
    const ENTRY: &str = "population_agq_nll_gradient_cached";
    reject_adaptive_quadrature_scope(model, policy, ENTRY)?;
    reject_omega_cell_reads(model, ENTRY)?;
    let grid = QuadratureGrid::plan(
        nodes_per_dimension,
        model.eta_dimension(),
        policy.max_quadrature_points_per_subject,
    )?;
    let rule = AgqRule::cached(nodes_per_dimension)?;
    let mut declaration =
        MarginalApproximationDeclaration::for_grid(&grid, policy.max_quadrature_points_per_subject);
    let names = theta_parameter_names(model);
    let theta_dim = names.len();
    let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;

    let mut ordered: Vec<&SubjectEvents> = population.subjects.iter().collect();
    ordered.sort_by(|a, b| a.subject.cmp(&b.subject));
    if ordered.is_empty() {
        return Err(MantraError::Validation(
            "population contains zero subjects".into(),
        ));
    }
    let run = || -> Vec<(SubjectId, Result<SubjectAgqClosure>)> {
        ordered
            .par_iter()
            .map(|subject| {
                (
                    subject.subject.clone(),
                    subject_agq_closure_cached(
                        model,
                        subject,
                        policy,
                        &precomputed,
                        &grid,
                        &rule,
                        cache,
                    ),
                )
            })
            .collect()
    };
    let results = if let Some(threads) = policy.num_threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| {
                MantraError::Numerical(format!("failed to initialize thread pool: {e}"))
            })?;
        pool.install(run)
    } else {
        run()
    };

    let total = results.len();
    let mut failures: Vec<(SubjectId, MantraError)> = Vec::new();
    let mut successes: Vec<(SubjectId, SubjectAgqClosure)> = Vec::new();
    for (id, result) in results {
        match result {
            Ok(closure) => successes.push((id, closure)),
            Err(error) if policy.capture_subject_failures => failures.push((id, error)),
            Err(error) => {
                return Err(MantraError::Numerical(format!(
                    "subject {} failed during the adaptive Gauss-Hermite gradient: {error}",
                    id.0
                )))
            }
        }
    }
    if successes.is_empty() {
        return Err(all_subjects_failed_error(
            "adaptive Gauss-Hermite gradient",
            total,
            failures,
        ));
    }
    declaration.failed_subjects = failures.iter().map(|(id, _)| id.0.clone()).collect();

    let mut values = vec![0.0; theta_dim];
    let mut objective = 0.0;
    let mut subjects = Vec::with_capacity(successes.len());
    let mut sensitivities = BTreeMap::new();
    let mut unconverged_subjects = Vec::new();
    for (id, closure) in successes {
        for (total, value) in values.iter_mut().zip(&closure.gradient) {
            *total += value;
        }
        objective += closure.marginal_nll;
        if !closure.converged {
            unconverged_subjects.push(id.clone());
        }
        subjects.push(SubjectGradientContribution {
            subject: id.clone(),
            values: closure.gradient,
        });
        sensitivities.insert(id, closure.eta_theta_sensitivity);
    }
    let gradient = PopulationGradientDecomposition {
        gradient: PopulationGradientVector {
            kind: PopulationGradientKind::PopulationAgqNllGradient,
            parameters: names,
            chart: "log-positive (fixed effects, residual parameters); log-cholesky (Omega)"
                .to_string(),
            expectation: "none - exact total derivative of the adaptive Gauss-Hermite population \
                objective at the realized data and current theta"
                .to_string(),
            random_effect_treatment: format!(
                "AdaptiveGaussHermiteContinuous, {} nodes per dimension over {} random effect(s) \
                 ({} nodes per subject), centred at the conditional mode and scaled by the exact \
                 undamped conditional Hessian; the gradient differentiates the same finite-n \
                 objective, including the response of every node to the conditional mode and to \
                 the Hessian's Cholesky scale (issue #252) - no finite differencing and no frozen \
                 nodes",
                declaration.nodes_per_dimension,
                declaration.random_effect_dimension,
                declaration.nodes_per_subject
            ),
            observation_model: crate::observation_model_label(model),
            censoring_treatment: "BLQ/M3 likelihood contribution included via the declared \
                conditional likelihood at every node; not separately decomposed by record"
                .to_string(),
            missing_treatment:
                "excluded from the likelihood at every node; not separately decomposed by record"
                    .to_string(),
            values,
        },
        subjects,
    };
    Ok(PopulationAgqGradient {
        gradient,
        objective,
        declaration,
        sensitivities,
        unconverged_subjects,
        failed_subjects: failures.into_iter().map(|(id, _)| id).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spd(seed: f64, q: usize) -> Vec<Vec<f64>> {
        // A well-conditioned SPD matrix with distinct off-diagonals.
        let base: Vec<Vec<f64>> = (0..q)
            .map(|i| {
                (0..q)
                    .map(|j| ((i as f64 + 1.0) * (j as f64 + 2.0) * seed).sin() * 0.4)
                    .collect()
            })
            .collect();
        let mut m = mat_mul(&base, &transpose(&base));
        for (i, row) in m.iter_mut().enumerate() {
            row[i] += 1.0 + 0.3 * i as f64;
        }
        m
    }

    fn sym(seed: f64, q: usize) -> Vec<Vec<f64>> {
        let mut m: Vec<Vec<f64>> = (0..q)
            .map(|i| {
                (0..q)
                    .map(|j| ((i * 7 + j * 3) as f64 * seed).cos())
                    .collect()
            })
            .collect();
        for i in 0..q {
            for j in 0..i {
                let v = 0.5 * (m[i][j] + m[j][i]);
                m[i][j] = v;
                m[j][i] = v;
            }
        }
        m
    }

    #[test]
    fn cholesky_differential_matches_central_finite_differences() {
        for q in [1usize, 2, 3, 5] {
            let sigma = spd(0.83, q);
            let direction = sym(1.7, q);
            let l = cholesky(&sigma).unwrap();
            let analytic = cholesky_differential(&l, &lower_inverse(&l), &direction);
            let shifted = |h: f64| -> Vec<Vec<f64>> {
                let m: Vec<Vec<f64>> = (0..q)
                    .map(|i| (0..q).map(|j| sigma[i][j] + h * direction[i][j]).collect())
                    .collect();
                cholesky(&m).unwrap()
            };
            let h = 1e-6;
            let (plus, minus) = (shifted(h), shifted(-h));
            for i in 0..q {
                for j in 0..q {
                    let fd = (plus[i][j] - minus[i][j]) / (2.0 * h);
                    assert!(
                        (analytic[i][j] - fd).abs() < 1e-8 * fd.abs().max(1.0),
                        "q={q} [{i}][{j}]: {} vs {fd}",
                        analytic[i][j]
                    );
                }
            }
        }
    }

    #[test]
    fn inverse_differential_matches_central_finite_differences() {
        // dSigma = -Sigma dH Sigma for Sigma = H^-1.
        for q in [1usize, 2, 4] {
            let h = spd(0.41, q);
            let direction = sym(2.3, q);
            let sigma = inverse_spd(&cholesky(&h).unwrap()).unwrap();
            let analytic: Vec<Vec<f64>> = mat_mul(&mat_mul(&sigma, &direction), &sigma)
                .into_iter()
                .map(|row| row.into_iter().map(|v| -v).collect())
                .collect();
            let inverse_at = |step: f64| {
                let m: Vec<Vec<f64>> = (0..q)
                    .map(|i| (0..q).map(|j| h[i][j] + step * direction[i][j]).collect())
                    .collect();
                inverse_spd(&cholesky(&m).unwrap()).unwrap()
            };
            let step = 1e-6;
            let (plus, minus) = (inverse_at(step), inverse_at(-step));
            for i in 0..q {
                for j in 0..q {
                    let fd = (plus[i][j] - minus[i][j]) / (2.0 * step);
                    assert!((analytic[i][j] - fd).abs() < 1e-8 * fd.abs().max(1.0));
                }
            }
        }
    }
}
