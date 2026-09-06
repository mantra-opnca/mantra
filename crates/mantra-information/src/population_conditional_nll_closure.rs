//! Population-level fixed/Omega/residual gradient and curvature closure for the
//! `conditional_nll`-only part of the Laplace population objective (issue #25, Phase 1).
//!
//! Deliberately **not** wired into `PopulationObservedHessian`/`SubjectScoreOuterProduct`
//! (this crate) or `mantra-fit`'s `block_gradient`/`block_diagonal_curvature`: those all target
//! the *full* `laplace_nll = conditional_nll + 0.5*logdet(H_i)`, and this module only closes the
//! `conditional_nll` term exactly. The Laplace log-determinant's `theta`-sensitivity needs
//! genuine third-order derivatives of the per-subject conditional objective (differentiating
//! `H_i` along the implicit `eta_hat(theta)` path) — a materially larger piece of machinery,
//! deliberately left as a follow-up rather than half-wired into production. See
//! `docs`/the issue for the full derivation; in short, for `theta = [fixed_log; residual_log;
//! omega_log_cholesky]`:
//!
//! - **Gradient** (envelope theorem): since `grad_eta Q_i = 0` at `eta_hat`,
//!   `d(conditional_nll)/d(theta) = partial(Q_i)/partial(theta)` evaluated at `eta_hat` — exact,
//!   with no `d(eta_hat)/d(theta)` term at all.
//! - **Curvature**: `d(conditional_nll)/d(theta_a)/d(theta_b) = partial²(Q_i)/partial(theta_a)
//!   partial(theta_b) + sum_k partial²(Q_i)/partial(theta_a)partial(eta_k) *
//!   d(eta_hat_k)/d(theta_b)`, needing `d(eta_hat)/d(theta)` (via the implicit function theorem,
//!   from the joint second-order Hessian) but no third derivatives.
//!
//! Composes, rather than re-derives:
//! - `mantra_engine::conditional_nll_joint_gradient_hessian` for the fixed/residual/eta blocks
//!   (structural AD plus closed-form residual-parameter derivatives),
//! - `mantra_engine::eta_prior_omega_natural_derivatives`/`eta_prior_omega_natural_hessian` for
//!   the eta-prior's dependence on Omega's natural-scale entries,
//! - `mantra_manifolds::SpdPoint`'s log-Cholesky chart Jacobian and its second-derivative
//!   extension to chain the Omega block through to log-Cholesky coordinates exactly.

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::{
    conditional_nll_joint_gradient_hessian, conditional_nll_joint_higher_order_derivatives,
    eta_prior_omega_natural_derivatives, eta_prior_omega_natural_hessian, evaluate_subject,
    omega_inverse_natural_derivatives, omega_inverse_natural_second_derivatives, solve_cholesky,
};
use mantra_manifolds::SpdPoint;
use mantra_model::{cholesky, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use rayon::prelude::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    add_matrix, factorization_status, observation_model_name, subject_only_record_contributions,
    zero_matrix, InformationDecomposition, InformationKind, InformationMatrix,
    SubjectInformationContribution,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PopulationGradientKind {
    PopulationConditionalNllGradientViaImplicitFunctionTheorem,
    /// Exact **full** `laplace_nll` gradient (`conditional_nll` plus the log-determinant term)
    /// via the implicit function theorem (issue #27).
    PopulationLaplaceNllGradientViaImplicitFunctionTheorem,
}

/// The vector-shaped analogue of `InformationMatrix`: same declared-treatment metadata
/// convention (AGENTS.md invariant 1 applies to gradients exactly as it does to information
/// matrices — a quantity's expectation/chart/random-effect treatment must always be stated), but
/// `values` is a vector, not a matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationGradientVector {
    pub kind: PopulationGradientKind,
    pub parameters: Vec<String>,
    pub chart: String,
    pub expectation: String,
    pub random_effect_treatment: String,
    pub observation_model: String,
    pub censoring_treatment: String,
    pub missing_treatment: String,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectGradientContribution {
    pub subject: SubjectId,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationGradientDecomposition {
    pub gradient: PopulationGradientVector,
    pub subjects: Vec<SubjectGradientContribution>,
}

/// Names every `theta = [fixed_log; residual_log; omega_log_cholesky]` coordinate from the
/// compiled plan's own semantic ids (fixed/residual) and the Omega chart's row-major
/// `(a,b)` convention (`SpdPoint::coordinates`), mirroring `parameter_names`'s "never assume
/// fixed CL/V/Ka-style names" discipline.
fn theta_parameter_names(model: &ExecutableModelPlan) -> Vec<String> {
    let mut names: Vec<String> = model
        .fixed_parameter_ids
        .iter()
        .map(|id| format!("log_{}", id.0))
        .collect();
    names.extend(
        model
            .residual_parameter_ids()
            .iter()
            .map(|id| format!("log_{}", id.0)),
    );
    let d = model.eta_dimension();
    for a in 0..d {
        for b in 0..=a {
            names.push(format!("omega_log_cholesky_{a}_{b}"));
        }
    }
    names
}

/// One subject's implicit-function-theorem closure: `d(eta_hat)/d(theta)`, and the exact
/// gradient/Hessian of this subject's own `conditional_nll` term with respect to
/// `theta = [fixed_log; residual_log; omega_log_cholesky]`.
pub struct SubjectImplicitFunctionTheoremClosure {
    pub eta_hat: Vec<f64>,
    /// `d(eta_hat)/d(theta)`, `q x theta_dim` (`eta_ids` order, then `theta_parameter_names` order).
    pub eta_theta_sensitivity: Vec<Vec<f64>>,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}

/// Computes `SubjectImplicitFunctionTheoremClosure` for one subject. See the module doc for the
/// exact math; in short: assembles the joint `theta-theta` Hessian and `theta-eta` cross block
/// (fixed/residual directly from `conditional_nll_joint_gradient_hessian`; Omega via the eta-prior
/// closed forms chained through `SpdPoint`'s chart Jacobian and its second-derivative extension),
/// solves the implicit function theorem against the eta-eta block (`H_i`, bit-identical to
/// `conditional_nll_gradient_hessian`'s), and applies the envelope theorem (gradient) / chain rule
/// (Hessian) to get the exact total-derivative closure.
#[allow(clippy::needless_range_loop)]
pub fn subject_implicit_function_theorem_closure(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> Result<SubjectImplicitFunctionTheoremClosure> {
    let evaluation = evaluate_subject(model, subject, policy)?;
    let eta_hat = evaluation.eta;
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_ids().len();
    let q = eta_hat.len();

    let (_, joint_gradient, joint_hessian) =
        conditional_nll_joint_gradient_hessian(model, subject, &eta_hat)?;

    let omega_point = SpdPoint::new(model.omega.clone())?;
    let (_, omega_jacobian) = omega_point.natural_lower_triangle_and_coordinate_jacobian()?;
    let (_, omega_second) = omega_point.natural_lower_triangle_second_coordinate_derivatives()?;
    let omega_rows = omega_jacobian.len();
    let m = omega_jacobian.first().map_or(0, |row| row.len());

    let (omega_gradient, omega_eta_cross) =
        eta_prior_omega_natural_derivatives(&eta_hat, &model.omega)?;
    let omega_hessian = eta_prior_omega_natural_hessian(&eta_hat, &model.omega)?;

    let theta_dim = p + r + m;
    let mut gradient = vec![0.0; theta_dim];
    let mut hessian = vec![vec![0.0; theta_dim]; theta_dim];
    // `cross[c][k] = d^2(nll)/d(theta_c)/d(eta_k)`, needed both for the implicit function
    // theorem (`d(eta_hat)/d(theta) = -H_i^-1 * cross`) and the Hessian chain rule.
    let mut cross = vec![vec![0.0; q]; theta_dim];

    for i in 0..(p + r) {
        gradient[i] = joint_gradient[i];
        for j in 0..(p + r) {
            hessian[i][j] = joint_hessian[i][j];
        }
        for k in 0..q {
            cross[i][k] = joint_hessian[i][p + r + k];
        }
    }
    for c in 0..m {
        let mut g = 0.0;
        for row in 0..omega_rows {
            g += omega_gradient[row] * omega_jacobian[row][c];
        }
        gradient[p + r + c] = g;
        for k in 0..q {
            let mut value = 0.0;
            for row in 0..omega_rows {
                value += omega_eta_cross[row][k] * omega_jacobian[row][c];
            }
            cross[p + r + c][k] = value;
        }
        for e in 0..m {
            let mut value = 0.0;
            for row_a in 0..omega_rows {
                for row_b in 0..omega_rows {
                    value += omega_hessian[row_a][row_b]
                        * omega_jacobian[row_a][c]
                        * omega_jacobian[row_b][e];
                }
                value += omega_gradient[row_a] * omega_second[row_a][c][e];
            }
            hessian[p + r + c][p + r + e] = value;
        }
    }
    // Fixed/residual <-> Omega cross blocks are exactly zero: Omega only enters `Q_i` through the
    // eta prior, which doesn't touch fixed effects or residual parameters at all.

    let eta_eta: Vec<Vec<f64>> = (0..q)
        .map(|i| joint_hessian[p + r + i][p + r..p + r + q].to_vec())
        .collect();
    let eta_eta_lower = cholesky(&eta_eta)?;
    let mut eta_theta_sensitivity = vec![vec![0.0; theta_dim]; q];
    for c in 0..theta_dim {
        let solved = solve_cholesky(&eta_eta_lower, &cross[c])?;
        for (k, value) in solved.into_iter().enumerate() {
            eta_theta_sensitivity[k][c] = -value;
        }
    }

    let mut total_hessian = vec![vec![0.0; theta_dim]; theta_dim];
    for c in 0..theta_dim {
        for e in 0..theta_dim {
            let mut value = hessian[c][e];
            for k in 0..q {
                value += cross[c][k] * eta_theta_sensitivity[k][e];
            }
            total_hessian[c][e] = value;
        }
    }
    // Symmetrize: the true composite Hessian is symmetric by Clairaut's theorem, but the chain
    // rule as assembled isn't manifestly symmetric in (c, e); this guards against floating-point
    // asymmetry without changing the exact-math answer.
    for c in 0..theta_dim {
        for e in (c + 1)..theta_dim {
            let averaged = 0.5 * (total_hessian[c][e] + total_hessian[e][c]);
            total_hessian[c][e] = averaged;
            total_hessian[e][c] = averaged;
        }
    }

    Ok(SubjectImplicitFunctionTheoremClosure {
        eta_hat,
        eta_theta_sensitivity,
        gradient,
        hessian: total_hessian,
    })
}

/// Exact `d(eta_hat)/d(theta)` for one subject (implicit function theorem), for direct validation
/// or use without also paying for the gradient/Hessian assembly.
pub fn subject_implicit_eta_theta_sensitivity(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let closure = subject_implicit_function_theorem_closure(model, subject, policy)?;
    Ok((closure.eta_hat, closure.eta_theta_sensitivity))
}

/// One subject's exact `laplace_nll = conditional_nll(eta_hat(theta)) +
/// 0.5*logdet(H_i(eta_hat(theta)))` gradient/Hessian in `theta = [fixed_log; residual_log;
/// omega_log_cholesky]` — issue #27's extension of `subject_implicit_function_theorem_closure`
/// (`conditional_nll`-only) to the full Laplace objective, adding the log-determinant term's
/// exact `theta`-sensitivity.
///
/// `d(logdet H_i)/d(theta_c) = tr(H_i^-1 * dH_i/d(theta_c))`, where `dH_i/d(theta_c) =
/// partial(H_i)/partial(theta_c) + sum_k partial(H_i)/partial(eta_k) * d(eta_hat_k)/d(theta_c)`.
/// Both partial derivatives are third-order derivatives of the per-subject conditional objective
/// `Q_i` for `theta_c` in `[fixed_log; residual_log]`
/// (`conditional_nll_joint_higher_order_derivatives`'s third-order tensor), and a closed-form
/// `Omega^-1` matrix-calculus derivative (`omega_inverse_natural_derivatives`, chained through
/// `SpdPoint`'s chart Jacobian) for `theta_c` in `omega_log_cholesky` — the eta-prior term never
/// depends on fixed/residual parameters (so its contribution to those legs is exactly zero), and
/// the data term never depends on Omega (so its contribution to the Omega leg is exactly zero).
///
/// The curvature needs `d²(eta_hat)/d(theta_a)/d(theta_b)` (not needed by
/// `subject_implicit_function_theorem_closure`, which only needs the first-order sensitivity via
/// the envelope theorem), obtained by differentiating the implicit-function-theorem identity once
/// more — this needs only third-order `Q_i` pieces (or the closed-form Omega pieces) for every
/// `theta`-pair, reusing the *same* Cholesky factorization of `H_i`.
///
/// The curvature's *direct* (non-implicit) second `theta`-derivative of `H_i` is a genuine
/// fourth-order `Q_i` derivative when both directions are `[fixed_log; residual_log]`
/// (`conditional_nll_joint_higher_order_derivatives`'s fourth-order tensor), a closed-form second
/// `Omega^-1` matrix-calculus derivative when both directions are Omega
/// (`omega_inverse_natural_second_derivatives`, chained through `SpdPoint`'s *second*-order chart
/// derivative), and exactly zero when the two directions are of different kinds (a fixed/residual
/// direction and an Omega direction) — the data term never depends on Omega and the eta-prior term
/// never depends on fixed/residual parameters, so any derivative mixing the two kinds vanishes.
pub struct SubjectLaplaceImplicitFunctionTheoremClosure {
    pub eta_hat: Vec<f64>,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}

#[allow(clippy::needless_range_loop)]
pub fn subject_laplace_implicit_function_theorem_closure(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> Result<SubjectLaplaceImplicitFunctionTheoremClosure> {
    let base = subject_implicit_function_theorem_closure(model, subject, policy)?;
    let eta_hat = base.eta_hat.clone();
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_ids().len();
    let q = eta_hat.len();
    let m = q * (q + 1) / 2;
    let theta_dim = p + r + m;
    let eta_pos = |k: usize| p + r + k;

    let (_, _, joint_hessian) = conditional_nll_joint_gradient_hessian(model, subject, &eta_hat)?;
    let h: Vec<Vec<f64>> = (0..q)
        .map(|i| joint_hessian[eta_pos(i)][eta_pos(0)..eta_pos(0) + q].to_vec())
        .collect();
    let h_lower = cholesky(&h)?;
    let mut h_inverse = vec![vec![0.0; q]; q];
    for a in 0..q {
        let mut basis = vec![0.0; q];
        basis[a] = 1.0;
        let column = solve_cholesky(&h_lower, &basis)?;
        for (row, value) in column.into_iter().enumerate() {
            h_inverse[row][a] = value;
        }
    }

    let higher = conditional_nll_joint_higher_order_derivatives(model, subject, &eta_hat)?;

    let omega_point = SpdPoint::new(model.omega.clone())?;
    let (_, omega_jacobian) = omega_point.natural_lower_triangle_and_coordinate_jacobian()?;
    let (_, omega_second) = omega_point.natural_lower_triangle_second_coordinate_derivatives()?;
    let omega_rows = omega_jacobian.len();
    let (_, omega_eta_cross) = eta_prior_omega_natural_derivatives(&eta_hat, &model.omega)?;
    let omega_inv_first = omega_inverse_natural_derivatives(&model.omega)?;
    let omega_inv_second = omega_inverse_natural_second_derivatives(&model.omega)?;
    // `d²(eta_prior_grad_k)/d(omega_natural_row)/d(omega_natural_row2)`, contracted with
    // `eta_hat` — the natural-scale piece of `T1`'s omega-omega closed form below (the eta-prior
    // is exactly quadratic in eta, so its gradient is linear in eta with `Omega^-1` coefficients;
    // one more natural-scale omega-derivative of those coefficients, contracted with eta, is
    // `omega_inv_second` contracted with eta directly).
    let mut omega_eta_second_cross = vec![vec![vec![0.0; q]; omega_rows]; omega_rows];
    for row in 0..omega_rows {
        for row2 in 0..omega_rows {
            for k in 0..q {
                omega_eta_second_cross[row][row2][k] = (0..q)
                    .map(|l| omega_inv_second[row][row2][k][l] * eta_hat[l])
                    .sum();
            }
        }
    }

    let is_omega = |c: usize| c >= p + r;

    // `dH_i/d(theta_c)`, a `q x q` matrix per `theta_c`.
    let mut d_h_dtheta: Vec<Vec<Vec<f64>>> = Vec::with_capacity(theta_dim);
    for c in 0..theta_dim {
        let mut matrix = vec![vec![0.0; q]; q];
        for k in 0..q {
            for l in 0..q {
                let direct = if !is_omega(c) {
                    higher.d3[eta_pos(k)][eta_pos(l)][c]
                } else {
                    let co = c - (p + r);
                    (0..omega_rows)
                        .map(|row| omega_inv_first[row][k][l] * omega_jacobian[row][co])
                        .sum()
                };
                let chain: f64 = (0..q)
                    .map(|mm| {
                        higher.d3[eta_pos(k)][eta_pos(l)][eta_pos(mm)]
                            * base.eta_theta_sensitivity[mm][c]
                    })
                    .sum();
                matrix[k][l] = direct + chain;
            }
        }
        d_h_dtheta.push(matrix);
    }

    // `d(logdet H_i)/d(theta_c) = tr(H_i^-1 * dH_i/d(theta_c))`.
    let mut logdet_gradient = vec![0.0; theta_dim];
    for c in 0..theta_dim {
        let mut trace = 0.0;
        for k in 0..q {
            for l in 0..q {
                trace += h_inverse[k][l] * d_h_dtheta[c][k][l];
            }
        }
        logdet_gradient[c] = trace;
    }
    let gradient: Vec<f64> = base
        .gradient
        .iter()
        .zip(&logdet_gradient)
        .map(|(g, lg)| g + 0.5 * lg)
        .collect();

    // `d²(eta_hat)/d(theta_a)/d(theta_b)`, solved by differentiating the implicit-function-theorem
    // identity once more (see this function's own doc comment for the term-by-term derivation).
    let mut d2_eta_hat: Vec<Vec<Vec<f64>>> = vec![vec![vec![0.0; q]; theta_dim]; theta_dim];
    for a in 0..theta_dim {
        for b in 0..theta_dim {
            let mut rhs = vec![0.0; q];
            for k in 0..q {
                // T1: direct 1-eta + 2-theta term.
                let t1 = if !is_omega(a) && !is_omega(b) {
                    higher.d3[eta_pos(k)][a][b]
                } else if is_omega(a) && is_omega(b) {
                    let co_a = a - (p + r);
                    let co_b = b - (p + r);
                    let mut value = 0.0;
                    for row in 0..omega_rows {
                        for row2 in 0..omega_rows {
                            value += omega_eta_second_cross[row][row2][k]
                                * omega_jacobian[row][co_a]
                                * omega_jacobian[row2][co_b];
                        }
                        value += omega_eta_cross[row][k] * omega_second[row][co_a][co_b];
                    }
                    value
                } else {
                    0.0
                };
                // T2: 2-eta + theta_a term, contracted over n with S[n][b].
                let t2: f64 = (0..q)
                    .map(|nn| {
                        let raw = if !is_omega(a) {
                            higher.d3[eta_pos(k)][eta_pos(nn)][a]
                        } else {
                            let co_a = a - (p + r);
                            (0..omega_rows)
                                .map(|row| omega_inv_first[row][k][nn] * omega_jacobian[row][co_a])
                                .sum()
                        };
                        raw * base.eta_theta_sensitivity[nn][b]
                    })
                    .sum();
                // T3: 2-eta + theta_b term, contracted over m with S[m][a].
                let t3: f64 = (0..q)
                    .map(|mm| {
                        let raw = if !is_omega(b) {
                            higher.d3[eta_pos(k)][eta_pos(mm)][b]
                        } else {
                            let co_b = b - (p + r);
                            (0..omega_rows)
                                .map(|row| omega_inv_first[row][k][mm] * omega_jacobian[row][co_b])
                                .sum()
                        };
                        raw * base.eta_theta_sensitivity[mm][a]
                    })
                    .sum();
                // T4: 3-eta term (always data-only: the eta-prior's 3rd eta-derivative is zero).
                let t4: f64 = (0..q)
                    .flat_map(|mm| (0..q).map(move |nn| (mm, nn)))
                    .map(|(mm, nn)| {
                        higher.d3[eta_pos(k)][eta_pos(mm)][eta_pos(nn)]
                            * base.eta_theta_sensitivity[mm][a]
                            * base.eta_theta_sensitivity[nn][b]
                    })
                    .sum();
                rhs[k] = t1 + t2 + t3 + t4;
            }
            let solved = solve_cholesky(&h_lower, &rhs)?;
            for (k, value) in solved.into_iter().enumerate() {
                d2_eta_hat[a][b][k] = -value;
            }
        }
    }

    // `d²(H_i)/d(theta_a)/d(theta_b)` (total, through the implicit `eta_hat(theta)` path).
    let mut total_hessian = base.hessian.clone();
    for a in 0..theta_dim {
        for b in 0..theta_dim {
            let mut d2_g = vec![vec![0.0; q]; q];
            for k in 0..q {
                for l in 0..q {
                    let direct2 = if !is_omega(a) && !is_omega(b) {
                        higher.d4[eta_pos(k)][eta_pos(l)][a][b]
                    } else if is_omega(a) && is_omega(b) {
                        let co_a = a - (p + r);
                        let co_b = b - (p + r);
                        let mut value = 0.0;
                        for row in 0..omega_rows {
                            for row2 in 0..omega_rows {
                                value += omega_inv_second[row][row2][k][l]
                                    * omega_jacobian[row][co_a]
                                    * omega_jacobian[row2][co_b];
                            }
                            value += omega_inv_first[row][k][l] * omega_second[row][co_a][co_b];
                        }
                        value
                    } else {
                        0.0
                    };
                    let term2: f64 = if !is_omega(a) {
                        (0..q)
                            .map(|nn| {
                                higher.d4[eta_pos(k)][eta_pos(l)][a][eta_pos(nn)]
                                    * base.eta_theta_sensitivity[nn][b]
                            })
                            .sum()
                    } else {
                        0.0
                    };
                    let term3: f64 = if !is_omega(b) {
                        (0..q)
                            .map(|mm| {
                                higher.d4[eta_pos(k)][eta_pos(l)][eta_pos(mm)][b]
                                    * base.eta_theta_sensitivity[mm][a]
                            })
                            .sum()
                    } else {
                        0.0
                    };
                    let term4: f64 = (0..q)
                        .flat_map(|mm| (0..q).map(move |nn| (mm, nn)))
                        .map(|(mm, nn)| {
                            higher.d4[eta_pos(k)][eta_pos(l)][eta_pos(mm)][eta_pos(nn)]
                                * base.eta_theta_sensitivity[mm][a]
                                * base.eta_theta_sensitivity[nn][b]
                        })
                        .sum();
                    let term5: f64 = (0..q)
                        .map(|mm| {
                            higher.d3[eta_pos(k)][eta_pos(l)][eta_pos(mm)] * d2_eta_hat[a][b][mm]
                        })
                        .sum();
                    d2_g[k][l] = direct2 + term2 + term3 + term4 + term5;
                }
            }
            // `tr(H_i^-1 * dH_i/d(theta_b) * H_i^-1 * dH_i/d(theta_a))`, via `X_c := H_i^-1 *
            // dH_i/d(theta_c)`, so this trace is `tr(X_b * X_a)`.
            let solve_matrix = |source: &Vec<Vec<f64>>| -> Result<Vec<Vec<f64>>> {
                let mut out = vec![vec![0.0; q]; q];
                for col in 0..q {
                    let rhs: Vec<f64> = (0..q).map(|row| source[row][col]).collect();
                    let solved = solve_cholesky(&h_lower, &rhs)?;
                    for (row, value) in solved.into_iter().enumerate() {
                        out[row][col] = value;
                    }
                }
                Ok(out)
            };
            let x_a = solve_matrix(&d_h_dtheta[a])?;
            let x_b = solve_matrix(&d_h_dtheta[b])?;
            let mut trace_xbxa = 0.0;
            for k in 0..q {
                for l in 0..q {
                    trace_xbxa += x_b[k][l] * x_a[l][k];
                }
            }
            let mut trace_h_inv_d2g = 0.0;
            for k in 0..q {
                for l in 0..q {
                    trace_h_inv_d2g += h_inverse[k][l] * d2_g[k][l];
                }
            }
            let logdet_hessian_ab = -trace_xbxa + trace_h_inv_d2g;
            total_hessian[a][b] += 0.5 * logdet_hessian_ab;
        }
    }
    // Symmetrize: the true composite Hessian is symmetric by Clairaut's theorem, but the chain
    // rule as assembled isn't manifestly symmetric in (a, b); this guards against floating-point
    // asymmetry without changing the exact-math answer (same convention
    // `subject_implicit_function_theorem_closure` uses for its own `conditional_nll`-only term).
    for a in 0..theta_dim {
        for b in (a + 1)..theta_dim {
            let averaged = 0.5 * (total_hessian[a][b] + total_hessian[b][a]);
            total_hessian[a][b] = averaged;
            total_hessian[b][a] = averaged;
        }
    }

    Ok(SubjectLaplaceImplicitFunctionTheoremClosure {
        eta_hat,
        gradient,
        hessian: total_hessian,
    })
}

/// Exact population-level gradient and curvature of the `conditional_nll`-only term of the
/// Laplace objective, summed additively across subjects (same separability `PopulationObservedHessian`
/// relies on). See the module doc for what's deliberately excluded (the Laplace log-determinant
/// term) and why.
pub fn population_conditional_nll_implicit_function_theorem_closure(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<(PopulationGradientDecomposition, InformationDecomposition)> {
    let names = theta_parameter_names(model);
    let theta_dim = names.len();

    let mut gradient_values = vec![0.0; theta_dim];
    let mut hessian_values = zero_matrix(theta_dim);
    let mut gradient_subjects = Vec::with_capacity(population.subjects.len());
    let mut hessian_subjects = Vec::with_capacity(population.subjects.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);

    let subject_closures: Vec<(
        mantra_data::SubjectEvents,
        SubjectImplicitFunctionTheoremClosure,
    )> = if !policy.capture_subject_failures {
        let evaluate_all = || -> Result<Vec<(mantra_data::SubjectEvents, SubjectImplicitFunctionTheoremClosure)>> {
                population
                    .subjects
                    .par_iter()
                    .map(|subject| {
                        let closure = subject_implicit_function_theorem_closure(model, subject, policy)?;
                        Ok((subject.clone(), closure))
                    })
                    .collect()
            };

        if let Some(threads) = policy.num_threads {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|e| {
                    MantraError::Numerical(format!("failed to initialize thread pool: {e}"))
                })?;
            pool.install(evaluate_all)?
        } else {
            evaluate_all()?
        }
    } else {
        let evaluate_all = || -> Vec<std::result::Result<(mantra_data::SubjectEvents, SubjectImplicitFunctionTheoremClosure), MantraError>> {
                population
                    .subjects
                    .par_iter()
                    .map(|subject| {
                        subject_implicit_function_theorem_closure(model, subject, policy)
                            .map(|closure| (subject.clone(), closure))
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
            pool.install(evaluate_all)
        } else {
            evaluate_all()
        };

        let successful: Vec<_> = results.into_iter().flatten().collect();

        if successful.is_empty() {
            return Err(MantraError::Numerical(format!(
                    "all {} subjects in the population failed numerical evaluation during implicit-function-theorem closure",
                    population.subjects.len()
                )));
        }
        successful
    };

    for (subject, closure) in &subject_closures {
        for (total, value) in gradient_values.iter_mut().zip(&closure.gradient) {
            *total += value;
        }
        add_matrix(&mut hessian_values, &closure.hessian);
        gradient_subjects.push(SubjectGradientContribution {
            subject: subject.subject.clone(),
            values: closure.gradient.clone(),
        });
        hessian_subjects.push(SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: closure.hessian.clone(),
        });
        record_contributions.extend(subject_only_record_contributions(
            subject,
            theta_dim,
            "implicit-function-theorem closure stops at subject granularity; record-level attribution is not defined for a profiled objective's gradient/Hessian",
        ));
    }

    let random_effect_treatment_gradient = "conditional mode differentiated exactly via the \
        envelope theorem (eta_hat's own first-order stationarity removes any explicit \
        d(eta_hat)/d(theta) term from this quantity); excludes the Laplace log-determinant \
        sensitivity term, which requires third-order derivatives of the conditional objective and \
        is deferred to a follow-up"
        .to_string();
    let random_effect_treatment_hessian = "conditional mode differentiated exactly via the \
        implicit function theorem (d(eta_hat)/d(theta), solved from the same exact per-subject \
        Hessian conditional_nll_gradient_hessian produces); excludes the Laplace log-determinant \
        sensitivity term, which requires third-order derivatives of the conditional objective and \
        is deferred to a follow-up"
        .to_string();
    let chart =
        "log-positive (fixed effects, residual parameters); log-cholesky (Omega)".to_string();
    let censoring_treatment = "BLQ/M3 likelihood contribution included via the declared \
        conditional likelihood; not separately decomposed by record for this operator"
        .to_string();
    let missing_treatment =
        "excluded from the likelihood; not separately decomposed by record for this operator"
            .to_string();

    let gradient = PopulationGradientDecomposition {
        gradient: PopulationGradientVector {
            kind:
                PopulationGradientKind::PopulationConditionalNllGradientViaImplicitFunctionTheorem,
            parameters: names.clone(),
            chart: chart.clone(),
            expectation: "none - exact total derivative of the conditional-mode-only term at the \
                realized data and current theta"
                .into(),
            random_effect_treatment: random_effect_treatment_gradient,
            observation_model: observation_model_name(&model.residual).into(),
            censoring_treatment: censoring_treatment.clone(),
            missing_treatment: missing_treatment.clone(),
            values: gradient_values,
        },
        subjects: gradient_subjects,
    };
    let hessian = InformationDecomposition {
        information: InformationMatrix {
            kind: InformationKind::PopulationConditionalNllObservedHessian,
            parameters: names,
            chart,
            expectation: "none - exact total derivative (observed curvature) of the \
                conditional-mode-only term at the realized data and current theta"
                .into(),
            random_effect_treatment: random_effect_treatment_hessian,
            observation_model: observation_model_name(&model.residual).into(),
            censoring_treatment,
            missing_treatment,
            regularization: 0.0,
            factorization_status: factorization_status(&hessian_values),
            values: hessian_values,
        },
        subjects: hessian_subjects,
        records: record_contributions,
    };
    Ok((gradient, hessian))
}

/// Exact population-level gradient and curvature of the **full** `laplace_nll` objective
/// (`conditional_nll` plus the `0.5*logdet(H_i)` term), summed additively across subjects — the
/// issue #27 completion of `population_conditional_nll_implicit_function_theorem_closure`, and
/// the exact closed-form replacement for `mantra-fit`'s `block_gradient`/`block_diagonal_curvature`
/// and this crate's `PopulationObservedHessian`/`SubjectScoreOuterProduct`, which previously
/// finite-differenced the full objective (see `subject_laplace_implicit_function_theorem_closure`
/// for the per-subject math).
pub fn population_laplace_nll_implicit_function_theorem_closure(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<(PopulationGradientDecomposition, InformationDecomposition)> {
    let names = theta_parameter_names(model);
    let theta_dim = names.len();

    let mut gradient_values = vec![0.0; theta_dim];
    let mut hessian_values = zero_matrix(theta_dim);
    let mut gradient_subjects = Vec::with_capacity(population.subjects.len());
    let mut hessian_subjects = Vec::with_capacity(population.subjects.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);

    use mantra_types::MantraError;
    use rayon::prelude::*;

    let subject_closures: Vec<(
        mantra_data::SubjectEvents,
        SubjectLaplaceImplicitFunctionTheoremClosure,
    )> = if !policy.capture_subject_failures {
        let evaluate_all = || -> Result<Vec<(mantra_data::SubjectEvents, SubjectLaplaceImplicitFunctionTheoremClosure)>> {
                population
                    .subjects
                    .par_iter()
                    .map(|subject| {
                        let closure = subject_laplace_implicit_function_theorem_closure(model, subject, policy)?;
                        Ok((subject.clone(), closure))
                    })
                    .collect()
            };

        if let Some(threads) = policy.num_threads {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|e| {
                    MantraError::Numerical(format!("failed to initialize thread pool: {e}"))
                })?;
            pool.install(evaluate_all)?
        } else {
            evaluate_all()?
        }
    } else {
        let evaluate_all = || -> Vec<std::result::Result<(mantra_data::SubjectEvents, SubjectLaplaceImplicitFunctionTheoremClosure), MantraError>> {
                population
                    .subjects
                    .par_iter()
                    .map(|subject| {
                        subject_laplace_implicit_function_theorem_closure(model, subject, policy)
                            .map(|closure| (subject.clone(), closure))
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
            pool.install(evaluate_all)
        } else {
            evaluate_all()
        };

        let successful: Vec<_> = results.into_iter().flatten().collect();

        if successful.is_empty() {
            return Err(MantraError::Numerical(format!(
                    "all {} subjects in the population failed numerical evaluation during implicit-function-theorem closure",
                    population.subjects.len()
                )));
        }
        successful
    };

    for (subject, closure) in &subject_closures {
        for (total, value) in gradient_values.iter_mut().zip(&closure.gradient) {
            *total += value;
        }
        add_matrix(&mut hessian_values, &closure.hessian);
        gradient_subjects.push(SubjectGradientContribution {
            subject: subject.subject.clone(),
            values: closure.gradient.clone(),
        });
        hessian_subjects.push(SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: closure.hessian.clone(),
        });
        record_contributions.extend(subject_only_record_contributions(
            subject,
            theta_dim,
            "implicit-function-theorem closure stops at subject granularity; record-level attribution is not defined for a profiled objective's gradient/Hessian",
        ));
    }

    let random_effect_treatment_gradient = "conditional mode differentiated exactly: the \
        conditional_nll term via the envelope theorem, and the Laplace log-determinant term's \
        exact theta-sensitivity via third-order derivatives of the conditional objective composed \
        with the implicit-function-theorem eta_hat sensitivity (issue #27) - no finite \
        differencing anywhere in this quantity"
        .to_string();
    let random_effect_treatment_hessian = "conditional mode differentiated exactly: the \
        conditional_nll term via the implicit function theorem, and the Laplace log-determinant \
        term's exact curvature via third/fourth-order derivatives of the conditional objective \
        (closed-form for any Omega-direction pair, via Omega^-1's own exact matrix-calculus \
        derivative) composed with first- and second-order implicit eta_hat sensitivities (issue \
        #27) - no finite differencing anywhere in this quantity"
        .to_string();
    let chart =
        "log-positive (fixed effects, residual parameters); log-cholesky (Omega)".to_string();
    let censoring_treatment = "BLQ/M3 likelihood contribution included via the declared \
        conditional likelihood; not separately decomposed by record for this operator"
        .to_string();
    let missing_treatment =
        "excluded from the likelihood; not separately decomposed by record for this operator"
            .to_string();

    let gradient = PopulationGradientDecomposition {
        gradient: PopulationGradientVector {
            kind: PopulationGradientKind::PopulationLaplaceNllGradientViaImplicitFunctionTheorem,
            parameters: names.clone(),
            chart: chart.clone(),
            expectation: "none - exact total derivative of the full laplace_nll objective at the \
                realized data and current theta"
                .into(),
            random_effect_treatment: random_effect_treatment_gradient,
            observation_model: observation_model_name(&model.residual).into(),
            censoring_treatment: censoring_treatment.clone(),
            missing_treatment: missing_treatment.clone(),
            values: gradient_values,
        },
        subjects: gradient_subjects,
    };
    let hessian = InformationDecomposition {
        information: InformationMatrix {
            kind: InformationKind::PopulationLaplaceNllObservedHessian,
            parameters: names,
            chart,
            expectation: "none - exact total derivative (observed curvature) of the full \
                laplace_nll objective at the realized data and current theta"
                .into(),
            random_effect_treatment: random_effect_treatment_hessian,
            observation_model: observation_model_name(&model.residual).into(),
            censoring_treatment,
            missing_treatment,
            regularization: 0.0,
            factorization_status: factorization_status(&hessian_values),
            values: hessian_values,
        },
        subjects: hessian_subjects,
        records: record_contributions,
    };
    Ok((gradient, hessian))
}
