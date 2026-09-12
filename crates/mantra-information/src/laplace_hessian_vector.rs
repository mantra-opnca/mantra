// Every loop below indexes several parallel `q`-dimensional vectors/matrices at once (`u`,
// `lambda`, `q_eta_fixed[c]`, the jet's tensors) — an idiomatic `.zip()`/`.enumerate()` rewrite
// would need as many zipped iterators as there are indexed arrays, which reads worse than the
// index itself for this tensor-heavy module (matching `mantra-fit`'s `rtr.rs`, which allows the
// same lint crate-wide for the same reason).
#![allow(clippy::needless_range_loop)]

//! Exact matrix-free Hessian-vector product for the fixed-effect block of the observed
//! `laplace_nll` population Hessian (issue #129 research question 3).
//!
//! **Scope.** This operator's direction and output are restricted to the `p` estimated fixed
//! effects — the same restriction `MatrixFreeObservedHessian`/`subject_laplace_hessian`
//! (`matrix_free.rs`) already draw for this exact family of curvature operators, and the same
//! restriction issue #129 research question 2's own primitive
//! (`mantra_engine::conditional_nll_eta_theta_fixed_cross_directional`) chose, for the same
//! reason stated there: residual parameters and Omega are small, closed-form-adjacent blocks by
//! design (never the hyperdimensional axis), while the fixed-effect block is the one whose
//! dimension can grow arbitrarily. Composing this operator's action with the residual/Omega
//! blocks (both cheap and already available from the existing dense closure at small
//! `r + omega_dimension`) is left to the caller, exactly as research question 2's own doc comment
//! describes for its cross term.
//!
//! **Derivation.** Write the per-subject adjoint gradient (`SubjectLaplaceAdjointGradient`,
//! `population_conditional_nll_closure.rs`) as `g_c = Q_c + 0.5*tr(H^-1 * Hθ_c) - λ · Qηc`, where
//! `H` is the eta-eta block of the joint Hessian at `eta_hat`, `Hθ_c = ∂H/∂θ_c`, `Qηc = ∂²Q/∂η∂θ_c`,
//! and `λ = H^-1 · φ` solves the adjoint equation against `φ_a = 0.5*tr(H^-1 * ∂H/∂η_a)`. This
//! operator computes `(H_theta_fixed · v)_c = D_v[g_c]` — the total directional derivative of `g_c`
//! along a fixed-effect direction `v`, treating `eta_hat` implicitly through
//! `u = Dη̂[v] = -H^-1 * (Qηθ_fixed · v)` (issue #129 research question 2's own quantity, recovered
//! here as a byproduct rather than a separate call).
//!
//! Every second-order-and-above quantity `D_v[X]` this needs is exactly a slot of
//! [`mantra_engine::conditional_nll_joint_hessian_vector_jet`]'s widened jet, retained under
//! `GradingPolicy::HessianVector` (at most one *theta*-typed index — the trailing direction column
//! `t` is deliberately eta-typed, so `D_v` never raises a slot's theta-degree past 1). Concretely,
//! for each fixed effect `c`:
//! - `D_v[Q_c] = jet.d2[c][t] + Σ_m u_m * jet.d2[c][η_m]`
//! - `D_v[Hθ_c][k][l] = jet.d4[[η_k,η_l,c,t]] + Σ_m u_m * jet.d4[[η_k,η_l,c,η_m]]`
//! - `D_v[Qηc][k] = jet.d3[[η_k,c,t]] + Σ_m u_m * jet.d3[[η_k,c,η_m]]`
//! - `D_v[H][k][l] = jet.d3[[η_k,η_l,t]] + Σ_m u_m * jet.d3[[η_k,η_l,η_m]]` (shared across every `c`)
//! - `D_v[φ_a]` (needed for `D_v[λ]`) is the same pattern one eta-index over:
//!   `jet.d4[[η_k,η_l,η_a,t]] + Σ_m u_m * jet.d4[[η_k,η_l,η_a,η_m]]`.
//! - `D log det(H)[v] = tr(H^-1 * D_v[H])` (issue #129 research question 4) is a free byproduct:
//!   it is exactly `trace(&y)` where `y = H^-1 * D_v[H]` is already assembled above for the
//!   adjoint correction terms, exposed via `apply_with_logdet_directional_trace`.
//!
//! **Cost.** One augmented jet solve per `apply()` call, at the *same* ODE-augmentation width
//! (`p + q + 1`, dense at second order) `conditional_nll_joint_third_order_derivatives`'s own base
//! assembly already pays — this primitive does **not** achieve the O(1)-in-`p` cost issue #129
//! research question 2's `(q+1)`-wide trick achieves for a first-order cross term, because a
//! Hessian-vector product's *output* is itself `p`-indexed (one entry per fixed effect), which a
//! collapsed single-direction jet cannot recover. What it *does* avoid is the dense closure's
//! `Hessian`-graded (theta-degree <= 2) third/fourth-order tensor, replacing it with a
//! `HessianVector`-graded (theta-degree <= 1) one — asymptotically cheaper in the derivative-tensor
//! dimension, though not in the shared second-order ODE augmentation. See
//! `validation/laplace_hessian_vector_spike/README.md` for measured crossover points against both
//! the dense closure and the plain adjoint gradient.

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::{
    conditional_nll_joint_hessian_vector_jet, conditional_nll_joint_third_order_derivatives,
    evaluate_subject_seeded, solve_cholesky, SubjectModeCache,
};
use mantra_model::{cholesky, ExecutableModelPlan, GradingPolicy, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use rayon::prelude::*;

use crate::MatrixFreeOperator;

fn zero_matrix(n: usize) -> Vec<Vec<f64>> {
    vec![vec![0.0; n]; n]
}

fn matmul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut out = zero_matrix(n);
    for i in 0..n {
        for k in 0..n {
            let aik = a[i][k];
            if aik != 0.0 {
                for j in 0..n {
                    out[i][j] += aik * b[k][j];
                }
            }
        }
    }
    out
}

/// `tr(a * b)` for two `q x q` matrices, without forming the product.
fn trace_product(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    let q = a.len();
    let mut total = 0.0;
    for i in 0..q {
        for j in 0..q {
            total += a[i][j] * b[j][i];
        }
    }
    total
}

/// Exact fixed-effect-block Hessian-vector-product operator for one subject's contribution to the
/// observed `laplace_nll` population Hessian. See the module doc for the derivation and scope.
pub struct SubjectLaplaceHessianVectorOperator {
    model: ExecutableModelPlan,
    subject: SubjectEvents,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    p: usize,
    r: usize,
    q: usize,
    eta_hat: Vec<f64>,
    h_lower: Vec<Vec<f64>>,
    h_inverse: Vec<Vec<f64>>,
    lambda: Vec<f64>,
    /// `Qηc = ∂²Q/∂η∂θ_c` for `c` in `0..p` (fixed effects only), `q`-vectors.
    q_eta_fixed: Vec<Vec<f64>>,
    /// `X_c = H^-1 * Hθ_c` for `c` in `0..p`, precomputed once (independent of any direction `v`).
    x_theta_fixed: Vec<Vec<Vec<f64>>>,
    /// `X'_a = H^-1 * Hη_a` for `a` in `0..q`, precomputed once.
    x_eta: Vec<Vec<Vec<f64>>>,
}

impl SubjectLaplaceHessianVectorOperator {
    /// Builds the direction-independent base for one subject: solves the conditional mode, then
    /// assembles `H`, its Cholesky factor and inverse, the adjoint `λ`, and every quantity that
    /// does not depend on the eventual direction `v` (`Qηc`, `Hθ_c`, `Hη_a`, and their `H^-1`
    /// products) — all from a *single* `Gradient`-graded (theta-degree <= 1) third-order jet, the
    /// same one `subject_laplace_implicit_adjoint_gradient_with_precomputed_cached` already pays
    /// for its own gradient.
    pub fn new(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        policy: &RuntimePolicy,
        cache: Option<&SubjectModeCache>,
    ) -> Result<Self> {
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_ids().len();
        let seed = cache.and_then(|c| c.seed_for(&subject.subject));
        let evaluation = evaluate_subject_seeded(model, subject, policy, seed)?;
        let eta_hat = evaluation.eta;
        let q = eta_hat.len();
        let eta_pos = |k: usize| p + r + k;

        let higher = conditional_nll_joint_third_order_derivatives(
            model,
            subject,
            &eta_hat,
            GradingPolicy::Gradient,
            policy.generic_ode_solver,
        )?;
        let omega_lower = cholesky(&model.omega)?;

        // The eta-prior's Hessian contribution to the eta-eta block is exactly `Omega^-1`
        // (constant in eta) — the same fact `subject_laplace_implicit_adjoint_gradient_with_precomputed_cached`
        // uses to assemble its own `h`.
        let mut omega_inverse = vec![vec![0.0; q]; q];
        for a in 0..q {
            let mut basis = vec![0.0; q];
            basis[a] = 1.0;
            let column = solve_cholesky(&omega_lower, &basis)?;
            for (row, value) in column.into_iter().enumerate() {
                omega_inverse[row][a] = value;
            }
        }
        let h: Vec<Vec<f64>> = (0..q)
            .map(|k| {
                (0..q)
                    .map(|l| higher.d2[eta_pos(k)][eta_pos(l)] + omega_inverse[k][l])
                    .collect()
            })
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

        // phi_a = 0.5 * tr(H^-1 * Hη_a), Hη_a[k][l] = higher.d3[[eta_k, eta_l, eta_a]].
        let h_eta: Vec<Vec<Vec<f64>>> = (0..q)
            .map(|a| {
                (0..q)
                    .map(|k| {
                        (0..q)
                            .map(|l| higher.d3[[eta_pos(k), eta_pos(l), eta_pos(a)]])
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let x_eta: Vec<Vec<Vec<f64>>> = h_eta.iter().map(|ha| matmul(&h_inverse, ha)).collect();
        let phi: Vec<f64> = x_eta.iter().map(|xa| 0.5 * trace(xa)).collect();
        let lambda = solve_cholesky(&h_lower, &phi)?;

        // Hθ_c[k][l] = higher.d3[[eta_k, eta_l, c]] for c in 0..p (fixed effects only).
        let h_theta_fixed: Vec<Vec<Vec<f64>>> = (0..p)
            .map(|c| {
                (0..q)
                    .map(|k| {
                        (0..q)
                            .map(|l| higher.d3[[eta_pos(k), eta_pos(l), c]])
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let x_theta_fixed: Vec<Vec<Vec<f64>>> = h_theta_fixed
            .iter()
            .map(|hc| matmul(&h_inverse, hc))
            .collect();

        let q_eta_fixed: Vec<Vec<f64>> = (0..p)
            .map(|c| (0..q).map(|k| higher.d2[c][eta_pos(k)]).collect())
            .collect();

        Ok(Self {
            model: model.clone(),
            subject: subject.clone(),
            generic_ode_solver: policy.generic_ode_solver,
            p,
            r,
            q,
            eta_hat,
            h_lower,
            h_inverse,
            lambda,
            q_eta_fixed,
            x_theta_fixed,
            x_eta,
        })
    }

    /// This subject's contribution to `(H_theta_fixed * v)`, `v` and the output both length `p`.
    pub fn apply(&self, v: &[f64]) -> Result<Vec<f64>> {
        Ok(self.apply_action(v)?.hvp)
    }

    /// Issue #129 research question 4: this subject's Hessian-vector product (identical to
    /// [`Self::apply`]) plus, as a free byproduct of the same jet evaluation, the eta-eta block's
    /// log-determinant directional trace `D log det(H)[v] = tr(H^-1 * D_v[H])`, evaluated at the
    /// conditional mode `eta_hat(theta)` and treating `eta_hat` implicitly through the same
    /// `u = Dη̂[v]` this operator already computes for its own Hessian-vector product.
    pub fn apply_with_logdet_directional_trace(
        &self,
        v: &[f64],
    ) -> Result<SubjectLaplaceHessianVectorProductWithLogdetTrace> {
        self.apply_action(v)
    }

    fn apply_action(&self, v: &[f64]) -> Result<SubjectLaplaceHessianVectorProductWithLogdetTrace> {
        if v.len() != self.p {
            return Err(MantraError::Validation(format!(
                "direction dimension mismatch: expected {} fixed effects, got {}",
                self.p,
                v.len()
            )));
        }
        let q = self.q;
        let eta_pos = |k: usize| self.p + self.r + k;
        let t = self.p + self.r + q;

        // u = Dη̂[v] = -H^-1 * (Qηθ_fixed . v)
        let cross: Vec<f64> = (0..q)
            .map(|k| (0..self.p).map(|c| self.q_eta_fixed[c][k] * v[c]).sum())
            .collect();
        let u_raw = solve_cholesky(&self.h_lower, &cross)?;
        let u: Vec<f64> = u_raw.iter().map(|value| -value).collect();

        let mut fixed_residual_direction = vec![0.0; self.p + self.r];
        fixed_residual_direction[..self.p].copy_from_slice(v);
        let jet = conditional_nll_joint_hessian_vector_jet(
            &self.model,
            &self.subject,
            &self.eta_hat,
            &fixed_residual_direction,
            self.generic_ode_solver,
        )?;

        // D_v[H][k][l] = jet.d3[[k,l,t]] + sum_m u_m * jet.d3[[k,l,eta_m]]
        let dv_h: Vec<Vec<f64>> = (0..q)
            .map(|k| {
                (0..q)
                    .map(|l| {
                        let mut value = jet.d3[[eta_pos(k), eta_pos(l), t]];
                        for m in 0..q {
                            value += u[m] * jet.d3[[eta_pos(k), eta_pos(l), eta_pos(m)]];
                        }
                        value
                    })
                    .collect()
            })
            .collect();

        // D_v[phi_a] for a in 0..q, then D_v[lambda] = -(H^-1 D_v[H]) * lambda + H^-1 D_v[phi]
        let y = matmul(&self.h_inverse, &dv_h);
        // Issue #129 research question 4: D log det(H)[v] = tr(H^-1 * D_v[H]) = tr(y), a free
        // byproduct of the same jet evaluation `y` above already pays for.
        let log_determinant_directional_trace = trace(&y);
        let mut dv_phi = vec![0.0; q];
        for a in 0..q {
            let dv_h_eta_a: Vec<Vec<f64>> = (0..q)
                .map(|k| {
                    (0..q)
                        .map(|l| {
                            let mut value = jet.d4[[eta_pos(k), eta_pos(l), eta_pos(a), t]];
                            for m in 0..q {
                                value +=
                                    u[m] * jet.d4[[eta_pos(k), eta_pos(l), eta_pos(a), eta_pos(m)]];
                            }
                            value
                        })
                        .collect()
                })
                .collect();
            dv_phi[a] = 0.5
                * (-trace_product(&y, &self.x_eta[a])
                    + trace_product(&self.h_inverse, &dv_h_eta_a));
        }
        let y_lambda: Vec<f64> = (0..q)
            .map(|k| (0..q).map(|l| y[k][l] * self.lambda[l]).sum())
            .collect();
        let h_inv_dv_phi = solve_cholesky(&self.h_lower, &dv_phi)?;
        let dv_lambda: Vec<f64> = (0..q).map(|k| -y_lambda[k] + h_inv_dv_phi[k]).collect();

        let mut output = vec![0.0; self.p];
        for c in 0..self.p {
            let dqc_dv = {
                let mut value = jet.d2[c][t];
                for m in 0..q {
                    value += u[m] * jet.d2[c][eta_pos(m)];
                }
                value
            };
            let dv_h_theta_c: Vec<Vec<f64>> = (0..q)
                .map(|k| {
                    (0..q)
                        .map(|l| {
                            let mut value = jet.d4[[eta_pos(k), eta_pos(l), c, t]];
                            for m in 0..q {
                                value += u[m] * jet.d4[[eta_pos(k), eta_pos(l), c, eta_pos(m)]];
                            }
                            value
                        })
                        .collect()
                })
                .collect();
            let term_b = 0.5
                * (-trace_product(&y, &self.x_theta_fixed[c])
                    + trace_product(&self.h_inverse, &dv_h_theta_c));
            let w_c: Vec<f64> = (0..q)
                .map(|k| {
                    let mut value = jet.d3[[eta_pos(k), c, t]];
                    for m in 0..q {
                        value += u[m] * jet.d3[[eta_pos(k), c, eta_pos(m)]];
                    }
                    value
                })
                .collect();
            let term_c = -(0..q)
                .map(|k| dv_lambda[k] * self.q_eta_fixed[c][k])
                .sum::<f64>()
                - (0..q).map(|k| self.lambda[k] * w_c[k]).sum::<f64>();
            output[c] = dqc_dv + term_b + term_c;
        }
        Ok(SubjectLaplaceHessianVectorProductWithLogdetTrace {
            hvp: output,
            log_determinant_directional_trace,
        })
    }
}

fn trace(m: &[Vec<f64>]) -> f64 {
    (0..m.len()).map(|i| m[i][i]).sum()
}

/// One subject's Hessian-vector product (identical to
/// [`SubjectLaplaceHessianVectorOperator::apply`]'s own output) plus, as a free byproduct of the
/// same jet evaluation, the eta-eta block's log-determinant directional trace (issue #129 research
/// question 4): `D log det(H_eta_eta)[v] = tr(H_eta_eta^-1 * D H_eta_eta[v])`, evaluated at the
/// conditional mode `eta_hat(theta)`, treating `eta_hat` implicitly through the same
/// `u = D eta_hat[v]` this operator already computes for its own Hessian-vector product. Scope:
/// one subject's own eta-eta block only — not a marginal/population quantity, and not the
/// population Laplace objective's fixed-effect-block curvature (`hvp` already is that).
#[derive(Debug, Clone, PartialEq)]
pub struct SubjectLaplaceHessianVectorProductWithLogdetTrace {
    pub hvp: Vec<f64>,
    pub log_determinant_directional_trace: f64,
}

/// Population-level matrix-free operator: `H_theta_fixed * v = sum_i (subject operator_i) * v`,
/// summed in subject order for bitwise thread-count invariance. See the module doc for scope.
pub struct PopulationLaplaceHessianVectorOperator {
    dimension: usize,
    subjects: Vec<(SubjectId, SubjectLaplaceHessianVectorOperator)>,
}

impl PopulationLaplaceHessianVectorOperator {
    pub fn new(
        model: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
        cache: Option<&SubjectModeCache>,
    ) -> Result<Self> {
        let dimension = model.fixed_parameter_ids.len();
        let build_all = || -> Result<Vec<(SubjectId, SubjectLaplaceHessianVectorOperator)>> {
            population
                .subjects
                .par_iter()
                .map(|subject| {
                    let operator =
                        SubjectLaplaceHessianVectorOperator::new(model, subject, policy, cache)?;
                    Ok((subject.subject.clone(), operator))
                })
                .collect()
        };
        let subjects = if let Some(threads) = policy.num_threads {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|e| {
                    MantraError::Numerical(format!("failed to initialize thread pool: {e}"))
                })?;
            pool.install(build_all)?
        } else {
            build_all()?
        };
        Ok(Self {
            dimension,
            subjects,
        })
    }
}

impl PopulationLaplaceHessianVectorOperator {
    /// Issue #129 research question 4: this population's Hessian-vector product (identical to
    /// [`MatrixFreeOperator::apply`]'s own output) plus the eta-eta block's log-determinant
    /// directional trace, summing each subject's
    /// [`SubjectLaplaceHessianVectorOperator::apply_with_logdet_directional_trace`] in subject
    /// order for the same bitwise-thread-count-invariance convention `apply` already relies on.
    pub fn apply_with_logdet_directional_trace(
        &self,
        vector: &[f64],
    ) -> Result<PopulationLaplaceHessianVectorProductWithLogdetTrace> {
        if vector.len() != self.dimension {
            return Err(MantraError::Validation(format!(
                "vector dimension mismatch: expected {}, got {}",
                self.dimension,
                vector.len()
            )));
        }
        let mut total = vec![0.0; self.dimension];
        let mut log_determinant_directional_trace = 0.0;
        for (_, operator) in &self.subjects {
            let contribution = operator.apply_with_logdet_directional_trace(vector)?;
            for (t, c) in total.iter_mut().zip(&contribution.hvp) {
                *t += c;
            }
            log_determinant_directional_trace += contribution.log_determinant_directional_trace;
        }
        Ok(PopulationLaplaceHessianVectorProductWithLogdetTrace {
            hvp: total,
            log_determinant_directional_trace,
        })
    }
}

impl MatrixFreeOperator for PopulationLaplaceHessianVectorOperator {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn apply(&self, vector: &[f64]) -> Result<Vec<f64>> {
        Ok(self.apply_with_logdet_directional_trace(vector)?.hvp)
    }
}

/// Population-level analog of [`SubjectLaplaceHessianVectorProductWithLogdetTrace`]: the
/// fixed-effect-block Hessian-vector product summed over subjects, plus the sum of each subject's
/// eta-eta block log-determinant directional trace (issue #129 research question 4).
#[derive(Debug, Clone, PartialEq)]
pub struct PopulationLaplaceHessianVectorProductWithLogdetTrace {
    pub hvp: Vec<f64>,
    pub log_determinant_directional_trace: f64,
}

/// Issue #129 research question 5: a conjugate-gradient solve against any [`MatrixFreeOperator`],
/// for recovering selected entries of a symmetric-positive-definite operator's inverse (e.g. a
/// handful of parameter variances) without ever assembling it densely.
///
/// `inverse_diagonal_preconditioner`, when given, is `1/M_ii` for a Jacobi preconditioner `M =
/// diag(operator)`. `trust_region_radius`, when given, bounds `‖x‖` exactly the way `mantra-fit`'s
/// `steihaug_toint_tcg` bounds its own step — truncating to the ball boundary on negative
/// curvature or on crossing the radius, then stopping. This is not an approximation shortcut:
/// empirically, plain (and even Jacobi-preconditioned) CG on the correlated fixed-effect curvature
/// blocks this operator targets (e.g. inter-compartmental clearance/peripheral-volume pairs,
/// nearly collinear in the observed Hessian at any sampling density — a structural
/// near-non-identifiability, not a data-density problem) can drive intermediate iterates to
/// extreme magnitudes before converging. That is harmless for an abstract dense matrix-vector
/// product, but this operator's `apply()` is a real nonlinear-ODE-based Hessian-vector evaluation,
/// not pure linear algebra, and can fail outright (ODE step-size collapse) on an aphysical
/// direction. A trust region keeps every intermediate direction fed to `apply()` at a bounded,
/// physically sane scale, at the cost of only approximating the true solution when the radius
/// actually binds — see `validation/laplace_hessian_vector_spike/README.md`'s research question 5
/// section for the measured before/after and what this implies for "what stays dense."
///
/// Returns the solution and the number of `apply()` calls used, since that count is exactly this
/// primitive's per-column cost for the crossover analysis in that same README section.
pub fn matrix_free_conjugate_gradient_solve(
    operator: &impl MatrixFreeOperator,
    rhs: &[f64],
    relative_tolerance: f64,
    max_iterations: usize,
    inverse_diagonal_preconditioner: Option<&[f64]>,
    trust_region_radius: Option<f64>,
) -> Result<(Vec<f64>, usize)> {
    let n = rhs.len();
    let precondition = |r: &[f64]| -> Vec<f64> {
        match inverse_diagonal_preconditioner {
            Some(inv_diag) => r.iter().zip(inv_diag).map(|(ri, mi)| ri * mi).collect(),
            None => r.to_vec(),
        }
    };
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    // Steihaug-Toint boundary intersection: the positive root `tau` of `‖x + tau*p‖ = delta`,
    // matching `rtr.rs`'s own `solve_boundary_intersection` derivation.
    let boundary_tau = |x: &[f64], p: &[f64], delta: f64| -> f64 {
        let pp = dot(p, p);
        let xp = dot(x, p);
        let xx = dot(x, x);
        let discriminant = xp * xp - pp * (xx - delta * delta);
        (-xp + discriminant.max(0.0).sqrt()) / pp
    };

    let mut x = vec![0.0; n];
    let mut residual = rhs.to_vec();
    let mut z = precondition(&residual);
    let mut direction = z.clone();
    let mut residual_dot_z: f64 = dot(&residual, &z);
    let rhs_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
    let mut iterations = 0;
    if residual.iter().map(|v| v * v).sum::<f64>().sqrt() / rhs_norm < relative_tolerance {
        return Ok((x, iterations));
    }
    for _ in 0..max_iterations {
        iterations += 1;
        let a_direction = operator.apply(&direction)?;
        let direction_dot_a_direction: f64 = dot(&direction, &a_direction);
        if let Some(delta) = trust_region_radius {
            if direction_dot_a_direction <= 0.0 {
                let tau = boundary_tau(&x, &direction, delta);
                for i in 0..n {
                    x[i] += tau * direction[i];
                }
                break;
            }
        }
        // Near-exact convergence can leave `direction` (and so `direction_dot_a_direction`) at
        // round-off scale before the residual check below ever fires — dividing through here
        // would amplify that round-off rather than reflect any real curvature, so stop instead of
        // taking a numerically meaningless step.
        if direction_dot_a_direction.abs() < 1e-300 {
            break;
        }
        let step = residual_dot_z / direction_dot_a_direction;
        if let Some(delta) = trust_region_radius {
            let mut candidate = x.clone();
            for i in 0..n {
                candidate[i] += step * direction[i];
            }
            if dot(&candidate, &candidate).sqrt() >= delta {
                let tau = boundary_tau(&x, &direction, delta);
                for i in 0..n {
                    x[i] += tau * direction[i];
                }
                break;
            }
        }
        for i in 0..n {
            x[i] += step * direction[i];
            residual[i] -= step * a_direction[i];
        }
        let residual_norm = residual.iter().map(|v| v * v).sum::<f64>().sqrt();
        if residual_norm / rhs_norm < relative_tolerance {
            break;
        }
        z = precondition(&residual);
        let new_residual_dot_z: f64 = dot(&residual, &z);
        let beta = new_residual_dot_z / residual_dot_z;
        for i in 0..n {
            direction[i] = z[i] + beta * direction[i];
        }
        residual_dot_z = new_residual_dot_z;
    }
    Ok((x, iterations))
}

/// Issue #129 research question 5: composes [`PopulationLaplaceHessianVectorOperator`]'s
/// fixed-effect-block action with the small, dense, closed-form-adjacent residual/Omega
/// ("nuisance") block to form the *exact* Schur-complement action
/// `S*v = H_ff*v - H_fn * H_nn^-1 * (H_nf * v)`. `S`'s inverse — not `H_ff`'s own inverse — is the
/// correct marginal curvature for the fixed-effect coordinates of the full joint
/// `[fixed; residual; omega_log_cholesky]` Hessian (the quantity `mantra-fit`'s uncertainty path
/// actually needs), so a caller after fixed-effect standard errors cannot use the raw operator
/// alone. This is exactly the composition the operator's own module doc anticipates ("left to the
/// caller"): only `O(p * m)` extra dense work for an `m`-sized nuisance block
/// (`m = r + omega_dimension`, small by construction, never the hyperdimensional axis), on top of
/// one operator `apply()` per action.
pub struct FixedEffectSchurComplementOperator<'a> {
    operator: &'a PopulationLaplaceHessianVectorOperator,
    /// `H_fn`: `p x m` cross block between fixed effects and the nuisance (residual + omega)
    /// coordinates, read directly from the dense joint closure's small nuisance columns.
    fixed_nuisance_cross: Vec<Vec<f64>>,
    /// Cholesky factor of `H_nn`, the `m x m` nuisance-nuisance block.
    nuisance_lower: Vec<Vec<f64>>,
}

impl<'a> FixedEffectSchurComplementOperator<'a> {
    /// `joint_hessian` is the dense `theta_dim x theta_dim` observed Hessian from
    /// [`crate::population_laplace_nll_implicit_function_theorem_closure`] (`[fixed; residual;
    /// omega_log_cholesky]` order) — only its small nuisance rows/columns are read and retained
    /// here; the `p x p` fixed-fixed block is never used (that block is exactly what `operator`
    /// replaces).
    pub fn new(
        operator: &'a PopulationLaplaceHessianVectorOperator,
        joint_hessian: &[Vec<f64>],
    ) -> Result<Self> {
        let p = operator.dimension();
        let theta_dim = joint_hessian.len();
        let m = theta_dim - p;
        let fixed_nuisance_cross: Vec<Vec<f64>> =
            (0..p).map(|c| joint_hessian[c][p..].to_vec()).collect();
        let nuisance_block: Vec<Vec<f64>> =
            (0..m).map(|i| joint_hessian[p + i][p..].to_vec()).collect();
        let nuisance_lower = mantra_model::cholesky(&nuisance_block)?;
        Ok(Self {
            operator,
            fixed_nuisance_cross,
            nuisance_lower,
        })
    }
}

impl MatrixFreeOperator for FixedEffectSchurComplementOperator<'_> {
    fn dimension(&self) -> usize {
        self.operator.dimension()
    }

    fn apply(&self, vector: &[f64]) -> Result<Vec<f64>> {
        let p = self.dimension();
        let m = self.nuisance_lower.len();
        let mut cross_action = vec![0.0; m];
        for c in 0..p {
            let vc = vector[c];
            if vc != 0.0 {
                for j in 0..m {
                    cross_action[j] += self.fixed_nuisance_cross[c][j] * vc;
                }
            }
        }
        let nuisance_solved = solve_cholesky(&self.nuisance_lower, &cross_action)?;
        let mut result = self.operator.apply(vector)?;
        for c in 0..p {
            let mut correction = 0.0;
            for j in 0..m {
                correction += self.fixed_nuisance_cross[c][j] * nuisance_solved[j];
            }
            result[c] -= correction;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subject_laplace_implicit_function_theorem_closure;
    use mantra_data::compile_events;
    use mantra_model::{
        load_model_package, Endpoint, EtaOptimizerMode, Expression, IndividualParameter,
        ObservationLikelihood, ParameterDomain, ParameterRole, PopulationParameter,
        PredictionSource, RandomEffectBlock, ScientificModel, StructuralComponent,
    };
    use mantra_types::{SemanticId, Unit};

    fn generic_ode_fixture() -> (ExecutableModelPlan, SubjectEvents, RuntimePolicy) {
        let model_bytes = include_bytes!("../../../fixtures/two_compartment_iv_bolus.model.json");
        let model = load_model_package(model_bytes)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let events_bytes = include_bytes!("../../../fixtures/two_compartment_iv_bolus.events.json");
        let document = mantra_data::load_event_document(events_bytes)
            .unwrap()
            .document;
        let population = compile_events(&document.records).unwrap();
        let subject = population.subjects[0].clone();
        let policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        (model, subject, policy)
    }

    /// Issue #129 research question 5: a minimal `generic_ode` one-compartment linear-elimination
    /// model with a *single* fixed effect (`CL`; `V` is fixed/known), one eta, and one residual
    /// parameter — used specifically so [`self_consistent_population`]'s resulting fixed-effect
    /// block is 1x1 and therefore trivially well-conditioned. `generic_ode_fixture`'s real
    /// two-compartment IV-bolus model has 4 fixed effects with a structural near-collinearity
    /// between its inter-compartmental clearance and peripheral volume (empirically: their
    /// observed-Hessian correlation stays >0.97 regardless of sampling density or subject count —
    /// see the round's README), which defeats plain and Jacobi-preconditioned matrix-free CG
    /// against this operator (its `apply()` is a real ODE-based Hessian-vector evaluation, not
    /// pure linear algebra, and can fail outright on the wild intermediate iterates that curvature
    /// induces). That correlation is itself part of research question 5's finding; this fixture
    /// isolates the *other* claim — that the Schur-complement composition and
    /// `matrix_free_conjugate_gradient_solve` are exactly correct — from that separate,
    /// already-disclosed conditioning problem.
    fn well_identified_one_compartment_model() -> ExecutableModelPlan {
        let sid = |name: &str| SemanticId(name.to_string());
        let unit = |symbol: &str| Unit::new(symbol).expect("valid unit symbol");
        let model = ScientificModel {
            id: sid("well_identified_one_compartment"),
            parameters: vec![
                PopulationParameter {
                    id: sid("CL"),
                    value: 5.0,
                    unit: unit("L/h"),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: sid("SIGMA_ADD"),
                    value: 0.5,
                    unit: unit("ng/mL"),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                id: sid("OMEGA"),
                effects: vec![sid("ETA_CL")],
                covariance: vec![vec![0.04]],
            }],
            individual_parameters: vec![IndividualParameter {
                id: sid("CL_i"),
                unit: unit("L/h"),
                expression: Expression::Multiply {
                    args: vec![
                        Expression::Fixed { id: sid("CL") },
                        Expression::Exp {
                            arg: Box::new(Expression::RandomEffect { id: sid("ETA_CL") }),
                        },
                    ],
                },
            }],
            components: vec![StructuralComponent::GenericOde {
                id: sid("PK"),
                compartments: vec![sid("S1")],
                // `V` is a fixed known constant (20 L), not a fixed effect — this fixture's whole
                // point is a single-fixed-effect (`CL`) model, so the elimination rate divides by
                // a literal rather than a second estimated parameter (which, undivided from the
                // raw compartment amount observed below, would make `CL` and `V` only jointly
                // identifiable through their ratio — exactly the kind of collinearity this
                // fixture exists to avoid).
                derivatives: vec![Expression::Negate {
                    arg: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Divide {
                                numerator: Box::new(Expression::Individual { id: sid("CL_i") }),
                                denominator: Box::new(Expression::Constant { value: 20.0 }),
                            },
                            Expression::State { id: sid("S1") },
                        ],
                    }),
                }],
                dose_compartment: sid("S1"),
            }],
            endpoints: vec![Endpoint {
                id: sid("DV"),
                component: sid("PK"),
                prediction: PredictionSource::Compartment { id: sid("S1") },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: sid("SIGMA_ADD"),
                },
            }],
        };
        model
            .compile()
            .expect("well-identified one-compartment model compiles")
    }

    /// Issue #129 research question 5: a population whose observations are the model's own
    /// noiseless predictions at `eta=0` and the fixture's default fixed effects, across `n`
    /// subjects distinguished only by dose — i.e. a self-consistent, correctly-specified dataset
    /// at its own generating parameters. Unlike `generic_ode_fixture`'s single real subject or
    /// `six_subject_population`'s hand-picked observation values (both fine for the bitwise/
    /// exact-vs-dense checks elsewhere in this module, which never invert a joint Hessian), a
    /// mismatched or under-informative dataset's observed Hessian is not guaranteed positive
    /// definite away from a genuine mode — confirmed empirically here: `six_subject_population`'s
    /// arbitrary observation values give a full joint Hessian, and even a Schur complement, that
    /// is not PD at this fixture's default parameters. This helper exists specifically so
    /// research question 5's correctness check has a fixture where the marginal fixed-effect
    /// curvature is actually invertible, matching the only regime in which "standard errors" are a
    /// meaningful quantity to ask for in the first place.
    fn self_consistent_population(
        model: &ExecutableModelPlan,
        n: usize,
    ) -> mantra_data::SegmentedPopulation {
        let obs_times = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
        let q = model.eta_dimension();
        let subjects =
            (1..=n)
                .map(|id| {
                    let subject_id = SubjectId(format!("ID{id:03}"));
                    let dose = 80.0 + (id % 5) as f64 * 10.0;
                    // A genuinely nonzero, bounded, deterministic per-subject eta (scaled to each
                    // random effect's own assumed OMEGA variance) rather than eta=0 for every subject:
                    // simulating every subject at exactly eta=0 (no between-subject variability at
                    // all) leaves the OMEGA-direction curvature evaluated at a value inconsistent with
                    // the data actually showing zero variability, which was found empirically to make
                    // that block (and so the Schur complement) fail to be positive definite even
                    // though the structural/fixed-effect directions alone were fine.
                    let eta: Vec<f64> = (0..q)
                        .map(|k| {
                            let omega_kk: f64 = model.omega[k][k];
                            0.6 * omega_kk.sqrt() * ((id * (k + 3)) as f64).sin()
                        })
                        .collect();
                    let placeholder_records: Vec<mantra_data::EventRecord> =
                        std::iter::once(mantra_data::EventRecord {
                            subject: subject_id.clone(),
                            time: 0.0,
                            order: Some(0),
                            source_row: 0,
                            event: mantra_data::EventKind::BolusDose { amount: dose },
                        })
                        .chain(obs_times.iter().enumerate().map(|(k, &t)| {
                            mantra_data::EventRecord {
                                subject: subject_id.clone(),
                                time: t,
                                order: None,
                                source_row: k + 1,
                                event: mantra_data::EventKind::Observation { value: 0.0 },
                            }
                        }))
                        .collect();
                    let placeholder_subject = compile_events(&placeholder_records)
                        .unwrap()
                        .subjects
                        .remove(0);
                    let predictions = mantra_engine::simulate_subject(
                        model,
                        &placeholder_subject,
                        &eta,
                        mantra_model::GenericOdeSolverPolicy::default(),
                    )
                    .unwrap();
                    // Likewise, a small deterministic (not exactly zero) residual perturbation: exactly
                    // matching the noiseless prediction leaves the residual-variance parameter's own
                    // curvature evaluated at data inconsistent with any positive residual variance,
                    // for the same reason as the per-subject eta above.
                    let records: Vec<mantra_data::EventRecord> =
                        std::iter::once(mantra_data::EventRecord {
                            subject: subject_id.clone(),
                            time: 0.0,
                            order: Some(0),
                            source_row: 0,
                            event: mantra_data::EventKind::BolusDose { amount: dose },
                        })
                        .chain(obs_times.iter().zip(&predictions).enumerate().map(
                            |(k, (&t, prediction))| {
                                let perturbation = 1.0 + 0.03 * ((id * 7 + k * 13) as f64).sin();
                                mantra_data::EventRecord {
                                    subject: subject_id.clone(),
                                    time: t,
                                    order: None,
                                    source_row: k + 1,
                                    event: mantra_data::EventKind::Observation {
                                        value: prediction.prediction * perturbation,
                                    },
                                }
                            },
                        ))
                        .collect();
                    compile_events(&records).unwrap().subjects.remove(0)
                })
                .collect();
        mantra_data::SegmentedPopulation {
            subjects,
            total_records: 0,
        }
    }

    /// Exact vs. exact: `SubjectLaplaceHessianVectorOperator::apply` must reproduce the dense
    /// `subject_laplace_implicit_function_theorem_closure`'s fixed-fixed Hessian sub-block acting
    /// on `v`, for every standard-basis direction and one mixed direction.
    #[test]
    fn matches_dense_closure_fixed_fixed_block_at_every_standard_basis_direction() {
        let (model, subject, policy) = generic_ode_fixture();
        let p = model.fixed_parameter_ids.len();

        let dense =
            subject_laplace_implicit_function_theorem_closure(&model, &subject, &policy).unwrap();
        let operator =
            SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();

        let mut directions: Vec<Vec<f64>> = (0..p)
            .map(|i| {
                let mut e = vec![0.0; p];
                e[i] = 1.0;
                e
            })
            .collect();
        directions.push((0..p).map(|i| 0.3 - 0.2 * i as f64).collect());

        for v in &directions {
            let got = operator.apply(v).unwrap();
            let expected: Vec<f64> = (0..p)
                .map(|c| (0..p).map(|e| dense.hessian[c][e] * v[e]).sum())
                .collect();
            for c in 0..p {
                let scale = expected[c].abs().max(1.0);
                assert!(
                    (got[c] - expected[c]).abs() < 1e-5 * scale,
                    "direction {v:?}, row {c}: got={}, expected={}",
                    got[c],
                    expected[c]
                );
            }
        }
    }

    /// Symmetry identity `u^T H v == v^T H u` without ever assembling `H` — the check issue #129's
    /// own validation-and-benchmarks section asks for.
    #[test]
    fn satisfies_the_symmetry_identity_without_assembling_the_dense_matrix() {
        let (model, subject, policy) = generic_ode_fixture();
        let p = model.fixed_parameter_ids.len();
        let operator =
            SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();

        let u: Vec<f64> = (0..p).map(|i| 0.4 + 0.15 * i as f64).collect();
        let v: Vec<f64> = (0..p).map(|i| -0.2 + 0.35 * i as f64).collect();
        let hv = operator.apply(&v).unwrap();
        let hu = operator.apply(&u).unwrap();
        let u_dot_hv: f64 = u.iter().zip(&hv).map(|(a, b)| a * b).sum();
        let v_dot_hu: f64 = v.iter().zip(&hu).map(|(a, b)| a * b).sum();
        assert!(
            (u_dot_hv - v_dot_hu).abs() < 1e-6 * u_dot_hv.abs().max(1.0),
            "u.Hv={u_dot_hv}, v.Hu={v_dot_hu}"
        );
    }

    /// Independent finite-difference oracle: central-difference the *adjoint gradient's*
    /// fixed-effect sub-vector (re-solving the conditional mode at each perturbed `theta`, not
    /// reusing `eta_hat`) against a direction `v`, and compare to `operator.apply(v)` — a check
    /// that shares no derivative machinery with either the operator or the dense closure test
    /// above (`subject_laplace_implicit_adjoint_gradient` re-solves the mode from scratch at each
    /// perturbed coordinate).
    #[test]
    fn matches_an_independent_finite_difference_reoptimization_oracle() {
        let (model, subject, policy) = generic_ode_fixture();
        let p = model.fixed_parameter_ids.len();
        let operator =
            SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();
        let v: Vec<f64> = (0..p).map(|i| 0.3 - 0.15 * i as f64).collect();
        let got = operator.apply(&v).unwrap();

        let h = 1e-4;
        let fixed_log0 = model.fixed_log_coordinates();
        let gradient_at = |coords: &[f64]| -> Vec<f64> {
            let perturbed = model.with_fixed_log_coordinates(coords).unwrap();
            crate::subject_laplace_implicit_adjoint_gradient(&perturbed, &subject, &policy)
                .unwrap()
                .gradient[..p]
                .to_vec()
        };
        let plus: Vec<f64> = fixed_log0.iter().zip(&v).map(|(c, d)| c + h * d).collect();
        let minus: Vec<f64> = fixed_log0.iter().zip(&v).map(|(c, d)| c - h * d).collect();
        let g_plus = gradient_at(&plus);
        let g_minus = gradient_at(&minus);
        let fd: Vec<f64> = g_plus
            .iter()
            .zip(&g_minus)
            .map(|(a, b)| (a - b) / (2.0 * h))
            .collect();

        for c in 0..p {
            let scale = fd[c].abs().max(1.0);
            assert!(
                (got[c] - fd[c]).abs() < 1e-2 * scale,
                "row {c}: exact={}, fd={}",
                got[c],
                fd[c]
            );
        }
    }

    /// Issue #129 research question 4, refactor-safety check: `apply_action`'s single shared
    /// computation must not let `apply` and `apply_with_logdet_directional_trace` diverge — the
    /// `hvp` component of the latter must bit-equal the former for every direction.
    #[test]
    fn apply_with_logdet_directional_trace_matches_apply_for_the_hvp_component() {
        let (model, subject, policy) = generic_ode_fixture();
        let p = model.fixed_parameter_ids.len();
        let operator =
            SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();

        let mut directions: Vec<Vec<f64>> = (0..p)
            .map(|i| {
                let mut e = vec![0.0; p];
                e[i] = 1.0;
                e
            })
            .collect();
        directions.push((0..p).map(|i| -0.4 + 0.3 * i as f64).collect());

        for v in &directions {
            let hvp_only = operator.apply(v).unwrap();
            let combined = operator.apply_with_logdet_directional_trace(v).unwrap();
            assert_eq!(hvp_only, combined.hvp, "direction {v:?}");
        }
    }

    /// Issue #129 research question 4: `D_v[H]` is exactly linear in `v` by construction (its
    /// assembly contracts `jet.d3` linearly against `v` via `u`, with no `v`-`v` term anywhere), so
    /// the resulting log-determinant directional trace is linear in the direction — an
    /// internal-consistency identity requiring no dense reference.
    #[test]
    fn logdet_directional_trace_is_linear_in_the_direction() {
        let (model, subject, policy) = generic_ode_fixture();
        let p = model.fixed_parameter_ids.len();
        let operator =
            SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();

        let p_dir: Vec<f64> = (0..p).map(|i| 0.3 + 0.1 * i as f64).collect();
        let q_dir: Vec<f64> = (0..p).map(|i| -0.2 + 0.25 * i as f64).collect();
        let a = 1.7;
        let b = -0.6;
        let combo: Vec<f64> = p_dir
            .iter()
            .zip(&q_dir)
            .map(|(x, y)| a * x + b * y)
            .collect();

        let ldt_p = operator
            .apply_with_logdet_directional_trace(&p_dir)
            .unwrap()
            .log_determinant_directional_trace;
        let ldt_q = operator
            .apply_with_logdet_directional_trace(&q_dir)
            .unwrap()
            .log_determinant_directional_trace;
        let ldt_combo = operator
            .apply_with_logdet_directional_trace(&combo)
            .unwrap()
            .log_determinant_directional_trace;
        let expected = a * ldt_p + b * ldt_q;
        assert!(
            (ldt_combo - expected).abs() < 1e-6 * expected.abs().max(1.0),
            "combo={ldt_combo}, expected={expected}"
        );
    }

    /// Issue #129 research question 4, independent finite-difference oracle: central-difference
    /// `log(det(H_eta_eta(theta)))` via `mantra_engine::evaluate_subject_seeded(...).hessian_log_determinant`
    /// — a completely different, second-order-only code path
    /// (`conditional_nll_gradient_hessian_internal`, built on
    /// `simulate_subject_with_second_order_sensitivities`) that never touches the third/fourth-order
    /// jet family this operator uses, and re-solves the conditional mode from scratch at each
    /// perturbed `theta` (no seed reuse) — strictly more independent than this file's own
    /// `matches_an_independent_finite_difference_reoptimization_oracle` test above, which reuses the
    /// same jet family via `subject_laplace_implicit_adjoint_gradient`.
    #[test]
    fn logdet_directional_trace_matches_an_independent_finite_difference_reoptimization_oracle() {
        let (model, subject, policy) = generic_ode_fixture();
        let p = model.fixed_parameter_ids.len();
        let operator =
            SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();
        let v: Vec<f64> = (0..p).map(|i| 0.3 - 0.15 * i as f64).collect();
        let got = operator
            .apply_with_logdet_directional_trace(&v)
            .unwrap()
            .log_determinant_directional_trace;

        let h = 1e-4;
        let fixed_log0 = model.fixed_log_coordinates();
        let logdet_at = |coords: &[f64]| -> f64 {
            let perturbed = model.with_fixed_log_coordinates(coords).unwrap();
            evaluate_subject_seeded(&perturbed, &subject, &policy, None)
                .unwrap()
                .hessian_log_determinant
        };
        let plus: Vec<f64> = fixed_log0.iter().zip(&v).map(|(c, d)| c + h * d).collect();
        let minus: Vec<f64> = fixed_log0.iter().zip(&v).map(|(c, d)| c - h * d).collect();
        let fd = (logdet_at(&plus) - logdet_at(&minus)) / (2.0 * h);

        let scale = fd.abs().max(1.0);
        assert!((got - fd).abs() < 1e-2 * scale, "exact={got}, fd={fd}");
    }

    /// Six synthetic subjects sharing the fixture model, for population-level bitwise-thread-count
    /// invariance checks.
    fn six_subject_population() -> mantra_data::SegmentedPopulation {
        let mut records = Vec::new();
        for id in 1..=6 {
            let subject = mantra_types::SubjectId(format!("ID{id:03}"));
            records.push(mantra_data::EventRecord {
                subject: subject.clone(),
                time: 0.0,
                order: None,
                source_row: (id - 1) * 3,
                event: mantra_data::EventKind::BolusDose {
                    amount: 100.0 + id as f64,
                },
            });
            records.push(mantra_data::EventRecord {
                subject: subject.clone(),
                time: 1.0,
                order: None,
                source_row: (id - 1) * 3 + 1,
                event: mantra_data::EventKind::Observation {
                    value: 3.0 + 0.1 * id as f64,
                },
            });
            records.push(mantra_data::EventRecord {
                subject,
                time: 2.0,
                order: None,
                source_row: (id - 1) * 3 + 2,
                event: mantra_data::EventKind::Observation {
                    value: 1.8 + 0.05 * id as f64,
                },
            });
        }
        compile_events(&records).unwrap()
    }

    /// Bitwise thread-count invariance: the population operator sums subject contributions in
    /// subject order regardless of `policy.num_threads`, matching this crate's own
    /// `closure_is_bitwise_identical_across_thread_counts` convention for every other population
    /// closure.
    #[test]
    fn population_operator_is_bitwise_identical_across_thread_counts() {
        let (model, _, base_policy) = generic_ode_fixture();
        let population = six_subject_population();
        let p = model.fixed_parameter_ids.len();
        let v: Vec<f64> = (0..p).map(|i| 0.2 + 0.1 * i as f64).collect();

        let single_threaded = PopulationLaplaceHessianVectorOperator::new(
            &model,
            &population,
            &RuntimePolicy {
                num_threads: Some(1),
                ..base_policy.clone()
            },
            None,
        )
        .unwrap()
        .apply(&v)
        .unwrap();
        let multi_threaded = PopulationLaplaceHessianVectorOperator::new(
            &model,
            &population,
            &RuntimePolicy {
                num_threads: Some(4),
                ..base_policy
            },
            None,
        )
        .unwrap()
        .apply(&v)
        .unwrap();

        assert_eq!(single_threaded, multi_threaded);
    }

    /// Issue #129 research question 4: `apply_with_logdet_directional_trace`'s population-level sum
    /// (both the `hvp` vector and the log-determinant directional trace) is bitwise identical
    /// regardless of `policy.num_threads`, matching the plain-`hvp` invariance test above.
    #[test]
    fn population_logdet_directional_trace_is_bitwise_identical_across_thread_counts() {
        let (model, _, base_policy) = generic_ode_fixture();
        let population = six_subject_population();
        let p = model.fixed_parameter_ids.len();
        let v: Vec<f64> = (0..p).map(|i| 0.2 + 0.1 * i as f64).collect();

        let single_threaded = PopulationLaplaceHessianVectorOperator::new(
            &model,
            &population,
            &RuntimePolicy {
                num_threads: Some(1),
                ..base_policy.clone()
            },
            None,
        )
        .unwrap()
        .apply_with_logdet_directional_trace(&v)
        .unwrap();
        let multi_threaded = PopulationLaplaceHessianVectorOperator::new(
            &model,
            &population,
            &RuntimePolicy {
                num_threads: Some(4),
                ..base_policy
            },
            None,
        )
        .unwrap()
        .apply_with_logdet_directional_trace(&v)
        .unwrap();

        assert_eq!(single_threaded, multi_threaded);
    }

    /// Issue #129 research question 4: a single-subject population's
    /// `apply_with_logdet_directional_trace` must match the subject-level operator's own result
    /// directly — the natural wiring check in place of `to_explicit_matrix` (below), which doesn't
    /// apply to a scalar-valued quantity.
    #[test]
    fn population_logdet_directional_trace_of_a_single_subject_population_matches_the_subject_level_value(
    ) {
        let (model, subject, policy) = generic_ode_fixture();
        let p = model.fixed_parameter_ids.len();
        let v: Vec<f64> = (0..p).map(|i| 0.1 + 0.2 * i as f64).collect();

        let subject_operator =
            SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();
        let expected = subject_operator
            .apply_with_logdet_directional_trace(&v)
            .unwrap();

        let population = mantra_data::SegmentedPopulation {
            subjects: vec![subject],
            total_records: 0,
        };
        let population_operator =
            PopulationLaplaceHessianVectorOperator::new(&model, &population, &policy, None)
                .unwrap();
        let got = population_operator
            .apply_with_logdet_directional_trace(&v)
            .unwrap();

        assert_eq!(got.hvp, expected.hvp);
        assert_eq!(
            got.log_determinant_directional_trace,
            expected.log_determinant_directional_trace
        );
    }

    /// `to_explicit_matrix` (the `MatrixFreeOperator` trait's own default) reassembled from a
    /// population of one subject must equal the dense closure's fixed-fixed block directly.
    #[test]
    fn population_operator_to_explicit_matrix_matches_dense_closure() {
        let (model, subject, policy) = generic_ode_fixture();
        let p = model.fixed_parameter_ids.len();
        let dense =
            subject_laplace_implicit_function_theorem_closure(&model, &subject, &policy).unwrap();
        let population = mantra_data::SegmentedPopulation {
            subjects: vec![subject],
            total_records: 0,
        };
        let operator =
            PopulationLaplaceHessianVectorOperator::new(&model, &population, &policy, None)
                .unwrap();
        let explicit = operator.to_explicit_matrix().unwrap();
        for i in 0..p {
            for j in 0..p {
                let scale = dense.hessian[i][j].abs().max(1.0);
                assert!(
                    (explicit[i][j] - dense.hessian[i][j]).abs() < 1e-5 * scale,
                    "[{i}][{j}]: explicit={}, dense={}",
                    explicit[i][j],
                    dense.hessian[i][j]
                );
            }
        }
    }

    /// Issue #129 research question 5: `matrix_free_conjugate_gradient_solve`'s own correctness,
    /// independent of any Laplace machinery — a hand-built 3x3 SPD system solved via a trivial
    /// in-test `MatrixFreeOperator` wrapper, checked against direct Cholesky back-substitution.
    #[test]
    fn conjugate_gradient_solve_matches_dense_cholesky_on_a_hand_built_spd_system() {
        struct DenseOperator(Vec<Vec<f64>>);
        impl MatrixFreeOperator for DenseOperator {
            fn dimension(&self) -> usize {
                self.0.len()
            }
            fn apply(&self, vector: &[f64]) -> Result<Vec<f64>> {
                Ok(self
                    .0
                    .iter()
                    .map(|row| row.iter().zip(vector).map(|(a, b)| a * b).sum())
                    .collect())
            }
        }
        let a = vec![
            vec![4.0, 1.0, 0.0],
            vec![1.0, 3.0, 1.0],
            vec![0.0, 1.0, 2.0],
        ];
        let b = vec![1.0, 2.0, 3.0];
        let operator = DenseOperator(a.clone());
        let (x, iterations) =
            matrix_free_conjugate_gradient_solve(&operator, &b, 1e-12, 50, None, None).unwrap();
        assert!(
            iterations <= 3,
            "CG should converge within dimension, got {iterations}"
        );
        let lower = mantra_model::cholesky(&a).unwrap();
        let expected = solve_cholesky(&lower, &b).unwrap();
        for i in 0..3 {
            assert!(
                (x[i] - expected[i]).abs() < 1e-8,
                "i={i}: cg={}, dense={}",
                x[i],
                expected[i]
            );
        }
    }

    /// Issue #129 research question 5: the composed Schur-complement action satisfies the
    /// symmetry identity `u^T S v == v^T S u`, the same check research question 3's raw
    /// fixed-fixed-block operator satisfies for itself.
    #[test]
    fn schur_complement_satisfies_the_symmetry_identity() {
        let (model, _, policy) = generic_ode_fixture();
        let p = model.fixed_parameter_ids.len();
        let population = six_subject_population();
        let (_, hessian_decomp) = crate::population_laplace_nll_implicit_function_theorem_closure(
            &model,
            &population,
            &policy,
        )
        .unwrap();
        let operator =
            PopulationLaplaceHessianVectorOperator::new(&model, &population, &policy, None)
                .unwrap();
        let schur =
            FixedEffectSchurComplementOperator::new(&operator, &hessian_decomp.information.values)
                .unwrap();

        let u: Vec<f64> = (0..p).map(|i| 0.4 + 0.15 * i as f64).collect();
        let v: Vec<f64> = (0..p).map(|i| -0.2 + 0.35 * i as f64).collect();
        let s_v = schur.apply(&v).unwrap();
        let s_u = schur.apply(&u).unwrap();
        let u_dot_sv: f64 = u.iter().zip(&s_v).map(|(a, b)| a * b).sum();
        let v_dot_su: f64 = v.iter().zip(&s_u).map(|(a, b)| a * b).sum();
        assert!(
            (u_dot_sv - v_dot_su).abs() < 1e-6 * u_dot_sv.abs().max(1.0),
            "u.Sv={u_dot_sv}, v.Su={v_dot_su}"
        );
    }

    /// Issue #129 research question 5, the decision-gate's central correctness check: `S^-1`'s
    /// diagonal — recovered via `matrix_free_conjugate_gradient_solve` against the
    /// Schur-complement operator, never assembling `S` or the joint Hessian's inverse — must match
    /// an independently, fully-densely-assembled Schur complement's own inverse diagonal: the
    /// exact marginal fixed-effect curvature the production uncertainty path
    /// (`mantra_fit::uncertainty`) needs. The reference is built from `S = H_ff - H_fn * H_nn^-1 *
    /// H_nf` directly via ordinary dense linear algebra, not by Cholesky-factoring the full joint
    /// `theta_dim x theta_dim` Hessian, so this check does not depend on the full joint matrix
    /// being positive definite (see [`self_consistent_population`]'s doc for why an arbitrary
    /// dataset's observed Hessian can fail to be PD even in its Schur complement).
    ///
    /// Uses [`well_identified_one_compartment_model`] rather than `generic_ode_fixture`'s real
    /// two-compartment model specifically to isolate this correctness claim from the separate,
    /// already-disclosed finding that realistic correlated fixed-effect blocks defeat plain and
    /// Jacobi-preconditioned matrix-free CG against this operator (see that fixture's own doc, and
    /// the round's README).
    #[test]
    fn conjugate_gradient_against_schur_complement_matches_dense_joint_inverse_diagonal() {
        let model = well_identified_one_compartment_model();
        let p = model.fixed_parameter_ids.len();
        let policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let population = self_consistent_population(&model, 20);
        let (_, hessian_decomp) = crate::population_laplace_nll_implicit_function_theorem_closure(
            &model,
            &population,
            &policy,
        )
        .unwrap();
        let joint = &hessian_decomp.information.values;
        let theta_dim = joint.len();
        let m = theta_dim - p;

        let operator =
            PopulationLaplaceHessianVectorOperator::new(&model, &population, &policy, None)
                .unwrap();
        let schur = FixedEffectSchurComplementOperator::new(&operator, joint).unwrap();

        let h_ff = operator.to_explicit_matrix().unwrap();
        let h_fn: Vec<Vec<f64>> = (0..p).map(|c| joint[c][p..].to_vec()).collect();
        let h_nn: Vec<Vec<f64>> = (0..m).map(|i| joint[p + i][p..].to_vec()).collect();
        let h_nn_lower = mantra_model::cholesky(&h_nn).unwrap();
        let mut h_nn_inv_h_nf = vec![vec![0.0; p]; m];
        for c in 0..p {
            let column: Vec<f64> = (0..m).map(|j| h_fn[c][j]).collect();
            let solved = solve_cholesky(&h_nn_lower, &column).unwrap();
            for j in 0..m {
                h_nn_inv_h_nf[j][c] = solved[j];
            }
        }
        let mut s_dense = h_ff;
        for c in 0..p {
            for e in 0..p {
                let mut correction = 0.0;
                for j in 0..m {
                    correction += h_fn[c][j] * h_nn_inv_h_nf[j][e];
                }
                s_dense[c][e] -= correction;
            }
        }
        let s_lower = mantra_model::cholesky(&s_dense)
            .expect("dense Schur complement must be PD at this fixture");

        // Jacobi preconditioner: `p` operator applies against standard-basis directions to read
        // `S`'s own diagonal — a real, matrix-free-only cost (no dense assembly), but still a
        // `p`-sized one-time cost shared across however many columns are ultimately solved for.
        // See the module doc on `matrix_free_conjugate_gradient_solve` for why this is needed at
        // all: plain CG diverges on this operator's correlated fixed-effect blocks.
        let inverse_diagonal_preconditioner: Vec<f64> = (0..p)
            .map(|i| {
                let mut basis = vec![0.0; p];
                basis[i] = 1.0;
                1.0 / schur.apply(&basis).unwrap()[i]
            })
            .collect();

        for i in 0..p {
            let mut basis = vec![0.0; p];
            basis[i] = 1.0;
            let dense_column = solve_cholesky(&s_lower, &basis).unwrap();
            let expected = dense_column[i];

            let mut e_i = vec![0.0; p];
            e_i[i] = 1.0;
            let max_iterations = 4 * p + 20;
            let (x, iterations) = matrix_free_conjugate_gradient_solve(
                &schur,
                &e_i,
                1e-10,
                max_iterations,
                Some(&inverse_diagonal_preconditioner),
                Some(1e6),
            )
            .unwrap();
            assert!(
                iterations < max_iterations,
                "CG did not converge within {max_iterations} iterations for i={i}"
            );
            let scale = expected.abs().max(1.0);
            assert!(
                (x[i] - expected).abs() < 1e-4 * scale,
                "i={i}: matrix-free={}, dense={}",
                x[i],
                expected
            );
        }
    }
}
