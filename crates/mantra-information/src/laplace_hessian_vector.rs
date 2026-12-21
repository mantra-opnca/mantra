// Every loop below indexes several parallel `q`-dimensional vectors/matrices at once (`u`,
// `lambda`, `q_eta_fixed[c]`, the jet's tensors) — an idiomatic `.zip()`/`.enumerate()` rewrite
// would need as many zipped iterators as there are indexed arrays, which reads worse than the
// index itself for this tensor-heavy module (matching `mantra-fit`'s `rtr.rs`, which allows the
// same lint crate-wide for the same reason).
#![allow(clippy::needless_range_loop)]

//! Exact matrix-free Hessian-vector product for the observed `laplace_nll` population Hessian —
//! the fixed-effect block (issue #129 research question 3) and, since issue #153, the full joint
//! `theta = [fixed_log; residual_log; omega_log_cholesky]` coordinate, including every cross block.
//!
//! **Scope.** [`SubjectLaplaceHessianVectorOperator::apply`] keeps research question 3's original
//! `p`-dimensional fixed-effect-block contract; [`SubjectLaplaceHessianVectorOperator::apply_joint`]
//! acts on the full `p + r + m` joint coordinate (`m = q(q+1)/2` Omega log-Cholesky coordinates),
//! in this crate's native closure order `[fixed_log; residual_log; omega_log_cholesky]` — the same
//! order [`crate::subject_laplace_implicit_function_theorem_closure`] returns. The population operator
//! additionally offers `mantra-fit`'s RTR order `[fixed; omega; residual]` via
//! [`HessianVectorScope::JointRtrOrder`].
//!
//! **Derivation.** Write the per-subject adjoint gradient (`SubjectLaplaceAdjointGradient`,
//! `population_conditional_nll_closure.rs`) as `g_c = Q_c + 0.5*tr(H^-1 * Hθ_c) - λ · Qηc`, where
//! `H` is the eta-eta block of the joint Hessian at `eta_hat`, `Hθ_c = ∂H/∂θ_c`, `Qηc = ∂²Q/∂η∂θ_c`,
//! and `λ = H^-1 · φ` solves the adjoint equation against `φ_a = 0.5*tr(H^-1 * ∂H/∂η_a)`. This
//! operator computes `(H_theta · w)_c = D_w[g_c]` — the total directional derivative of `g_c`
//! along a joint direction `w = (w_f, w_r, w_ω)`, treating `eta_hat` implicitly through
//! `u = Dη̂[w] = -H^-1 * (Qηθ · w)` (issue #129 research question 2's own quantity, recovered
//! here as a byproduct rather than a separate call).
//!
//! The random effects are eliminated in the basis `η = B(ω) w` that moves with Omega's chart
//! (issue #278, `moving_basis`): the per-subject objective is `Q = D(B(ω) w, θ_f, θ_r) + 0.5 w'w`,
//! Omega enters through the point the data term is evaluated at, and the prior has no parameter.
//! Every second-order-and-above quantity is then a slot of one joint derivative over
//! `[θ_f; θ_r; ω; w; t]`: [`mantra_engine::conditional_nll_joint_hessian_vector_jet`]'s widened
//! jet, whose trailing direction column `t` carries `(w_f, w_r)` — the residual part is seeded
//! there exactly like the fixed part — retained under `GradingPolicy::HessianVector` (at most one
//! *theta*-typed index; `t` is eta-typed), composed with the basis (`MovingBasis::compose`), which
//! adds the Omega coordinates as rows and the Omega part `w_ω` of the direction to `t`. With `H`
//! the latent block `I + Bᵀ A B` and `η` below the latent coordinates, for every row `c` in
//! `[fixed; residual; Omega]` alike:
//! - `D_w[H][k][l] = jet.d3[[η_k,η_l,t]] + Σ_m u_m * jet.d3[[η_k,η_l,η_m]]` (shared across rows).
//! - `D_w[φ_a]` (needed for `D_w[λ]`): `jet.d4[[η_k,η_l,η_a,t]] + Σ_m u_m * jet.d4[[η_k,η_l,η_a,η_m]]`.
//! - `D_w[Q_c] = jet.d2[c][t] + Σ_m u_m * jet.d2[c][η_m]`,
//!   `D_w[Hθ_c][k][l] = jet.d4[[η_k,η_l,c,t]] + Σ_m u_m * jet.d4[[η_k,η_l,c,η_m]]`,
//!   `D_w[Qηc][k] = jet.d3[[η_k,c,t]] + Σ_m u_m * jet.d3[[η_k,c,η_m]]`.
//!
//! Until issue #278 the Omega rows and the Omega part of the direction were closed forms of the
//! prior at fixed `η` (`d(Ω⁻¹)/dω`, `d²(Ω⁻¹)/dω dω` and the prior's chart Hessian `P_ωω`). Those
//! grow as the inverse square of a collapsing pivot of Omega's factor and cancel against the
//! implicit correction through `u`, which lost the product from a pivot of `1e-8`
//! (`validation/omega_conditioning`).
//! - `D log det(H)[w] = tr(H^-1 * D_w[H])` (issue #129 research question 4, extended to every
//!   joint direction by issue #153) is a free byproduct: it is exactly `trace(&y)` where
//!   `y = H^-1 * D_w[H]` is already assembled above for the adjoint correction terms, exposed via
//!   the `*_with_logdet_directional_trace` methods.
//!
//! **Cost.** One augmented jet solve per `apply()`/`apply_joint()` call, at the *same*
//! ODE-augmentation width (`p + q + 1`, dense at second order)
//! `conditional_nll_joint_third_order_derivatives`'s own base assembly already pays — the
//! residual and Omega extensions add no ODE work at all, only `O((p + r + m) q³ + m² q²)` dense
//! algebra per call. This primitive does **not** achieve the O(1)-in-`p` cost issue #129
//! research question 2's `(q+1)`-wide trick achieves for a first-order cross term, because a
//! Hessian-vector product's *output* is itself `p`-indexed (one entry per fixed effect), which a
//! collapsed single-direction jet cannot recover. What it *does* avoid is the dense closure's
//! `Hessian`-graded (theta-degree <= 2) third/fourth-order tensor, replacing it with a
//! `HessianVector`-graded (theta-degree <= 1) one. See
//! `validation/laplace_hessian_vector_spike/README.md` (fixed block) and
//! `validation/laplace_joint_hessian_vector_spike/README.md` (joint coordinate) for measured
//! crossover points against the dense closure.

use std::sync::Arc;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::{
    conditional_nll_joint_hessian_vector_jet, conditional_nll_joint_third_order_derivatives,
    evaluate_subject_seeded, solve_cholesky, SubjectModeCache,
};
use mantra_exec::reduce::Accumulator;
use mantra_model::{
    cholesky_with_damping_floor, ExecutableModelPlan, GradingPolicy, RuntimePolicy,
};
use mantra_types::{MantraError, ReductionOrder, Result, SubjectId};

use crate::moving_basis::MovingBasis;
use crate::omega_cell_fold::OmegaCellFold;
use crate::third_order_jet_memo::{shared_third_order_jet, ThirdOrderJetMemo};
use crate::{MatrixFreeOperator, OmegaPrecomputedDerivatives};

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

/// Exact joint-coordinate Hessian-vector-product operator for one subject's contribution to the
/// observed `laplace_nll` population Hessian. See the module doc for the derivation and scope.
pub struct SubjectLaplaceHessianVectorOperator {
    model: Arc<ExecutableModelPlan>,
    subject: SubjectEvents,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    p: usize,
    r: usize,
    /// Omega log-Cholesky coordinate count.
    m: usize,
    eta_hat: Vec<f64>,
    /// Issue #278: every latent-indexed quantity below is in the basis `eta = B(c) w` that moves
    /// with Omega's chart (`moving_basis`): `w` is the mode there, `latent` its dimension, and
    /// each `apply` composes the engine's jet with `basis`, the Omega part of its direction
    /// going into the jet's own direction column.
    w: Vec<f64>,
    latent: usize,
    basis: Arc<MovingBasis>,
    h_lower: Vec<Vec<f64>>,
    h_inverse: Vec<Vec<f64>>,
    lambda: Vec<f64>,
    /// `Qηc = ∂²Q/∂η∂θ_c` for every joint coordinate `c` in `0..p+r+m` (closure order), `q`-vectors.
    q_eta_theta: Vec<Vec<f64>>,
    /// `X_c = H^-1 * Hθ_c` for every joint coordinate `c`, precomputed once (direction-independent).
    x_theta: Vec<Vec<Vec<f64>>>,
    /// `X'_a = H^-1 * Hη_a` for each latent coordinate `a`, precomputed once.
    x_eta: Vec<Vec<Vec<f64>>>,
    /// `evaluate_subject_seeded`'s own convergence flag for `eta_hat`'s conditional-mode search
    /// (issue #154). Every quantity this operator's `apply*` methods return is built from
    /// `eta_hat` under the envelope/implicit-function-theorem assumption; check
    /// [`Self::converged`] before trusting them exactly when this is `false`.
    converged: bool,
    /// See [`SubjectImplicitFunctionTheoremClosure::eta_hessian_damping`]'s doc (issue #143) — the
    /// analogous one-shot Levenberg-style damping applied when factoring this operator's own eta-eta
    /// Hessian block `h`, distinct from the damped-Newton search that already produced `eta_hat`
    /// inside `evaluate_subject_seeded`. Zero when `h` was already positive definite.
    eta_hessian_damping: f64,
}

impl SubjectLaplaceHessianVectorOperator {
    /// Builds the direction-independent base for one subject. Convenience wrapper over
    /// [`Self::new_with_precomputed`] that builds the subject-independent Omega derivatives itself.
    pub fn new(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        policy: &RuntimePolicy,
        cache: Option<&SubjectModeCache>,
    ) -> Result<Self> {
        let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
        Self::new_with_precomputed(model, subject, policy, &precomputed, cache)
    }

    /// Builds the direction-independent base for one subject: solves the conditional mode, then
    /// assembles `H`, its Cholesky factor and inverse, the adjoint `λ`, and every quantity that
    /// does not depend on the eventual direction `w` (`Qηc`, `Hθ_c`, `Hη_a`, and their `H^-1`
    /// products for every joint coordinate, plus the closed-form Omega-prior pieces) — all from a
    /// *single* `Gradient`-graded (theta-degree <= 1) third-order jet, the same one
    /// `subject_laplace_implicit_adjoint_gradient_with_precomputed_cached` already pays for its own
    /// gradient. `precomputed` must be built from `model.omega` (subject-independent; the
    /// population operator builds it once).
    pub fn new_with_precomputed(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        policy: &RuntimePolicy,
        precomputed: &OmegaPrecomputedDerivatives,
        cache: Option<&SubjectModeCache>,
    ) -> Result<Self> {
        Self::new_with_precomputed_and_shared_model(
            model,
            Arc::new(model.clone()),
            subject,
            policy,
            precomputed,
            cache,
            None,
        )
    }

    /// Same as [`Self::new_with_precomputed`], but stores `model_shared` (rather than cloning
    /// `model`) as this operator's own retained model plan. `model` and `model_shared` must refer
    /// to the same plan — `model` is still taken separately (rather than derived from
    /// `model_shared`) because every computation below only ever needs to borrow it, and callers
    /// that already hold both (e.g. [`PopulationLaplaceHessianVectorOperator::new_with_scope`],
    /// which builds one `Arc<ExecutableModelPlan>` and cheaply `Arc::clone`s it per subject instead
    /// of deep-cloning the model 300 times, issue #159) can pass the existing `&ExecutableModelPlan`
    /// through without an extra deref. `pub(crate)` (rather than private) since issue #175's
    /// `PopulationMixtureLaplaceHessianVectorOperator` builds one `Arc<ExecutableModelPlan>` per
    /// mixture class (not per subject) and shares each across every subject's per-class operator
    /// the same way.
    ///
    /// `jets`, when given, supplies this subject's third-order jet if the adjoint gradient at the
    /// same point already solved it (issue #254; see [`ThirdOrderJetMemo`]).
    pub(crate) fn new_with_precomputed_and_shared_model(
        model: &ExecutableModelPlan,
        model_shared: Arc<ExecutableModelPlan>,
        subject: &SubjectEvents,
        policy: &RuntimePolicy,
        precomputed: &OmegaPrecomputedDerivatives,
        cache: Option<&SubjectModeCache>,
        jets: Option<&ThirdOrderJetMemo>,
    ) -> Result<Self> {
        // Bind this subject's declared covariate and categorical covariate values, if the model
        // reads either (issue #60, Stage 1; issue #187 Stage 3; issue #219) — a provable no-op
        // (no clone, same `model` reference) for every model that reads neither. Only this
        // function's own local computation needs the bound plan; `self.model` stays
        // `model_shared` (see this function's doc comment on why), so any later per-subject use
        // of the stored model must bind again itself.
        let bound;
        let model = if let Some(plan) =
            mantra_engine::covariates::bind_subject_covariates(model, subject)?
        {
            bound = plan;
            &bound
        } else {
            model
        };
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_count();
        let seed = cache.and_then(|c| c.seed_for(&subject.subject));
        let evaluation = evaluate_subject_seeded(model, subject, policy, seed)?;
        let z_hat = evaluation.eta_whitened;
        let eta_hat = evaluation.eta;
        let converged = evaluation.converged;
        let q = eta_hat.len();
        // Omega's coordinates and, on a FREM plan, the covariate block's after them (issue #212).
        let m = precomputed.chart_dimension();

        let higher = shared_third_order_jet(jets, &subject.subject, &eta_hat, p + r + q, || {
            // Issue #434: under the factored joint pass the jet is that pass's.
            if policy.execution.joint_pass.is_direct() {
                conditional_nll_joint_third_order_derivatives(
                    model,
                    subject,
                    &eta_hat,
                    GradingPolicy::Gradient,
                    policy.generic_ode_solver,
                )
            } else {
                mantra_engine::conditional_nll_joint_derivatives_realized(
                    model,
                    subject,
                    &eta_hat,
                    3,
                    GradingPolicy::Gradient,
                    policy.generic_ode_solver,
                    policy.execution.joint_pass,
                )
            }
        })?;

        // Issue #278: from here on the random effects are in the basis `eta = B(c) w` that moves
        // with Omega's chart (`moving_basis`), and `higher` is the observation term's joint
        // derivative over `[fixed; residual; c; w]`: an Omega coordinate is a row of it like a
        // fixed or residual one. The jet may be the adjoint gradient's own; the composition is a
        // copy.
        let whitening = precomputed.whitening()?;
        let basis = precomputed.moving_basis()?;
        let z = crate::whitened_eta::whitened_mode(&whitening.lower, &eta_hat, z_hat.as_deref())?;
        let w = basis.latent_mode(&z)?;
        let higher = crate::frem_term::with_covariate_term(
            model,
            basis.compose(&higher, p + r, &w, GradingPolicy::Gradient, None)?,
            p + r,
            basis.coordinates(),
            &w,
            GradingPolicy::Gradient,
            None,
        )?;
        let latent = w.len();
        let rows = p + r + m;
        let eta_pos = |k: usize| rows + k;

        // The prior's Hessian contribution to the latent block is the identity.
        let h: Vec<Vec<f64>> = (0..latent)
            .map(|k| {
                (0..latent)
                    .map(|l| higher.d2[eta_pos(k)][eta_pos(l)] + if k == l { 1.0 } else { 0.0 })
                    .collect()
            })
            .collect();
        let mut eta_hessian_damping = 0.0_f64;
        let h_lower = cholesky_with_damping_floor(&h, &mut eta_hessian_damping)?;
        let mut h_inverse = vec![vec![0.0; latent]; latent];
        for a in 0..latent {
            let mut unit = vec![0.0; latent];
            unit[a] = 1.0;
            let column = solve_cholesky(&h_lower, &unit)?;
            for (row, value) in column.into_iter().enumerate() {
                h_inverse[row][a] = value;
            }
        }

        // `H` differentiated with respect to the coordinate at `position` of `higher`.
        let h_along = |position: usize| -> Vec<Vec<f64>> {
            (0..latent)
                .map(|k| {
                    (0..latent)
                        .map(|l| higher.d3[[eta_pos(k), eta_pos(l), position]])
                        .collect()
                })
                .collect()
        };
        // phi_a = 0.5 * tr(H^-1 * Hη_a).
        let x_eta: Vec<Vec<Vec<f64>>> = (0..latent)
            .map(|a| matmul(&h_inverse, &h_along(eta_pos(a))))
            .collect();
        let phi: Vec<f64> = x_eta.iter().map(|xa| 0.5 * trace(xa)).collect();
        let lambda = solve_cholesky(&h_lower, &phi)?;

        // Every joint coordinate `c`, fixed, residual and Omega alike:
        // `Hθ_c = higher.d3[[w_k, w_l, c]]` and `Qηc[k] = higher.d2[c][w_k]`.
        let x_theta: Vec<Vec<Vec<f64>>> =
            (0..rows).map(|c| matmul(&h_inverse, &h_along(c))).collect();
        let q_eta_theta: Vec<Vec<f64>> = (0..rows)
            .map(|c| (0..latent).map(|k| higher.d2[c][eta_pos(k)]).collect())
            .collect();

        Ok(Self {
            // `self.model` must itself carry this subject's resolved covariates, not just the
            // local `model` used above (issue #60, Stage 1; issue #187 Stage 3; issue #219):
            // `apply_action` below reads `self.model` again for every Hessian-vector product this
            // operator computes, well after this constructor returns. Reusing `model_shared`
            // as-is when the model reads neither covariate kind keeps the "no per-subject deep
            // clone" property the doc comment above describes; only a covariate-reading model
            // pays for a fresh `Arc`. `model` here is already the bound plan from above (or the
            // original, unbound reference, when neither kind is read), so cloning it is correct
            // either way.
            model: if model.uses_covariates()
                || model.uses_categorical_covariates()
                || model.frem().is_some()
            {
                Arc::new(model.clone())
            } else {
                model_shared
            },
            subject: subject.clone(),
            generic_ode_solver: policy.generic_ode_solver,
            p,
            r,
            m,
            eta_hat,
            w,
            latent,
            basis: basis.clone(),
            h_lower,
            h_inverse,
            lambda,
            q_eta_theta,
            x_theta,
            x_eta,
            converged,
            eta_hessian_damping,
        })
    }

    /// Whether `eta_hat`'s conditional-mode search converged; see the field's own doc (issue
    /// #154). `false` means every quantity this operator computes relies on an
    /// envelope/implicit-function-theorem assumption that does not exactly hold here.
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// Damping applied when factoring this subject's eta-eta Hessian block `h`; see the field's
    /// own doc (issue #143/#152). `0.0` means `h` was already positive definite.
    pub fn eta_hessian_damping(&self) -> f64 {
        self.eta_hessian_damping
    }

    /// Joint coordinate dimension `p + r + m`.
    pub fn joint_dimension(&self) -> usize {
        self.p + self.r + self.m
    }

    /// This subject's contribution to `(H_theta_fixed * v)`, `v` and the output both length `p`.
    pub fn apply(&self, v: &[f64]) -> Result<Vec<f64>> {
        Ok(self.apply_with_logdet_directional_trace(v)?.hvp)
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
        if v.len() != self.p {
            return Err(MantraError::Validation(format!(
                "direction dimension mismatch: expected {} fixed effects, got {}",
                self.p,
                v.len()
            )));
        }
        let mut joint = vec![0.0; self.joint_dimension()];
        joint[..self.p].copy_from_slice(v);
        self.apply_action(&joint, self.p)
    }

    /// Issue #153: this subject's contribution to the full joint `H_theta * w`, `w` and the output
    /// both length `p + r + m` in closure order `[fixed_log; residual_log; omega_log_cholesky]`.
    pub fn apply_joint(&self, w: &[f64]) -> Result<Vec<f64>> {
        Ok(self.apply_joint_with_logdet_directional_trace(w)?.hvp)
    }

    /// Issue #153: [`Self::apply_joint`] plus the eta-eta block's log-determinant directional
    /// trace along the joint direction `w` (fixed, residual, and Omega components alike).
    pub fn apply_joint_with_logdet_directional_trace(
        &self,
        w: &[f64],
    ) -> Result<SubjectLaplaceHessianVectorProductWithLogdetTrace> {
        let d = self.joint_dimension();
        if w.len() != d {
            return Err(MantraError::Validation(format!(
                "joint direction dimension mismatch: expected {d} ([fixed; residual; omega] = {} + {} + {}), got {}",
                self.p,
                self.r,
                self.m,
                w.len()
            )));
        }
        self.apply_action(w, d)
    }

    /// Joint direction `w` (closure order, length `p + r + m`); computes the leading `rows` output
    /// rows (`p` for the fixed-effect-block contract, `p + r + m` for the joint one).
    fn apply_action(
        &self,
        w: &[f64],
        rows: usize,
    ) -> Result<SubjectLaplaceHessianVectorProductWithLogdetTrace> {
        let q = self.latent;
        let n_data = self.p + self.r;
        let joint = n_data + self.m;
        let eta_pos = |k: usize| joint + k;
        let t = joint + q;

        // u = Dη̂[w] = -H^-1 * (Qηθ . w), the mode's own tangent in the latent coordinates.
        let cross: Vec<f64> = (0..q)
            .map(|k| (0..w.len()).map(|c| self.q_eta_theta[c][k] * w[c]).sum())
            .collect();
        let u_raw = solve_cholesky(&self.h_lower, &cross)?;
        let u: Vec<f64> = u_raw.iter().map(|value| -value).collect();

        // The engine's jet is over `[theta; eta; direction]`, its direction column carrying the
        // fixed and residual part of `w`. Composed with the moving basis (issue #278) it is over
        // `[theta; c; w; direction]`, and the direction column carries the Omega part as well.
        let jet = crate::frem_term::with_covariate_term(
            &self.model,
            self.basis.compose(
                &conditional_nll_joint_hessian_vector_jet(
                    &self.model,
                    &self.subject,
                    &self.eta_hat,
                    &w[..n_data],
                    self.generic_ode_solver,
                )?,
                n_data,
                &self.w,
                GradingPolicy::HessianVector,
                Some(&w[n_data..]),
            )?,
            n_data,
            self.m,
            &self.w,
            GradingPolicy::HessianVector,
            Some(&w[n_data..]),
        )?;

        // D_w[H][k][l] = jet.d3[[k,l,t]] + sum_m u_m * jet.d3[[k,l,w_m]]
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

        // D_w[phi_a] for each latent a, then D_w[lambda] = -(H^-1 D_w[H]) * lambda + H^-1 D_w[phi]
        let y = matmul(&self.h_inverse, &dv_h);
        // Issue #129 research question 4: D log det(H)[w] = tr(H^-1 * D_w[H]) = tr(y), a free
        // byproduct of the same jet evaluation `y` above already pays for. `y` is of the latent
        // block `I + B^T A B`, whose log-determinant is that of the eta block `A + Omega^-1` plus
        // `ln|Omega|`: the reported trace is the eta block's, as it has always been.
        let log_determinant_directional_trace = trace(&y)
            - self
                .basis
                .log_determinant_gradient()
                .iter()
                .zip(&w[n_data..])
                .map(|(gradient, tangent)| gradient * tangent)
                .sum::<f64>();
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

        let mut output = vec![0.0; rows];
        // Every row is a coordinate of the composed jet: fixed, residual and Omega alike.
        for c in 0..rows {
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
                * (-trace_product(&y, &self.x_theta[c])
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
                .map(|k| dv_lambda[k] * self.q_eta_theta[c][k])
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
/// [`SubjectLaplaceHessianVectorOperator::apply`]'s or
/// [`SubjectLaplaceHessianVectorOperator::apply_joint`]'s own output) plus, as a free byproduct of
/// the same jet evaluation, the eta-eta block's log-determinant directional trace (issue #129
/// research question 4): `D log det(H_eta_eta)[w] = tr(H_eta_eta^-1 * D H_eta_eta[w])`, evaluated
/// at the conditional mode `eta_hat(theta)`, treating `eta_hat` implicitly through the same
/// `u = D eta_hat[w]` this operator already computes for its own Hessian-vector product. Scope:
/// one subject's own eta-eta block only — not a marginal/population quantity, and not the
/// population Laplace objective's curvature (`hvp` already is that).
#[derive(Debug, Clone, PartialEq)]
pub struct SubjectLaplaceHessianVectorProductWithLogdetTrace {
    pub hvp: Vec<f64>,
    pub log_determinant_directional_trace: f64,
}

/// Which coordinate a [`PopulationLaplaceHessianVectorOperator`] acts on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HessianVectorScope {
    /// Issue #129 research question 3's original contract: the `p x p` fixed-effect block.
    FixedEffects,
    /// Issue #153: the full joint coordinate in this crate's closure order
    /// `[fixed_log; residual_log; omega_log_cholesky]`.
    JointClosureOrder,
    /// Issue #153: the full joint coordinate in `mantra-fit`'s RTR trust-region order
    /// `[fixed; omega; residual]` (the same permutation `rtr.rs`'s `full_gradient_and_hessian`
    /// applies to the dense closure).
    JointRtrOrder,
}

/// Population-level matrix-free operator: `H * v = sum_i (subject operator_i) * v`, summed in
/// subject order for bitwise thread-count invariance. See the module doc for scope.
pub struct PopulationLaplaceHessianVectorOperator {
    scope: HessianVectorScope,
    p: usize,
    r: usize,
    m: usize,
    subjects: Vec<(SubjectId, SubjectLaplaceHessianVectorOperator)>,
    /// Subjects whose operator construction returned a hard error, captured instead of propagated
    /// when `policy.capture_subject_failures` is set (issue #152) — mirrors every population-level
    /// constructor in `population_conditional_nll_closure.rs`. Excluded from every `apply*` sum
    /// (like the dense closure's own `failed_subjects`), but reported via [`Self::failed_subjects`]
    /// rather than silently dropped.
    failed_subjects: Vec<SubjectId>,
    /// `policy.num_threads` at construction time, retained so `apply()`'s own per-subject sum
    /// (issue #160) can self-scope a rayon pool exactly like [`Self::new_with_scope`] already
    /// does, rather than depending on a caller having already installed an ambient pool.
    num_threads: Option<usize>,
    /// `policy.execution.reduction()` at construction time: the order every `apply*` sums the
    /// subjects' products in (issue #17).
    reduction: ReductionOrder,
    /// Issue #97, stage 3: set when an expression reads a free `omega` cell. The subject operators
    /// then differentiate the plan with each cell promoted to a fixed coordinate
    /// (`OmegaCellFold::plan`); a product is taken along the cell tangent `T w` and pulled back as
    /// `T' (H' T w) + (sum_k g[cell k] Hess c_k) w`, with `g[cell k]` the population gradient's cell
    /// components, computed once at construction.
    omega_fold: Option<Box<OmegaFoldedProduct>>,
}

/// The state [`PopulationLaplaceHessianVectorOperator`] keeps for a plan that reads `omega` cells.
struct OmegaFoldedProduct {
    fold: OmegaCellFold,
    cell_gradient: Vec<f64>,
}

impl PopulationLaplaceHessianVectorOperator {
    /// Fixed-effect-block operator ([`HessianVectorScope::FixedEffects`]).
    pub fn new(
        model: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
        cache: Option<&SubjectModeCache>,
    ) -> Result<Self> {
        Self::new_with_scope(
            model,
            population,
            policy,
            cache,
            HessianVectorScope::FixedEffects,
        )
    }

    pub fn new_with_scope(
        model: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
        cache: Option<&SubjectModeCache>,
        scope: HessianVectorScope,
    ) -> Result<Self> {
        Self::new_with_scope_shared(model, population, policy, cache, scope, None)
    }

    /// [`Self::new_with_scope`] taking each subject's third-order jet from `jets` when the adjoint
    /// gradient at the same point already solved it (issue #254). `jets` must be scoped to this
    /// one `model`; see [`ThirdOrderJetMemo`].
    pub fn new_with_scope_shared(
        model: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
        cache: Option<&SubjectModeCache>,
        scope: HessianVectorScope,
        jets: Option<&ThirdOrderJetMemo>,
    ) -> Result<Self> {
        // Issue #199: this matrix-free Hessian-vector operator (the `ImplicitAdjoint` +
        // matrix-free Hessian backend combination) has not been extended to the free coordinate
        // space the way `population_conditional_nll_closure.rs`'s dense closure has — it still
        // assumes every fixed/residual coordinate `OmegaPrecomputedDerivatives::for_omega` (now
        // held-nonzero-tolerant) hands it is a genuine fitting coordinate. Reject explicitly
        // rather than silently misalign.
        model.reject_any_held("PopulationLaplaceHessianVectorOperator")?;
        crate::subject_axis::refuse_uncovered_joint_pass(model, policy)?;
        let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
        let outer_model = model;
        let omega_fold = OmegaCellFold::new(model, &precomputed)?;
        if omega_fold.is_some() && scope == HessianVectorScope::FixedEffects {
            return Err(MantraError::Unsupported(
                "the fixed-effect-block Hessian-vector scope does not support an omega leaf read \
(issue #97): the product must be taken along the covariance chart too"
                    .into(),
            ));
        }
        let omega_fold = match omega_fold {
            Some(fold) => {
                let gradient = crate::population_laplace_nll_implicit_adjoint_gradient_cached(
                    &fold.plan, population, policy, cache,
                )?;
                let values = &gradient.gradient.gradient.values;
                let cell_gradient = (0..fold.cell_count())
                    .map(|k| values[fold.cell_gradient_index(k)])
                    .collect();
                Some(Box::new(OmegaFoldedProduct {
                    fold,
                    cell_gradient,
                }))
            }
            None => None,
        };
        let model = omega_fold
            .as_ref()
            .map_or(model, |folded| &folded.fold.plan);
        // Built once and `Arc::clone`d per subject below, rather than each of the (up to hundreds
        // of) per-subject operators deep-cloning the full model plan independently (issue #159) —
        // `model` is the same candidate plan for every subject in this call.
        let model_shared = Arc::new(model.clone());
        let (built, failed_subjects) = crate::subject_axis::map_subjects(
            population,
            policy,
            "matrix-free Hessian-vector operator construction",
            |subject| {
                SubjectLaplaceHessianVectorOperator::new_with_precomputed_and_shared_model(
                    model,
                    Arc::clone(&model_shared),
                    subject,
                    policy,
                    &precomputed,
                    cache,
                    jets,
                )
            },
        )?;
        let subjects = built
            .into_iter()
            .map(|(subject, operator)| (subject.subject.clone(), operator))
            .collect();
        Ok(Self {
            scope,
            p: outer_model.fixed_parameter_ids.len(),
            r: outer_model.residual_parameter_count(),
            m: precomputed.chart_dimension(),
            subjects,
            failed_subjects,
            num_threads: policy.num_threads,
            reduction: policy.execution.reduction(),
            omega_fold,
        })
    }

    /// Runs `build` under a `self.num_threads`-scoped rayon pool when set, matching every other
    /// population-level entry point's own self-scoping convention ([`Self::new_with_scope`]
    /// itself, `population_laplace_nll_implicit_adjoint_gradient_cached`) rather than depending on
    /// an ambient pool a caller may or may not have already installed (issue #160).
    fn run_scoped<T: Send>(&self, build: impl FnOnce() -> Result<T> + Send) -> Result<T> {
        mantra_exec::scope(self.num_threads, build)?
    }

    pub fn scope(&self) -> HessianVectorScope {
        self.scope
    }

    /// Subjects whose conditional-mode search did not converge (issue #154) — computed on demand
    /// from each subject operator's own [`SubjectLaplaceHessianVectorOperator::converged`] rather
    /// than duplicating that state here.
    pub fn unconverged_subjects(&self) -> Vec<SubjectId> {
        self.subjects
            .iter()
            .filter(|(_, operator)| !operator.converged())
            .map(|(subject, _)| subject.clone())
            .collect()
    }

    /// Subjects whose eta-eta Hessian block needed damping to stay positive definite (issue
    /// #143/#152) — computed on demand from each subject operator's own
    /// [`SubjectLaplaceHessianVectorOperator::eta_hessian_damping`], mirroring
    /// [`Self::unconverged_subjects`]'s style.
    pub fn damped_subjects(&self) -> Vec<SubjectId> {
        self.subjects
            .iter()
            .filter(|(_, operator)| operator.eta_hessian_damping() > 0.0)
            .map(|(subject, _)| subject.clone())
            .collect()
    }

    /// Subjects whose operator construction returned a hard error, captured instead of propagated
    /// when `policy.capture_subject_failures` was set at construction time (issue #152).
    pub fn failed_subjects(&self) -> Vec<SubjectId> {
        self.failed_subjects.clone()
    }

    /// Scope-order index `i` -> closure-order index.
    fn to_closure_index(&self, i: usize) -> usize {
        match self.scope {
            HessianVectorScope::FixedEffects | HessianVectorScope::JointClosureOrder => i,
            HessianVectorScope::JointRtrOrder => {
                let (p, r, m) = (self.p, self.r, self.m);
                if i < p {
                    i
                } else if i < p + m {
                    p + r + (i - p)
                } else {
                    p + (i - p - m)
                }
            }
        }
    }

    /// Issue #129 research question 4 (extended to every scope by issue #153): this population's
    /// Hessian-vector product (identical to [`MatrixFreeOperator::apply`]'s own output) plus the
    /// eta-eta block's log-determinant directional trace, summing each subject's contribution in
    /// subject order for the same bitwise-thread-count-invariance convention `apply` relies on.
    pub fn apply_with_logdet_directional_trace(
        &self,
        vector: &[f64],
    ) -> Result<PopulationLaplaceHessianVectorProductWithLogdetTrace> {
        let dimension = self.dimension();
        if vector.len() != dimension {
            return Err(MantraError::Validation(format!(
                "vector dimension mismatch: expected {dimension}, got {}",
                vector.len()
            )));
        }
        let joint_direction = match self.scope {
            HessianVectorScope::FixedEffects => None,
            _ => {
                let mut w = vec![0.0; dimension];
                for (i, &value) in vector.iter().enumerate() {
                    w[self.to_closure_index(i)] = value;
                }
                Some(w)
            }
        };
        // Issue #160: each contribution is a real per-subject augmented-ODE jet solve (comparable
        // cost to a chunk of construction's own third-order pass), called up to ~13x per outer RTR
        // iterate — parallelize the map, then reduce serially in subject order (rayon preserves
        // input order for `Vec`-backed `par_iter`) to keep the sum bitwise thread-count invariant.
        // Issue #97, stage 3: along the cell tangent when a plan reads `omega` cells.
        let augmented_direction = match (&self.omega_fold, &joint_direction) {
            (Some(folded), Some(w)) => Some(folded.fold.tangent(w)),
            _ => None,
        };
        let contributions: Vec<SubjectLaplaceHessianVectorProductWithLogdetTrace> = self
            .run_scoped(|| {
                mantra_exec::try_map(
                    mantra_exec::Axis::Subject,
                    &self.subjects,
                    |(_, operator)| match (&augmented_direction, &joint_direction) {
                        (Some(w), _) => operator.apply_joint_with_logdet_directional_trace(w),
                        (None, None) => operator.apply_with_logdet_directional_trace(vector),
                        (None, Some(w)) => operator.apply_joint_with_logdet_directional_trace(w),
                    },
                )
            })?;
        let mut log_determinant_directional_trace = Accumulator::scalar(self.reduction);
        if let (Some(folded), Some(w)) = (&self.omega_fold, &joint_direction) {
            let mut augmented = Accumulator::vector(
                self.reduction,
                contributions.first().map_or(0, |c| c.hvp.len()),
            );
            for contribution in &contributions {
                augmented.add(&contribution.hvp);
                log_determinant_directional_trace
                    .add(&contribution.log_determinant_directional_trace);
            }
            let mut total = vec![0.0; dimension];
            let mut closure_order = folded.fold.fold_vector(&augmented.finish())?;
            for (t, c) in closure_order
                .iter_mut()
                .zip(folded.fold.curvature_term(&folded.cell_gradient, w))
            {
                *t += c;
            }
            for (i, t) in total.iter_mut().enumerate() {
                *t = closure_order[self.to_closure_index(i)];
            }
            return Ok(PopulationLaplaceHessianVectorProductWithLogdetTrace {
                hvp: total,
                log_determinant_directional_trace: log_determinant_directional_trace.finish(),
            });
        }
        let mut total = Accumulator::vector(self.reduction, dimension);
        for contribution in &contributions {
            total.add_with(|total| {
                for (i, t) in total.iter_mut().enumerate() {
                    *t += contribution.hvp[self.to_closure_index(i)];
                }
            });
            log_determinant_directional_trace.add(&contribution.log_determinant_directional_trace);
        }
        Ok(PopulationLaplaceHessianVectorProductWithLogdetTrace {
            hvp: total.finish(),
            log_determinant_directional_trace: log_determinant_directional_trace.finish(),
        })
    }

    /// Joint `H * w` in closure order regardless of this operator's own scope — used to read the
    /// small nuisance columns matrix-free (see [`FixedEffectSchurComplementOperator::new_matrix_free`]).
    fn apply_joint_closure_order(&self, w: &[f64]) -> Result<Vec<f64>> {
        // Issue #160: same parallel-map/ordered-serial-reduce pattern as
        // `apply_with_logdet_directional_trace` above.
        let augmented_direction = self.omega_fold.as_ref().map(|f| f.fold.tangent(w));
        let contributions: Vec<Vec<f64>> = self.run_scoped(|| {
            mantra_exec::try_map(
                mantra_exec::Axis::Subject,
                &self.subjects,
                |(_, operator)| operator.apply_joint(augmented_direction.as_deref().unwrap_or(w)),
            )
        })?;
        if let Some(folded) = &self.omega_fold {
            let mut augmented =
                Accumulator::vector(self.reduction, contributions.first().map_or(0, Vec::len));
            for contribution in &contributions {
                augmented.add(contribution);
            }
            let mut total = folded.fold.fold_vector(&augmented.finish())?;
            for (t, c) in total
                .iter_mut()
                .zip(folded.fold.curvature_term(&folded.cell_gradient, w))
            {
                *t += c;
            }
            return Ok(total);
        }
        let mut total = Accumulator::vector(self.reduction, self.p + self.r + self.m);
        for contribution in &contributions {
            total.add(contribution);
        }
        Ok(total.finish())
    }
}

impl MatrixFreeOperator for PopulationLaplaceHessianVectorOperator {
    fn dimension(&self) -> usize {
        match self.scope {
            HessianVectorScope::FixedEffects => self.p,
            _ => self.p + self.r + self.m,
        }
    }

    fn apply(&self, vector: &[f64]) -> Result<Vec<f64>> {
        Ok(self.apply_with_logdet_directional_trace(vector)?.hvp)
    }
}

/// Population-level analog of [`SubjectLaplaceHessianVectorProductWithLogdetTrace`]: the
/// Hessian-vector product summed over subjects, plus the sum of each subject's eta-eta block
/// log-determinant directional trace (issue #129 research question 4).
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
/// alone. Only `O(p * m)` extra dense work for an `m`-sized nuisance block
/// (`m = r + omega_dimension`, small by construction, never the hyperdimensional axis), on top of
/// one operator `apply()` per action. The nuisance blocks come either from the dense joint closure
/// ([`Self::new`]) or, since issue #153, matrix-free from `m` joint Hessian-vector products
/// ([`Self::new_matrix_free`]).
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
        require_fixed_effect_scope(operator)?;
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

    /// Issue #153: the same Schur-complement operator with its `H_fn`/`H_nn` nuisance blocks read
    /// from `m = r + omega_dimension` joint Hessian-vector products (one per nuisance coordinate,
    /// through the operator's own cached per-subject setup) instead of the dense joint closure —
    /// no `Hessian`-graded assembly anywhere.
    pub fn new_matrix_free(operator: &'a PopulationLaplaceHessianVectorOperator) -> Result<Self> {
        require_fixed_effect_scope(operator)?;
        let p = operator.p;
        let theta_dim = operator.p + operator.r + operator.m;
        let m = theta_dim - p;
        let mut fixed_nuisance_cross = vec![vec![0.0; m]; p];
        let mut nuisance_block = vec![vec![0.0; m]; m];
        for j in 0..m {
            let mut basis = vec![0.0; theta_dim];
            basis[p + j] = 1.0;
            let column = operator.apply_joint_closure_order(&basis)?;
            for c in 0..p {
                fixed_nuisance_cross[c][j] = column[c];
            }
            for i in 0..m {
                nuisance_block[i][j] = column[p + i];
            }
        }
        // The exact block is symmetric; average out round-off so the Cholesky factor sees a
        // symmetric input (the same convention the dense closure applies to its own assembly).
        for i in 0..m {
            for j in (i + 1)..m {
                let averaged = 0.5 * (nuisance_block[i][j] + nuisance_block[j][i]);
                nuisance_block[i][j] = averaged;
                nuisance_block[j][i] = averaged;
            }
        }
        let nuisance_lower = mantra_model::cholesky(&nuisance_block)?;
        Ok(Self {
            operator,
            fixed_nuisance_cross,
            nuisance_lower,
        })
    }
}

fn require_fixed_effect_scope(operator: &PopulationLaplaceHessianVectorOperator) -> Result<()> {
    if operator.scope() != HessianVectorScope::FixedEffects {
        return Err(MantraError::Validation(format!(
            "FixedEffectSchurComplementOperator needs a HessianVectorScope::FixedEffects operator, got {:?}",
            operator.scope()
        )));
    }
    Ok(())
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
        load_model_package, Endpoint, EtaOptimizerMode, Expression, GenericOdeDosing,
        GenericOdeSolverMethod, GenericOdeSolverPolicy, IndividualParameter, ObservationLikelihood,
        ParameterDomain, ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
        ScientificModel, StructuralComponent,
    };
    use mantra_types::math;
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
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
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
                level: Default::default(),
                id: sid("OMEGA"),
                effects: vec![sid("ETA_CL")],
                covariance: vec![vec![0.04]],
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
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
                state_units: Default::default(),
                history: Default::default(),
                reactions: Vec::new(),
                initial_state: Default::default(),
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
                dosing: GenericOdeDosing::Direct {
                    dose_compartment: sid("S1"),
                },
                assignments: Vec::new(),
                algebraic: Vec::new(),
                process_noise: None,
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: sid("DV"),
                component: sid("PK"),
                prediction: PredictionSource::Compartment { id: sid("S1") },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: sid("SIGMA_ADD"),
                },
            }],
            interface: None,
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
                            0.6 * omega_kk.sqrt() * math::sin((id * (k + 3)) as f64)
                        })
                        .collect();
                    let placeholder_records: Vec<mantra_data::EventRecord> =
                        std::iter::once(mantra_data::EventRecord {
                            record_values: Default::default(),
                            nominal_time: None,
                            endpoint: None,
                            subject: subject_id.clone(),
                            time: 0.0,
                            order: Some(0),
                            source_row: 0,
                            event: mantra_data::EventKind::BolusDose { amount: dose },
                        })
                        .chain(obs_times.iter().enumerate().map(|(k, &t)| {
                            mantra_data::EventRecord {
                                record_values: Default::default(),
                                nominal_time: None,
                                endpoint: None,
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
                            record_values: Default::default(),
                            nominal_time: None,
                            endpoint: None,
                            subject: subject_id.clone(),
                            time: 0.0,
                            order: Some(0),
                            source_row: 0,
                            event: mantra_data::EventKind::BolusDose { amount: dose },
                        })
                        .chain(obs_times.iter().zip(&predictions).enumerate().map(
                            |(k, (&t, prediction))| {
                                let perturbation = 1.0 + 0.03 * math::sin((id * 7 + k * 13) as f64);
                                mantra_data::EventRecord {
                                    record_values: Default::default(),
                                    nominal_time: None,
                                    endpoint: None,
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
            declarations: Default::default(),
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
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: 0.0,
                order: None,
                source_row: (id - 1) * 3,
                event: mantra_data::EventKind::BolusDose {
                    amount: 100.0 + id as f64,
                },
            });
            records.push(mantra_data::EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: 1.0,
                order: None,
                source_row: (id - 1) * 3 + 1,
                event: mantra_data::EventKind::Observation {
                    value: 3.0 + 0.1 * id as f64,
                },
            });
            records.push(mantra_data::EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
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

    /// Issue #145 phase 3B.3: the same bitwise thread-count invariance as
    /// `population_operator_is_bitwise_identical_across_thread_counts`, but with
    /// `generic_ode_solver.second_order` selecting `Rodas4Jet` instead of the default `bdf` —
    /// closes the decision gate's "deterministic-across-thread-count check" gap for the
    /// jet-valued path specifically (parallelism sums *subject* contributions in a fixed order;
    /// this confirms selecting `Rodas4Jet` doesn't introduce any per-subject nondeterminism of
    /// its own, e.g. through shared mutable scratch state in `evaluate_jet_rhs`).
    #[test]
    fn population_operator_is_bitwise_identical_across_thread_counts_with_rodas4_jet() {
        let (model, _, base_policy) = generic_ode_fixture();
        let base_policy = RuntimePolicy {
            generic_ode_solver: GenericOdeSolverPolicy {
                second_order: GenericOdeSolverMethod::Rodas4Jet,
                ..GenericOdeSolverPolicy::default()
            },
            ..base_policy
        };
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
            declarations: Default::default(),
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
            declarations: Default::default(),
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

    /// Issue #153: a `q = 3` fixture with a correlated (non-diagonal) Omega block and a combined
    /// (`r = 2`) residual model — `one_compartment_oral` (`p = 3`, `r = 2`, `m = 6`), so the
    /// off-diagonal log-Cholesky coordinates, the Omega×Omega `d²Ω⁻¹` path, and more than one
    /// residual direction are all exercised (`generic_ode_fixture` has `q = 1`, `r = 1`).
    fn correlated_omega_combined_residual_fixture(
    ) -> (ExecutableModelPlan, SubjectEvents, RuntimePolicy) {
        let model_bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
        let model = load_model_package(model_bytes)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let events_bytes = include_bytes!("../../../fixtures/one_compartment_oral.events.json");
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

    /// Each fixture carries its exact-vs-exact relative tolerance: the adaptive `generic_ode`
    /// solver integrates the directional jet and the dense closure's augmentation on different
    /// step sequences, so their agreement (and the operator's own `H[i][j]` vs. `H[j][i]`) is
    /// bounded by solver tolerance — measured ~4e-6 relative on this fixture's fixed×residual
    /// cross entries, the same 1e-5 gate research question 3's fixed-block test already uses. The
    /// analytical one-compartment kernel has no such error source and is held to 1e-10 (measured
    /// ~1e-14), which is the check that actually pins the derivation.
    fn joint_fixtures() -> Vec<(
        &'static str,
        f64,
        (ExecutableModelPlan, SubjectEvents, RuntimePolicy),
    )> {
        vec![
            ("two_compartment_iv_bolus", 1e-5, generic_ode_fixture()),
            (
                "one_compartment_oral",
                1e-10,
                correlated_omega_combined_residual_fixture(),
            ),
        ]
    }

    fn mixed_direction(d: usize, offset: f64, slope: f64) -> Vec<f64> {
        (0..d)
            .map(|i| offset + slope * i as f64 + 0.1 * math::sin((i * 7) as f64))
            .collect()
    }

    /// Issue #153, exact vs. exact: `apply_joint` must reproduce the *whole* dense
    /// `subject_laplace_implicit_function_theorem_closure` Hessian — fixed, residual, and Omega
    /// blocks and every cross block — at every standard-basis direction plus one direction mixing
    /// all three blocks.
    #[test]
    fn apply_joint_matches_every_block_of_the_dense_closure() {
        for (name, tolerance, (model, subject, policy)) in joint_fixtures() {
            let dense =
                subject_laplace_implicit_function_theorem_closure(&model, &subject, &policy)
                    .unwrap();
            let operator =
                SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();
            let d = operator.joint_dimension();
            assert_eq!(d, dense.hessian.len(), "{name}: joint dimension");

            let mut directions: Vec<Vec<f64>> = (0..d)
                .map(|i| {
                    let mut e = vec![0.0; d];
                    e[i] = 1.0;
                    e
                })
                .collect();
            directions.push(mixed_direction(d, 0.3, -0.07));

            for w in &directions {
                let got = operator.apply_joint(w).unwrap();
                for c in 0..d {
                    let expected: f64 = (0..d).map(|e| dense.hessian[c][e] * w[e]).sum();
                    let scale = expected.abs().max(1.0);
                    assert!(
                        (got[c] - expected).abs() < tolerance * scale,
                        "{name}: direction {w:?}, row {c}: got={}, expected={expected}",
                        got[c]
                    );
                }
            }
        }
    }

    /// Issue #153: symmetry `u^T H w == w^T H u` for directions mixing fixed, residual, and Omega
    /// components, without assembling `H`.
    #[test]
    fn apply_joint_satisfies_the_symmetry_identity_across_blocks() {
        for (name, tolerance, (model, subject, policy)) in joint_fixtures() {
            let operator =
                SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();
            let d = operator.joint_dimension();
            let u = mixed_direction(d, 0.4, 0.05);
            let w = mixed_direction(d, -0.2, 0.11);
            let hw = operator.apply_joint(&w).unwrap();
            let hu = operator.apply_joint(&u).unwrap();
            let u_dot_hw: f64 = u.iter().zip(&hw).map(|(a, b)| a * b).sum();
            let w_dot_hu: f64 = w.iter().zip(&hu).map(|(a, b)| a * b).sum();
            assert!(
                (u_dot_hw - w_dot_hu).abs() < tolerance * u_dot_hw.abs().max(1.0),
                "{name}: u.Hw={u_dot_hw}, w.Hu={w_dot_hu}"
            );
        }
    }

    /// Issue #153 refactor safety: the fixed-effect-block `apply` must bit-equal the leading `p`
    /// rows of `apply_joint` on the same direction embedded with zero residual/Omega components,
    /// and the log-determinant trace must agree bitwise too.
    #[test]
    fn apply_bit_equals_the_fixed_rows_of_apply_joint() {
        for (name, _, (model, subject, policy)) in joint_fixtures() {
            let p = model.fixed_parameter_ids.len();
            let operator =
                SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();
            let v = mixed_direction(p, 0.25, -0.1);
            let mut joint = vec![0.0; operator.joint_dimension()];
            joint[..p].copy_from_slice(&v);
            let fixed = operator.apply_with_logdet_directional_trace(&v).unwrap();
            let full = operator
                .apply_joint_with_logdet_directional_trace(&joint)
                .unwrap();
            assert_eq!(fixed.hvp, full.hvp[..p].to_vec(), "{name}");
            assert_eq!(
                fixed.log_determinant_directional_trace, full.log_determinant_directional_trace,
                "{name}"
            );
        }
    }

    /// Rebuilds `model` at joint closure-order coordinates `theta = [fixed_log; residual_log;
    /// omega_log_cholesky]` through the plan's own public mutators.
    use crate::test_support::{joint_coordinates, model_at_joint_coordinates};

    /// Issue #153, independent finite-difference oracle along pure-residual, pure-Omega, and
    /// all-blocks-mixed directions: central-difference the full adjoint gradient, rebuilding the
    /// model (`with_residual_log_coordinates`/`with_omega`) and **re-solving the conditional mode**
    /// at each perturbed point — never reusing `eta_hat`, `OmegaPrecomputedDerivatives`' second
    /// derivatives, or any fourth-order jet slot.
    #[test]
    fn apply_joint_matches_an_independent_finite_difference_reoptimization_oracle() {
        for (name, _, (model, subject, policy)) in joint_fixtures() {
            let p = model.fixed_parameter_ids.len();
            let r = model.residual_parameter_count();
            let operator =
                SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();
            let d = operator.joint_dimension();
            let theta0 = joint_coordinates(&model);
            // Chart round trip must be exact enough not to pollute the FD quotient.
            let round_trip = joint_coordinates(&model_at_joint_coordinates(&model, &theta0));
            for (a, b) in theta0.iter().zip(&round_trip) {
                assert!((a - b).abs() < 1e-12, "{name}: chart round trip {a} vs {b}");
            }

            let mut residual_only = vec![0.0; d];
            residual_only[p..p + r].copy_from_slice(&mixed_direction(r, 0.6, -0.3));
            let mut omega_only = vec![0.0; d];
            omega_only[p + r..].copy_from_slice(&mixed_direction(d - p - r, 0.5, -0.08));
            let mixed = mixed_direction(d, 0.3, -0.05);

            let h = 1e-4;
            let gradient_at = |theta: &[f64]| -> Vec<f64> {
                crate::subject_laplace_implicit_adjoint_gradient(
                    &model_at_joint_coordinates(&model, theta),
                    &subject,
                    &policy,
                )
                .unwrap()
                .gradient
            };
            for (label, w) in [
                ("residual", &residual_only),
                ("omega", &omega_only),
                ("mixed", &mixed),
            ] {
                let got = operator.apply_joint(w).unwrap();
                let plus: Vec<f64> = theta0.iter().zip(w).map(|(c, e)| c + h * e).collect();
                let minus: Vec<f64> = theta0.iter().zip(w).map(|(c, e)| c - h * e).collect();
                let g_plus = gradient_at(&plus);
                let g_minus = gradient_at(&minus);
                for c in 0..d {
                    let fd = (g_plus[c] - g_minus[c]) / (2.0 * h);
                    let scale = fd.abs().max(1.0);
                    assert!(
                        (got[c] - fd).abs() < 1e-2 * scale,
                        "{name}/{label}, row {c}: exact={}, fd={fd}",
                        got[c]
                    );
                }
            }
        }
    }

    /// Issue #153 research question 5: the log-determinant directional trace along residual and
    /// Omega directions against an independent central difference of
    /// `evaluate_subject_seeded(..).hessian_log_determinant` — a second-order-only code path that
    /// re-solves the conditional mode at each perturbed point.
    #[test]
    fn joint_logdet_directional_trace_matches_an_independent_finite_difference_oracle() {
        for (name, _, (model, subject, policy)) in joint_fixtures() {
            let p = model.fixed_parameter_ids.len();
            let r = model.residual_parameter_count();
            let operator =
                SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();
            let d = operator.joint_dimension();
            let theta0 = joint_coordinates(&model);
            let mut residual_only = vec![0.0; d];
            residual_only[p..p + r].copy_from_slice(&mixed_direction(r, 0.6, -0.3));
            let mut omega_only = vec![0.0; d];
            omega_only[p + r..].copy_from_slice(&mixed_direction(d - p - r, 0.5, -0.08));
            let mixed = mixed_direction(d, 0.3, -0.05);

            let h = 1e-4;
            let logdet_at = |theta: &[f64]| -> f64 {
                evaluate_subject_seeded(
                    &model_at_joint_coordinates(&model, theta),
                    &subject,
                    &policy,
                    None,
                )
                .unwrap()
                .hessian_log_determinant
            };
            for (label, w) in [
                ("residual", &residual_only),
                ("omega", &omega_only),
                ("mixed", &mixed),
            ] {
                let got = operator
                    .apply_joint_with_logdet_directional_trace(w)
                    .unwrap()
                    .log_determinant_directional_trace;
                let plus: Vec<f64> = theta0.iter().zip(w).map(|(c, e)| c + h * e).collect();
                let minus: Vec<f64> = theta0.iter().zip(w).map(|(c, e)| c - h * e).collect();
                let fd = (logdet_at(&plus) - logdet_at(&minus)) / (2.0 * h);
                let scale = fd.abs().max(1.0);
                assert!(
                    (got - fd).abs() < 1e-2 * scale,
                    "{name}/{label}: exact={got}, fd={fd}"
                );
            }
        }
    }

    /// Issue #153: the population operator in `JointRtrOrder` reassembled via `to_explicit_matrix`
    /// must equal the dense population closure permuted exactly as `mantra-fit`'s
    /// `rtr.rs::full_gradient_and_hessian` permutes it (`[fixed; omega; residual]`), and
    /// `JointClosureOrder` must equal it unpermuted.
    #[test]
    fn joint_population_operator_matches_the_dense_closure_in_rtr_and_closure_order() {
        let (model, _, policy) = generic_ode_fixture();
        let population = six_subject_population();
        let (_, hessian_decomp) = crate::population_laplace_nll_implicit_function_theorem_closure(
            &model,
            &population,
            &policy,
        )
        .unwrap();
        let dense = &hessian_decomp.information.values;
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_count();
        let d = dense.len();
        let o = d - p - r;
        let coord_to_closure = |i: usize| -> usize {
            if i < p {
                i
            } else if i < p + o {
                p + r + (i - p)
            } else {
                p + (i - p - o)
            }
        };

        for (scope, permute) in [
            (HessianVectorScope::JointRtrOrder, true),
            (HessianVectorScope::JointClosureOrder, false),
        ] {
            let operator = PopulationLaplaceHessianVectorOperator::new_with_scope(
                &model,
                &population,
                &policy,
                None,
                scope,
            )
            .unwrap();
            assert_eq!(operator.dimension(), d);
            let explicit = operator.to_explicit_matrix().unwrap();
            for i in 0..d {
                for j in 0..d {
                    let (ci, cj) = if permute {
                        (coord_to_closure(i), coord_to_closure(j))
                    } else {
                        (i, j)
                    };
                    let expected = dense[ci][cj];
                    let scale = expected.abs().max(1.0);
                    // `generic_ode` solver tolerance; see `joint_fixtures`.
                    assert!(
                        (explicit[i][j] - expected).abs() < 1e-5 * scale,
                        "{scope:?} [{i}][{j}]: explicit={}, dense={expected}",
                        explicit[i][j]
                    );
                }
            }
        }
    }

    /// Issue #153: bitwise thread-count invariance for the joint scope (both the `hvp` and the
    /// log-determinant trace).
    #[test]
    fn joint_population_operator_is_bitwise_identical_across_thread_counts() {
        let (model, _, base_policy) = generic_ode_fixture();
        let population = six_subject_population();
        let build = |threads: usize| {
            PopulationLaplaceHessianVectorOperator::new_with_scope(
                &model,
                &population,
                &RuntimePolicy {
                    num_threads: Some(threads),
                    ..base_policy.clone()
                },
                None,
                HessianVectorScope::JointRtrOrder,
            )
            .unwrap()
        };
        let single = build(1);
        let multi = build(4);
        let w = mixed_direction(single.dimension(), 0.2, 0.1);
        assert_eq!(
            single.apply_with_logdet_directional_trace(&w).unwrap(),
            multi.apply_with_logdet_directional_trace(&w).unwrap()
        );
    }

    /// Issue #153: the matrix-free Schur-complement constructor (nuisance blocks from `m` joint
    /// Hessian-vector products) must match the dense-closure-built one's action, and the scope
    /// guard must reject a joint-scoped operator.
    #[test]
    fn matrix_free_schur_complement_matches_the_dense_closure_built_one() {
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
        let operator =
            PopulationLaplaceHessianVectorOperator::new(&model, &population, &policy, None)
                .unwrap();
        let dense_built =
            FixedEffectSchurComplementOperator::new(&operator, &hessian_decomp.information.values)
                .unwrap();
        let matrix_free = FixedEffectSchurComplementOperator::new_matrix_free(&operator).unwrap();
        let v = mixed_direction(p, 0.7, 0.2);
        let expected = dense_built.apply(&v).unwrap();
        let got = matrix_free.apply(&v).unwrap();
        for c in 0..p {
            let scale = expected[c].abs().max(1.0);
            assert!(
                (got[c] - expected[c]).abs() < 1e-6 * scale,
                "row {c}: matrix-free={}, dense={}",
                got[c],
                expected[c]
            );
        }

        let joint = PopulationLaplaceHessianVectorOperator::new_with_scope(
            &model,
            &population,
            &policy,
            None,
            HessianVectorScope::JointRtrOrder,
        )
        .unwrap();
        assert!(FixedEffectSchurComplementOperator::new_matrix_free(&joint).is_err());
    }

    /// Issue #154: `SubjectLaplaceHessianVectorOperator`/`PopulationLaplaceHessianVectorOperator`
    /// must not silently trust an unconverged `eta_hat` either — same discipline as
    /// `population_conditional_nll_closure`'s own tests, forcing genuine non-convergence via
    /// `eta_max_iterations: 1` rather than assuming it.
    fn population_fixture() -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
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
        (model, population)
    }

    #[test]
    fn subject_operator_converged_true_when_it_converges() {
        let (model, subject, _) = generic_ode_fixture();
        let policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let operator =
            SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();
        assert!(operator.converged());
    }

    #[test]
    fn subject_operator_flags_forced_nonconvergence() {
        let (model, subject, _) = generic_ode_fixture();
        let policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::FisherScoring,
            eta_max_iterations: 1,
            ..RuntimePolicy::default()
        };
        let operator =
            SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();
        assert!(!operator.converged());
    }

    #[test]
    fn population_operator_unconverged_subjects_empty_when_it_converges() {
        let (model, population) = population_fixture();
        let policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let operator =
            PopulationLaplaceHessianVectorOperator::new(&model, &population, &policy, None)
                .unwrap();
        assert!(operator.unconverged_subjects().is_empty());
    }

    #[test]
    fn population_operator_reports_forced_unconverged_subject() {
        let (model, population) = population_fixture();
        let policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::FisherScoring,
            eta_max_iterations: 1,
            ..RuntimePolicy::default()
        };
        let operator =
            PopulationLaplaceHessianVectorOperator::new(&model, &population, &policy, None)
                .unwrap();
        assert_eq!(
            operator.unconverged_subjects(),
            vec![population.subjects[0].subject.clone()]
        );
    }

    #[test]
    fn subject_operator_eta_hessian_damping_is_zero_when_well_conditioned() {
        let (model, subject, _) = generic_ode_fixture();
        let policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let operator =
            SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();
        assert_eq!(operator.eta_hessian_damping(), 0.0);
    }

    #[test]
    fn population_operator_damped_subjects_empty_when_well_conditioned() {
        let (model, population) = population_fixture();
        let policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let operator =
            PopulationLaplaceHessianVectorOperator::new(&model, &population, &policy, None)
                .unwrap();
        assert!(operator.damped_subjects().is_empty());
    }

    /// Same adversarial fixture as `population_conditional_nll_closure.rs`'s own
    /// `adversarial_fixture` (one hard-failing subject, `subject-2`, mixed with two valid
    /// subjects) — reused here to exercise this operator's `failed_subjects` accounting (issue
    /// #152).
    fn adversarial_fixture() -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
        let model_bytes =
            include_bytes!("../../../validation/error-handling/fixtures/oral_lognormal.model.json");
        let package = load_model_package(model_bytes).unwrap().package;
        let plan = package.compile().unwrap();

        let events_bytes = include_bytes!(
            "../../../validation/error-handling/fixtures/mixed_population.events.json"
        );
        let event_doc: mantra_data::CanonicalEventDocument =
            serde_json::from_slice(events_bytes).unwrap();
        let population = compile_events(&event_doc.records).unwrap();
        (plan, population)
    }

    #[test]
    fn population_operator_reports_forced_failed_subject() {
        let (model, population) = adversarial_fixture();
        let capture_policy = RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        };
        let operator =
            PopulationLaplaceHessianVectorOperator::new(&model, &population, &capture_policy, None)
                .unwrap();
        assert_eq!(
            operator.failed_subjects(),
            vec![SubjectId("subject-2".to_string())]
        );
    }

    #[test]
    fn population_operator_without_capture_flag_hard_fails_on_the_same_adversarial_population() {
        let (model, population) = adversarial_fixture();
        let no_capture_policy = RuntimePolicy::default();
        let result = PopulationLaplaceHessianVectorOperator::new(
            &model,
            &population,
            &no_capture_policy,
            None,
        );
        assert!(result.is_err());
    }

    #[test]
    fn population_operator_failed_subjects_empty_on_a_normal_run() {
        let (model, _) = adversarial_fixture();
        let events_bytes = include_bytes!(
            "../../../validation/error-handling/fixtures/mixed_population.events.json"
        );
        let event_doc: mantra_data::CanonicalEventDocument =
            serde_json::from_slice(events_bytes).unwrap();
        let filtered: Vec<_> = event_doc
            .records
            .iter()
            .filter(|record| record.subject.0 != "subject-2")
            .cloned()
            .collect();
        let valid_only_population = compile_events(&filtered).unwrap();
        let capture_policy = RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        };
        let operator = PopulationLaplaceHessianVectorOperator::new(
            &model,
            &valid_only_population,
            &capture_policy,
            None,
        )
        .unwrap();
        assert!(operator.failed_subjects().is_empty());
    }

    /// A dense matrix as a [`MatrixFreeOperator`], for the conjugate-gradient solver's own cases.
    struct DenseMatrix(Vec<Vec<f64>>);
    impl MatrixFreeOperator for DenseMatrix {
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

    /// The trust region of `matrix_free_conjugate_gradient_solve` truncates exactly as Steihaug's
    /// does: on a direction of zero or negative curvature it goes to the ball's boundary along
    /// it; on a step that would leave the ball it stops on the boundary; with the radius not
    /// binding it is plain CG; a zero right-hand side takes no `apply` at all.
    #[test]
    fn conjugate_gradient_trust_region_truncates_at_the_ball_boundary() {
        // Indefinite: the first direction (1, 1) has curvature 1 - 1 = 0, so the iterate goes to
        // the boundary along it, at radius 2: (sqrt 2, sqrt 2).
        let indefinite = DenseMatrix(vec![vec![1.0, 0.0], vec![0.0, -1.0]]);
        let (x, iterations) = matrix_free_conjugate_gradient_solve(
            &indefinite,
            &[1.0, 1.0],
            1e-12,
            10,
            None,
            Some(2.0),
        )
        .unwrap();
        assert_eq!(iterations, 1);
        let root2 = 2.0_f64.sqrt();
        assert!(
            (x[0] - root2).abs() < 1e-14 && (x[1] - root2).abs() < 1e-14,
            "{x:?}"
        );

        // Positive definite, but the Newton point (10, 0) lies outside a unit ball: the first
        // step is cut to the boundary, (1, 0).
        let identity = DenseMatrix(vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
        let (x, iterations) = matrix_free_conjugate_gradient_solve(
            &identity,
            &[10.0, 0.0],
            1e-12,
            10,
            None,
            Some(1.0),
        )
        .unwrap();
        assert_eq!(iterations, 1);
        assert!((x[0] - 1.0).abs() < 1e-14 && x[1].abs() < 1e-14, "{x:?}");

        // A second step leaves the ball: diag(1, 4) against (1, 1) solves to (1, 0.25), of norm
        // 1.03, so a radius of 1 stops on the boundary after the second direction.
        let diagonal = DenseMatrix(vec![vec![1.0, 0.0], vec![0.0, 4.0]]);
        let (unbounded, _) =
            matrix_free_conjugate_gradient_solve(&diagonal, &[1.0, 1.0], 1e-14, 10, None, None)
                .unwrap();
        assert!((unbounded[0] - 1.0).abs() < 1e-12 && (unbounded[1] - 0.25).abs() < 1e-12);
        let (x, iterations) = matrix_free_conjugate_gradient_solve(
            &diagonal,
            &[1.0, 1.0],
            1e-14,
            10,
            None,
            Some(1.0),
        )
        .unwrap();
        assert_eq!(iterations, 2);
        let norm = (x[0] * x[0] + x[1] * x[1]).sqrt();
        assert!((norm - 1.0).abs() < 1e-12, "{x:?} has norm {norm}");
        // A radius larger than the solution's norm leaves CG's answer unchanged.
        let (x, _) = matrix_free_conjugate_gradient_solve(
            &diagonal,
            &[1.0, 1.0],
            1e-14,
            10,
            Some(&[1.0, 0.25]),
            Some(5.0),
        )
        .unwrap();
        assert!(
            (x[0] - 1.0).abs() < 1e-12 && (x[1] - 0.25).abs() < 1e-12,
            "{x:?}"
        );

        let (x, iterations) =
            matrix_free_conjugate_gradient_solve(&diagonal, &[0.0, 0.0], 1e-12, 10, None, None)
                .unwrap();
        assert_eq!(iterations, 0);
        assert_eq!(x, vec![0.0, 0.0]);
    }

    /// A direction of the wrong length is refused by both operators, naming the length each
    /// expects and the layout of the joint one, never padded or truncated.
    #[test]
    fn a_direction_of_the_wrong_length_is_refused_with_the_expected_dimension() {
        let (model, subject, policy) = generic_ode_fixture();
        let p = model.fixed_parameter_ids.len();
        let operator =
            SubjectLaplaceHessianVectorOperator::new(&model, &subject, &policy, None).unwrap();
        let error = operator.apply(&vec![0.1; p + 1]).unwrap_err().to_string();
        assert!(
            error.contains(&format!(
                "direction dimension mismatch: expected {p} fixed effects, got {}",
                p + 1
            )),
            "{error}"
        );
        let d = operator.joint_dimension();
        assert!(d > p);
        let error = operator.apply_joint(&vec![0.1; p]).unwrap_err().to_string();
        assert!(
            error.contains(&format!("joint direction dimension mismatch: expected {d}"))
                && error.ends_with(&format!("got {p}")),
            "{error}"
        );
        let population = mantra_data::SegmentedPopulation {
            declarations: Default::default(),
            subjects: vec![subject],
            total_records: 0,
        };
        let operator =
            PopulationLaplaceHessianVectorOperator::new(&model, &population, &policy, None)
                .unwrap();
        let error = operator.apply(&[0.1]).unwrap_err().to_string();
        assert!(
            error.contains(&format!("vector dimension mismatch: expected {p}, got 1")),
            "{error}"
        );
    }
}
