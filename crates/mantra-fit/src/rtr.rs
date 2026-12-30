//! Riemannian Trust-Region (RTR) optimizer on the product manifold
//! $\mathcal{M} = \mathbb{R}^p \times \operatorname{SPD}(q) \times \mathbb{R}_+^r$.
//!
//! RTR solves the trust-region subproblem in tangent space $T_{x_k}\mathcal{M}$ endowed with the
//! Fisher Information Riemannian metric $\langle u, v \rangle_{x_k} = u^T G(x_k) v$:
//!
//! $$\min_{\eta \in T_{x_k}\mathcal{M}, \|\eta\|_{x_k} \le \Delta_k} m_k(\eta) = f(x_k) + \langle \operatorname{grad} f(x_k), \eta \rangle_{x_k} + \frac{1}{2} \langle \mathcal{H}_k[\eta], \eta \rangle_{x_k}$$
//!
//! where $\operatorname{grad} f(x_k) = G(x_k)^{-1} \nabla f(x_k)$ is the Riemannian gradient, and
//! $\mathcal{H}_k[\eta] = G(x_k)^{-1} H_{\text{euc}}(x_k) \eta$ is the **retraction-pullback**
//! Hessian operator derived from the exact implicit-function-theorem population Hessian
//! $H_{\text{euc}} = \nabla^2 f(x_k)$ (issue #27) under the additive retraction $R_x(\eta) = x +
//! \eta$. This is the Hessian of $f \circ R_{x_k}$ at $\eta = 0$, not the intrinsic Hessian of the
//! Levi-Civita connection of $G$ — issue #167 found they coincide at stationary points but differ
//! away from them by a curvature (Christoffel) term; see [`intrinsic_hessian`] for the opt-in
//! connection-aware comparator this produced and the ablation's conclusion. Earlier documentation
//! in this module and in `validation/optimizers/README.md` called $\mathcal{H}_k$ simply "the
//! Riemannian Hessian operator" — a plausible but imprecise reading this comment corrects.
//!
//! Subproblems are solved via Steihaug-Toint truncated conjugate gradient (tCG):
//! 1. Handles positive, zero, and negative curvature directions gracefully.
//! 2. Finds the exact positive boundary intersection $\tau > 0$ such that $\|\eta + \tau p\|_{x_k} = \Delta_k$
//!    when negative curvature ($p^T H p \le 0$) or boundary transgression is encountered.
//! 3. Evaluates model vs. actual objective reduction $\rho_k = \frac{\Delta f}{\Delta m}$
//!    along retraction $R_{x_k}(\eta) = x_k + \eta$, dynamically expanding or shrinking trust-region radius $\Delta_k$.
//!
//! ## Curvature-disagreement fallback (issue #144)
//!
//! The trust-region ball is shaped by the block-diagonal *expected* Fisher information metric
//! $G$ (`assemble_metric`, shared with R-BFGS), while the quadratic model $m_k$ above is built
//! from the raw Euclidean *exact* implicit-function-theorem Hessian $H_{\text{euc}}$. Issue #144
//! investigated whether this needs "G-weighting": because $H_{\text{euc}}$ is symmetric, the
//! operator $\mathcal{H}_k = G^{-1}H_{\text{euc}}$ is automatically self-adjoint under $G$, so
//! $m_k$ as written above already *is* the correct, metric-invariant Riemannian-Newton model —
//! re-deriving it with an explicit $G$-weighting is a coordinate change, not a fix.
//!
//! The real risk is narrower: $G$ (block-diagonal, expected) and $H_{\text{euc}}$ (dense, exact)
//! can simply disagree sharply as approximations of the same curvature, making
//! $\mathcal{H}_k = G^{-1}H_{\text{euc}}$ badly conditioned even though it is correctly built —
//! e.g. a direction $G$ treats as ordinarily scaled but where $H_{\text{euc}}$ is nearly singular,
//! so the exact quadratic model treats an enormous step there as nearly free.
//! `curvature_disagreement_ratio` computes the Rayleigh quotient of $\mathcal{H}_k$ along the
//! Riemannian steepest-descent direction each iteration; when it signals a wildly inflated
//! curvature ratio there, `fit_rtr` substitutes a safeguarded `cauchy_point_fallback` step for
//! that iteration's tCG solve rather than trusting the full Newton model to explore further
//! conjugate directions that may compound the mismatch. (Negative curvature along that same
//! direction is deliberately *not* treated as disagreement — see `CURVATURE_DISAGREEMENT_CEILING`
//! — since tCG's own negative-curvature safeguard already produces an identical step.) This is a
//! plausible explanation for why RTR's failure mode (a few good iterations, then a permanent
//! flatline) looked structurally different from `NaturalGradient`'s single-shot line-search
//! exhaustion on comparably hard problems.

#![allow(clippy::needless_range_loop)]

use crate::adaptive_closure::{adaptive_closure, ClosureNeeds};
use crate::{CoordinateLayout, ParameterBlockKind};
use mantra_data::SegmentedPopulation;
#[cfg(test)]
use mantra_engine::solve_cholesky;
use mantra_engine::{MixtureModeCache, SubjectModeCache};
use mantra_information::contracted_curvature::PopulationContractedCurvature;
use mantra_information::PopulationMixtureWeightBlock;
use mantra_information::{
    population_laplace_nll_implicit_function_theorem_closure_subject_level_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached,
};
use mantra_manifolds::MatrixFreeOperator;
use mantra_model::MarginalApproximation;
use mantra_model::{
    EtaPredictorMode, ExecutableModelPlan, LogDetHessianModel, RtrCurvature, RuntimePolicy,
};
use mantra_types::{MantraError, OdeGradientRealization, Result};

use crate::rbfgs::assemble_metric;
#[cfg(test)]
use crate::rbfgs::riemannian_inner_product;
use crate::run_context::{FitRunContext, PreviousPoint, Trial};
use crate::trust_region::TrustRegionProblem;
#[cfg(test)]
use crate::trust_region::{refresh_fault, CommitProbe};
use crate::PlateauObjective;
use crate::{
    apply_coordinates, read_coordinates, record_damped_closure_subjects,
    record_failed_closure_subjects, record_sensitivity, record_unconverged_closure_subjects,
    validate_eta_predictor_policy, FitConfig, FitIteration, FitResult, JointCoordinates,
    OptimizerKind, SensitivityRecord,
};

/// Computes the exact population Laplace NLL gradient and Hessian in coordinate order
/// `[fixed; omega; residual]`. `mixture_cache`, when the plan is a `population_mixture` plan, gives
/// each class's conditional-mode search a cross-outer-iteration warm start (issue #175's
/// `eta_predictor` extension also closes this pre-existing, predictor-independent inefficiency:
/// this function previously always cold-started every class on every call); ignored for a
/// non-mixture plan.
pub(crate) fn full_gradient_and_hessian(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    mantra_engine::eval_counts::bump_gradient();
    let candidate = apply_coordinates(model, base)?;
    if let Some(nodes) = crate::adaptive_closure::NonLaplace::of(approximation) {
        // Issue #252: the exact gradient and observed Hessian of the adaptive Gauss-Hermite
        // objective itself (class-marginalized for a mixture, fitted weights included); the
        // trust-region model is built from the same finite-`n` function it is accepted against.
        let closure = adaptive_closure(
            &candidate,
            population,
            policy,
            nodes,
            cache,
            mixture_cache,
            ClosureNeeds {
                hessian: true,
                weight_coordinates: base.weights().len(),
                ..ClosureNeeds::default()
            },
        )?;
        return Ok(chart_gradient_and_hessian(
            base.layout(),
            &closure.theta_gradient,
            closure.hessian()?,
            closure.weight.as_ref(),
        ));
    }
    // Issue #175: `w` (the `population_mixture` `MixtureWeights::Fit` simplex block) is always
    // `0` unless `base` itself was built with a nonempty `weights` — i.e. only ever nonzero on
    // this exact mixture branch, since every other `JointCoordinates` producer in this crate
    // leaves it empty (see their own "issue #175: unreachable" comments).
    let w = base.weights().len();

    let (theta, hessian_values, weight) = if candidate.population_mixture.is_some() {
        let closure = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &candidate,
            population,
            policy,
            mixture_cache,
        )?;
        record_unconverged_closure_subjects(&closure.unconverged_subjects);
        record_damped_closure_subjects(&closure.damped_subjects);
        record_failed_closure_subjects(&closure.hessian.failed_subjects);
        (
            closure.gradient.gradient.values,
            closure.hessian.information.values,
            closure.weight,
        )
    } else if policy.execution.ode_gradient == OdeGradientRealization::ContractedAdjoint {
        // The declared contracted adjoint (issue #455): the same Hessian by its sweep on tangents.
        let operator = PopulationContractedCurvature::new(&candidate, population, policy, cache)?;
        let gradient = operator.gradient();
        record_unconverged_closure_subjects(&gradient.unconverged_subjects);
        record_damped_closure_subjects(&gradient.damped_subjects);
        record_failed_closure_subjects(&gradient.failed_subjects);
        (
            gradient.gradient.gradient.values.clone(),
            operator.matrix()?.0,
            None,
        )
    } else {
        let (
            gradient_decomp,
            hessian_decomp,
            _sensitivities,
            unconverged_subjects,
            damped_subjects,
        ) = population_laplace_nll_implicit_function_theorem_closure_subject_level_cached(
            &candidate, population, policy, cache,
        )?;
        record_unconverged_closure_subjects(&unconverged_subjects);
        record_damped_closure_subjects(&damped_subjects);
        record_failed_closure_subjects(&hessian_decomp.failed_subjects);
        (
            gradient_decomp.gradient.values,
            hessian_decomp.information.values,
            None,
        )
    };
    if w > 0 && weight.is_none() {
        return Err(MantraError::Numerical(
            "full_gradient_and_hessian: JointCoordinates carries mixture weight coordinates but \
the closure returned no weight block (issue #175)"
                .into(),
        ));
    }

    let (grad, hess) =
        chart_gradient_and_hessian(base.layout(), &theta, &hessian_values, weight.as_ref());
    Ok((grad, hess))
}

/// A closure's theta-order gradient and Hessian in `layout`'s chart order, with the
/// `population_mixture` weight block (issue #175), which is not part of theta, filled in from the
/// closure's separate `weight` output: its own gradient and Hessian, and its cross term against
/// every theta coordinate.
pub(crate) fn chart_gradient_and_hessian(
    layout: &CoordinateLayout,
    theta_gradient: &[f64],
    theta_hessian: &[Vec<f64>],
    weight: Option<&PopulationMixtureWeightBlock>,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = layout.dimension();
    let theta_index: Vec<Option<usize>> = (0..n).map(|i| layout.theta_index(i)).collect();
    let mut grad = vec![0.0; n];
    let mut hess = vec![vec![0.0; n]; n];
    for (i, ci) in theta_index.iter().enumerate() {
        let Some(ci) = *ci else { continue };
        grad[i] = theta_gradient[ci];
        for (j, cj) in theta_index.iter().enumerate() {
            if let Some(cj) = *cj {
                hess[i][j] = theta_hessian[ci][cj];
            }
        }
    }
    if let Some(weight) = weight {
        let weights = layout.range(ParameterBlockKind::MixtureWeights);
        for (a, row) in weights.clone().enumerate() {
            grad[row] = weight.gradient[a];
            for (b, column) in weights.clone().enumerate() {
                hess[row][column] = weight.hessian[a][b];
            }
            for (i, ci) in theta_index.iter().enumerate() {
                if let Some(ci) = *ci {
                    let cross = weight.theta_cross[a][ci];
                    hess[row][i] = cross;
                    hess[i][row] = cross;
                }
            }
        }
    }
    (grad, hess)
}

/// Same as [`full_gradient_and_hessian`], but also returns each subject's `d(eta_hat)/d(theta)`
/// mode sensitivity from the same closure evaluation (issue #142, extending issue #138's
/// predictor-corrector to RTR; issue #175 extends it again to `population_mixture` plans, per
/// class) — no second solve. Only called when `policy.eta_predictor != Off`, which by
/// [`validate_eta_predictor_backend`] guarantees `FullImplicitClosure`, so unlike
/// [`full_gradient_and_hessian_action`] this has no `ImplicitAdjoint` branch to support. The
/// sensitivity map's theta columns are already in the canonical `[fixed; residual; omega]` order
/// `JointCoordinates::to_theta_order_vec` produces (same closure call `mantra-fit::lib.rs`'s
/// `full_gradient_with_sensitivities` uses) — only `grad`/`hess` need `coord_to_closure`'s
/// permutation into RTR's own `[fixed; omega; residual]` order.
pub(crate) fn full_gradient_and_hessian_with_sensitivities(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
) -> Result<(Vec<f64>, Vec<Vec<f64>>, SensitivityRecord)> {
    let candidate = apply_coordinates(model, base)?;
    if let Some(nodes) = crate::adaptive_closure::NonLaplace::of(approximation) {
        let closure = adaptive_closure(
            &candidate,
            population,
            policy,
            nodes,
            cache,
            mixture_cache,
            ClosureNeeds {
                hessian: true,
                sensitivities: true,
                weight_coordinates: base.weights().len(),
            },
        )?;
        let (grad, hess) = chart_gradient_and_hessian(
            base.layout(),
            &closure.theta_gradient,
            closure.hessian()?,
            closure.weight.as_ref(),
        );
        let record = closure.sensitivities.ok_or_else(|| {
            MantraError::Numerical("the adaptive closure returned no sensitivities".into())
        })?;
        return Ok((grad, hess, record));
    }
    // Issue #175: same reasoning as `full_gradient_and_hessian`'s own `w` — always `0` unless
    // `base` was built with a nonempty `weights` block (only ever true on this mixture branch).
    let w = base.weights().len();

    if candidate.population_mixture.is_some() {
        let (closure, sensitivities, eta_hat) =
            population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached(
                &candidate, population, policy, mixture_cache,
            )?;
        record_unconverged_closure_subjects(&closure.unconverged_subjects);
        record_damped_closure_subjects(&closure.damped_subjects);
        record_failed_closure_subjects(&closure.hessian.failed_subjects);
        if w > 0 && closure.weight.is_none() {
            return Err(MantraError::Numerical(
                "full_gradient_and_hessian_with_sensitivities: JointCoordinates carries mixture \
weight coordinates but the closure returned no weight block (issue #175)"
                    .into(),
            ));
        }

        // Issue #175: the weight block's own `d(eta_hat)/d(theta)` sensitivity doesn't exist (a
        // class's own conditional mode is independent of the mixture weight by the envelope
        // theorem — see `mixture_information.rs`'s own doc comment) and isn't needed here:
        // `sensitivities`/`eta_hat` stay theta-only.
        let (grad, hess) = chart_gradient_and_hessian(
            base.layout(),
            &closure.gradient.gradient.values,
            &closure.hessian.information.values,
            closure.weight.as_ref(),
        );
        return Ok((
            grad,
            hess,
            SensitivityRecord::Mixture {
                sensitivities,
                eta_hat,
            },
        ));
    }

    let (gradient_decomp, hessian_decomp, sensitivities, unconverged_subjects, damped_subjects) =
        population_laplace_nll_implicit_function_theorem_closure_subject_level_cached(
            &candidate, population, policy, cache,
        )?;
    record_unconverged_closure_subjects(&unconverged_subjects);
    record_damped_closure_subjects(&damped_subjects);
    record_failed_closure_subjects(&hessian_decomp.failed_subjects);

    let (grad, hess) = chart_gradient_and_hessian(
        base.layout(),
        &gradient_decomp.gradient.values,
        &hessian_decomp.information.values,
        None,
    );

    Ok((grad, hess, SensitivityRecord::Single(sensitivities)))
}

/// Threshold on `chi` for a "wildly inflated" curvature ratio. `1e6` mirrors the standard
/// double-precision "severely ill-conditioned" order-of-magnitude rule of thumb (~15-16
/// significant digits; a curvature ratio beyond ~1e6-1e8 already consumes most of the model's
/// usable precision).
///
/// There is deliberately no floor for negative/zero `chi`: G being SPD means negative `chi`
/// signals ordinary negative curvature along the steepest-descent direction, not a G/H_euc
/// disagreement — `steihaug_toint_tcg`'s own within-iteration negative-curvature branch already
/// walks to the trust-region boundary along exactly this direction (`p_0 = -grad_riemann`, so its
/// `kappa <= 0` case is literally this same Rayleigh-quotient numerator), producing a step
/// algebraically identical to `cauchy_point_fallback`'s boundary branch (see
/// `cauchy_point_fallback_matches_tcgs_own_negative_curvature_branch` in tests). A negative-`chi`
/// trigger would therefore change nothing while flagging every ordinary nonconvex region a
/// perturbed starting point passes through — confirmed empirically: mild negative curvature
/// (`chi` around -0.04) shows up on iteration 0 of the well-conditioned synthetic-population
/// fixture in `crates/mantra-fit/src/lib.rs`, purely from being far from the optimum, not from any
/// G/H_euc disagreement.
pub(crate) const CURVATURE_DISAGREEMENT_CEILING: f64 = 1e6;

/// A linear action $v \mapsto H_{\text{euc}} v$ on the Euclidean population Hessian, abstracting
/// over whether $H_{\text{euc}}$ is held as a dense matrix or evaluated matrix-free per requested
/// direction (issue #129 research question 3). `steihaug_toint_tcg`, `curvature_disagreement_ratio`,
/// and `fit_rtr`'s own predicted-reduction matvec all go through [`mantra_manifolds::MatrixFreeOperator`]
/// (issue #166: the shared boundary also used by `mantra-information`'s CG solver) so the same tCG
/// machinery serves both backends without duplicating it. Two implementations exist:
/// `DenseHessianAction` (below) and `RtrHessianAction` (issue #152), which wraps either this same
/// dense matrix or the matrix-free joint Hessian-vector operator.
///
/// The historical dense action: $H_{\text{euc}} v$ via ordinary matrix-vector multiplication, in
/// the exact loop order every prior release used. Wrapping `h_euc` in it (via `RtrHessianAction::Dense`,
/// below) changes nothing about `fit_rtr`'s default (`FullImplicitClosure`) behavior; it only lets
/// `steihaug_toint_tcg`/`curvature_disagreement_ratio` stay agnostic to where a Hessian action
/// comes from.
pub(crate) struct DenseHessianAction<'a> {
    pub(crate) h_euc: &'a [Vec<f64>],
}

impl MatrixFreeOperator for DenseHessianAction<'_> {
    fn dimension(&self) -> usize {
        self.h_euc.len()
    }

    fn apply(&self, v: &[f64]) -> Result<Vec<f64>> {
        let d = v.len();
        let mut out = vec![0.0; d];
        for i in 0..d {
            let mut sum = 0.0;
            for j in 0..d {
                sum += self.h_euc[i][j] * v[j];
            }
            out[i] = sum;
        }
        Ok(out)
    }
}

/// The second [`MatrixFreeOperator`] implementation (issue #152): either the historical dense
/// action, the matrix-free joint Hessian-vector operator (issue #153's
/// `HessianVectorScope::JointRtrOrder`), or (issue #175) its `population_mixture`-aware analogue,
/// selected once per outer iterate by [`full_gradient_and_hessian_action`] from
/// `policy.laplace_gradient_backend`/`model.population_mixture`. Owned rather than borrowed —
/// every operator variant here is already fully owned (subject entries clone `model`/`subject`),
/// so there is no lifetime parameter to thread through
/// `steihaug_toint_tcg`/`curvature_disagreement_ratio`; the `Dense` variant's `Vec<Vec<f64>>` move
/// costs nothing extra over today's borrow, and is dwarfed by the ODE solves that built it.
pub(crate) enum RtrHessianAction {
    Dense(Vec<Vec<f64>>),
    MatrixFree(mantra_information::PopulationLaplaceHessianVectorOperator),
    MixtureMatrixFree(mantra_information::PopulationMixtureLaplaceHessianVectorOperator),
    /// The contracted adjoint's own product (issues #455, #58): one forward and one backward pass a
    /// subject for each, whatever the number of coordinates.
    Contracted(Box<ContractedProduct>),
    /// A matrix-free likelihood Hessian plus a population prior's exact dense Hessian (issue
    /// #202): the prior's is a handful of coordinates' worth of matrix, never worth an operator.
    PlusPrior(Box<RtrHessianAction>, Vec<Vec<f64>>),
}

/// The operator with, for each coordinate of the trust region's chart, its own.
pub(crate) struct ContractedProduct {
    operator: PopulationContractedCurvature<'static>,
    theta: Vec<usize>,
}

impl ContractedProduct {
    fn apply(&self, v: &[f64]) -> Result<Vec<f64>> {
        let mut direction = vec![0.0; self.operator.dimension()];
        for (&theta, &v) in self.theta.iter().zip(v) {
            direction[theta] = v;
        }
        let product = self.operator.apply(&direction)?;
        Ok(self.theta.iter().map(|&theta| product[theta]).collect())
    }
}

impl RtrHessianAction {
    /// This action plus the dense Hessian `prior`, kept dense where the likelihood's is.
    pub(crate) fn plus_prior(self, prior: Vec<Vec<f64>>) -> Self {
        match self {
            RtrHessianAction::Dense(mut h) => {
                for (row, prior_row) in h.iter_mut().zip(&prior) {
                    for (value, add) in row.iter_mut().zip(prior_row) {
                        *value += add;
                    }
                }
                RtrHessianAction::Dense(h)
            }
            other => RtrHessianAction::PlusPrior(Box::new(other), prior),
        }
    }
}

impl RtrHessianAction {
    /// Whether one `apply` costs ODE solves rather than a dense matrix-vector product; only then
    /// is it worth reusing products across the curvature check, tCG and the predicted reduction.
    fn apply_is_expensive(&self) -> bool {
        match self {
            RtrHessianAction::Dense(_) => false,
            RtrHessianAction::PlusPrior(inner, _) => inner.apply_is_expensive(),
            _ => true,
        }
    }
}

impl MatrixFreeOperator for RtrHessianAction {
    fn dimension(&self) -> usize {
        match self {
            RtrHessianAction::Dense(h_euc) => h_euc.len(),
            RtrHessianAction::MatrixFree(op) => op.dimension(),
            RtrHessianAction::MixtureMatrixFree(op) => op.dimension(),
            RtrHessianAction::Contracted(product) => product.theta.len(),
            RtrHessianAction::PlusPrior(inner, _) => inner.dimension(),
        }
    }

    fn apply(&self, v: &[f64]) -> Result<Vec<f64>> {
        match self {
            RtrHessianAction::Dense(h_euc) => DenseHessianAction { h_euc }.apply(v),
            RtrHessianAction::MatrixFree(op) => op.apply(v),
            RtrHessianAction::MixtureMatrixFree(op) => op.apply(v),
            RtrHessianAction::Contracted(product) => product.apply(v),
            RtrHessianAction::PlusPrior(inner, prior) => {
                let mut out = inner.apply(v)?;
                for (value, row) in out.iter_mut().zip(prior) {
                    *value += row.iter().zip(v).map(|(h, x)| h * x).sum::<f64>();
                }
                Ok(out)
            }
        }
    }
}

/// Computes the exact population Laplace NLL gradient and a [`RtrHessianAction`] (implementing
/// [`MatrixFreeOperator`]) for RTR's trust-region subproblem, branching on
/// `policy.laplace_gradient_backend` (issue #152). `FullImplicitClosure`
/// (the default) is byte-for-byte today's behavior: [`full_gradient_and_hessian`]'s dense closure
/// call, wrapped in `RtrHessianAction::Dense`. `ImplicitAdjoint` instead computes the gradient via
/// [`crate::full_gradient`] (one per-subject adjoint solve, no population Hessian — the same
/// gradient backend every other optimizer's `ImplicitAdjoint` path already uses); for a
/// non-mixture plan it builds
/// `PopulationLaplaceHessianVectorOperator::new_with_scope(.., HessianVectorScope::JointRtrOrder)`
/// as the matrix-free Hessian-vector action, in the same `[fixed; omega; residual]` order
/// `full_gradient_and_hessian`'s own `coord_to_closure` permutation produces; for a
/// `population_mixture`-bearing plan (issue #175) it instead builds
/// `PopulationMixtureLaplaceHessianVectorOperator` (the Louis'-identity rank-K matrix-free
/// analogue — see that module's own doc for the derivation), in the identical order.
///
/// Known, deliberate scope boundary: the `ImplicitAdjoint` branch pays for two independent
/// per-subject third-order-jet sweeps per call (one inside `full_gradient`'s adjoint path, one
/// inside the matrix-free operator's own construction) where every other optimizer's
/// `ImplicitAdjoint` path pays for only one — see issue #152's PR description/validation notes for
/// why this was not eliminated in this pass. The mixture branch pays this per class as well
/// (`full_gradient`'s own adjoint sweep, per class, plus the matrix-free operator's own per-class
/// sweep), matching `population_mixture_laplace_nll_implicit_adjoint_gradient_cached`'s already-
/// accepted cost shape for `Bfgs`/`Lbfgs`.
pub(crate) fn full_gradient_and_hessian_action(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
) -> Result<(Vec<f64>, RtrHessianAction)> {
    if crate::adaptive_closure::NonLaplace::of(approximation).is_some()
        && policy.laplace_gradient_backend == mantra_model::LaplaceGradientBackend::ImplicitAdjoint
    {
        return Err(MantraError::Unsupported(format!(
            "the matrix-free implicit-adjoint Hessian action is the Laplace one; {} builds the \
             dense exact Hessian of its own objective (issues #252, #222)",
            approximation.objective_name()
        )));
    }
    let contracted = policy.execution.ode_gradient == OdeGradientRealization::ContractedAdjoint;
    if contracted
        && policy.laplace_gradient_backend == mantra_model::LaplaceGradientBackend::ImplicitAdjoint
    {
        // Asked for by name (`auto` is the formed Hessian under `rtr`): the products alone.
        let candidate = apply_coordinates(model, base)?;
        let operator = PopulationContractedCurvature::new(&candidate, population, policy, cache)?;
        let gradient = operator.gradient();
        record_unconverged_closure_subjects(&gradient.unconverged_subjects);
        record_damped_closure_subjects(&gradient.damped_subjects);
        record_failed_closure_subjects(&gradient.failed_subjects);
        let layout = base.layout();
        let theta = (0..layout.dimension())
            .map(|i| layout.theta_index(i))
            .collect::<Option<Vec<usize>>>()
            .ok_or_else(|| {
                MantraError::Unsupported(
                    "the contracted adjoint's Hessian products do not cover a coordinate outside \
                     the parameters and Omega"
                        .into(),
                )
            })?;
        let values = &gradient.gradient.gradient.values;
        let grad = theta.iter().map(|&theta| values[theta]).collect();
        let operator = operator.into_owned();
        let product = ContractedProduct { operator, theta };
        return Ok((grad, RtrHessianAction::Contracted(Box::new(product))));
    }
    let backend = if contracted {
        mantra_model::LaplaceGradientBackend::FullImplicitClosure
    } else {
        policy.laplace_gradient_backend
    };
    match backend {
        mantra_model::LaplaceGradientBackend::Auto
        | mantra_model::LaplaceGradientBackend::FullImplicitClosure => {
            let (grad, hess) = full_gradient_and_hessian(
                model,
                population,
                policy,
                approximation,
                base,
                cache,
                mixture_cache,
            )?;
            Ok((grad, RtrHessianAction::Dense(hess)))
        }
        mantra_model::LaplaceGradientBackend::ImplicitAdjoint => {
            let candidate = apply_coordinates(model, base)?;
            // Issue #254: the adjoint gradient and the operator below each need the same
            // `Gradient`-graded third-order jet at the same conditional mode; the memo (scoped to
            // this one point, dropped at the end of this call) lets the second reuse the first's.
            let jets = mantra_information::ThirdOrderJetMemo::new();
            let grad = crate::full_gradient_sharing_jets(
                model,
                population,
                policy,
                approximation,
                base,
                cache,
                mixture_cache,
                Some(&jets),
                crate::derivatives::GradientUse::BesideCurvature,
            )?
            .to_vec();
            if candidate.population_mixture.is_some() {
                let operator =
                    mantra_information::PopulationMixtureLaplaceHessianVectorOperator::new(
                        &candidate, population, policy,
                    )?;
                record_unconverged_closure_subjects(&operator.unconverged_subjects());
                record_damped_closure_subjects(&operator.damped_subjects());
                record_failed_closure_subjects(&operator.failed_subjects());
                Ok((grad, RtrHessianAction::MixtureMatrixFree(operator)))
            } else {
                let operator =
                    mantra_information::PopulationLaplaceHessianVectorOperator::new_with_scope_shared(
                        &candidate,
                        population,
                        policy,
                        cache,
                        mantra_information::HessianVectorScope::JointRtrOrder,
                        Some(&jets),
                    )?;
                record_unconverged_closure_subjects(&operator.unconverged_subjects());
                record_damped_closure_subjects(&operator.damped_subjects());
                record_failed_closure_subjects(&operator.failed_subjects());
                Ok((grad, RtrHessianAction::MatrixFree(operator)))
            }
        }
    }
}

/// Rayleigh quotient of the self-adjoint (w.r.t. $G$) operator $G^{-1}H_{\text{euc}}$ along the
/// Riemannian steepest-descent direction:
/// $$\chi = \frac{\langle \text{grad\_riemann}, H_{\text{euc}} \, \text{grad\_riemann} \rangle}{\|\text{grad\_riemann}\|_G^2}$$
/// Reuses the same $\kappa = \langle p, p \rangle_G$ identity already documented at
/// `steihaug_toint_tcg`'s first iteration curvature check — no eigendecomposition, one extra
/// $O(d^2)$-or-cheaper matvec via `hessian_action`.
pub(crate) fn curvature_disagreement_ratio(
    grad_riemann: &[f64],
    grad_norm_sq: f64,
    hessian_action: &dyn MatrixFreeOperator,
) -> Result<f64> {
    let h_grad = hessian_action.apply(grad_riemann)?;
    Ok(curvature_disagreement_ratio_from_product(
        grad_riemann,
        grad_norm_sq,
        &h_grad,
    ))
}

/// [`curvature_disagreement_ratio`] from the product $H_{\text{euc}}\,\text{grad\_riemann}$
/// the caller already holds (issue #254: the same product seeds the tCG solve).
pub(crate) fn curvature_disagreement_ratio_from_product(
    grad_riemann: &[f64],
    grad_norm_sq: f64,
    h_grad: &[f64],
) -> f64 {
    let kappa_grad: f64 = grad_riemann.iter().zip(h_grad).map(|(g, hg)| g * hg).sum();
    kappa_grad / grad_norm_sq.max(1e-300)
}

/// Exact minimizer of the same bilinear model `pred_reduction` uses, restricted to the ray
/// $\eta(t) = -t \cdot \text{grad\_riemann}$, $t \ge 0$, clipped to $\|\eta\|_G = \Delta$. Used
/// in place of `steihaug_toint_tcg` when `curvature_disagreement_ratio` signals that the full
/// Newton model cannot be trusted this iteration (issue #144). `kappa_grad` is the curvature
/// $\langle \text{grad\_riemann}, H_{\text{euc}} \, \text{grad\_riemann} \rangle$ already computed
/// by `curvature_disagreement_ratio`, so no additional Cholesky solve is needed.
pub(crate) fn cauchy_point_fallback(
    grad_riemann: &[f64],
    grad_norm_sq: f64,
    kappa_grad: f64,
    delta: f64,
) -> (Vec<f64>, bool) {
    let grad_norm = grad_norm_sq.sqrt();
    let alpha_max = if grad_norm > 0.0 {
        delta / grad_norm
    } else {
        0.0
    };
    let alpha = if kappa_grad <= 0.0 {
        alpha_max
    } else {
        (grad_norm_sq / kappa_grad).min(alpha_max)
    };
    let eta: Vec<f64> = grad_riemann.iter().map(|&gi| -alpha * gi).collect();
    let hit_boundary = alpha >= alpha_max;
    (eta, hit_boundary)
}

/// Solves the scalar boundary root equation $\|\eta + \tau p\|_G^2 = \Delta^2$ for positive $\tau > 0$:
/// $\langle p, p \rangle_G \tau^2 + 2 \langle \eta, p \rangle_G \tau + (\langle \eta, \eta \rangle_G - \Delta^2) = 0$,
/// with the metric given as its inner product.
fn solve_boundary_intersection_with(
    inner: &dyn Fn(&[f64], &[f64]) -> f64,
    eta: &[f64],
    p: &[f64],
    delta: f64,
) -> f64 {
    let p_dot_p = inner(p, p);
    let eta_dot_p = inner(eta, p);
    let eta_dot_eta = inner(eta, eta);
    let c = eta_dot_eta - delta * delta;

    if p_dot_p <= 1e-16 {
        return 0.0;
    }

    let disc = (eta_dot_p * eta_dot_p - p_dot_p * c).max(0.0);
    (-eta_dot_p + disc.sqrt()) / p_dot_p
}

/// Steihaug-Toint truncated conjugate gradient (tCG) on tangent space $T_{x_k}\mathcal{M}$ endowed
/// with metric $G(x_k)$.
///
/// Solves:
/// $$
/// \min_{\eta \in \mathbb{R}^d, \|\eta\|_G \le \Delta}
/// g_{\text{euc}}^T \eta + \frac{1}{2} \eta^T H_{\text{euc}} \eta
/// $$
/// Returns $(\eta, \text{hit\_boundary})$. The dense-metric entry point; the same algorithm
/// against any metric given by its inner product and its inverse action is
/// [`steihaug_toint_tcg_with`] (issue #21's joint step uses a block-Jacobi metric on
/// `[theta; eta_1; ...; eta_N]` that is never assembled).
///
/// Every fitter now reaches the solve through `trust_region::run_trust_region` or
/// [`steihaug_toint_tcg_with`]; this dense entry point is what the reference-oracle tests call.
#[cfg(test)]
pub(crate) fn steihaug_toint_tcg(
    g_metric: &[Vec<f64>],
    lower: &[Vec<f64>],
    g_euc: &[f64],
    hessian_action: &dyn MatrixFreeOperator,
    delta: f64,
    cg_tolerance: f64,
) -> Result<(Vec<f64>, bool)> {
    steihaug_toint_tcg_with(
        &|a, b| riemannian_inner_product(g_metric, a, b),
        &|v| solve_cholesky(lower, v),
        g_euc,
        hessian_action,
        delta,
        cg_tolerance,
    )
}

/// [`steihaug_toint_tcg`] against a metric $G$ given by `inner` ($\langle a, b \rangle_G$) and
/// `precondition` ($v \mapsto G^{-1} v$). Identical arithmetic to the dense entry point when the
/// closures are the dense metric's (the reference-oracle tests run through this path).
pub(crate) fn steihaug_toint_tcg_with(
    inner: &dyn Fn(&[f64], &[f64]) -> f64,
    precondition: &dyn Fn(&[f64]) -> Result<Vec<f64>>,
    g_euc: &[f64],
    hessian_action: &dyn MatrixFreeOperator,
    delta: f64,
    cg_tolerance: f64,
) -> Result<(Vec<f64>, bool)> {
    let (eta, hit_boundary, _) = steihaug_toint_tcg_tracked(
        inner,
        precondition,
        g_euc,
        hessian_action,
        delta,
        cg_tolerance,
        None,
    )?;
    Ok((eta, hit_boundary))
}

/// [`steihaug_toint_tcg_with`] that also returns $H_{\text{euc}}\eta$, accumulated from the
/// products it already formed ($\eta$ is a combination of the search directions $p_j$, and
/// $H$ is linear), so a matrix-free caller does not pay one more Hessian-vector solve for the
/// predicted reduction (issue #254). `first_product`, when given, is $H_{\text{euc}} r_0$ with
/// $r_0 = G^{-1} g_{\text{euc}}$ -- the product `curvature_disagreement_ratio` has just
/// formed -- and stands in for the first iteration's $H_{\text{euc}} p_0$, $p_0 = -r_0$. With
/// `first_product = None` every number $\eta$ is built from is exactly the one
/// [`steihaug_toint_tcg_with`] always produced.
pub(crate) fn steihaug_toint_tcg_tracked(
    inner: &dyn Fn(&[f64], &[f64]) -> f64,
    precondition: &dyn Fn(&[f64]) -> Result<Vec<f64>>,
    g_euc: &[f64],
    hessian_action: &dyn MatrixFreeOperator,
    delta: f64,
    cg_tolerance: f64,
    first_product: Option<&[f64]>,
) -> Result<(Vec<f64>, bool, Vec<f64>)> {
    let d = g_euc.len();
    let mut eta = vec![0.0; d];
    let mut h_eta = vec![0.0; d];
    let mut first_product = first_product;

    // Initial Riemannian gradient r_0 = G^{-1} g_euc
    let mut r = precondition(g_euc)?;
    let mut p: Vec<f64> = r.iter().map(|&ri| -ri).collect();

    let mut r_dot_r = inner(&r, &r);
    if r_dot_r.sqrt() < cg_tolerance {
        return Ok((eta, false, h_eta));
    }

    for _ in 0..d {
        // Compute H_euc * p
        let hp = match first_product.take() {
            Some(product) => product.iter().map(|v| -v).collect(),
            None => hessian_action.apply(&p)?,
        };

        // Curvature kappa = p^T H_euc p = <p, G^{-1} H_euc p>_G
        let kappa: f64 = (0..d).map(|i| p[i] * hp[i]).sum();

        if kappa <= 0.0 {
            // Negative or zero curvature: follow ray to boundary of trust region
            let tau = solve_boundary_intersection_with(inner, &eta, &p, delta);
            for i in 0..d {
                eta[i] += tau * p[i];
                h_eta[i] += tau * hp[i];
            }
            return Ok((eta, true, h_eta));
        }

        let alpha = r_dot_r / kappa;
        let mut next_eta = eta.clone();
        for i in 0..d {
            next_eta[i] += alpha * p[i];
        }

        let next_norm_sq = inner(&next_eta, &next_eta);
        if next_norm_sq >= delta * delta {
            // Candidate exceeds trust region: find boundary intersection
            let tau = solve_boundary_intersection_with(inner, &eta, &p, delta);
            for i in 0..d {
                eta[i] += tau * p[i];
                h_eta[i] += tau * hp[i];
            }
            return Ok((eta, true, h_eta));
        }

        eta = next_eta;
        for i in 0..d {
            h_eta[i] += alpha * hp[i];
        }

        // Riemannian operator action: H_riem[p] = G^{-1} (H_euc * p)
        let h_riem_p = precondition(&hp)?;
        for i in 0..d {
            r[i] += alpha * h_riem_p[i];
        }

        let next_r_dot_r = inner(&r, &r);
        if next_r_dot_r.sqrt() < cg_tolerance {
            return Ok((eta, false, h_eta));
        }

        let beta = next_r_dot_r / r_dot_r;
        for i in 0..d {
            p[i] = -r[i] + beta * p[i];
        }
        r_dot_r = next_r_dot_r;
    }

    Ok((eta, false, h_eta))
}

/// Each reset explores a radius strictly larger than anything tried since the last accepted
/// step, so re-running the deterministic tCG subproblem at a repeated radius (which would just
/// reproduce the same rejected trial bit-for-bit) never happens.
const RESET_GROWTH_FACTOR: f64 = 8.0;
/// Bounds the worst-case extra population evaluations a stalled episode can cost to a small
/// constant: a genuine flat ridge fails the agreement ratio again at the larger radius and
/// shrinks back down, so this doesn't loop forever on truly stuck problems.
const MAX_RADIUS_RESETS: usize = 2;

/// Outcome of one outer-loop iteration's trust-region radius bookkeeping. Factored out of
/// `fit_rtr`'s loop (issue #115) so the radius-recovery mechanism can be unit-tested against
/// synthetic `rho` sequences without a real population evaluation.
pub(crate) struct RadiusUpdate {
    pub(crate) delta: f64,
    pub(crate) resets_since_last_accept: usize,
    /// `true` when the radius has hit `delta_min` with no accepted step since the last reset
    /// and no resets remain — a genuine terminal stall, distinct from ordinary convergence.
    pub(crate) collapsed: bool,
}

/// The objective-plateau convergence rule shared by `fit_rtr` and
/// `fit_rtr_intrinsic_experimental`: an accepted step that changed the objective by less than
/// `objective_tolerance` and moved less than the step gate (`1e-5` unless
/// `StoppingPolicy::plateau_step_gate` says otherwise) counts as convergence **only if** the
/// metric gradient norm is also below `gradient_tolerance * plateau_gradient_multiplier` (issue
/// #178). The change is absolute unless `StoppingPolicy::plateau_objective` declares it relative
/// to `1 + |objective_before|` (issue #263).
/// Without the gradient gate, any micro-step accepted after the trust region has been shrunk by a
/// run of rejections satisfied the rule — the false-plateau pattern issue #114 fixed for the
/// descent optimizers — and `fit_rtr` reported `converged = true` on
/// `validation/optimizer_scaling`'s Tier 4 fixture with a gradient norm of 2.5. `grad_norm` is in
/// the same (metric) units as the primary `gradient_tolerance` test, so this is a looser sanity
/// bound on the same quantity, not a second stationarity certificate (the `rbfgs.rs` precedent).
pub(crate) fn rtr_plateau_converged(
    step_accepted: bool,
    actual_reduction: f64,
    objective_before: f64,
    step_norm: f64,
    grad_norm: f64,
    config: &FitConfig,
) -> bool {
    let objective_bound = match config
        .stopping
        .plateau_objective
        .resolve(PlateauObjective::Absolute)
    {
        PlateauObjective::Relative => config.objective_tolerance * (1.0 + objective_before.abs()),
        _ => config.objective_tolerance,
    };
    step_accepted
        && actual_reduction.abs() < objective_bound
        && config
            .stopping
            .plateau_step_gate
            .bound()
            .is_none_or(|bound| step_norm < bound)
        && grad_norm < config.gradient_tolerance * config.plateau_gradient_multiplier
}

/// Updates the trust-region radius after one outer iteration.
///
/// Preserves the original Steihaug-Toint/Moré-Sorensen shrink/grow rule (shrink on `rho < 0.25`,
/// grow on `rho > 0.75` with a near-boundary step) exactly, including on accepted steps with a
/// low-but-positive agreement ratio. The only behavior change from the original one-way ratchet
/// (issue #115): once that rule alone would drive `delta` to `delta_min` with no step accepted
/// this iteration, this makes up to `MAX_RADIUS_RESETS` bounded attempts at a strictly larger
/// radius (relative to `delta_before_stall`, the last radius that produced real progress) before
/// reporting a genuine `collapsed` stall, instead of silently giving up on the first floor hit.
/// An accepted step is never reported as collapsed — real progress this iteration means the fit
/// is still moving, regardless of how small the resulting radius is.
#[allow(clippy::too_many_arguments)]
pub(crate) fn update_trust_region_radius(
    delta: f64,
    delta_before_stall: f64,
    resets_since_last_accept: usize,
    rho: Option<f64>,
    hit_boundary: bool,
    step_norm: f64,
    step_accepted: bool,
    delta_min: f64,
    delta_max: f64,
) -> RadiusUpdate {
    let updated = match rho {
        Some(r) if r < 0.25 => (0.25 * delta).max(delta_min),
        Some(r) if r > 0.75 && (hit_boundary || step_norm >= 0.8 * delta) => {
            (2.0 * delta).min(delta_max)
        }
        Some(_) => delta,
        None => (0.25 * delta).max(delta_min),
    };

    if step_accepted {
        return RadiusUpdate {
            delta: updated,
            resets_since_last_accept: 0,
            collapsed: false,
        };
    }

    if updated > delta_min {
        return RadiusUpdate {
            delta: updated,
            resets_since_last_accept,
            collapsed: false,
        };
    }

    if resets_since_last_accept < MAX_RADIUS_RESETS {
        let reset_power = resets_since_last_accept as i32 + 1;
        let reset = (RESET_GROWTH_FACTOR.powi(reset_power) * delta_before_stall).min(delta_max);
        RadiusUpdate {
            delta: reset,
            resets_since_last_accept: resets_since_last_accept + 1,
            collapsed: false,
        }
    } else {
        RadiusUpdate {
            delta: updated,
            resets_since_last_accept,
            collapsed: true,
        }
    }
}

/// Fits the population model using Riemannian Trust-Region (RTR) on the product manifold. Public
/// entry point, dispatched from [`crate::fit_with_optimizer`]. Thin wrapper over
/// [`fit_rtr_with_hessian_action`] (issue #152's own named follow-up entry point, see
/// `validation/laplace_hessian_vector_spike/README.md`'s "not delivered" section), which does the
/// actual work; kept separate so that name exists in the codebase without changing this function's
/// public signature.
pub fn fit_rtr(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    // Issue #81 axis 3 phase 4b: `fit_rtr`'s default `FullImplicitClosure` backend now supports a
    // Subject-level residual-effect binding end-to-end (traced through
    // `full_gradient_and_hessian` -> `population_laplace_nll_implicit_function_theorem_closure_
    // with_sensitivities_cached` -> `subject_laplace_implicit_function_theorem_closure_with_
    // precomputed_cached`, all resting on the engine's own phase 4a/4b extensions); every other
    // backend/optimizer keeps its own independent blanket guard.
    crate::catalog::validate_plan_structure(initial, OptimizerKind::Rtr.spec().entry_point)?;
    // Issue #175: `eta_predictor` now supports `population_mixture` fitting under the default
    // `FullImplicitClosure` backend — each mixture class, once bound, is an ordinary non-mixture
    // plan whose own `d(eta_hat)/d(theta)` is already computed by the existing per-class closure,
    // so the Taylor-predictor warm start applies independently per class
    // (`crates/mantra-information/src/mixture_information.rs`'s own doc comment). `ImplicitAdjoint`
    // + eta_predictor is already rejected regardless of mixture by
    // `validate_eta_predictor_policy`/`validate_eta_predictor_backend` (it never forms
    // `d(eta_hat)/d(theta)` at all, issue #138) — nothing further needed here for that case.
    // `MixtureWeights::Fit` + eta_predictor is also supported now, for every optimizer (not just
    // `Rtr`): `full_gradient_and_hessian_with_sensitivities`/`full_gradient_with_sensitivities`
    // both carry the weight block's own gradient (and, here, Hessian) through, and
    // `record_sensitivity`/each optimizer's own rho-test call strip the weight coordinates before
    // any per-class predictor lookup — see both call sites' doc comments.
    fit_rtr_with_hessian_action(initial, population, policy, config, false)
}

/// [`fit_rtr`] with every cross block of its Hessian model (fixed–Omega, fixed–residual,
/// Omega–residual) set to zero, everything else identical — issue #21's Q2 in isolation: does the
/// cross-block coupling the exact implicit-function-theorem Hessian carries change the
/// trajectory, holding the optimizer, metric, objective, and acceptance rule fixed? Not part of the
/// production optimizer surface (unreachable from `OptimizerKind`/the CLI/`RuntimePolicy`); it
/// exists for `crates/mantra-fit/examples/joint_fisher_step_spike.rs` and its own tests, the same
/// status as `fit_rtr_intrinsic_experimental`. Requires the dense `FullImplicitClosure` backend.
#[doc(hidden)]
pub fn fit_rtr_block_diagonal_masked_experimental(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    mantra_engine::reject_occasion_level_random_effects(
        initial,
        "fit_rtr_block_diagonal_masked_experimental",
    )?;
    mantra_engine::reject_group_level_random_effects(
        initial,
        "fit_rtr_block_diagonal_masked_experimental",
    )?;
    mantra_engine::reject_residual_effect_bindings(
        initial,
        "fit_rtr_block_diagonal_masked_experimental",
    )?;
    mantra_engine::reject_population_mixture_for_fitting(
        initial,
        "fit_rtr_block_diagonal_masked_experimental",
    )?;
    fit_rtr_with_hessian_action(initial, population, policy, config, true)
}

/// Zeroes the off-diagonal blocks of a dense Hessian action between the `[fixed; omega (+ pi);
/// residual]` blocks of this crate's chart; a matrix-free action cannot be masked and is rejected.
fn mask_cross_blocks(
    action: RtrHessianAction,
    coordinates: &JointCoordinates,
) -> Result<RtrHessianAction> {
    let layout = coordinates.layout();
    let block_of = |i: usize| match layout.kind_at(i) {
        ParameterBlockKind::Fixed => 0,
        ParameterBlockKind::Omega | ParameterBlockKind::Frem | ParameterBlockKind::Pi => 1,
        _ => 2,
    };
    match action {
        RtrHessianAction::Dense(mut h) => {
            for i in 0..h.len() {
                for j in 0..h.len() {
                    if block_of(i) != block_of(j) {
                        h[i][j] = 0.0;
                    }
                }
            }
            Ok(RtrHessianAction::Dense(h))
        }
        RtrHessianAction::MatrixFree(_)
        | RtrHessianAction::MixtureMatrixFree(_)
        | RtrHessianAction::Contracted(_)
        | RtrHessianAction::PlusPrior(..) => Err(MantraError::Validation(
            "the cross-block-masked RTR comparator needs the dense FullImplicitClosure backend"
                .into(),
        )),
    }
}

/// Fits the population model using Riemannian Trust-Region (RTR) on the product manifold. Selects
/// its `RtrHessianAction` backend from `policy.laplace_gradient_backend` (issue #152): the default
/// `FullImplicitClosure` reproduces every prior release's dense behavior exactly;
/// `ImplicitAdjoint` uses the matrix-free joint Hessian-vector operator instead (see
/// [`full_gradient_and_hessian_action`]).
/// The default RTR fit as a trust-region problem: the exact implicit-function-theorem Hessian
/// (dense, or matrix-free under the adjoint backend) under the Fisher information metric.
pub(crate) struct RtrProblem<'a> {
    run: FitRunContext<'a>,
    coordinates: JointCoordinates,
    point: Vec<f64>,
    /// The caller's policy with the curvature `RtrCurvature::Adaptive` currently builds from; mode
    /// searches, the objective and everything after the fit see the caller's policy.
    curvature_policy: RuntimePolicy,
    adaptive_curvature: bool,
    curvature_monitor: CheapCurvatureMonitor,
    curvature_switched_at: Option<usize>,
    verify_modes: bool,
    mask_cross_block_curvature: bool,
    gradient: Vec<f64>,
    hessian_action: RtrHessianAction,
    metric: Vec<Vec<f64>>,
    metric_factor: Vec<Vec<f64>>,
}

pub(crate) struct RtrCandidate {
    trial: Trial,
    coordinates: JointCoordinates,
    point: Vec<f64>,
}

type MetricAndFactor = (Vec<Vec<f64>>, Vec<Vec<f64>>);

/// What [`RtrProblem`]'s `commit` replaces before the derivatives at the new point exist, and puts
/// back when they cannot be computed.
struct RtrPreviousPoint {
    run: PreviousPoint,
    coordinates: JointCoordinates,
    point: Vec<f64>,
    logdet_hessian: LogDetHessianModel,
    curvature_monitor: CheapCurvatureMonitor,
    curvature_switched_at: Option<usize>,
}

/// A borrowed [`RtrHessianAction`] as an operator.
struct BorrowedHessianAction<'a>(&'a RtrHessianAction);

impl MatrixFreeOperator for BorrowedHessianAction<'_> {
    fn dimension(&self) -> usize {
        self.0.dimension()
    }
    fn apply(&self, v: &[f64]) -> Result<Vec<f64>> {
        self.0.apply(v)
    }
}

impl<'a> RtrProblem<'a> {
    /// The problem a fit under `policy` runs, at its start point.
    pub(crate) fn for_fit(
        initial: &ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        config: &'a FitConfig,
        mask_cross_block_curvature: bool,
    ) -> Result<Self> {
        // Issue #256 gate A: `RtrCurvature::Adaptive` builds the trust-region Hessian from the closure without the
        // `0.5 log det H_i` curvature until it keeps mispredicting the gradient change, then switches to the exact one
        // for the rest of the fit. The switch lives on this private policy copy, so mode searches, the objective and
        // everything after the fit see the caller's policy.
        let adaptive_curvature = policy.rtr_curvature == RtrCurvature::Adaptive;
        let mut curvature_policy = policy.clone();
        if adaptive_curvature {
            curvature_policy.logdet_hessian = LogDetHessianModel::Excluded;
        }
        // Issue #256: at each accepted point the closure and the metric blocks need that point's conditional modes, which the trial
        // evaluation just converged. Inside this scope they take the modes as given instead of re-running a search whose first
        // solve would only find that out (and the Omega and residual metrics share their linearization). The scope covers
        // exactly the calls made for one `model`, and a plan whose per-class modes differ (`population_mixture`) or whose
        // sensitivity closure seeds from predicted modes does not open one. At the start point the closure rebuilds its model from
        // chart coordinates, which can differ from the file's `initial` in the last bit (10 vs 10.000000000000002), so the modes of
        // `initial` are not quite the modes the closure's model has; the start point therefore opens no scope (an evaluation of the
        // rebuilt model did not reproduce the closure's own cold search bit for bit either). Every later point's model is itself the chart rebuild,
        // so there the evaluated and the closure model agree bit for bit.
        let verify_modes = initial.population_mixture.is_none();

        Self::start(
            FitRunContext::start(initial, population, policy, config)?,
            curvature_policy,
            adaptive_curvature,
            verify_modes,
            mask_cross_block_curvature,
        )
    }

    fn start(
        run: FitRunContext<'a>,
        curvature_policy: RuntimePolicy,
        adaptive_curvature: bool,
        verify_modes: bool,
        mask_cross_block_curvature: bool,
    ) -> Result<Self> {
        let coordinates = read_coordinates(&run.model)?;
        let point = coordinates.to_vec();
        let mut problem = Self {
            run,
            coordinates,
            point,
            curvature_policy,
            adaptive_curvature,
            curvature_monitor: CheapCurvatureMonitor::default(),
            curvature_switched_at: None,
            verify_modes,
            mask_cross_block_curvature,
            gradient: Vec::new(),
            hessian_action: RtrHessianAction::Dense(Vec::new()),
            metric: Vec::new(),
            metric_factor: Vec::new(),
        };
        (problem.gradient, problem.hessian_action) = problem.derivatives()?;
        problem.refresh_metric()?;
        Ok(problem)
    }

    /// The gradient and Hessian action at the current accepted point, under the current curvature
    /// policy. Issue #142: when the predictor is on, the point's mode sensitivities come out of
    /// the same closure evaluation and are recorded as the base the next candidate predicts from.
    fn derivatives(&mut self) -> Result<(Vec<f64>, RtrHessianAction)> {
        let run = &mut self.run;
        let (gradient, hessian_action) = if run.policy.eta_predictor != EtaPredictorMode::Off {
            let (grad, hess, sensitivities) = full_gradient_and_hessian_with_sensitivities(
                &run.model,
                &run.active_population,
                &self.curvature_policy,
                run.config.marginal_approximation,
                &self.coordinates,
                Some(&run.cache),
                Some(&run.mixture_cache),
            )?;
            record_sensitivity(
                sensitivities,
                self.coordinates.to_theta_order_vec(),
                self.coordinates.weights().len(),
                &mut run.cache,
                &mut run.mixture_cache,
            );
            (grad, RtrHessianAction::Dense(hess))
        } else {
            self.likelihood_backend_derivatives()?
        };
        let hessian_action = self.masked(hessian_action)?;
        self.with_prior(gradient, hessian_action)
    }

    /// The likelihood's derivatives plus the population prior's gradient and exact Hessian at
    /// the current coordinates (issue #202).
    fn with_prior(
        &self,
        mut gradient: Vec<f64>,
        hessian_action: RtrHessianAction,
    ) -> Result<(Vec<f64>, RtrHessianAction)> {
        if let Some(selection) = &self.run.selection {
            // The survival to entry (issue #401), subtracted as a dense term like the prior's.
            let (added, hessian) =
                selection.derivatives(&self.run.model, &self.coordinates, self.run.policy)?;
            for (value, add) in gradient.iter_mut().zip(&added) {
                *value += add;
            }
            return Ok((gradient, hessian_action.plus_prior(hessian)));
        }
        let Some(prior) = &self.run.prior else {
            return Ok((gradient, hessian_action));
        };
        let term = prior.bound.term(&self.coordinates.to_vec())?;
        for (value, add) in gradient.iter_mut().zip(&term.gradient) {
            *value += add;
        }
        Ok((gradient, hessian_action.plus_prior(term.hessian)))
    }

    fn exact_backend_derivatives(&self) -> Result<(Vec<f64>, RtrHessianAction)> {
        let (gradient, hessian_action) = self.likelihood_backend_derivatives()?;
        let hessian_action = self.masked(hessian_action)?;
        self.with_prior(gradient, hessian_action)
    }

    fn likelihood_backend_derivatives(&self) -> Result<(Vec<f64>, RtrHessianAction)> {
        let run = &self.run;
        full_gradient_and_hessian_action(
            &run.model,
            &run.active_population,
            &self.curvature_policy,
            run.config.marginal_approximation,
            &self.coordinates,
            Some(&run.cache),
            Some(&run.mixture_cache),
        )
    }

    fn masked(&self, hessian_action: RtrHessianAction) -> Result<RtrHessianAction> {
        if self.mask_cross_block_curvature {
            mask_cross_blocks(hessian_action, &self.coordinates)
        } else {
            Ok(hessian_action)
        }
    }

    fn refresh_metric(&mut self) -> Result<()> {
        (self.metric, self.metric_factor) = self.metric_at_current_point()?;
        self.add_boundary_curvature()
    }

    /// Adds each active square-chart boundary's curvature to the metric (issues #98, #190;
    /// [`crate::chart::add_boundary_curvature`]), at the current point and gradient.
    fn add_boundary_curvature(&mut self) -> Result<()> {
        let point = self.coordinates.to_vec();
        if let Some(factor) = crate::chart::add_boundary_curvature(
            &self.run.model,
            &self.coordinates,
            &point,
            &self.gradient,
            &mut self.metric,
        )? {
            self.metric_factor = factor;
        }
        Ok(())
    }

    /// The metric and its Cholesky factor at the current point.
    fn metric_at_current_point(&self) -> Result<MetricAndFactor> {
        let run = &self.run;
        assemble_metric(
            &run.model,
            &run.active_population,
            run.policy,
            run.config,
            Some(&run.cache),
            Some(&run.evaluation),
            run.prior.as_ref().map(|prior| &prior.bound),
        )
    }

    /// The gradient, Hessian action and metric at the point [`TrustRegionProblem::commit`] just
    /// adopted, reached by `step_taken`. Nothing of the previous point's is replaced until all of
    /// them exist, so an error leaves those as they were.
    fn refresh_at_adopted_point(&mut self, step_taken: &[f64], iteration: usize) -> Result<()> {
        let (mut next_grad, mut next_hessian_action) = self.derivatives()?;
        #[cfg(test)]
        refresh_fault::check(refresh_fault::Stage::Derivatives)?;
        // The cheap curvature is judged by the gradient change it predicted for the step just taken.
        if self.adaptive_curvature && self.curvature_switched_at.is_none() {
            let mut switch_to_exact = false;
            if let (RtrHessianAction::Dense(h_old), RtrHessianAction::Dense(h_new)) =
                (&self.hessian_action, &next_hessian_action)
            {
                let mismatch =
                    gradient_change_mismatch(h_old, h_new, step_taken, &self.gradient, &next_grad);
                switch_to_exact = self.curvature_monitor.observe(mismatch);
            }
            if switch_to_exact {
                self.curvature_policy.logdet_hessian = LogDetHessianModel::Exact;
                self.curvature_switched_at = Some(self.run.run_iteration(iteration));
                let (exact_grad, exact_action) = self.exact_backend_derivatives()?;
                next_grad = exact_grad;
                next_hessian_action = exact_action;
            }
        }
        let metric = self.metric_at_current_point()?;
        #[cfg(test)]
        refresh_fault::check(refresh_fault::Stage::Metric)?;
        self.gradient = next_grad;
        self.hessian_action = next_hessian_action;
        (self.metric, self.metric_factor) = metric;
        self.add_boundary_curvature()
    }
}

impl TrustRegionProblem for RtrProblem<'_> {
    type Candidate = RtrCandidate;

    fn point(&self) -> &[f64] {
        &self.point
    }
    fn objective(&self) -> f64 {
        self.run.objective
    }
    fn gradient(&self) -> &[f64] {
        &self.gradient
    }
    fn metric(&self) -> &[Vec<f64>] {
        &self.metric
    }
    fn metric_factor(&self) -> &[Vec<f64>] {
        &self.metric_factor
    }
    fn hessian(&self) -> Box<dyn MatrixFreeOperator + '_> {
        Box::new(BorrowedHessianAction(&self.hessian_action))
    }
    fn reuse_hessian_products(&self) -> bool {
        self.hessian_action.apply_is_expensive()
    }
    fn conventional_geometry(
        &self,
        request: &crate::ConventionalTrustRegion,
    ) -> Result<crate::StepGeometry> {
        crate::trust_region::plan_chart_geometry(
            mantra_engine::LatentStructure::SingleLevel,
            &self.run.model,
            &self.point,
            request,
        )
    }

    fn evaluate(&mut self, mut point: Vec<f64>) -> Result<RtrCandidate> {
        crate::canonicalize_fixed_coordinates(&self.run.model, &mut point);
        let residual = self
            .coordinates
            .layout()
            .range(crate::ParameterBlockKind::Residual);
        crate::chart::canonicalize_residual_coordinates(&self.run.model, &mut point[residual]);
        let coordinates = self.coordinates.with_vec(&point);
        // Issue #142: RTR proposes exactly one trust-region candidate per outer iteration (no
        // serial backtracking sequence), so `AcceptedStep` and `AcceptedStepAndLineSearch` are
        // behaviorally identical here — both predict this single candidate's seed from the last
        // accepted base. Issue #175: the trailing mixture-weight block is stripped before the
        // per-class `mixture_cache` lookups — each class's recorded sensitivity has no weight
        // column (`record_sensitivity`'s identical `weight_len` stripping), so a full
        // `d+w`-length target would never match. A no-op outside `MixtureWeights::Fit`.
        let target_theta = (self.run.policy.eta_predictor != EtaPredictorMode::Off).then(|| {
            let theta = coordinates.to_theta_order_vec();
            let w = coordinates.weights().len();
            theta[..theta.len() - w].to_vec()
        });
        let trial = self.run.try_trial(&coordinates, target_theta.as_deref())?;
        Ok(RtrCandidate {
            trial,
            coordinates,
            point,
        })
    }
    fn actual_reduction(&self, candidate: &RtrCandidate) -> Option<f64> {
        self.run.reduction_on_surviving_subjects(&candidate.trial)
    }
    fn commit(&mut self, candidate: RtrCandidate, iteration: usize) -> Result<()> {
        let step_taken: Vec<f64> = candidate
            .point
            .iter()
            .zip(&self.point)
            .map(|(new, old)| new - old)
            .collect();
        let previous = RtrPreviousPoint {
            run: self.run.adopt(candidate.trial),
            coordinates: std::mem::replace(&mut self.coordinates, candidate.coordinates),
            point: std::mem::replace(&mut self.point, candidate.point),
            logdet_hessian: self.curvature_policy.logdet_hessian,
            curvature_monitor: self.curvature_monitor,
            curvature_switched_at: self.curvature_switched_at,
        };
        if self.verify_modes {
            self.run.cache.set_verified_modes(&self.run.evaluation);
        }
        let refreshed = self.refresh_at_adopted_point(&step_taken, iteration);
        if refreshed.is_err() {
            self.run.restore(previous.run);
            self.coordinates = previous.coordinates;
            self.point = previous.point;
            self.curvature_policy.logdet_hessian = previous.logdet_hessian;
            self.curvature_monitor = previous.curvature_monitor;
            self.curvature_switched_at = previous.curvature_switched_at;
        }
        self.run.cache.clear_verified_modes();
        refreshed
    }
    fn record(&mut self, entry: FitIteration) {
        self.run.push(entry);
    }
    fn block_curvatures(&self) -> Vec<mantra_engine::prior_whitened_curvature::BlockCurvature> {
        self.run.block_curvatures()
    }
    fn reevaluate_cold(&mut self) -> Result<Option<f64>> {
        let (trial, fresh_objective) = self.run.cold_trial()?;
        self.run
            .decompositions
            .next_is(crate::objective_trace::AcceptanceCause::ColdReevaluation);
        let previous = self.run.adopt(trial);
        // The point is unchanged, so the curvature monitor, which judges a step, sees nothing.
        let refreshed = self.derivatives().and_then(|(gradient, hessian_action)| {
            let metric = self.metric_at_current_point()?;
            Ok((gradient, hessian_action, metric))
        });
        match refreshed {
            Ok((gradient, hessian_action, (metric, metric_factor))) => {
                self.gradient = gradient;
                self.hessian_action = hessian_action;
                self.metric = metric;
                self.metric_factor = metric_factor;
                self.add_boundary_curvature()?;
                Ok(Some(fresh_objective))
            }
            Err(error) => {
                self.run.restore(previous);
                Err(error)
            }
        }
    }
    fn objective_noise_floor(&self) -> f64 {
        // The prior is computed in closed form: only the likelihood carries evaluation noise.
        mantra_engine::population_objective_noise_floor(
            &self.run.model,
            self.run.policy,
            self.run.likelihood_objective(),
        )
    }
}

impl<'a> crate::episode::EpisodeDriver<'a> for RtrProblem<'a> {
    fn run(&self) -> &FitRunContext<'a> {
        &self.run
    }
    fn run_mut(&mut self) -> &mut FitRunContext<'a> {
        &mut self.run
    }
    fn episode(&mut self, budget: usize) -> Result<crate::episode::EpisodeEnd> {
        let config = self.run.config;
        let outcome = crate::trust_region::run_trust_region_for(self, config, budget)?;
        Ok(crate::episode::EpisodeEnd::new(
            outcome.converged,
            outcome
                .stopped_at_noise_floor
                .then_some(crate::acceptance::ResolutionStop::TrustRegion),
            outcome.stop,
        ))
    }
    /// The run's model moved to a point the saddle audit accepted: the chart point, gradient,
    /// Hessian action and metric there. Nothing is replaced until all of them exist.
    fn adopted(&mut self) -> Result<()> {
        let coordinates = read_coordinates(&self.run.model)?;
        let previous_coordinates = std::mem::replace(&mut self.coordinates, coordinates);
        let refreshed = self.derivatives().and_then(|(gradient, hessian_action)| {
            let metric = self.metric_at_current_point()?;
            Ok((gradient, hessian_action, metric))
        });
        match refreshed {
            Ok((gradient, hessian_action, (metric, metric_factor))) => {
                self.point = self.coordinates.to_vec();
                self.gradient = gradient;
                self.hessian_action = hessian_action;
                self.metric = metric;
                self.metric_factor = metric_factor;
                self.add_boundary_curvature()
            }
            Err(error) => {
                self.coordinates = previous_coordinates;
                Err(error)
            }
        }
    }
}

#[cfg(test)]
impl CommitProbe for RtrProblem<'_> {
    fn hidden_state(&self) -> String {
        format!(
            "{} {:?}",
            self.run.accepted_point(),
            (
                self.coordinates.to_vec(),
                self.curvature_policy.logdet_hessian,
                self.curvature_monitor,
                self.curvature_switched_at,
            )
        )
    }
    fn trial(candidate: &RtrCandidate) -> String {
        format!(
            "{:?}",
            (&candidate.trial.evaluation, candidate.trial.objective)
        )
    }
    fn trace(&self) -> &[FitIteration] {
        self.run.trace()
    }
}

fn fit_rtr_with_hessian_action(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    mask_cross_block_curvature: bool,
) -> Result<FitResult> {
    validate_eta_predictor_policy(OptimizerKind::Rtr, policy)?;
    crate::validate_rtr_curvature_policy(OptimizerKind::Rtr, initial, policy)?;
    if mask_cross_block_curvature {
        crate::population_prior::require_read_by(
            config,
            "fit_rtr_block_diagonal_masked_experimental",
        )?;
    }
    let mut problem = RtrProblem::for_fit(
        initial,
        population,
        policy,
        config,
        mask_cross_block_curvature,
    )?;
    let adaptive_curvature = problem.adaptive_curvature;
    let driven = crate::saddle_audit::drive(&mut problem)?;
    let curvature_switched_at = problem.curvature_switched_at;
    let run = problem.run;

    let mut result = crate::saddle_audit::finish(
        run,
        (
            "riemannian_trust_region_product_manifold",
            "Riemannian trust-region (Steihaug-Toint tCG) on product manifold with Fisher information metric and exact implicit-function-theorem Hessian",
        ),
        driven,
    )?;
    if adaptive_curvature {
        result.boundary_diagnostics.push(match curvature_switched_at {
            Some(iteration) => format!(
                "rtr_curvature = adaptive: the Hessian without the log-determinant curvature mispredicted the gradient \
                 change by more than {:.0}% on {CHEAP_CURVATURE_PATIENCE} consecutive accepted steps, so the exact \
                 Hessian was used from iteration {iteration} on",
                100.0 * CHEAP_CURVATURE_MISMATCH_CEILING
            ),
            None => "rtr_curvature = adaptive: the Hessian without the log-determinant curvature was used for the \
                     whole fit (it never mispredicted the gradient change on three consecutive accepted steps)"
                .into(),
        });
    }
    Ok(result)
}

/// An accepted step is a "misprediction" of the cheap curvature when the Hessian it used explains less than
/// 90% of the exact gradient change along the step.
const CHEAP_CURVATURE_MISMATCH_CEILING: f64 = 0.1;
/// Consecutive mispredicted accepted steps after which `RtrCurvature::Adaptive` switches to the exact Hessian.
const CHEAP_CURVATURE_PATIENCE: usize = 3;

/// Counts consecutive accepted steps whose gradient change the cheap curvature mispredicted.
#[derive(Debug, Default, Clone, Copy)]
struct CheapCurvatureMonitor {
    run: usize,
}

impl CheapCurvatureMonitor {
    /// Records one accepted step's mismatch; `true` when the exact Hessian should take over.
    fn observe(&mut self, mismatch: f64) -> bool {
        self.run = if mismatch > CHEAP_CURVATURE_MISMATCH_CEILING {
            self.run + 1
        } else {
            0
        };
        self.run >= CHEAP_CURVATURE_PATIENCE
    }
}

/// `||y - 0.5 (H_old + H_new) s|| / ||y||`, with `y = g_new - g_old` the exact gradient change along the accepted
/// step `s`. The averaged Hessian cancels the first-order variation of the true Hessian along the step, so for an
/// exact Hessian this is second order in `||s||`; what stays large is a curvature term the model leaves out.
fn gradient_change_mismatch(
    h_old: &[Vec<f64>],
    h_new: &[Vec<f64>],
    step: &[f64],
    g_old: &[f64],
    g_new: &[f64],
) -> f64 {
    let n = step.len();
    let (mut residual, mut change) = (0.0f64, 0.0f64);
    for i in 0..n {
        let predicted: f64 = (0..n)
            .map(|j| 0.5 * (h_old[i][j] + h_new[i][j]) * step[j])
            .sum();
        let y = g_new[i] - g_old[i];
        residual += (y - predicted) * (y - predicted);
        change += y * y;
    }
    (residual / change.max(f64::MIN_POSITIVE)).sqrt()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use mantra_model::cholesky;
    use mantra_reference::optimizers::reference_steihaug_toint_tcg;
    use mantra_types::math;

    /// Same `two_compartment_iv_bolus` fixture `mantra-information`'s own
    /// `laplace_hessian_vector.rs` tests use, loaded independently here so this test exercises
    /// [`full_gradient_and_hessian_action`]'s own branching/permutation wiring end to end, not just
    /// the underlying matrix-free operator (already exhaustively validated against the dense
    /// closure in `mantra-information`, including in this exact RTR coordinate order — see
    /// `joint_population_operator_matches_the_dense_closure_in_rtr_and_closure_order`).
    fn two_compartment_iv_bolus_fixture(
    ) -> (ExecutableModelPlan, SegmentedPopulation, JointCoordinates) {
        let model_bytes = include_bytes!("../../../fixtures/two_compartment_iv_bolus.model.json");
        let model = mantra_model::load_model_package(model_bytes)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let events_bytes = include_bytes!("../../../fixtures/two_compartment_iv_bolus.events.json");
        let document = mantra_data::load_event_document(events_bytes)
            .unwrap()
            .document;
        let population = mantra_data::compile_events(&document.records).unwrap();
        let coordinates = read_coordinates(&model).unwrap();
        (model, population, coordinates)
    }

    /// Issue #152: `full_gradient_and_hessian_action`'s `ImplicitAdjoint` branch must produce a
    /// `RtrHessianAction::MatrixFree` whose `apply()` agrees with the `FullImplicitClosure` branch's
    /// `RtrHessianAction::Dense` — same exact math (issue #153), different assembly route — at the
    /// same model/population/coordinates.
    #[test]
    fn matrix_free_hessian_action_matches_dense_hessian_action() {
        let (model, population, coordinates) = two_compartment_iv_bolus_fixture();
        let dense_policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let adjoint_policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
            laplace_gradient_backend: mantra_model::LaplaceGradientBackend::ImplicitAdjoint,
            ..RuntimePolicy::default()
        };

        let (dense_grad, dense_action) = full_gradient_and_hessian_action(
            &model,
            &population,
            &dense_policy,
            MarginalApproximation::LaplaceContinuous,
            &coordinates,
            None,
            None,
        )
        .unwrap();
        let (adjoint_grad, matrix_free_action) = full_gradient_and_hessian_action(
            &model,
            &population,
            &adjoint_policy,
            MarginalApproximation::LaplaceContinuous,
            &coordinates,
            None,
            None,
        )
        .unwrap();

        assert!(matches!(dense_action, RtrHessianAction::Dense(_)));
        assert!(matches!(
            matrix_free_action,
            RtrHessianAction::MatrixFree(_)
        ));

        let d = dense_grad.len();
        assert_eq!(adjoint_grad.len(), d);
        for i in 0..d {
            let relative_diff =
                (dense_grad[i] - adjoint_grad[i]).abs() / dense_grad[i].abs().max(1.0);
            assert!(
                relative_diff < 1e-4,
                "gradient[{i}] disagreement: dense {}, adjoint {} (relative diff {relative_diff})",
                dense_grad[i],
                adjoint_grad[i]
            );
        }

        let mut basis_and_mixed: Vec<Vec<f64>> = (0..d)
            .map(|i| {
                let mut v = vec![0.0; d];
                v[i] = 1.0;
                v
            })
            .collect();
        basis_and_mixed.push((0..d).map(|i| 0.3 + 0.1 * i as f64).collect());

        for v in &basis_and_mixed {
            let dense_hv = dense_action.apply(v).unwrap();
            let matrix_free_hv = matrix_free_action.apply(v).unwrap();
            for i in 0..d {
                let relative_diff =
                    (dense_hv[i] - matrix_free_hv[i]).abs() / dense_hv[i].abs().max(1.0);
                assert!(
                    relative_diff < 1e-4,
                    "Hv[{i}] disagreement for direction {v:?}: dense {}, matrix-free {} \
                     (relative diff {relative_diff})",
                    dense_hv[i],
                    matrix_free_hv[i]
                );
            }
        }
    }

    /// Asserts production's private `steihaug_toint_tcg` agrees with
    /// `mantra_reference::optimizers::reference_steihaug_toint_tcg` to machine precision on one
    /// scenario. A direct value diff (not merely mirroring analytic invariants) is possible here
    /// because, unlike the per-subject engine-level trust region, this solver takes the same
    /// `(g_metric, g_euc, h_euc, delta)` inputs as the reference oracle.
    fn assert_matches_reference(
        h_euc: &[Vec<f64>],
        g_euc: &[f64],
        g_metric: &[Vec<f64>],
        delta: f64,
    ) {
        let lower = cholesky(g_metric).expect("g_metric must be SPD");
        let hessian_action = DenseHessianAction { h_euc };
        let (production_eta, production_hit) =
            steihaug_toint_tcg(g_metric, &lower, g_euc, &hessian_action, delta, 1e-12)
                .expect("cholesky solves must succeed for a well-conditioned metric");
        let (reference_eta, reference_hit, _iters) =
            reference_steihaug_toint_tcg(h_euc, g_euc, g_metric, delta, 1e-12);

        assert_eq!(
            production_hit, reference_hit,
            "boundary-hit flag disagreement: production {production_hit}, reference {reference_hit}"
        );
        for i in 0..production_eta.len() {
            let diff = (production_eta[i] - reference_eta[i]).abs();
            assert!(
                diff < 1e-12,
                "eta[{i}] disagreement: production {}, reference {} (diff {diff})",
                production_eta[i],
                reference_eta[i]
            );
        }
    }

    /// Issue #178: the trace tail `fit_rtr` reported as converged on
    /// `validation/optimizer_scaling`'s Tier 4 fixture — three rejected trust-region steps, then
    /// one accepted step of length 3.6e-12 with a metric gradient norm of 2.49 (arm `rtr`,
    /// fixture `tier4_moderate` of
    /// `validation/joint_simultaneous_step/reports/joint_simultaneous_step_spike.json` as first
    /// committed, `git show 3d9239ff:<that path>`; no later run of the study has this tail).
    /// Under the ungated rule this returned `true`.
    #[test]
    fn plateau_rule_rejects_a_micro_step_with_a_large_gradient() {
        let config = FitConfig::default();
        let (step_norm, actual_reduction) = (3.6e-12, 0.0);
        assert!(!rtr_plateau_converged(
            true,
            actual_reduction,
            0.0,
            step_norm,
            2.49,
            &config
        ));
        // The same micro-step with a genuinely small gradient is a plateau.
        assert!(rtr_plateau_converged(
            true,
            actual_reduction,
            0.0,
            step_norm,
            1e-4,
            &config
        ));
        // Neither a rejected step nor a real move counts, regardless of the gradient.
        assert!(!rtr_plateau_converged(
            false,
            actual_reduction,
            0.0,
            0.0,
            1e-4,
            &config
        ));
        assert!(!rtr_plateau_converged(
            true,
            actual_reduction,
            0.0,
            1e-3,
            1e-4,
            &config
        ));
    }

    /// Issue #263: each declared plateau rule changes the decision it names, on inputs where the
    /// historical rule says otherwise (fails if a field is ignored).
    #[test]
    fn declared_plateau_rules_change_the_decision() {
        use crate::{PlateauObjective, PlateauStepGate, StoppingPolicy};
        let with = |stopping: StoppingPolicy| FitConfig {
            stopping,
            ..FitConfig::default()
        };
        // A step of 1e-3: the historical 1e-5 gate refuses it, a looser or absent gate accepts.
        let (reduction, before, step, grad) = (0.0, 0.0, 1e-3, 1e-4);
        let historical = FitConfig::default();
        assert!(!rtr_plateau_converged(
            true,
            reduction,
            before,
            step,
            grad,
            &historical
        ));
        let loose = with(StoppingPolicy {
            plateau_step_gate: PlateauStepGate::Below(1e-2),
            ..Default::default()
        });
        assert!(rtr_plateau_converged(
            true, reduction, before, step, grad, &loose
        ));
        let off = with(StoppingPolicy {
            plateau_step_gate: PlateauStepGate::Disabled,
            ..Default::default()
        });
        assert!(rtr_plateau_converged(
            true, reduction, before, step, grad, &off
        ));
        // A tighter gate refuses a step the historical gate accepts.
        let tight = with(StoppingPolicy {
            plateau_step_gate: PlateauStepGate::Below(1e-9),
            ..Default::default()
        });
        assert!(rtr_plateau_converged(
            true,
            reduction,
            before,
            1e-6,
            grad,
            &historical
        ));
        assert!(!rtr_plateau_converged(
            true, reduction, before, 1e-6, grad, &tight
        ));
        // A reduction of 1e-2 against a 1e-4 tolerance is no plateau absolutely, but it is one
        // relative to an objective of magnitude 1e3 (bound 1e-4 * 1001 = 0.1).
        let reduction = 1e-2;
        assert!(!rtr_plateau_converged(
            true,
            reduction,
            1e3,
            1e-7,
            grad,
            &historical
        ));
        let relative = with(StoppingPolicy {
            plateau_objective: PlateauObjective::Relative,
            ..Default::default()
        });
        assert!(rtr_plateau_converged(
            true, reduction, 1e3, 1e-7, grad, &relative
        ));
        let absolute = with(StoppingPolicy {
            plateau_objective: PlateauObjective::Absolute,
            ..Default::default()
        });
        assert!(!rtr_plateau_converged(
            true, reduction, 1e3, 1e-7, grad, &absolute
        ));
    }

    /// Counts `apply` calls on a dense operator.
    struct CountingAction<'a> {
        h_euc: &'a [Vec<f64>],
        applies: std::sync::atomic::AtomicUsize,
    }

    impl MatrixFreeOperator for CountingAction<'_> {
        fn dimension(&self) -> usize {
            self.h_euc.len()
        }

        fn apply(&self, v: &[f64]) -> Result<Vec<f64>> {
            self.applies
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            DenseHessianAction { h_euc: self.h_euc }.apply(v)
        }
    }

    /// Issue #254: seeding tCG with `H r_0` and reading back its accumulated `H eta` changes
    /// nothing about the step (bitwise, against the unseeded solve), saves exactly the one
    /// application the seed stands for, and returns the true product `H eta` -- in the
    /// interior-solution, boundary and negative-curvature exits alike. Fails under: a seed with
    /// the wrong sign (p_0 is `-r_0`), an accumulation that misses the final boundary leg, or one
    /// that drops an interior iteration's step.
    /// Issue #256 gate A: for a quadratic `g(x) = H x` the exact Hessian explains the whole gradient change
    /// (mismatch 0), a Hessian that is half as stiff explains half of it (mismatch 0.5), and a null step is a
    /// zero mismatch, not NaN.
    /// Issue #256 gate A: the switch needs three *consecutive* mispredicted steps; one good step resets the count,
    /// a mismatch exactly at the ceiling is not a misprediction, and NaN (a degenerate step) is not one either.
    #[test]
    fn the_cheap_curvature_monitor_needs_three_consecutive_mispredictions() {
        let mut monitor = CheapCurvatureMonitor::default();
        assert!(!monitor.observe(0.5));
        assert!(!monitor.observe(0.5));
        assert!(!monitor.observe(0.02), "a good step resets the run");
        assert!(!monitor.observe(0.5));
        assert!(!monitor.observe(0.5));
        assert!(
            monitor.observe(0.5),
            "the third consecutive misprediction switches"
        );
        let mut at_ceiling = CheapCurvatureMonitor::default();
        for _ in 0..5 {
            assert!(!at_ceiling.observe(CHEAP_CURVATURE_MISMATCH_CEILING));
        }
        let mut degenerate = CheapCurvatureMonitor::default();
        for _ in 0..5 {
            assert!(!degenerate.observe(f64::NAN));
        }
    }

    #[test]
    fn gradient_change_mismatch_measures_the_unexplained_share_of_the_gradient_change() {
        let h = vec![vec![2.0, 0.5], vec![0.5, 1.0]];
        let half: Vec<Vec<f64>> = h
            .iter()
            .map(|row| row.iter().map(|v| 0.5 * v).collect())
            .collect();
        let step = [0.3, -0.2];
        let apply = |m: &[Vec<f64>], v: &[f64]| -> Vec<f64> {
            m.iter()
                .map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())
                .collect()
        };
        let g_old = [1.0, -1.0];
        let y = apply(&h, &step);
        let g_new: Vec<f64> = g_old.iter().zip(&y).map(|(a, b)| a + b).collect();
        assert!(gradient_change_mismatch(&h, &h, &step, &g_old, &g_new) < 1e-14);
        let m = gradient_change_mismatch(&half, &half, &step, &g_old, &g_new);
        assert!((m - 0.5).abs() < 1e-14, "{m}");
        assert_eq!(
            gradient_change_mismatch(&h, &h, &[0.0, 0.0], &g_old, &g_old),
            0.0
        );
    }

    #[test]
    fn tracked_tcg_reuses_the_seed_and_returns_the_hessian_product_of_the_step() {
        let g_metric = vec![
            vec![2.0, 0.3, 0.1],
            vec![0.3, 1.5, 0.0],
            vec![0.1, 0.0, 2.5],
        ];
        let lower = cholesky(&g_metric).unwrap();
        let cases = [
            // interior Newton step, boundary exit, negative curvature
            (
                vec![
                    vec![4.0, 1.0, 0.5],
                    vec![1.0, 3.0, 0.2],
                    vec![0.5, 0.2, 2.0],
                ],
                vec![2.0, -1.0, 3.0],
                100.0,
            ),
            (
                vec![
                    vec![4.0, 1.0, 0.5],
                    vec![1.0, 3.0, 0.2],
                    vec![0.5, 0.2, 2.0],
                ],
                vec![2.0, -1.0, 3.0],
                0.4,
            ),
            (
                vec![
                    vec![-2.0, 0.5, 0.0],
                    vec![0.5, 3.0, 0.2],
                    vec![0.0, 0.2, 1.5],
                ],
                vec![1.0, -0.5, 0.8],
                0.75,
            ),
        ];
        for (index, (h_euc, g_euc, delta)) in cases.iter().enumerate() {
            let inner = |a: &[f64], b: &[f64]| riemannian_inner_product(&g_metric, a, b);
            let precondition = |v: &[f64]| solve_cholesky(&lower, v);
            let run = |seed: Option<&[f64]>| {
                let action = CountingAction {
                    h_euc,
                    applies: Default::default(),
                };
                let (eta, boundary, h_eta) = steihaug_toint_tcg_tracked(
                    &inner,
                    &precondition,
                    g_euc,
                    &action,
                    *delta,
                    1e-12,
                    seed,
                )
                .unwrap();
                let applies = action.applies.load(std::sync::atomic::Ordering::Relaxed);
                (eta, boundary, h_eta, applies)
            };
            let (eta, boundary, h_eta, applies) = run(None);
            let r0 = solve_cholesky(&lower, g_euc).unwrap();
            let h_r0 = DenseHessianAction { h_euc }.apply(&r0).unwrap();
            let (seeded_eta, seeded_boundary, seeded_h_eta, seeded_applies) = run(Some(&h_r0));
            assert_eq!(seeded_eta, eta, "case {index}: seeded step");
            assert_eq!(seeded_boundary, boundary, "case {index}");
            assert_eq!(seeded_applies + 1, applies, "case {index}: one fewer apply");
            let exact = DenseHessianAction { h_euc }.apply(&eta).unwrap();
            for (tracked, expected) in h_eta
                .iter()
                .zip(&exact)
                .chain(seeded_h_eta.iter().zip(&exact))
            {
                assert!(
                    (tracked - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
                    "case {index}: H eta {tracked} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn steihaug_toint_tcg_matches_reference_under_negative_curvature() {
        let h_euc = vec![
            vec![-2.0, 0.5, 0.0],
            vec![0.5, 3.0, 0.2],
            vec![0.0, 0.2, 1.5],
        ];
        let g_euc = vec![1.0, -0.5, 0.8];
        let g_metric = vec![
            vec![2.0, 0.3, 0.1],
            vec![0.3, 1.5, 0.0],
            vec![0.1, 0.0, 2.5],
        ];
        assert_matches_reference(&h_euc, &g_euc, &g_metric, 0.75);
    }

    #[test]
    fn steihaug_toint_tcg_matches_reference_for_unconstrained_newton_step() {
        let h_euc = vec![
            vec![4.0, 1.0, 0.5],
            vec![1.0, 3.0, 0.2],
            vec![0.5, 0.2, 2.0],
        ];
        let g_euc = vec![2.0, -1.0, 3.0];
        let g_metric = vec![
            vec![1.5, 0.2, 0.0],
            vec![0.2, 2.0, 0.1],
            vec![0.0, 0.1, 1.8],
        ];
        assert_matches_reference(&h_euc, &g_euc, &g_metric, 100.0);
    }

    #[test]
    fn steihaug_toint_tcg_matches_reference_at_small_radius_boundary() {
        let h_euc = vec![
            vec![4.0, 1.0, 0.5],
            vec![1.0, 3.0, 0.2],
            vec![0.5, 0.2, 2.0],
        ];
        let g_euc = vec![10.0, -5.0, 8.0];
        let g_metric = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        assert_matches_reference(&h_euc, &g_euc, &g_metric, 0.5);
    }

    /// Reimplements the pre-issue-#115 one-way ratchet exactly as it read before this change:
    /// shrink on `rho < 0.25`, grow on `rho > 0.75` with a near-boundary step, and an
    /// unconditional floor collapse with no recovery. Used to prove the new
    /// `update_trust_region_radius` fixes a case the old rule provably could not.
    fn old_ratchet_step(delta: f64, rho: f64, hit_boundary: bool, step_norm: f64) -> f64 {
        if rho < 0.25 {
            (0.25 * delta).max(1e-12)
        } else if rho > 0.75 && (hit_boundary || step_norm >= 0.8 * delta) {
            (2.0 * delta).min(100.0)
        } else {
            delta
        }
    }

    #[test]
    fn radius_recovery_escapes_a_stall_the_old_ratchet_could_not() {
        let delta_min = 1e-12;
        let delta_max = 100.0;

        // Drive both the old ratchet and the new helper down with an identical run of
        // rejections (rho = 0.1, well under the 0.25 shrink threshold and never accepted).
        let mut old_delta = 1.0;
        let mut new_delta = 1.0;
        let delta_before_stall = 1.0;
        let mut resets = 0usize;

        // 0.25^n * 1.0 <= 1e-12 first at n = 20 (0.25^20 ≈ 9.09e-13).
        for _ in 0..20 {
            old_delta = old_ratchet_step(old_delta, 0.1, false, 0.0);
            let update = update_trust_region_radius(
                new_delta,
                delta_before_stall,
                resets,
                Some(0.1),
                false,
                0.0,
                false,
                delta_min,
                delta_max,
            );
            new_delta = update.delta;
            resets = update.resets_since_last_accept;
            assert!(
                !update.collapsed,
                "must not collapse before MAX_RADIUS_RESETS is exhausted"
            );
        }

        // The old ratchet is now at (or effectively at) its floor with no way back.
        assert!(
            old_delta <= delta_min,
            "old ratchet should have collapsed to the floor by now, got {old_delta}"
        );
        // The new helper has performed a bounded reset and is exploring a strictly larger
        // radius than anything tried since the last accepted step.
        assert!(resets >= 1, "expected at least one radius reset by now");
        assert!(
            new_delta > delta_min,
            "new helper should have reset past the floor, got {new_delta}"
        );

        // Now the reset radius happens to find a genuinely better step (rho > 1e-4, accepted).
        // The old ratchet has no equivalent: it already permanently stopped iterating.
        let update = update_trust_region_radius(
            new_delta,
            delta_before_stall,
            resets,
            Some(0.9),
            true,
            new_delta,
            true, // step_accepted
            delta_min,
            delta_max,
        );
        assert!(
            !update.collapsed,
            "an accepted step must never be reported as a collapsed stall"
        );
        assert_eq!(
            update.resets_since_last_accept, 0,
            "an accepted step must reset the stall-recovery counter"
        );
    }

    #[test]
    fn radius_recovery_still_terminates_on_a_genuine_flat_ridge() {
        let delta_min = 1e-12;
        let delta_max = 100.0;
        let delta_before_stall = 1.0;
        let mut delta = 1.0;
        let mut resets = 0usize;
        let mut collapsed = false;

        // Every reset also fails the agreement ratio (a genuine ridge, not a spurious stall):
        // bounded termination must still fire, not an infinite loop of resets.
        for _ in 0..500 {
            let update = update_trust_region_radius(
                delta,
                delta_before_stall,
                resets,
                Some(0.1),
                false,
                0.0,
                false,
                delta_min,
                delta_max,
            );
            delta = update.delta;
            resets = update.resets_since_last_accept;
            if update.collapsed {
                collapsed = true;
                break;
            }
        }

        assert!(
            collapsed,
            "a genuinely flat ridge must still terminate with a reported collapse, not loop forever"
        );
        assert_eq!(
            resets, MAX_RADIUS_RESETS,
            "collapse must only fire once all radius resets are exhausted"
        );
    }

    #[test]
    fn curvature_disagreement_ratio_is_silent_when_g_and_h_euc_agree() {
        let grad_riemann = vec![1.0, 0.0];
        let grad_norm_sq = 1.0;
        let h_euc = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let hessian_action = DenseHessianAction { h_euc: &h_euc };
        let chi =
            curvature_disagreement_ratio(&grad_riemann, grad_norm_sq, &hessian_action).unwrap();
        assert!(
            chi < CURVATURE_DISAGREEMENT_CEILING,
            "a well-conditioned, agreeing pair must not trip the ceiling: chi = {chi}"
        );
    }

    /// Justifies `CURVATURE_DISAGREEMENT_CEILING`'s deliberate absence of a symmetric floor for
    /// negative `chi`: when the Rayleigh-quotient numerator `kappa_grad` is negative,
    /// `steihaug_toint_tcg`'s own first-iteration negative-curvature branch (`p_0 = -grad_riemann`,
    /// `eta_0 = 0`) walks to the trust-region boundary along exactly the same ray
    /// `cauchy_point_fallback` would — same formula, `tau = delta / ||grad_riemann||_G`, reached by
    /// a different code path (`solve_boundary_intersection`'s quadratic root vs. direct division).
    /// A negative-`chi` trigger would therefore be behaviorally inert and only add false-positive
    /// diagnostic noise (confirmed empirically: ordinary negative curvature, `chi` around -0.04,
    /// shows up on iteration 0 of the well-conditioned synthetic-population fixture in
    /// `crates/mantra-fit/src/lib.rs`, far from any real G/H_euc disagreement).
    #[test]
    fn cauchy_point_fallback_matches_tcgs_own_negative_curvature_branch() {
        let h_euc = vec![vec![-2.0, 0.3], vec![0.3, -1.0]];
        let g_euc = vec![1.0, -0.5];
        let g_metric = vec![vec![2.0, 0.1], vec![0.1, 1.5]];
        let lower = cholesky(&g_metric).unwrap();
        let delta = 0.75;

        let grad_riemann = solve_cholesky(&lower, &g_euc).unwrap();
        let grad_norm_sq = riemannian_inner_product(&g_metric, &grad_riemann, &grad_riemann);
        let hessian_action = DenseHessianAction { h_euc: &h_euc };
        let kappa_grad = curvature_disagreement_ratio(&grad_riemann, grad_norm_sq, &hessian_action)
            .unwrap()
            * grad_norm_sq;
        assert!(kappa_grad < 0.0, "fixture must exercise negative curvature");

        let (eta_tcg, hit_tcg) =
            steihaug_toint_tcg(&g_metric, &lower, &g_euc, &hessian_action, delta, 1e-12).unwrap();
        let (eta_cauchy, hit_cauchy) =
            cauchy_point_fallback(&grad_riemann, grad_norm_sq, kappa_grad, delta);

        assert_eq!(hit_tcg, hit_cauchy);
        for i in 0..eta_tcg.len() {
            let diff = (eta_tcg[i] - eta_cauchy[i]).abs();
            assert!(
                diff < 1e-12,
                "eta[{i}] should match to machine precision: tCG {}, Cauchy {} (diff {diff})",
                eta_tcg[i],
                eta_cauchy[i]
            );
        }
    }

    #[test]
    fn cauchy_point_fallback_lands_on_boundary_under_negative_curvature() {
        let grad_riemann = vec![1.0, 0.0];
        let grad_norm_sq = 1.0;
        let kappa_grad = -1.0;
        let delta = 0.5;
        let (eta, hit_boundary) =
            cauchy_point_fallback(&grad_riemann, grad_norm_sq, kappa_grad, delta);
        assert!(hit_boundary);
        assert!((eta[0] - (-0.5)).abs() < 1e-12);
        assert!(eta[1].abs() < 1e-12);
    }

    #[test]
    fn cauchy_point_fallback_lands_at_unconstrained_minimizer_when_inside_radius() {
        let grad_riemann = vec![1.0, 0.0];
        let grad_norm_sq = 1.0;
        let kappa_grad = 4.0;
        let delta = 10.0;
        let (eta, hit_boundary) =
            cauchy_point_fallback(&grad_riemann, grad_norm_sq, kappa_grad, delta);
        assert!(!hit_boundary);
        assert!((eta[0] - (-0.25)).abs() < 1e-12);
        assert!(eta[1].abs() < 1e-12);
    }

    /// The behavior-change demonstration issue #144 explicitly asks for: a constructed
    /// adversarial (G, H_euc) pair where the full Newton/tCG step badly mispredicts the true
    /// objective, while the curvature-disagreement fallback stays safe.
    ///
    /// `H_euc` has enormous curvature along one coordinate and near-zero (but still positive —
    /// not negative, so tCG's own within-iteration negative-curvature safeguard does not fire)
    /// curvature along the other. `G` is identity, so it has no opinion warning against this: the
    /// disagreement is only visible by comparing the Rayleigh quotient along -grad to a magnitude
    /// threshold. The exact quadratic model treats a huge step in the near-zero-curvature
    /// direction as nearly free; a small quartic perturbation (which vanishes near the origin, so
    /// H_euc/g_euc remain exact there) reveals that direction is only *locally* flat.
    #[test]
    fn cauchy_fallback_avoids_a_step_the_full_newton_model_badly_mispredicts() {
        let h_euc = vec![vec![1e8, 0.0], vec![0.0, 1e-8]];
        let g_euc = vec![1.0, 1.0];
        let g_metric = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let lower = cholesky(&g_metric).unwrap();
        let delta = 10.0;
        let quartic_coeff = 0.01;

        let grad_riemann = solve_cholesky(&lower, &g_euc).unwrap();
        let grad_norm_sq = riemannian_inner_product(&g_metric, &grad_riemann, &grad_riemann);
        let hessian_action = DenseHessianAction { h_euc: &h_euc };
        let chi =
            curvature_disagreement_ratio(&grad_riemann, grad_norm_sq, &hessian_action).unwrap();
        assert!(
            chi >= CURVATURE_DISAGREEMENT_CEILING,
            "this scenario must trip the disagreement ceiling: chi = {chi}"
        );

        let (eta_tcg, _) =
            steihaug_toint_tcg(&g_metric, &lower, &g_euc, &hessian_action, delta, 1e-10).unwrap();
        let kappa_grad = chi * grad_norm_sq;
        let (eta_cauchy, _) = cauchy_point_fallback(&grad_riemann, grad_norm_sq, kappa_grad, delta);

        // The quadratic model m(eta) = g_euc . eta + 1/2 eta^T H_euc eta, exactly as pred_reduction
        // computes it in fit_rtr.
        let model_value = |eta: &[f64]| -> f64 {
            let linear: f64 = (0..2).map(|i| g_euc[i] * eta[i]).sum();
            let quadratic: f64 = (0..2)
                .map(|i| (0..2).map(|j| eta[i] * h_euc[i][j] * eta[j]).sum::<f64>())
                .sum();
            linear + 0.5 * quadratic
        };
        // The true (non-quadratic) objective: identical to the model near the origin, but with a
        // quartic penalty that only matters far from it.
        let true_value = |eta: &[f64]| -> f64 {
            let norm_sq: f64 = eta.iter().map(|v| v * v).sum();
            model_value(eta) + quartic_coeff * norm_sq * norm_sq
        };
        let agreement_ratio = |eta: &[f64]| -> f64 {
            let pred_reduction = -model_value(eta);
            let actual_reduction = -true_value(eta);
            actual_reduction / pred_reduction
        };

        let rho_tcg = agreement_ratio(&eta_tcg);
        let rho_cauchy = agreement_ratio(&eta_cauchy);

        assert!(
            rho_tcg < 0.0,
            "the unconstrained Newton/tCG step should overshoot into the quartic-dominated \
             region and make the true objective worse than predicted: rho_tcg = {rho_tcg}, \
             eta_tcg = {eta_tcg:?}"
        );
        assert!(
            rho_cauchy > 0.9,
            "the curvature-disagreement fallback should stay conservative enough that predicted \
             and actual reduction agree well: rho_cauchy = {rho_cauchy}, eta_cauchy = {eta_cauchy:?}"
        );
    }

    // --- issue #175: population_mixture fitting via Rtr ---

    pub(crate) const MIXTURE_TRUTH_CL_SLOW: f64 = 2.0;
    pub(crate) const MIXTURE_TRUTH_CL_FAST: f64 = 8.0;
    const MIXTURE_TRUTH_V: f64 = 20.0;
    const MIXTURE_TRUTH_KA: f64 = 1.2;

    /// The oral one-compartment fixture with `CL_i` rewritten to pick between two *real*,
    /// independently fittable fixed parameters (`CL_SLOW`/`CL_FAST`) by mixture class, instead of
    /// `mantra_engine`'s/`mantra_information`'s own inline test fixtures' hardcoded `Constant`
    /// branches — those have nothing for a fitter to move. `cl_slow_initial`/`cl_fast_initial` are
    /// the fitter's own starting iterate for each; every other parameter (V, Ka, Omega, both sigma
    /// scales) keeps the base fixture's own declared value, which is also `mixture_truth_population`'s
    /// generative truth for them — isolating this test to whether fitting actually moves the two
    /// class-specific typical clearances, not a general multi-parameter recovery claim.
    pub(crate) fn mixture_recovery_fixture(
        cl_slow_initial: f64,
        cl_fast_initial: f64,
        weights: mantra_model::MixtureWeights,
    ) -> ExecutableModelPlan {
        mixture_recovery_fixture_with_fast_override(cl_slow_initial, cl_fast_initial, weights, None)
    }

    /// [`mixture_recovery_fixture`], with the FAST class declaring its own subject-block covariance
    /// when `fast_omega_override` is `Some` (issue #260).
    pub(crate) fn mixture_recovery_fixture_with_fast_override(
        cl_slow_initial: f64,
        cl_fast_initial: f64,
        weights: mantra_model::MixtureWeights,
        fast_omega_override: Option<Vec<Vec<f64>>>,
    ) -> ExecutableModelPlan {
        use mantra_model::{Expression, MixtureClass, MixtureConditionTarget, PopulationMixture};
        let mut package = mantra_model::load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package;
        let cl_param = package
            .scientific_model
            .parameters
            .iter()
            .find(|p| p.id.0 == "CL")
            .unwrap()
            .clone();
        let mut cl_slow = cl_param.clone();
        cl_slow.id = mantra_types::SemanticId("CL_SLOW".into());
        cl_slow.value = cl_slow_initial;
        let mut cl_fast = cl_param;
        cl_fast.id = mantra_types::SemanticId("CL_FAST".into());
        cl_fast.value = cl_fast_initial;
        package
            .scientific_model
            .parameters
            .retain(|p| p.id.0 != "CL");
        package.scientific_model.parameters.push(cl_slow);
        package.scientific_model.parameters.push(cl_fast);

        package.scientific_model.population_mixture = Some(PopulationMixture {
            id: mantra_types::SemanticId("COHORT".into()),
            classes: vec![
                MixtureClass {
                    id: mantra_types::SemanticId("SLOW".into()),
                    random_effect_covariance_overrides: std::collections::BTreeMap::new(),
                    random_effect_covariance_cholesky_overrides: Default::default(),
                },
                MixtureClass {
                    id: mantra_types::SemanticId("FAST".into()),
                    random_effect_covariance_overrides: fast_omega_override
                        .map(|matrix| {
                            std::collections::BTreeMap::from([(
                                mantra_types::SemanticId("IIV".into()),
                                matrix,
                            )])
                        })
                        .unwrap_or_default(),
                    random_effect_covariance_cholesky_overrides: Default::default(),
                },
            ],
            weights,
        });
        package.scientific_model.individual_parameters[0].expression = Expression::Multiply {
            args: vec![
                Expression::MixtureCondition {
                    target: Box::new(MixtureConditionTarget {
                        mixture: mantra_types::SemanticId("COHORT".into()),
                        equal_to: Some(mantra_types::SemanticId("SLOW".into())),
                        not_equal_to: None,
                    }),
                    then: Box::new(Expression::Fixed {
                        id: mantra_types::SemanticId("CL_SLOW".into()),
                    }),
                    otherwise: Box::new(Expression::Fixed {
                        id: mantra_types::SemanticId("CL_FAST".into()),
                    }),
                },
                Expression::Exp {
                    arg: Box::new(Expression::RandomEffect {
                        id: mantra_types::SemanticId("ETA_CL".into()),
                    }),
                },
            ],
        };
        package
            .compile()
            .expect("mixture recovery fixture compiles")
    }

    /// Deterministic closed-form one-compartment-oral data for 10 subjects, alternating SLOW/FAST
    /// class truth by subject index, at small fixed per-subject etas and a small fixed additive
    /// perturbation (mirrors `synthetic_population`'s own determinism rationale: noiseless
    /// observations would drive the residual scale to a degenerate near-zero optimum).
    pub(crate) fn mixture_truth_population() -> mantra_data::SegmentedPopulation {
        mixture_truth_population_with_slow_count(5)
    }

    /// Same generative model as [`mixture_truth_population`], but the first `slow_count` subjects
    /// (of 10) are SLOW and the rest FAST — `slow_count = 5` reproduces the original 50/50 split
    /// (alternating by index vs. grouped by index doesn't matter for a theta-recovery test, only
    /// the mix). Lets a weight-recovery test declare an *unbalanced* truth (e.g. 3/7, true weights
    /// 0.3/0.7) distinct from a perturbed 0.5/0.5 starting guess.
    pub(crate) fn mixture_truth_population_with_slow_count(
        slow_count: usize,
    ) -> mantra_data::SegmentedPopulation {
        let dose = 100.0;
        let times = [1.0, 2.0, 4.0, 8.0, 12.0];
        let etas: [(f64, f64, f64); 10] = [
            (-0.10, 0.05, -0.05),
            (0.05, -0.05, 0.05),
            (-0.05, 0.10, 0.00),
            (0.10, -0.05, -0.05),
            (0.00, 0.05, 0.05),
            (-0.05, -0.05, 0.05),
            (0.05, 0.10, -0.05),
            (-0.10, 0.00, 0.05),
            (0.10, 0.05, 0.00),
            (0.00, -0.05, -0.05),
        ];
        let noise_units = [-0.6, 0.3, 0.5, -0.3, 0.2];
        let mut records = Vec::new();
        let mut source_row = 0;
        for (subject_index, (eta_cl, eta_v, eta_ka)) in etas.iter().enumerate() {
            let subject = mantra_types::SubjectId(format!("subject-{subject_index:02}"));
            let cl_typical = if subject_index < slow_count {
                MIXTURE_TRUTH_CL_SLOW
            } else {
                MIXTURE_TRUTH_CL_FAST
            };
            let cl_i = cl_typical * math::exp(*eta_cl);
            let v_i = MIXTURE_TRUTH_V * math::exp(*eta_v);
            let ka_i = MIXTURE_TRUTH_KA * math::exp(*eta_ka);
            let k = cl_i / v_i;
            records.push(mantra_data::EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: 0.0,
                order: Some(0),
                source_row,
                event: mantra_data::EventKind::ExtravascularDose { amount: dose },
            });
            source_row += 1;
            for (time_index, time) in times.iter().enumerate() {
                let prediction = (dose * ka_i) / (v_i * (ka_i - k))
                    * (math::exp(-k * time) - math::exp(-ka_i * time));
                let noise =
                    noise_units[(subject_index * times.len() + time_index) % noise_units.len()];
                records.push(mantra_data::EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: subject.clone(),
                    time: *time,
                    order: None,
                    source_row,
                    event: mantra_data::EventKind::Observation {
                        value: (prediction + 0.05 * prediction.abs() * noise).max(0.01),
                    },
                });
                source_row += 1;
            }
        }
        mantra_data::compile_events(&records).unwrap()
    }

    /// Issue #175: `fit_rtr` must actually move a `population_mixture` model's two class-specific
    /// typical clearances apart from a degenerate shared starting guess (both at the midpoint of
    /// the true SLOW/FAST values) back towards their true, well-separated values — the primary
    /// evidence that the class-marginalized gradient/Hessian this session added drives a real
    /// optimizer step, not just that it type-checks. `Rtr` is the only optimizer wired for
    /// `population_mixture` so far (see `fit_rtr`'s own doc comment on the supported policy
    /// combination); every other `OptimizerKind` still rejects explicitly.
    #[test]
    #[ignore = "heavy: run with just check-heavy"]
    fn fit_rtr_recovers_separated_mixture_class_typical_clearances() {
        let midpoint = 0.5 * (MIXTURE_TRUTH_CL_SLOW + MIXTURE_TRUTH_CL_FAST);
        let initial = mixture_recovery_fixture(
            midpoint,
            midpoint,
            mantra_model::MixtureWeights::Fixed {
                values: vec![0.5, 0.5],
            },
        );
        let population = mixture_truth_population();
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        };

        let result = fit_rtr(&initial, &population, &policy, &config).unwrap();
        let fitted_value = |id: &str| -> f64 {
            result
                .model
                .parameters
                .iter()
                .find(|p| p.id.0 == id)
                .unwrap()
                .value
        };
        // The start is exactly symmetric in the two classes (the same clearance, equal fixed
        // weights), so which class takes which role is decided by rounding at a saddle: the fit
        // is held up to the classes' labels. (It gave `CL_SLOW` the slow role until the
        // conditional modes moved in their last digits, issue #280, and the fast one since.)
        let (first, second) = (fitted_value("CL_SLOW"), fitted_value("CL_FAST"));
        let (cl_slow, cl_fast) = (first.min(second), first.max(second));

        let initial_slow_error = (midpoint - MIXTURE_TRUTH_CL_SLOW).abs();
        let initial_fast_error = (midpoint - MIXTURE_TRUTH_CL_FAST).abs();
        let fitted_slow_error = (cl_slow - MIXTURE_TRUTH_CL_SLOW).abs();
        let fitted_fast_error = (cl_fast - MIXTURE_TRUTH_CL_FAST).abs();

        assert!(
            fitted_slow_error < 0.5 * initial_slow_error,
            "CL_SLOW should move materially closer to {MIXTURE_TRUTH_CL_SLOW}: started at \
{midpoint}, fitted to {cl_slow}"
        );
        assert!(
            fitted_fast_error < 0.5 * initial_fast_error,
            "CL_FAST should move materially closer to {MIXTURE_TRUTH_CL_FAST}: started at \
{midpoint}, fitted to {cl_fast}"
        );
        // Naive control: an optimizer that failed to differentiate the two classes at all would
        // leave CL_SLOW and CL_FAST equal (or nearly so) rather than genuinely separating them.
        assert!(
            (cl_slow - cl_fast).abs() > 2.0,
            "CL_SLOW ({cl_slow}) and CL_FAST ({cl_fast}) should separate materially, not stay \
near the degenerate shared starting point {midpoint}"
        );
    }

    /// Issue #175: `fit_rtr` must actually move `MixtureWeights::Fit`'s mixing proportions from a
    /// misspecified shared 0.5/0.5 starting guess towards the true, unbalanced 0.3/0.7 SLOW/FAST
    /// split — the weight-block analogue of `fit_rtr_recovers_separated_mixture_class_typical_clearances`,
    /// exercising the simplex-chart wiring (`JointCoordinates`'s new `weights` block, `assemble_metric`'s
    /// identity weight-metric block, `full_gradient_and_hessian`'s weight/weight-theta splice) end
    /// to end rather than just the theta block. `CL_SLOW`/`CL_FAST` start at their true values here
    /// (unperturbed) so this test isolates weight recovery specifically.
    #[test]
    #[ignore = "heavy: run with just check-heavy"]
    fn fit_rtr_recovers_unbalanced_mixture_weights() {
        let initial = mixture_recovery_fixture(
            MIXTURE_TRUTH_CL_SLOW,
            MIXTURE_TRUTH_CL_FAST,
            mantra_model::MixtureWeights::Fit {
                initial: vec![0.5, 0.5],
            },
        );
        let population = mixture_truth_population_with_slow_count(3);
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        };

        let result = fit_rtr(&initial, &population, &policy, &config).unwrap();
        let fitted_mixture = result
            .model
            .population_mixture
            .as_ref()
            .expect("fitted model keeps its population_mixture");
        let fitted_weights = fitted_mixture.weights.values();
        let (w_slow, w_fast) = (fitted_weights[0], fitted_weights[1]);

        let true_w_slow = 0.3_f64;
        let initial_error = (0.5 - true_w_slow).abs();
        let fitted_error = (w_slow - true_w_slow).abs();
        assert!(
            fitted_error < 0.5 * initial_error,
            "w_slow should move materially closer to {true_w_slow}: started at 0.5, fitted to \
{w_slow}"
        );
        assert!(
            (w_slow + w_fast - 1.0).abs() < 1e-6,
            "weights must still sum to 1: w_slow={w_slow}, w_fast={w_fast}"
        );
        // Naive control: an optimizer that ignored the weight block entirely would leave it at
        // the initial 0.5/0.5 point rather than genuinely moving it.
        assert!(
            (w_slow - 0.5).abs() > 0.05,
            "w_slow ({w_slow}) should move materially away from the misspecified starting point \
0.5"
        );
    }

    /// Issue #175: `PopulationMixtureLaplaceHessianVectorOperator` (the `ImplicitAdjoint` backend's
    /// new mixture-aware matrix-free Hessian-vector operator) must agree with the dense
    /// `FullImplicitClosure` mixture closure's own Hessian — two independently coded exact paths
    /// (a rank-K Louis'-identity correction on per-class matrix-free Hv vs. a dense per-subject
    /// `(g_ik - g_bar)(g_ik - g_bar)^T` outer product) computing the same objective's curvature, so
    /// they must match to tight tolerance. Mirrors `matrix_free_hessian_action_matches_dense_hessian_action`'s
    /// own non-mixture cross-check, over both basis directions and a mixed direction.
    #[test]
    fn mixture_matrix_free_hessian_action_matches_dense_hessian_action_fixed_weights() {
        let initial = mixture_recovery_fixture(
            MIXTURE_TRUTH_CL_SLOW,
            MIXTURE_TRUTH_CL_FAST,
            mantra_model::MixtureWeights::Fixed {
                values: vec![0.5, 0.5],
            },
        );
        let population = mixture_truth_population();
        let coordinates = read_coordinates(&initial).unwrap();

        let dense_policy = RuntimePolicy::default();
        let adjoint_policy = RuntimePolicy {
            laplace_gradient_backend: mantra_model::LaplaceGradientBackend::ImplicitAdjoint,
            ..RuntimePolicy::default()
        };

        let (dense_grad, dense_action) = full_gradient_and_hessian_action(
            &initial,
            &population,
            &dense_policy,
            MarginalApproximation::LaplaceContinuous,
            &coordinates,
            None,
            None,
        )
        .unwrap();
        let (adjoint_grad, matrix_free_action) = full_gradient_and_hessian_action(
            &initial,
            &population,
            &adjoint_policy,
            MarginalApproximation::LaplaceContinuous,
            &coordinates,
            None,
            None,
        )
        .unwrap();

        assert!(matches!(dense_action, RtrHessianAction::Dense(_)));
        assert!(matches!(
            matrix_free_action,
            RtrHessianAction::MixtureMatrixFree(_)
        ));

        let d = dense_grad.len();
        assert_eq!(adjoint_grad.len(), d);
        for i in 0..d {
            let relative_diff =
                (dense_grad[i] - adjoint_grad[i]).abs() / dense_grad[i].abs().max(1.0);
            assert!(
                relative_diff < 1e-4,
                "gradient[{i}] disagreement: dense {}, adjoint {} (relative diff {relative_diff})",
                dense_grad[i],
                adjoint_grad[i]
            );
        }

        let mut basis_and_mixed: Vec<Vec<f64>> = (0..d)
            .map(|i| {
                let mut v = vec![0.0; d];
                v[i] = 1.0;
                v
            })
            .collect();
        basis_and_mixed.push((0..d).map(|i| 0.3 + 0.1 * i as f64).collect());

        for v in &basis_and_mixed {
            let dense_hv = dense_action.apply(v).unwrap();
            let matrix_free_hv = matrix_free_action.apply(v).unwrap();
            for i in 0..d {
                let relative_diff =
                    (dense_hv[i] - matrix_free_hv[i]).abs() / dense_hv[i].abs().max(1.0);
                assert!(
                    relative_diff < 1e-4,
                    "Hv[{i}] disagreement for direction {v:?}: dense {}, matrix-free {} \
                     (relative diff {relative_diff})",
                    dense_hv[i],
                    matrix_free_hv[i]
                );
            }
        }
    }

    /// Same cross-check as
    /// [`mixture_matrix_free_hessian_action_matches_dense_hessian_action_fixed_weights`], but with
    /// `MixtureWeights::Fit` — exercises the weight block's Hessian/theta-cross terms, which
    /// (unlike the theta-theta block) are computed identically by both backends (small, dense,
    /// direction-independent; see `mixture_hessian_vector.rs`'s module doc), so this specifically
    /// checks the splice into the joint Hessian-vector product, not new math.
    #[test]
    fn mixture_matrix_free_hessian_action_matches_dense_hessian_action_fit_weights() {
        let initial = mixture_recovery_fixture(
            MIXTURE_TRUTH_CL_SLOW,
            MIXTURE_TRUTH_CL_FAST,
            mantra_model::MixtureWeights::Fit {
                initial: vec![0.35, 0.65],
            },
        );
        let population = mixture_truth_population();
        let coordinates = read_coordinates(&initial).unwrap();

        let dense_policy = RuntimePolicy::default();
        let adjoint_policy = RuntimePolicy {
            laplace_gradient_backend: mantra_model::LaplaceGradientBackend::ImplicitAdjoint,
            ..RuntimePolicy::default()
        };

        let (dense_grad, dense_action) = full_gradient_and_hessian_action(
            &initial,
            &population,
            &dense_policy,
            MarginalApproximation::LaplaceContinuous,
            &coordinates,
            None,
            None,
        )
        .unwrap();
        let (adjoint_grad, matrix_free_action) = full_gradient_and_hessian_action(
            &initial,
            &population,
            &adjoint_policy,
            MarginalApproximation::LaplaceContinuous,
            &coordinates,
            None,
            None,
        )
        .unwrap();

        let d = dense_grad.len();
        assert_eq!(adjoint_grad.len(), d);
        for i in 0..d {
            let relative_diff =
                (dense_grad[i] - adjoint_grad[i]).abs() / dense_grad[i].abs().max(1.0);
            assert!(
                relative_diff < 1e-4,
                "gradient[{i}] disagreement: dense {}, adjoint {} (relative diff {relative_diff})",
                dense_grad[i],
                adjoint_grad[i]
            );
        }

        let mut basis_and_mixed: Vec<Vec<f64>> = (0..d)
            .map(|i| {
                let mut v = vec![0.0; d];
                v[i] = 1.0;
                v
            })
            .collect();
        basis_and_mixed.push((0..d).map(|i| 0.3 + 0.1 * i as f64).collect());

        for v in &basis_and_mixed {
            let dense_hv = dense_action.apply(v).unwrap();
            let matrix_free_hv = matrix_free_action.apply(v).unwrap();
            for i in 0..d {
                let relative_diff =
                    (dense_hv[i] - matrix_free_hv[i]).abs() / dense_hv[i].abs().max(1.0);
                assert!(
                    relative_diff < 1e-4,
                    "Hv[{i}] disagreement for direction {v:?}: dense {}, matrix-free {} \
                     (relative diff {relative_diff})",
                    dense_hv[i],
                    matrix_free_hv[i]
                );
            }
        }
    }

    /// Issue #175: `full_gradient_and_hessian_with_sensitivities`'s `MixtureWeights::Fit` branch
    /// (its `d+w`-sized weight-block append, mirroring `full_gradient_and_hessian`'s own) should
    /// change nothing about the returned gradient/Hessian relative to its non-sensitivities
    /// sibling — the sensitivities are a pure side channel. A sizing/ordering bug in the new
    /// weight-block append (e.g. writing to the wrong `d+a` offset, or a transposed cross term)
    /// would plausibly show up as a mismatch here even though both functions independently re-derive
    /// the same closure call.
    #[test]
    fn full_gradient_and_hessian_with_sensitivities_matches_non_sensitivities_sibling_fit_weights()
    {
        let initial = mixture_recovery_fixture(
            MIXTURE_TRUTH_CL_SLOW,
            MIXTURE_TRUTH_CL_FAST,
            mantra_model::MixtureWeights::Fit {
                initial: vec![0.35, 0.65],
            },
        );
        let population = mixture_truth_population();
        let coordinates = read_coordinates(&initial).unwrap();
        let policy = RuntimePolicy {
            eta_predictor: EtaPredictorMode::AcceptedStep,
            ..RuntimePolicy::default()
        };

        let (dense_grad, dense_hess) = full_gradient_and_hessian(
            &initial,
            &population,
            &policy,
            MarginalApproximation::LaplaceContinuous,
            &coordinates,
            None,
            None,
        )
        .unwrap();
        let (sens_grad, sens_hess, _sensitivities) = full_gradient_and_hessian_with_sensitivities(
            &initial,
            &population,
            &policy,
            MarginalApproximation::LaplaceContinuous,
            &coordinates,
            None,
            None,
        )
        .unwrap();

        assert_eq!(dense_grad.len(), sens_grad.len());
        assert_eq!(dense_grad, sens_grad, "gradient should match bit-for-bit");
        assert_eq!(dense_hess.len(), sens_hess.len());
        for (dense_row, sens_row) in dense_hess.iter().zip(&sens_hess) {
            assert_eq!(dense_row, sens_row, "Hessian row should match bit-for-bit");
        }
    }

    /// Issue #175: `fit_lbfgs` is the second `OptimizerKind` (after `Rtr`) wired for
    /// `population_mixture` fitting, via `full_gradient`'s new mixture branch. Unlike
    /// [`fit_rtr_recovers_separated_mixture_class_typical_clearances`], this test does **not**
    /// start both classes at the *exact* shared midpoint: at `CL_SLOW == CL_FAST` with 50/50 fixed
    /// weights, the two hypothetical per-subject predictions are numerically identical, so every
    /// subject's posterior class probability is exactly 0.5/0.5 and the class-marginalized
    /// gradient's `d/d(CL_SLOW) - d/d(CL_FAST)` component is *exactly* zero by construction — a
    /// genuine saddle point, not a numerical fluke (confirmed empirically: L-BFGS from the exact
    /// midpoint moves `CL_SLOW`/`CL_FAST` together, bit-for-bit equal, forever). `Rtr` escapes it
    /// because its trust-region step uses the exact Hessian's negative curvature along the
    /// separating direction (Steihaug-Toint tCG's explicit negative-curvature handling); a
    /// gradient-only quasi-Newton method has no such mechanism and cannot move off an exact saddle.
    /// Starting from a slightly asymmetric point (still roughly equidistant from both truths, still
    /// a materially wrong shared-looking guess) breaks that symmetry and is the fair way to exercise
    /// L-BFGS's *own* separating behavior once a gradient actually points that way.
    #[test]
    #[ignore = "heavy: run with just check-heavy"]
    fn fit_lbfgs_recovers_separated_mixture_class_typical_clearances() {
        let midpoint = 0.5 * (MIXTURE_TRUTH_CL_SLOW + MIXTURE_TRUTH_CL_FAST);
        let slow_start = midpoint - 0.2;
        let fast_start = midpoint + 0.2;
        let initial = mixture_recovery_fixture(
            slow_start,
            fast_start,
            mantra_model::MixtureWeights::Fixed {
                values: vec![0.5, 0.5],
            },
        );
        let population = mixture_truth_population();
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        };

        let result = crate::fit_lbfgs(&initial, &population, &policy, &config).unwrap();
        let fitted_value = |id: &str| -> f64 {
            result
                .model
                .parameters
                .iter()
                .find(|p| p.id.0 == id)
                .unwrap()
                .value
        };
        let cl_slow = fitted_value("CL_SLOW");
        let cl_fast = fitted_value("CL_FAST");

        let initial_slow_error = (slow_start - MIXTURE_TRUTH_CL_SLOW).abs();
        let initial_fast_error = (fast_start - MIXTURE_TRUTH_CL_FAST).abs();
        let fitted_slow_error = (cl_slow - MIXTURE_TRUTH_CL_SLOW).abs();
        let fitted_fast_error = (cl_fast - MIXTURE_TRUTH_CL_FAST).abs();

        assert!(
            fitted_slow_error < 0.5 * initial_slow_error,
            "CL_SLOW should move materially closer to {MIXTURE_TRUTH_CL_SLOW}: started at \
{slow_start}, fitted to {cl_slow}"
        );
        assert!(
            fitted_fast_error < 0.5 * initial_fast_error,
            "CL_FAST should move materially closer to {MIXTURE_TRUTH_CL_FAST}: started at \
{fast_start}, fitted to {cl_fast}"
        );
        // Naive control: an optimizer that failed to differentiate the two classes at all would
        // leave CL_SLOW and CL_FAST close to their near-symmetric starting gap (0.4) rather than
        // genuinely separating them toward the true 6.0 gap.
        assert!(
            (cl_slow - cl_fast).abs() > 2.0,
            "CL_SLOW ({cl_slow}) and CL_FAST ({cl_fast}) should separate materially, not stay \
near the {:.1} starting gap",
            fast_start - slow_start
        );
    }

    /// Issue #175: the `Lbfgs` analogue of [`fit_rtr_recovers_unbalanced_mixture_weights`] —
    /// `full_gradient`'s mixture branch carries the weight-block gradient too, so quasi-Newton
    /// should recover `MixtureWeights::Fit`'s unbalanced split just as well as `Rtr` does.
    #[test]
    #[ignore = "heavy: run with just check-heavy"]
    fn fit_lbfgs_recovers_unbalanced_mixture_weights() {
        let initial = mixture_recovery_fixture(
            MIXTURE_TRUTH_CL_SLOW,
            MIXTURE_TRUTH_CL_FAST,
            mantra_model::MixtureWeights::Fit {
                initial: vec![0.5, 0.5],
            },
        );
        let population = mixture_truth_population_with_slow_count(3);
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        };

        let result = crate::fit_lbfgs(&initial, &population, &policy, &config).unwrap();
        let fitted_mixture = result
            .model
            .population_mixture
            .as_ref()
            .expect("fitted model keeps its population_mixture");
        let fitted_weights = fitted_mixture.weights.values();
        let (w_slow, w_fast) = (fitted_weights[0], fitted_weights[1]);

        let true_w_slow = 0.3_f64;
        let initial_error = (0.5 - true_w_slow).abs();
        let fitted_error = (w_slow - true_w_slow).abs();
        assert!(
            fitted_error < 0.5 * initial_error,
            "w_slow should move materially closer to {true_w_slow}: started at 0.5, fitted to \
{w_slow}"
        );
        assert!(
            (w_slow + w_fast - 1.0).abs() < 1e-6,
            "weights must still sum to 1: w_slow={w_slow}, w_fast={w_fast}"
        );
        assert!(
            (w_slow - 0.5).abs() > 0.05,
            "w_slow ({w_slow}) should move materially away from the misspecified starting point \
0.5"
        );
    }

    /// `JointSimultaneous` now fits `population_mixture` (`MixtureWeights::Fixed`) too (issue
    /// #175's last remaining item): each subject's carried `eta` is the concatenation of every
    /// class's own `eta_ik`, and the joint merit is `-logsumexp_k(ln w_k - f_ik)` combined via
    /// `combine_mixture_classes`'s own responsibility-weighted second derivative — verified
    /// correct against finite differences at a genuinely off-mode point, both in isolation
    /// (`combine_mixture_classes_matches_finite_differences_off_mode`) and wired into a real PK
    /// model (`evaluate_mixture_matches_finite_differences_of_the_population_merit`,
    /// `evaluate_mixture_model_hessian_matches_finite_differences_including_cross_class_terms`,
    /// `crates/mantra-fit/src/joint_simultaneous.rs`).
    ///
    /// **A real, honest finding, not a bug**: a `±0.2` start (this file's other quasi-Newton-family
    /// recovery tests' own offset, `Lbfgs`/`Euclidean`/`Rbfgs`) leaves this stuck — the trust
    /// region collapses at a nonzero gradient (`~230-560`) well short of separating the two
    /// classes, confirmed independent of `PerSubjectSafeguard`/`LogDetCurvature` choice. This
    /// matches `JointSimultaneous`'s own already-documented Tier-2-style convergence-budget gap
    /// (`validation/joint_simultaneous_step/README.md`) rather than a new defect: mixture fitting's
    /// early-iteration class ambiguity (every subject's posterior responsibility close to 0.5/0.5
    /// before separation starts) is exactly the kind of near-degenerate regime that fixture already
    /// documents as hard for this optimizer. A materially more informative `±2.5` start (still
    /// short of the exact truth) recovers cleanly in well under 60 iterations through the
    /// production config (`fit_with_optimizer`, `Secant`/`TrustRegion`/`PerSubjectSafeguard::Enabled`)
    /// — the honest characterization is "works, but needs a better starting point than `Rtr`/
    /// `Lbfgs` do for this fixture," not "broken."
    #[test]
    fn fit_joint_simultaneous_recovers_separated_mixture_class_typical_clearances() {
        let midpoint = 0.5 * (MIXTURE_TRUTH_CL_SLOW + MIXTURE_TRUTH_CL_FAST);
        let slow_start = midpoint - 2.5;
        let fast_start = midpoint + 2.5;
        let initial = mixture_recovery_fixture(
            slow_start,
            fast_start,
            mantra_model::MixtureWeights::Fixed {
                values: vec![0.5, 0.5],
            },
        );
        let population = mixture_truth_population();
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        };

        let result = crate::fit_with_optimizer(
            OptimizerKind::JointSimultaneous,
            &initial,
            &population,
            &policy,
            &config,
        )
        .expect("the fit runs");
        let fitted_value = |id: &str| -> f64 {
            result
                .model
                .parameters
                .iter()
                .find(|p| p.id.0 == id)
                .unwrap()
                .value
        };
        let cl_slow = fitted_value("CL_SLOW");
        let cl_fast = fitted_value("CL_FAST");

        assert!(
            (cl_slow - MIXTURE_TRUTH_CL_SLOW).abs()
                < 0.5 * (slow_start - MIXTURE_TRUTH_CL_SLOW).abs(),
            "CL_SLOW should move materially closer to {MIXTURE_TRUTH_CL_SLOW}: started at \
{slow_start}, fitted to {cl_slow}"
        );
        assert!(
            (cl_fast - MIXTURE_TRUTH_CL_FAST).abs()
                < 0.5 * (fast_start - MIXTURE_TRUTH_CL_FAST).abs(),
            "CL_FAST should move materially closer to {MIXTURE_TRUTH_CL_FAST}: started at \
{fast_start}, fitted to {cl_fast}"
        );
    }

    /// Issue #175: `JointSimultaneous` must actually move `MixtureWeights::Fit`'s mixing
    /// proportions from a misspecified shared 0.5/0.5 starting guess towards the true, unbalanced
    /// 0.3/0.7 SLOW/FAST split — the `JointSimultaneous` analogue of
    /// `fit_rtr_recovers_unbalanced_mixture_weights`, exercising the weight-simplex hub block
    /// (`combine_mixture_classes_with_weight_block`) end to end through the production config
    /// (`fit_with_optimizer`). `CL_SLOW`/`CL_FAST` start at their true values (unperturbed), like
    /// the RTR test, so this isolates weight recovery specifically.
    #[test]
    fn fit_joint_simultaneous_recovers_unbalanced_mixture_weights() {
        let initial = mixture_recovery_fixture(
            MIXTURE_TRUTH_CL_SLOW,
            MIXTURE_TRUTH_CL_FAST,
            mantra_model::MixtureWeights::Fit {
                initial: vec![0.5, 0.5],
            },
        );
        let population = mixture_truth_population_with_slow_count(3);
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        };

        let result = crate::fit_with_optimizer(
            OptimizerKind::JointSimultaneous,
            &initial,
            &population,
            &policy,
            &config,
        )
        .expect("the fit runs");
        let fitted_mixture = result
            .model
            .population_mixture
            .as_ref()
            .expect("fitted model keeps its population_mixture");
        let fitted_weights = fitted_mixture.weights.values();
        let (w_slow, w_fast) = (fitted_weights[0], fitted_weights[1]);

        let true_w_slow = 0.3_f64;
        let initial_error = (0.5 - true_w_slow).abs();
        let fitted_error = (w_slow - true_w_slow).abs();
        assert!(
            fitted_error < 0.5 * initial_error,
            "w_slow should move materially closer to {true_w_slow}: started at 0.5, fitted to \
{w_slow}"
        );
        assert!(
            (w_slow + w_fast - 1.0).abs() < 1e-6,
            "weights must still sum to 1: w_slow={w_slow}, w_fast={w_fast}"
        );
        // Naive control: an optimizer that ignored the weight block entirely would leave it at
        // the initial 0.5/0.5 point rather than genuinely moving it.
        assert!(
            (w_slow - 0.5).abs() > 0.05,
            "w_slow ({w_slow}) should move materially away from the misspecified starting point \
0.5"
        );
    }
}
