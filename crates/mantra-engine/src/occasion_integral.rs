//! A subject's likelihood with some of its random effects fixed and the rest integrated under their
//! own Gaussian law (issue #494, `docs/nonparametric.md` "Occasion effects").
//!
//! The nonparametric stage puts the subject-level effects on a support point `eta_k` and leaves an
//! occasion plan's effects Gaussian. On the plan's single-level form the latent vector is `[eta;
//! kappa]`, `kappa` every occasion's effects one after another, independent of `eta`, and
//!
//! ```text
//! Psi_ik = int p(y_i | eta_k, kappa) N(kappa; 0, P) dkappa
//! ```
//!
//! is integrated over all of `kappa` at once, since what an occasion leaves in the body is read by
//! the next one. The rule is `AdaptiveGaussHermiteContinuous`'s (`agq`): the tensor Gauss-Hermite
//! grid centred at the integrand's mode in `kappa` and scaled by its exact Hessian there, both in the
//! basis where `P` is the identity. It is exact where the records are Gaussian and linear in
//! `kappa`, at any node count. A Hessian with no Cholesky factor fails the point: nothing is damped.

use std::sync::Arc;

use mantra_data::SubjectEvents;
use mantra_model::{
    cholesky, AgqRule, ExecutableModelPlan, OnlineLogSumExp, QuadratureGrid, RuntimePolicy,
};
use mantra_types::{math, MantraError, Result};

use crate::occasion_execution::{newton_mode_search, DenseDampedCholesky, MODE_SEARCH_MERIT};
use crate::prior_whitening::{inverse_from_cholesky, PriorWhitening};
use crate::SubjectModeCarrier;

/// The declared grid over the effects after the first `fixed` ones.
#[derive(Debug, Clone)]
pub struct NestedGrid {
    fixed: usize,
    grid: QuadratureGrid,
    rule: Arc<AgqRule>,
}

/// One node of a subject's grid.
#[derive(Debug, Clone, PartialEq)]
pub struct NestedNode {
    /// The integrated effects in the basis where their covariance is the identity.
    pub whitened: Vec<f64>,
    pub effects: Vec<f64>,
    /// Its share of the integral: the shares sum to one.
    pub weight: f64,
}

/// A subject's integral at one support point.
#[derive(Debug, Clone, PartialEq)]
pub struct NestedLikelihood {
    pub log_likelihood: f64,
    /// Whether the mode search met its tolerance. The grid is the declared one about the point the
    /// search ended at either way.
    pub converged: bool,
}

impl NestedGrid {
    /// `nodes` per integrated effect of `plan`, whose first `fixed` effects are given. Refused above
    /// the policy's points per subject.
    pub fn new(
        plan: &ExecutableModelPlan,
        fixed: usize,
        nodes: usize,
        policy: &RuntimePolicy,
    ) -> Result<Self> {
        let q = plan.eta_dimension();
        if fixed >= q {
            return Err(MantraError::Validation(format!(
                "a nested integral with {fixed} of {q} random effects given has none to integrate"
            )));
        }
        Ok(Self {
            fixed,
            grid: QuadratureGrid::plan(nodes, q - fixed, policy.max_quadrature_points_per_subject)?,
            rule: AgqRule::cached(nodes)?,
        })
    }

    /// The number of effects a point gives.
    pub fn given(&self) -> usize {
        self.fixed
    }

    /// The number of nodes per subject and support point.
    pub fn points(&self) -> usize {
        self.grid.total_points()
    }

    /// The law the effects after the given ones have on their own: refused where they are correlated
    /// with a given one, whose value would then move their law.
    pub(crate) fn whitening(&self, plan: &ExecutableModelPlan) -> Result<PriorWhitening> {
        let rows = &plan.omega_lower()?[self.fixed..];
        if rows
            .iter()
            .any(|row| row[..self.fixed].iter().any(|v| *v != 0.0))
        {
            return Err(MantraError::Unsupported(
                "a nested integral needs its effects independent of the given ones".into(),
            ));
        }
        PriorWhitening::single(rows.iter().map(|row| row[self.fixed..].to_vec()).collect())
    }

    /// The integral for a `plan` bound to `subject`'s covariates, with the leading effects at
    /// `given`. `visit` reads every node, its weight not yet normalized by the integral.
    pub(crate) fn integrate(
        &self,
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        given: &[f64],
        policy: &RuntimePolicy,
        value: &mut crate::kernel_program::SubjectValue<'_>,
        mut visit: impl FnMut(Vec<f64>, Vec<f64>, f64),
    ) -> Result<NestedLikelihood> {
        let solver = policy.generic_ode_solver;
        let whitening = self.whitening(plan)?;
        let m = whitening.dimension();
        let search = whitening.for_search();
        let start = search.cold_start();
        let all = |effects: &[f64]| -> Vec<f64> { given.iter().chain(effects).copied().collect() };
        let outcome = newton_mode_search(
            |u| {
                let effects = search.latent_from(&start, u);
                let found = crate::observation_nll_gradient_hessian_internal(
                    plan,
                    subject,
                    &all(&effects),
                    solver,
                )?;
                Ok(search.conditional_carrier(
                    u,
                    SubjectModeCarrier {
                        gradient: found.gradient[self.fixed..].to_vec(),
                        hessian: found.hessian[self.fixed..]
                            .iter()
                            .map(|row| row[self.fixed..].to_vec())
                            .collect(),
                        ..found
                    },
                ))
            },
            start.coordinates().to_vec(),
            policy.eta_tolerance,
            policy.eta_max_iterations,
            &DenseDampedCholesky,
            MODE_SEARCH_MERIT,
            None,
            &|gradient| search.latent_gradient_norm(gradient),
        )?;
        let mode = search.whitened(&outcome.point);
        let lower = cholesky(&search.whitened_matrix(&outcome.carrier.hessian))?;
        let scale = cholesky(&inverse_from_cholesky(&lower)?)?;
        let log_determinant = whitening.latent_log_determinant(crate::logdet_from_cholesky(&lower));
        let mut sum = OnlineLogSumExp::new(0);
        for point in self.grid.points(Arc::clone(&self.rule)) {
            let z: Vec<f64> = (0..m)
                .map(|i| {
                    let along = scale[i].iter().zip(&point.z).take(i + 1);
                    mode[i] + along.map(|(a, x)| a * x).sum::<f64>()
                })
                .collect();
            let effects = whitening.latent(&z);
            let nll = value.observation_nll(&all(&effects))? + whitening.prior_nll(&z);
            if nll.is_nan() {
                return Err(MantraError::Numerical(format!(
                    "the integrand is not a number at node {} {:?}",
                    point.ordinal, point.index
                )));
            }
            let term = point.ln_weight + point.x_norm_sq - nll;
            sum.push(term, &[]);
            visit(z, effects, term);
        }
        let half_width = 0.5 * m as f64 * math::ln(2.0 * std::f64::consts::PI);
        Ok(NestedLikelihood {
            log_likelihood: sum.log_sum_exp() + half_width - 0.5 * log_determinant,
            converged: outcome.converged,
        })
    }

    /// `subject`'s nodes with the leading effects at `given`, whose weights sum to one. A node whose
    /// weight is zero to rounding beside the others' is left out.
    pub fn nodes(
        &self,
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        given: &[f64],
        policy: &RuntimePolicy,
    ) -> Result<Vec<NestedNode>> {
        let bound = crate::covariates::bind_subject_covariates(plan, subject)?;
        let plan = bound.as_ref().unwrap_or(plan);
        let mut value = crate::kernel_program::SubjectValue::of_bound_plan(
            plan,
            subject,
            policy.generic_ode_solver,
        );
        let mut nodes = Vec::with_capacity(self.points());
        self.integrate(
            plan,
            subject,
            given,
            policy,
            &mut value,
            |z, effects, term| {
                nodes.push(NestedNode {
                    whitened: z,
                    effects,
                    weight: term,
                });
            },
        )?;
        let top = nodes
            .iter()
            .map(|n| n.weight)
            .fold(f64::NEG_INFINITY, f64::max);
        nodes
            .iter_mut()
            .for_each(|node| node.weight = math::exp(node.weight - top));
        nodes.retain(|node| node.weight > f64::EPSILON);
        let total: f64 = nodes.iter().map(|node| node.weight).sum();
        nodes.iter_mut().for_each(|node| node.weight /= total);
        Ok(nodes)
    }
}
