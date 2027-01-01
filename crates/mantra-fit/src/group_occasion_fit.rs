//! Group+occasion/period trust-region Newton fitter (issue #81 axis 1 item C, phase C-vi).
//!
//! **Reached through [`crate::any_fit::fit_any`]** (issue #185): `rtr` on a plan with one tree of
//! group tiers and an occasion-level block (`mantra fit`).
//!
//! **Nested group tiers (issue #512).** `Sigma_group` is one block per tier. The Laplace block is a
//! top-level unit, whose hub holds the effects of every group of every tier below it; with one tier
//! that is the group itself, with the bits it had.
//!
//! **Other optimizers (issue #314).** `fit_group_occasion` runs the same problem under any optimizer the
//! catalog lists for this structure: a line-search optimizer through
//! `structured_line_search.rs`, with this fitter's metric where it reads one (the dense expected information, `geometric_uncertainty_group_occasion::group_occasion_fit_metric_values`), and a
//! population search's polish or best-candidate report (`global_search::structured`). The result
//! is this fitter's own, its `optimizer` naming the optimizer.
//!
//! **Method, declared.** A Riemannian trust-region Newton method on the product chart
//! `[fixed_log; omega_log_cholesky; pi_log_cholesky; rho_log_cholesky?; sigma_group_log_cholesky;
//! residual_log]`, accepting every step against the exact `LaplaceContinuous` population objective
//! under the group-hub joint-Laplace latent treatment when the group hub's own members are
//! themselves occasion/period-block subjects
//! (`mantra_information::population_group_occasion_laplace_nll_closure`). `fit_rtr`'s
//! Steihaug-Toint solver, curvature-disagreement fallback, and radius rule are reused unchanged —
//! identical machinery to `group_fit.rs`, just built on the wider closure phase C-iv computes.
//!
//! **Metric: identity**, mirroring `group_fit.rs`'s own scope decision and reasoning exactly (an
//! absent preconditioner changes the convergence path, never the fitted point, since acceptance
//! always uses the exact objective). A declared expected-information metric for this combined
//! case is deferred, exactly as it originally was for the group-only case before phase 4b-ii-D
//! built one — a legitimate follow-up, not attempted here.
//!
//! **Warm-start caching**, mirroring `group_fit.rs`'s own phase 4b-ii-F fix: a master
//! `GroupOccasionModeCache` seeds every group's mode search from its last *accepted* value.
//!
//! **Model Hessian and stopping (issue #231).** The closure's Hessian is the conditional term's
//! alone; the curvature of the `0.5 log det` term is carried by a symmetric-rank-one secant
//! estimate built from the change of the log-determinant gradient over accepted steps
//! (`trust_region::LatentClosureProblem`), the same treatment `occasion_fit.rs` uses. Without it
//! the model had the wrong sign in the variance directions, the radius stayed near `1e-3`, and
//! the fit crept for hundreds of iterations until a relative plateau rule stopped it two orders
//! of magnitude above the gradient tolerance. The fit now stops on the rule every trust-region
//! fitter shares (`rtr_plateau_converged`: an absolute objective change, a tiny step, a bounded
//! gradient). `validation/optimizer_consolidation/README.md` has the measurements.

use mantra_data::SegmentedPopulation;
use mantra_engine::group_occasion_execution::GroupOccasionModeCache;
use mantra_information::{
    population_group_occasion_laplace_nll_closure, GroupOccasionPopulationClosure,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

use crate::structured_line_search::StructuredDriver;
use crate::trust_region::{ClosureDerivatives, LatentClosure, LatentClosureProblem};
use crate::{
    apply_coordinates, read_coordinates, FitConfig, FitIteration, JointCoordinates, OptimizerKind,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupOccasionFitConfig {
    pub fit: FitConfig,
    pub logdet_step: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupOccasionFitResult {
    pub optimizer: String,
    pub metric: String,
    pub model: ScientificModel,
    pub objective: f64,
    pub converged: bool,
    pub iterations: Vec<FitIteration>,
    pub boundary_diagnostics: Vec<String>,
    pub group_count: usize,
    /// Every group's own joint mode, Laplace NLL, convergence status, and arrow-derived posterior
    /// variance at the final accepted point — computed as part of the fit's own objective/
    /// gradient loop, so surfacing it here is free, mirroring `GroupFitResult::group_closures`.
    pub group_closures: Vec<mantra_information::GroupOccasionLaplaceClosure>,
    /// Populated by an uncertainty orchestration layer, mirroring
    /// `GroupFitResult::uncertainty` (issue #81 axis 1 item C, phase C-xi) — `mantra
    /// fit` adds this (`crate::any_fit::estimate_uncertainty_for`) by calling
    /// [`crate::group_occasion_uncertainty::estimate_group_occasion_parameter_uncertainty`]
    /// unless `--no-uncertainty` is passed. `None` on a fit result that has not yet had
    /// uncertainty estimated against it (`#[serde(default)]` keeps older bundled
    /// `GroupOccasionFitResult` JSON deserializing).
    #[serde(default)]
    pub uncertainty:
        Option<crate::group_occasion_uncertainty::GroupOccasionParameterUncertaintyReport>,
    /// Why the fit has no uncertainty report where one was requested: the named error its
    /// uncertainty step ended in, the fit kept beside it (issue #323). Absent where the report was
    /// made or none was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_unavailable: Option<String>,
    /// Why the fit has no uncertainty report because there is none to make: the fit estimated
    /// no coordinate (every parameter held), so it is one evaluation (issue #382). Not a failure:
    /// never counted as one, and the default uncertainty step is not run. Absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_not_applicable: Option<String>,
    /// The declared stopping and step-acceptance rules this fit ran under (issue #263); omitted
    /// when they were every fitter's own, so a default fit's result is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopping_policy: Option<crate::StoppingPolicy>,
    /// Which parameters and random-effect groups this fit held at their declared value (issue #199,
    /// read under issue #325), reconstructed from the fitted plan's own held annotations; `None`
    /// for a fit that held nothing, so such a result is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<mantra_model::held::HeldParameterRequest>,
    /// The audit of every group's conditional Hessian at the fitted point (issue #271): the
    /// blocks whose Hessian is nearly singular against the random-effect prior, or not positive
    /// definite, where the Laplace term is unreliable, and the blocks that could not be audited.
    /// Omitted when every evaluated block was audited and none was flagged, so such a fit's
    /// result is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_hessian_audit: Option<crate::ConditionalHessianAudit>,
    /// What the closures this fit evaluated said of their blocks on the way to the fitted point
    /// (issue #276): each group whose latent Hessian was damped, or whose mode search stopped
    /// short, in an evaluation the fit used, a refused trial included. Omitted when none was, so
    /// such a fit's result is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<crate::BlockEvaluationReport>,
    /// The declared population prior the fit minimized with (issue #202); `objective` is then
    /// the closure's likelihood plus the prior. Omitted for every fit without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_prior: Option<Box<crate::population_prior::PopulationPriorRecord>>,
    /// The closure evaluations the fit asked for: the start and every trial (issue #315).
    #[serde(default)]
    pub closure_evaluations: usize,
    /// The fit ended at the objective's resolution (issue #34); omitted when it did not.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stopped_at_noise_floor: bool,
    /// The population search this fit is the result of (issue #314: `gage`, `cma-es`,
    /// `multistart` on a structured plan); omitted for every other fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_search: Option<Box<crate::global_search::GlobalSearchReport>>,
    /// A penalized fit's record (issues #368 and #494): the objective it minimized,
    /// `lasso(<objective>)`, with the likelihood and the penalty apart; `objective` is then their
    /// total. Omitted for every other fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_lasso: Option<Box<crate::group_lasso::GroupLassoRecord>>,
    /// The objective decomposed over the units at the start, at every accepted point and at the
    /// final point (issue #225). Absent on a result written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_decomposition: Option<Box<crate::objective_trace::FitObjectiveDecomposition>>,
}

pub(crate) struct GroupStructure<'a> {
    pub(crate) population: &'a SegmentedPopulation,
    pub(crate) policy: &'a RuntimePolicy,
    pub(crate) logdet_step: f64,
    /// The fit's chart; only its layout is read, which no step changes.
    pub(crate) chart: &'a JointCoordinates,
}

impl LatentClosure for GroupStructure<'_> {
    type Cache = GroupOccasionModeCache;
    type Closure = GroupOccasionPopulationClosure;

    fn block_kind(&self) -> crate::BlockKind {
        crate::BlockKind::GroupWithOccasions
    }
    fn unit_searches(closure: &Self::Closure) -> Vec<crate::structured_two_start::UnitSearch> {
        closure
            .group_closures
            .iter()
            .map(|unit| crate::structured_two_start::UnitSearch {
                label: unit.group_label.clone(),
                class: None,
                joint_objective: unit.conditional_nll,
                term: unit.laplace_nll,
                converged: unit.converged,
            })
            .collect()
    }
    fn kept_cache(
        warm: &Self::Closure,
        cold: &Self::Closure,
        kept: &std::collections::BTreeSet<(String, Option<String>)>,
    ) -> Self::Cache {
        let mut cache = Self::Cache::default();
        warm.record_modes(&mut cache);
        for unit in &cold.group_closures {
            if kept.contains(&(unit.group_label.clone(), None)) {
                cache.record(unit.group_label.clone(), unit.mode.clone());
            }
        }
        cache
    }
    #[cfg(test)]
    fn uniform_cache(closure: &Self::Closure, value: f64) -> Self::Cache {
        let mut cache = Self::Cache::default();
        for unit in &closure.group_closures {
            cache.record(unit.group_label.clone(), vec![value; unit.mode.len()]);
        }
        cache
    }

    fn units(
        closure: &Self::Closure,
    ) -> Vec<(
        String,
        Option<&mantra_engine::objective_decomposition::SubjectObjectiveDecomposition>,
        usize,
    )> {
        closure
            .group_closures
            .iter()
            .map(|unit| {
                (
                    unit.group_label.clone(),
                    unit.objective_decomposition.as_deref(),
                    unit.member_subjects.len(),
                )
            })
            .collect()
    }

    fn evaluate(&self, model: &ExecutableModelPlan, cache: &Self::Cache) -> Result<Self::Closure> {
        population_group_occasion_laplace_nll_closure(
            model,
            self.population,
            self.policy,
            self.logdet_step,
            Some(cache),
        )
    }
    fn record_modes(closure: &Self::Closure, cache: &mut Self::Cache) {
        closure.record_modes(cache);
    }
    fn objective(closure: &Self::Closure) -> f64 {
        closure.objective
    }
    fn blocks(closure: &Self::Closure) -> Vec<crate::block_evaluations::BlockEvaluation> {
        closure.block_evaluations()
    }
    fn model_at(&self, model: &ExecutableModelPlan, point: &[f64]) -> Result<ExecutableModelPlan> {
        apply_coordinates(model, &self.chart.with_vec(point))
    }
    fn block_curvatures(
        &self,
        model: &ExecutableModelPlan,
        closure: &Self::Closure,
    ) -> Vec<mantra_engine::prior_whitened_curvature::BlockCurvature> {
        mantra_information::group_occasion_block_curvatures(
            model,
            self.population,
            self.policy,
            &closure.group_closures,
        )
    }
    /// The closure's theta-order gradient and Hessian in the fit's chart order (residual last).
    fn policy(&self) -> &RuntimePolicy {
        self.policy
    }
    fn chart_units(
        &self,
        model: &ExecutableModelPlan,
    ) -> Result<Vec<crate::chart_units::ChartUnit>> {
        use crate::chart_units::{chart_units_in, group_occasion_chart_blocks};
        chart_units_in(model, &group_occasion_chart_blocks(model))
    }
    fn expected_metric(
        &self,
        model: &ExecutableModelPlan,
        cache: &Self::Cache,
        config: &crate::FitConfig,
    ) -> Result<Vec<Vec<f64>>> {
        crate::geometric_uncertainty_group_occasion::group_occasion_fit_metric_values(
            model,
            self.population,
            self.policy,
            config,
            Some(cache),
        )
    }
    fn derivatives(&self, closure: &Self::Closure) -> ClosureDerivatives {
        let layout = self.chart.layout();
        let mut logdet_gradient = vec![0.0; closure.gradient.len()];
        for group in &closure.group_closures {
            for (total, value) in logdet_gradient.iter_mut().zip(&group.logdet_gradient) {
                *total += value;
            }
        }
        ClosureDerivatives {
            gradient: layout.theta_vector_in_chart_order(&closure.gradient),
            hessian: layout.theta_matrix_in_chart_order(&closure.hessian),
            logdet_gradient: layout.theta_vector_in_chart_order(&logdet_gradient),
        }
    }
}

/// Fits a model with one tree of group-level random-effect blocks combined with an occasion (and
/// optionally period) block (see the module doc).
pub fn fit_trust_region_group_occasion(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &GroupOccasionFitConfig,
) -> Result<GroupOccasionFitResult> {
    fit_group_occasion(OptimizerKind::Rtr, initial, population, policy, config)
}

/// [`fit_trust_region_group_occasion`]'s plan fitted with `optimizer`: `rtr`'s trust region or a
/// line-search optimizer stepping the same exact objective (issue #314,
/// `structured_line_search.rs`).
pub fn fit_group_occasion(
    optimizer: OptimizerKind,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &GroupOccasionFitConfig,
) -> Result<GroupOccasionFitResult> {
    let driver = StructuredDriver::of(
        optimizer,
        mantra_engine::LatentStructure::GroupOccasion,
        "fit_group_occasion",
    )?;
    fit_group_occasion_driven(driver, initial, population, policy, config)
}

/// [`fit_group_occasion`] under `driver`.
pub(crate) fn fit_group_occasion_driven(
    driver: StructuredDriver,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &GroupOccasionFitConfig,
) -> Result<GroupOccasionFitResult> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        fit_group_occasion_in_region(driver, initial, population, policy, config)
    })?
}

/// [`fit_group_occasion_driven`], inside the region it opened.
fn fit_group_occasion_in_region(
    driver: StructuredDriver,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &GroupOccasionFitConfig,
) -> Result<GroupOccasionFitResult> {
    // Per-thread counters outlive a fit; start this one's trace from zero.
    mantra_engine::eval_counts::reset();
    config
        .fit
        .validate_for(driver.family(), "fit_trust_region_group_occasion")?;
    config.fit.conditional_hessian_flag_below()?;
    crate::marginal_approximation::reject_for_entry_point(
        config.fit.marginal_approximation,
        "fit_trust_region_group_occasion",
    )?;
    crate::saddle_audit::reject_for_entry_point(&config.fit, "fit_trust_region_group_occasion")?;
    mantra_engine::group_membership::require_connected_group_tree(
        initial,
        "fit_trust_region_group_occasion",
    )?;
    if initial.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "fit_trust_region_group_occasion needs an occasion-level random-effect \
block; a group-only plan is fitted by fit_trust_region_group"
                .into(),
        ));
    }
    // A held parameter, scale, Omega group, cell or correlation is read (issue #325): the closures
    // and information are over the free coordinates. Residual relations stay refused.
    initial.reject_residual_relations("fit_trust_region_group_occasion")?;
    initial.reject_structured_omega("fit_trust_region_group_occasion")?;
    // Issue #81 axis 3 phase 10: no guard needed any more — `conditional_nll_occasion_aware_with_
    // group_joint_gradient_hessian` resolves a Subject/Occasion/Period/Group-level residual-effect
    // binding correctly, and this identity-metric MVP fitter needs no fitter-layer expected-
    // information code (confirmed by grep, not assumed), mirroring `group_fit.rs`'s phase 9d guard
    // removal.
    let coordinates = read_coordinates(initial)?;
    let structure = GroupStructure {
        population,
        policy,
        logdet_step: config.logdet_step,
        chart: &coordinates,
    };
    crate::chart::reset_pivot_floor_refusals();
    let mut problem = LatentClosureProblem::start(
        &structure,
        initial.clone(),
        coordinates.to_vec(),
        GroupOccasionModeCache::new(),
        config.fit.covariance_pivot_floor()?,
        crate::population_prior::bound_for(
            &config.fit,
            initial,
            coordinates.layout(),
            crate::population_prior::VectorOrder::Chart,
        )?,
        driver.needs_expected_metric(false).then_some(&config.fit),
    )?;
    let (outcome, closing) =
        crate::structured_line_search::drive_with_two_starts(&mut problem, driver, &config.fit)?;
    let converged = outcome.converged;
    let final_point = problem.point_decomposition(true);
    let objective_decomposition = Some(Box::new(
        std::mem::take(&mut problem.decompositions).finish(
            mantra_model::LAPLACE_CONTINUOUS_NAME,
            driver.trace_kind(),
            final_point,
        ),
    ));
    let population_prior = problem.population_prior_record()?;
    let closure_evaluations = problem.closure_evaluations;
    let (model, current_closure, trace, evaluations) = (
        problem.model,
        problem.closure,
        problem.trace,
        problem.evaluations,
    );
    let current_obj = current_closure.objective;

    let mut boundary_diagnostics = crate::finalize::structured_fitted_point_diagnostics(
        &model,
        outcome
            .stopped_at_noise_floor
            .then(|| crate::acceptance::resolution_stop_diagnostic(driver.resolution_stop())),
        crate::finalize::non_converged_modes_line(
            current_closure
                .group_closures
                .iter()
                .filter(|g| !g.converged)
                .count(),
            current_closure.group_closures.len(),
            "groups",
            "[kappa_g; latent_1..latent_m]",
            false,
        ),
        || {
            if model.uses_monte_carlo_information() {
                return Vec::new();
            }
            use crate::chart_units::ChartBlock;
            crate::finalize::uninformed_blocks_at_the_fitted_point(
                &model,
                mantra_information::group_occasion_expected_information_blocks_cached(
                    &model,
                    population,
                    policy,
                    config.fit.finite_difference_step,
                )
                .map(|blocks| {
                    let mut read = vec![
                        ("Omega", ChartBlock::Omega, blocks.omega),
                        ("Pi", ChartBlock::Pi, blocks.pi),
                    ];
                    if model.period_block.is_some() {
                        read.push(("Rho", ChartBlock::Rho, blocks.rho));
                    }
                    let mut start = 0;
                    for tier in 0..model.group_chain.len() {
                        let end = start + model.group_coordinate_dimension(tier);
                        read.push((
                            "Sigma_group",
                            ChartBlock::GroupSigma { tier },
                            blocks.sigma_group[start..end]
                                .iter()
                                .map(|row| row[start..end].to_vec())
                                .collect(),
                        ));
                        start = end;
                    }
                    read.push(("residual-error", ChartBlock::Residual, blocks.residual));
                    read
                }),
            )
        },
        config.fit.covariance_pivot_floor()?,
    )?;
    let block_evaluations = crate::block_evaluations::report(
        &evaluations,
        crate::BlockKind::GroupWithOccasions,
        current_closure.group_closures.len(),
        &<GroupStructure as LatentClosure>::blocks(&current_closure),
        &mut boundary_diagnostics,
    );
    let conditional_hessian_audit = crate::conditional_hessian_audit::attach(
        crate::conditional_hessian_audit::audit_blocks(
            &mantra_information::group_occasion_block_curvatures(
                &model,
                population,
                policy,
                &current_closure.group_closures,
            ),
            &crate::conditional_hessian_audit::AuditContext::structured(
                crate::BlockKind::GroupWithOccasions,
                "fit_trust_region_group_occasion",
                0,
            )
            .with_start_dependent_modes(closing.modes.clone()),
            config.fit.conditional_hessian_flag_below()?,
        ),
        &mut boundary_diagnostics,
    );
    boundary_diagnostics.extend(closing.boundary_lines());
    let (objective, group_lasso) = crate::group_lasso::structured::report(
        closing.penalized,
        population_prior
            .as_ref()
            .map_or(current_obj, |record| record.components.total),
        &mut boundary_diagnostics,
    );

    Ok(GroupOccasionFitResult {
        objective_decomposition,
        optimizer: driver
            .optimizer()
            .label_for(mantra_engine::LatentStructure::GroupOccasion),
        metric: driver
            .method("dense group- and occasion-level expected-information metric (fixed; omega; pi; rho; sigma_group; residual, cross blocks among the variance components kept)")
            .unwrap_or_else(|| {
                "riemannian trust region (identity metric: no expected-information metric for a \
group- and occasion-level fit, see the module doc); objective: LaplaceContinuous; model Hessian: exact conditional-term implicit-function-theorem curvature plus a \
symmetric-rank-one secant estimate of the Laplace log-determinant curvature"
                    .into()
            }),
        model: model.model.clone(),
        held: model.held_parameter_request(),
        objective,
        converged,
        iterations: trace,
        boundary_diagnostics,
        group_count: current_closure.group_closures.len(),
        group_closures: current_closure.group_closures,
        uncertainty: None,
        uncertainty_unavailable: None,
        uncertainty_not_applicable: None,
        stopping_policy: config.fit.stopping.recorded(),
        conditional_hessian_audit,
        block_evaluations,
        population_prior,
        closure_evaluations,
        stopped_at_noise_floor: outcome.stopped_at_noise_floor,
        global_search: None,
        group_lasso,
    })
}
