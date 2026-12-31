//! Group-hub trust-region Newton fitter (issue #81 axis 1 phase 4b-ii-E).
//!
//! **Reached through [`crate::any_fit::fit_any`]** (issue #185): `rtr` on a plan with one group
//! tier (`mantra fit`); [`crate::fit_with_optimizer`] refuses such a plan by name.
//!
//! **Other optimizers (issue #314).** `fit_group` runs the same problem under any optimizer the
//! catalog lists for this structure: a line-search optimizer through
//! `structured_line_search.rs`, with this fitter's metric where it reads one (the dense group-level expected information, `geometric_uncertainty_group::group_fit_metric_values`), and a
//! population search's polish or best-candidate report (`global_search::structured`). The result
//! is this fitter's own, its `optimizer` naming the optimizer.
//!
//! **Method, declared.** A Riemannian trust-region Newton method on the product chart `[fixed_log;
//! omega_log_cholesky; sigma_group_log_cholesky; residual_log]`, accepting every step against the
//! exact `LaplaceContinuous` population objective under the group-hub joint-Laplace latent
//! treatment (`mantra_information::population_group_laplace_nll_closure`). Its quadratic model
//! uses that closure's own exact conditional-term implicit-function-theorem Hessian and envelope
//! gradient, plus the Laplace log-determinant gradient (central-finite-difference candidate,
//! phase 4b-ii-C's only one). `fit_rtr`'s Steihaug-Toint solver, curvature-disagreement fallback,
//! and radius rule are reused unchanged.
//!
//! **Metric: identity.** Unlike `occasion_fit.rs`'s `assemble_occasion_metric` (an
//! expected-information block-diagonal preconditioner), this phase uses the identity metric — an
//! ordinary (unpreconditioned) trust-region Newton-CG on the exact observed Hessian. Because
//! acceptance always uses the exact objective, an imperfect (or absent) preconditioner changes the
//! convergence path, never the fitted point — the same argument `assemble_occasion_metric`'s own
//! doc comment makes for its block-diagonal approximation, one step further. A declared
//! expected-information metric for the group-hub case is a legitimate follow-up if the identity
//! metric is ever found to cost real iterations on a production-scale cohort, not attempted here.
//!
//! **Warm-start caching (issue #81 axis 1 phase 4b-ii-F).** A master
//! `mantra_engine::group_execution::GroupModeCache`, mirroring `occasion_fit.rs`'s
//! `OccasionSubjectModeCache`, seeds every group's mode search from its last *accepted* value
//! rather than a cold `[0,...,0]` start. Only accepted trust-region steps write to the master
//! cache — a rejected trial's evaluation reads the master cache but never mutates it, so no
//! rollback logic is needed. Paired with a second, more consequential fix in
//! `group_joint_mode_search` itself: every one of the logdet gradient's own `2*theta_dim`
//! per-group re-solves was *already* warm-started (seeded from the unperturbed mode within the
//! same closure evaluation) but used the plain `LineSearchMerit::ObjectiveValue`, whose
//! exact-decrease requirement a warm-started search cannot satisfy in floating point — so those
//! re-solves were silently burning their full `eta_max_iterations` budget on every call, the same
//! stall pattern `occasion_execution.rs` already documents and works around with
//! `LineSearchMerit::ObjectiveValueWithRoundoffSlack`.
//!
//! **What this did and did not fix, verified against the real MBMA trial-nested fixture**
//! (`biomarker_meta_analysis.trial_nested.model.json`, 4 groups × 5 subjects, nonlinear
//! `generic_ode` + `aggregate_likelihood`): before this phase, the group fit (`mantra fit-group`, now `mantra fit`) did not finish
//! in 15+ minutes at 15 iterations (killed, inconclusive — the merit stall above). After, 8
//! iterations complete in ~9.5 minutes with the gradient norm dropping three orders of magnitude
//! (1217 → 2109 → 777 → 115 → 15.0 → 23.8 → 8.6 → 0.82) — the pathological "never finishes"
//! failure mode is gone and the fit is genuinely converging, not merely surviving. What remains is
//! a real, separate cost: each iteration still costs on the order of a minute, so a full run to
//! `RuntimePolicy::default()`'s gradient tolerance (`1e-5`) at this scale should still budget on
//! the order of ten to twenty minutes, not the sub-second cost of the small closed-form synthetic
//! model in `crates/mantra-fit/tests/group_fit.rs` — recorded here so phase 4b-ii-G's own
//! real-fixture recovery run sizes its iteration/time budget accordingly rather than assuming this
//! fix made the real fixture cheap outright.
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
use mantra_engine::group_execution::GroupModeCache;
use mantra_information::{population_group_laplace_nll_closure, GroupPopulationClosure};
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

use crate::structured_line_search::StructuredDriver;
use crate::trust_region::{ClosureDerivatives, LatentClosure, LatentClosureProblem};
use crate::{
    apply_coordinates, read_coordinates, FitConfig, FitIteration, JointCoordinates, OptimizerKind,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupFitConfig {
    pub fit: FitConfig,
    pub logdet_step: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupFitResult {
    pub optimizer: String,
    pub metric: String,
    pub model: ScientificModel,
    pub objective: f64,
    pub converged: bool,
    pub iterations: Vec<FitIteration>,
    pub boundary_diagnostics: Vec<String>,
    pub group_count: usize,
    /// Every group's own joint mode, Laplace NLL, convergence status, and arrow-derived posterior
    /// variance at the final accepted point — computed as part of the fit's own objective/gradient
    /// loop, so surfacing it here is free.
    pub group_closures: Vec<mantra_information::GroupLaplaceClosure>,
    /// Populated by an uncertainty orchestration layer, mirroring
    /// [`crate::occasion_fit::OccasionFitResult::uncertainty`] — `mantra fit` adds this by
    /// calling [`crate::group_uncertainty::estimate_group_parameter_uncertainty`] unless
    /// `--no-uncertainty` is passed. `None` on a fit result that has not yet had uncertainty
    /// estimated against it (`#[serde(default)]` keeps older bundled `GroupFitResult` JSON
    /// deserializing).
    #[serde(default)]
    pub uncertainty: Option<crate::group_uncertainty::GroupParameterUncertaintyReport>,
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
    /// read by the group fitter under issue #325), reconstructed from the fitted plan's own held
    /// annotations; `None` for a fit that held nothing, so such a result is unchanged.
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
    type Cache = GroupModeCache;
    type Closure = GroupPopulationClosure;

    fn block_kind(&self) -> crate::BlockKind {
        crate::BlockKind::Group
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
        population_group_laplace_nll_closure(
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
        mantra_information::group_block_curvatures(
            model,
            self.population,
            self.policy,
            &closure.group_closures,
        )
    }
    fn policy(&self) -> &RuntimePolicy {
        self.policy
    }
    fn chart_units(
        &self,
        model: &ExecutableModelPlan,
    ) -> Result<Vec<crate::chart_units::ChartUnit>> {
        use crate::chart_units::{chart_units_in, ChartBlock};
        chart_units_in(
            model,
            &[
                ChartBlock::Fixed,
                ChartBlock::Omega,
                ChartBlock::GroupSigma { tier: 0 },
                ChartBlock::Residual,
            ],
        )
    }
    fn expected_metric(
        &self,
        model: &ExecutableModelPlan,
        cache: &Self::Cache,
        config: &crate::FitConfig,
    ) -> Result<Vec<Vec<f64>>> {
        crate::geometric_uncertainty_group::group_fit_metric_values(
            model,
            self.population,
            self.policy,
            config,
            Some(cache),
        )
    }
    /// The closure's theta-order gradient and Hessian in the fit's chart order (residual last).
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

/// Fits a model with a single, unparented group-level random-effect block (see the module doc).
pub fn fit_trust_region_group(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &GroupFitConfig,
) -> Result<GroupFitResult> {
    fit_group(OptimizerKind::Rtr, initial, population, policy, config)
}

/// Fits a model with a single, unparented group-level random-effect block with `optimizer`:
/// `rtr`'s trust region (see the module doc) or a line-search optimizer stepping the same exact
/// objective (issue #314, `structured_line_search.rs`).
pub fn fit_group(
    optimizer: OptimizerKind,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &GroupFitConfig,
) -> Result<GroupFitResult> {
    let driver = StructuredDriver::of(
        optimizer,
        mantra_engine::LatentStructure::Group,
        "fit_group",
    )?;
    fit_group_driven(driver, initial, population, policy, config)
}

/// [`fit_group`] under `driver`.
pub(crate) fn fit_group_driven(
    driver: StructuredDriver,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &GroupFitConfig,
) -> Result<GroupFitResult> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        fit_group_in_region(driver, initial, population, policy, config)
    })?
}

/// [`fit_group_driven`], inside the region it opened.
fn fit_group_in_region(
    driver: StructuredDriver,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &GroupFitConfig,
) -> Result<GroupFitResult> {
    // Per-thread counters outlive a fit; start this one's trace from zero.
    mantra_engine::eval_counts::reset();
    config
        .fit
        .validate_for(driver.family(), "fit_trust_region_group")?;
    config.fit.conditional_hessian_flag_below()?;
    crate::marginal_approximation::reject_for_entry_point(
        config.fit.marginal_approximation,
        "fit_trust_region_group",
    )?;
    crate::saddle_audit::reject_for_entry_point(&config.fit, "fit_trust_region_group")?;
    if initial.group_chain.len() != 1 || initial.group_chain[0].parent.is_some() {
        return Err(MantraError::Validation(
            "fit_trust_region_group needs a compiled plan with exactly one, \
unparented group-level random-effect block (issue #81 axis 1 phase 4b-ii+ scope)"
                .into(),
        ));
    }
    // A held parameter, scale, Omega group, cell or correlation is read (issue #325): the closures
    // and information are over the free coordinates. Residual relations stay refused.
    initial.reject_residual_relations("fit_trust_region_group")?;
    initial.reject_structured_omega("fit_trust_region_group")?;
    // Issue #81 axis 3 phase 9d: no guard needed any more. This fitter uses an identity metric
    // (see the module doc) with gradient/Hessian from `population_group_laplace_nll_closure`,
    // already confirmed to need zero changes for a Subject- or Group-level residual-effect binding
    // (phase 9b) — the only two levels a group-only (no occasion/period block) model could ever
    // declare.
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
        GroupModeCache::new(),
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
            "[kappa_g; eta]",
            false,
        ),
        || {
            if model.uses_monte_carlo_information() {
                return Vec::new();
            }
            use crate::chart_units::ChartBlock;
            crate::finalize::uninformed_blocks_at_the_fitted_point(
                &model,
                mantra_information::group_expected_information_blocks_cached(
                    &model,
                    population,
                    policy,
                    config.fit.finite_difference_step,
                )
                .map(|blocks| {
                    vec![
                        ("Omega", ChartBlock::Omega, blocks.omega),
                        (
                            "Sigma_group",
                            ChartBlock::GroupSigma { tier: 0 },
                            blocks.sigma_group,
                        ),
                        ("residual-error", ChartBlock::Residual, blocks.residual),
                    ]
                }),
            )
        },
        config.fit.covariance_pivot_floor()?,
    )?;
    let block_evaluations = crate::block_evaluations::report(
        &evaluations,
        crate::BlockKind::Group,
        current_closure.group_closures.len(),
        &<GroupStructure as LatentClosure>::blocks(&current_closure),
        &mut boundary_diagnostics,
    );
    let conditional_hessian_audit = crate::conditional_hessian_audit::attach(
        crate::conditional_hessian_audit::audit_blocks(
            &mantra_information::group_block_curvatures(
                &model,
                population,
                policy,
                &current_closure.group_closures,
            ),
            &crate::conditional_hessian_audit::AuditContext::structured(
                crate::BlockKind::Group,
                "fit_trust_region_group",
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

    Ok(GroupFitResult {
        objective_decomposition,
        optimizer: driver
            .optimizer()
            .label_for(mantra_engine::LatentStructure::Group),
        metric: driver
            .method("dense group-level expected-information metric (fixed; omega; sigma_group; \
                     residual, cross blocks among the variance components kept)")
            .unwrap_or_else(|| {
                "riemannian trust region (identity metric: no expected-information metric for a \
group-level fit, see the module doc); objective: LaplaceContinuous; model Hessian: exact conditional-term implicit-function-theorem curvature plus a \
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
