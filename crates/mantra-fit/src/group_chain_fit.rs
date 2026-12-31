//! Multi-tier group-hub trust-region Newton fitter (issue #81 axis 1 item D1 production support).
//!
//! **Other optimizers (issue #314).** `fit_group_chain` runs the same problem under any optimizer the
//! catalog lists for this structure: a line-search optimizer through
//! `structured_line_search.rs`, with this fitter's metric where it reads one (`geometric_uncertainty_group_chain::group_chain_fit_metric_values`, reordered to this fitter's theta chart), and a
//! population search's polish or best-candidate report (`global_search::structured`). The result
//! is this fitter's own, its `optimizer` naming the optimizer.
//!
//! Same method, scope, and metric decision as `group_fit.rs`'s own single-tier fitter, generalized
//! to a genuine `group_chain` tree (`group_membership::require_connected_group_tree`) built on
//! phase 3's `group_chain_population_closure`. Unlike `group_fit.rs`, no `chart_to_theta` remap is
//! needed: `group_chain_theta_coordinates`'s own `[fixed_log; residual_log; omega_log_cholesky;
//! sigma_tier_0_log_cholesky; ...]` order is used directly as this fitter's coordinate chart
//! (there is no shared `JointCoordinates`/`read_coordinates` type to reuse across a variable
//! number of per-tier SPD blocks, so this fitter does not participate in that shared
//! infrastructure — mirroring how `group_fit.rs`/`occasion_fit.rs` are themselves each their own
//! dedicated CLI subcommand path, not a case of `OptimizerKind`).
//!
//! **Metric: identity**, same reasoning as `group_fit.rs` — acceptance always uses the exact
//! closure objective, so an absent preconditioner changes the convergence path, never the fitted
//! point. A separate declared expected-information module now backs parameter uncertainty
//! (`group_chain_information.rs`/`geometric_uncertainty_group_chain.rs`), but the fit's own
//! trust-region step still never uses it as a preconditioner, exactly like `group_fit.rs`.
//!
//! **Warm-start caching** via `mantra_engine::group_chain_execution::GroupChainModeCache`, keyed
//! by root label, mirroring `group_fit.rs`'s own `GroupModeCache` usage exactly.
//!
//! **Caveat carried from item D1/RQ6's decision-gate sweep** (`validation/nested_random_effects/
//! README.md`): a chain deeper than one tier has no bias-free guarantee — the middle tier's own
//! bias against the exact oracle does not shrink with more studies the way the single-tier case's
//! did. `GroupChainFitResult::metric` names this explicitly so a caller cannot mistake this for a
//! validated-unbiased estimator.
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
use mantra_engine::group_chain_execution::GroupChainModeCache;
use mantra_information::{
    group_chain_model_at_theta, group_chain_theta_coordinates,
    population_group_chain_laplace_nll_closure, GroupChainPopulationClosure,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::Result;
use serde::{Deserialize, Serialize};

use crate::structured_line_search::StructuredDriver;
use crate::trust_region::{ClosureDerivatives, LatentClosure, LatentClosureProblem};
use crate::{FitConfig, FitIteration, OptimizerKind};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupChainFitConfig {
    pub fit: FitConfig,
    pub logdet_step: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupChainFitResult {
    pub optimizer: String,
    pub metric: String,
    pub model: ScientificModel,
    pub objective: f64,
    pub converged: bool,
    pub iterations: Vec<FitIteration>,
    pub boundary_diagnostics: Vec<String>,
    pub unit_count: usize,
    /// Every top-level unit's own joint mode, Laplace NLL, convergence status, and arrow-derived
    /// posterior variance at the final accepted point.
    pub unit_closures: Vec<mantra_information::GroupChainLaplaceClosure>,
    /// Populated by an uncertainty orchestration layer, mirroring
    /// [`crate::group_fit::GroupFitResult::uncertainty`] — `mantra fit` adds this by calling
    /// [`crate::group_chain_uncertainty::estimate_group_chain_parameter_uncertainty`] unless
    /// `--no-uncertainty` is passed. `None` on a fit result that has not yet had uncertainty
    /// estimated against it.
    #[serde(default)]
    pub uncertainty: Option<crate::group_chain_uncertainty::GroupChainParameterUncertaintyReport>,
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
    /// The audit of every top-level unit's conditional Hessian at the fitted point (issue #271): the
    /// blocks whose Hessian is nearly singular against the random-effect prior, or not positive
    /// definite, where the Laplace term is unreliable, and the blocks that could not be audited.
    /// Omitted when every evaluated block was audited and none was flagged, so such a fit's
    /// result is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_hessian_audit: Option<crate::ConditionalHessianAudit>,
    /// What the closures this fit evaluated said of their blocks on the way to the fitted point
    /// (issue #276): each top-level unit whose latent Hessian was damped, or whose mode search stopped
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

pub(crate) struct GroupChainStructure<'a> {
    pub(crate) population: &'a SegmentedPopulation,
    pub(crate) policy: &'a RuntimePolicy,
    pub(crate) logdet_step: f64,
}

impl LatentClosure for GroupChainStructure<'_> {
    type Cache = GroupChainModeCache;
    type Closure = GroupChainPopulationClosure;

    fn block_kind(&self) -> crate::BlockKind {
        crate::BlockKind::GroupChainUnit
    }
    fn unit_searches(closure: &Self::Closure) -> Vec<crate::structured_two_start::UnitSearch> {
        closure
            .unit_closures
            .iter()
            .map(|unit| crate::structured_two_start::UnitSearch {
                label: unit.root_label.clone(),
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
        for unit in &cold.unit_closures {
            if kept.contains(&(unit.root_label.clone(), None)) {
                cache.record(unit.root_label.clone(), unit.mode.clone());
            }
        }
        cache
    }
    #[cfg(test)]
    fn uniform_cache(closure: &Self::Closure, value: f64) -> Self::Cache {
        let mut cache = Self::Cache::default();
        for unit in &closure.unit_closures {
            cache.record(unit.root_label.clone(), vec![value; unit.mode.len()]);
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
            .unit_closures
            .iter()
            .map(|unit| {
                (
                    unit.root_label.clone(),
                    unit.objective_decomposition.as_deref(),
                    unit.member_subjects.len(),
                )
            })
            .collect()
    }

    fn evaluate(&self, model: &ExecutableModelPlan, cache: &Self::Cache) -> Result<Self::Closure> {
        population_group_chain_laplace_nll_closure(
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
        group_chain_model_at_theta(model, point)
    }
    fn block_curvatures(
        &self,
        model: &ExecutableModelPlan,
        closure: &Self::Closure,
    ) -> Vec<mantra_engine::prior_whitened_curvature::BlockCurvature> {
        mantra_information::group_chain_block_curvatures(
            model,
            self.population,
            self.policy,
            &closure.unit_closures,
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
        // `group_chain_theta_coordinates`' order: residual second, one block per tier.
        let mut blocks = vec![ChartBlock::Fixed, ChartBlock::Residual, ChartBlock::Omega];
        blocks.extend((0..model.group_chain.len()).map(|tier| ChartBlock::GroupSigma { tier }));
        chart_units_in(model, &blocks)
    }
    fn expected_metric(
        &self,
        model: &ExecutableModelPlan,
        cache: &Self::Cache,
        config: &crate::FitConfig,
    ) -> Result<Vec<Vec<f64>>> {
        crate::geometric_uncertainty_group_chain::group_chain_fit_metric_values(
            model,
            self.population,
            self.policy,
            config,
            Some(cache),
        )
    }
    fn derivatives(&self, closure: &Self::Closure) -> ClosureDerivatives {
        let mut logdet_gradient = vec![0.0; closure.gradient.len()];
        for unit in &closure.unit_closures {
            for (total, value) in logdet_gradient.iter_mut().zip(&unit.logdet_gradient) {
                *total += value;
            }
        }
        ClosureDerivatives {
            gradient: closure.gradient.clone(),
            hessian: closure.hessian.clone(),
            logdet_gradient,
        }
    }
}

/// Fits a model with a `group_chain` forming a single tree of any depth/branching (see the module
/// doc's caveat).
pub fn fit_trust_region_group_chain(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &GroupChainFitConfig,
) -> Result<GroupChainFitResult> {
    fit_group_chain(OptimizerKind::Rtr, initial, population, policy, config)
}

/// [`fit_trust_region_group_chain`]'s plan fitted with `optimizer`: `rtr`'s trust region or a
/// line-search optimizer stepping the same exact objective (issue #314,
/// `structured_line_search.rs`).
pub fn fit_group_chain(
    optimizer: OptimizerKind,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &GroupChainFitConfig,
) -> Result<GroupChainFitResult> {
    let driver = StructuredDriver::of(
        optimizer,
        mantra_engine::LatentStructure::GroupChain,
        "fit_group_chain",
    )?;
    fit_group_chain_driven(driver, initial, population, policy, config)
}

/// [`fit_group_chain`] under `driver`.
pub(crate) fn fit_group_chain_driven(
    driver: StructuredDriver,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &GroupChainFitConfig,
) -> Result<GroupChainFitResult> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        fit_group_chain_in_region(driver, initial, population, policy, config)
    })?
}

/// [`fit_group_chain_driven`], inside the region it opened.
fn fit_group_chain_in_region(
    driver: StructuredDriver,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &GroupChainFitConfig,
) -> Result<GroupChainFitResult> {
    // Per-thread counters outlive a fit; start this one's trace from zero.
    mantra_engine::eval_counts::reset();
    config
        .fit
        .validate_for(driver.family(), "fit_trust_region_group_chain")?;
    config.fit.conditional_hessian_flag_below()?;
    crate::marginal_approximation::reject_for_entry_point(
        config.fit.marginal_approximation,
        "fit_trust_region_group_chain",
    )?;
    crate::saddle_audit::reject_for_entry_point(&config.fit, "fit_trust_region_group_chain")?;
    mantra_engine::group_membership::require_connected_group_tree(
        initial,
        "fit_trust_region_group_chain",
    )?;
    // A held parameter, scale, Omega group, cell or correlation is read (issue #325): the closures
    // and information are over the free coordinates. Residual relations stay refused.
    initial.reject_residual_relations("fit_trust_region_group_chain")?;
    initial.reject_structured_omega("fit_trust_region_group_chain")?;
    // Issue #81 axis 3 phase 9d: no guard needed any more, mirroring `fit_trust_region_group_
    // experimental`'s identical phase 9d change — this fitter's identity metric uses gradient/
    // Hessian from `population_group_chain_laplace_nll_closure`, already confirmed to need zero
    // changes for a Subject- or Group-level residual-effect binding (phase 9b).
    let structure = GroupChainStructure {
        population,
        policy,
        logdet_step: config.logdet_step,
    };
    crate::chart::reset_pivot_floor_refusals();
    let mut problem = LatentClosureProblem::start(
        &structure,
        initial.clone(),
        group_chain_theta_coordinates(initial)?,
        GroupChainModeCache::new(),
        config.fit.covariance_pivot_floor()?,
        crate::population_prior::bound_for(
            &config.fit,
            initial,
            &crate::geometric_uncertainty_group_chain::group_chain_layout(initial)?,
            crate::population_prior::VectorOrder::Theta,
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
                .unit_closures
                .iter()
                .filter(|u| !u.converged)
                .count(),
            current_closure.unit_closures.len(),
            "units",
            "[hub; eta]",
            false,
        ),
        || {
            if model.uses_monte_carlo_information() {
                return Vec::new();
            }
            use crate::chart_units::{chart_units_in, ChartBlock};
            // The variance components come as one dense matrix over `[omega; one block per tier;
            // residual]`: read each diagonal block by its place in the chart.
            let blocks = (|| {
                let dense = mantra_information::group_chain_expected_information_blocks_cached(
                    &model,
                    population,
                    policy,
                    config.fit.finite_difference_step,
                )?
                .variance_component_information;
                let mut chart = vec![("Omega", ChartBlock::Omega)];
                chart.extend(
                    (0..model.group_chain.len())
                        .map(|tier| ("Sigma_group", ChartBlock::GroupSigma { tier })),
                );
                chart.push(("residual-error", ChartBlock::Residual));
                let mut offset = 0;
                let mut read = Vec::with_capacity(chart.len());
                for (label, block) in chart {
                    let length = chart_units_in(&model, &[block])?.len();
                    let end = (offset + length).min(dense.len());
                    read.push((
                        label,
                        block,
                        dense[offset.min(end)..end]
                            .iter()
                            .map(|row| row[offset.min(end)..end].to_vec())
                            .collect::<Vec<_>>(),
                    ));
                    offset += length;
                }
                if offset != dense.len() {
                    return Err(mantra_types::MantraError::Numerical(format!(
                        "the variance-component information has {} coordinates and the chart {offset}",
                        dense.len()
                    )));
                }
                Ok(read)
            })();
            crate::finalize::uninformed_blocks_at_the_fitted_point(&model, blocks)
        },
        config.fit.covariance_pivot_floor()?,
    )?;
    let block_evaluations = crate::block_evaluations::report(
        &evaluations,
        crate::BlockKind::GroupChainUnit,
        current_closure.unit_closures.len(),
        &<GroupChainStructure as LatentClosure>::blocks(&current_closure),
        &mut boundary_diagnostics,
    );
    let conditional_hessian_audit = crate::conditional_hessian_audit::attach(
        crate::conditional_hessian_audit::audit_blocks(
            &mantra_information::group_chain_block_curvatures(
                &model,
                population,
                policy,
                &current_closure.unit_closures,
            ),
            &crate::conditional_hessian_audit::AuditContext::structured(
                crate::BlockKind::GroupChainUnit,
                "fit_trust_region_group_chain",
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

    Ok(GroupChainFitResult {
        objective_decomposition,
        optimizer: driver
            .optimizer()
            .label_for(mantra_engine::LatentStructure::GroupChain),
        metric: driver
            .method("dense group-chain expected-information metric (fixed; residual; omega; sigma tiers, cross blocks among the variance components kept)")
            .unwrap_or_else(|| {
                "riemannian trust region (identity metric: no expected-information metric for a \
group-chain fit, see the module doc; its parameter uncertainty reads the expected information of \
group_chain_uncertainty.rs); objective: LaplaceContinuous; model Hessian: exact conditional-term implicit-function-theorem curvature plus a \
symmetric-rank-one secant estimate of the Laplace log-determinant curvature"
                    .into()
            }),
        model: model.model.clone(),
        held: model.held_parameter_request(),
        objective,
        converged,
        iterations: trace,
        boundary_diagnostics,
        unit_count: current_closure.unit_closures.len(),
        unit_closures: current_closure.unit_closures,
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
