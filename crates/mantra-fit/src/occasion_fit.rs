//! Experimental occasion-aware trust-region Newton fitter (issue #52 Stage 4; the fitting
//! substrate for issue #21's comparison of nested profiling against a joint-consistent step).
//!
//! **Reached through [`crate::any_fit::fit_any`]** (issue #185): `rtr` on a plan whose latent
//! structure is occasion-level runs this fitter, which [`crate::fit_with_optimizer`] refuses by
//! name. The four inner treatments of [`OccasionInnerTreatment`] are compared on one otherwise
//! identical outer loop here.
//!
//! **Other optimizers (issue #314).** `fit_occasion` runs the same problem under any optimizer the
//! catalog lists for this structure: a line-search optimizer through
//! `structured_line_search.rs`, with this fitter's metric where it reads one (`assemble_occasion_metric`; the identity for `bfgs` and `lbfgs`, which read none), and a
//! population search's polish or best-candidate report (`global_search::structured`). The result
//! is this fitter's own, its `optimizer` naming the optimizer.
//!
//! **Method, declared.** A Riemannian trust-region Newton method on the product chart
//! `[fixed_log; omega_log_cholesky; pi_log_cholesky; rho_log_cholesky; residual_log]` (the
//! `rho_log_cholesky` block, issue #81 Stage 2a phase 4, is empty for a plan without a
//! period-level block), accepting every step against the exact `LaplaceContinuous` population
//! objective under the exact `joint_laplace` latent treatment
//! (`mantra_engine::occasion_population::evaluate_population_occasion_aware`). Its quadratic model
//! uses the exact conditional-term implicit-function-theorem Hessian and the conditional-term
//! envelope gradient from `mantra_information::population_occasion_laplace_nll_closure`, plus the
//! Laplace log-determinant gradient by the declared [`LogdetGradientCandidate`]. The
//! log-determinant's *curvature* has no analytic backend (Research Question A of
//! `validation/iov_fitting/README.md`, still open — see
//! `validation/occasion_logdet_backend_spike/README.md`); it enters the model as a symmetric-rank-one
//! secant correction built from the change of the log-determinant gradient over accepted steps
//! (issue #246: without it the trust region crawled along the CL-Omega valley). Because acceptance uses the exact
//! objective, the model's approximations affect the path, never the estimand. `fit_rtr`'s
//! Steihaug-Toint solver, curvature-disagreement fallback, and radius rule are reused unchanged;
//! the metric (issue #52 Stage 4 Gate B; the Rho diagonal block added by issue #81 Stage 2a
//! phase 4) is the block-diagonal `[fixed; omega; pi; rho; residual]` expected-information tensor
//! from `mantra_information::occasion_expected_information_blocks_cached`
//! (`assemble_occasion_metric` below), and the per-subject latent treatment differs from
//! `fit_rtr`'s eta-only path.

#![allow(clippy::needless_range_loop, clippy::type_complexity)]

use mantra_data::SegmentedPopulation;
use mantra_engine::occasion_population::{
    evaluate_population_occasion_aware_with_cache, OccasionPopulationEvaluation,
    OccasionPopulationSettings, OccasionPopulationTreatment, OccasionSubjectModeCache,
};
use mantra_information::{
    occasion_expected_information_blocks_cached, occasion_fixed_information_at_conditional_modes,
    population_occasion_laplace_nll_closure, LogdetGradientCandidate, OccasionClosureSettings,
    OccasionPopulationClosure,
};
use mantra_manifolds::MatrixFreeOperator;
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, Result, SubjectId};
use serde::{Deserialize, Serialize};

use crate::block_evaluations::BlockEvaluations;
use crate::metric_assembly::place_blocks;
use crate::structured_line_search::StructuredDriver;
use crate::trust_region::{
    identity_metric, model_hessian, sr1_update, ProblemMetric, TrustRegionProblem,
};
#[cfg(test)]
use crate::trust_region::{refresh_fault, CommitProbe};
use crate::{
    apply_coordinates, read_coordinates, FitConfig, FitIteration, FixedEffectMetric,
    JointCoordinates,
};
use mantra_information::block_evaluations::of_occasion_evaluation;

/// The six cross blocks among Omega, Pi, Rho and the residual, each oriented as
/// `OccasionExpectedInformationBlocks` gives it (the first-named block's rows).
struct OccasionCrossBlocks {
    omega_pi: Vec<Vec<f64>>,
    omega_rho: Vec<Vec<f64>>,
    omega_residual: Vec<Vec<f64>>,
    pi_rho: Vec<Vec<f64>>,
    pi_residual: Vec<Vec<f64>>,
    residual_rho: Vec<Vec<f64>>,
}

impl OccasionCrossBlocks {
    /// Writes each block and its transpose into `g`, whose diagonal blocks have the lengths
    /// `[fixed, omega, pi, rho, residual]`.
    fn place(&self, g: &mut [Vec<f64>], lengths: [usize; 5]) {
        let omega = lengths[0];
        let pi = omega + lengths[1];
        let rho = pi + lengths[2];
        let residual = rho + lengths[3];
        let mut set = |rows: usize, columns: usize, block: &[Vec<f64>]| {
            for (i, row) in block.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    g[rows + i][columns + j] = *value;
                    g[columns + j][rows + i] = *value;
                }
            }
        };
        set(omega, pi, &self.omega_pi);
        set(omega, rho, &self.omega_rho);
        set(omega, residual, &self.omega_residual);
        set(pi, rho, &self.pi_rho);
        set(pi, residual, &self.pi_residual);
        set(residual, rho, &self.residual_rho);
    }
}

/// The block-diagonal `[fixed; omega; pi; rho; residual]` expected-information metric for an
/// occasion-aware model (issue #52 Stage 4 Gate B; the Rho block added by issue #81 Stage 2a
/// phase 4) — the occasion-fit analogue of `crate::rbfgs::assemble_metric`, using
/// `mantra_information::occasion_expected_information_blocks_cached` for every block instead of
/// the eta-only path's blocks (which cannot process an occasion-tagged event stream at all; see
/// that module's own doc comment).
///
/// **Block-diagonal, not the full sandwich.** `occasion_expected_information_blocks_cached` also
/// computes every pairwise cross-information block among Omega, Pi, Rho, and residual, since
/// unlike Omega-vs-residual, they are not structurally independent in the marginal covariance
/// sandwich (see that function's own doc comment). This assembly drops every cross block
/// deliberately, but not on an unmeasured assumption:
/// `occasion_information::tests::omega_pi_cross_information_relative_magnitude` measured the
/// Omega x Pi cross term at ~11% of `sqrt(omega * pi)` on a representative synthetic cohort —
/// real, not negligible, so this is a declared approximation rather than an asserted-zero cross
/// term (consistent with `crate::rbfgs::assemble_metric`'s own block-diagonal treatment of every
/// other pair, which is also not zero against the true observed Hessian). Rho's own cross terms
/// are dropped by the same declared approximation, not separately measured. Because acceptance
/// here always uses the exact `LaplaceContinuous` objective, an imperfect metric changes the
/// trust-region path, never the fitted point — the existing `moves_every_block_toward_truth` test
/// still converges correctly under this approximation. Including the cross blocks properly (and
/// propagating them into uncertainty reporting) is left for a follow-up if the block-diagonal
/// approximation is ever found to cost real iterations, not attempted here.
fn assemble_occasion_metric(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    density: OccasionMetricDensity,
    cache: Option<&OccasionSubjectModeCache>,
    prior: Option<&crate::population_prior::BoundPopulationPrior>,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    let (fixed_block, omega_block, pi_block, rho_block, residual_block, crosses) = if model
        .uses_monte_carlo_information()
    {
        if density == OccasionMetricDensity::Dense {
            return Err(MantraError::Validation(
                "the dense occasion metric does not apply to a plan whose likelihood has no usable \
                 per-record Fisher weight: its metric is the diagonal blocks of a Monte Carlo score \
                 outer product, which has no cross blocks"
                    .into(),
            ));
        }
        // No usable per-record Fisher weight (a hidden-Markov chain, or a family with no closed
        // form): the block-diagonal metric is the diagonal blocks of the Monte Carlo score outer
        // product of the occasion-aware closure (issue #82, stage 7g). Issue #81 Stage 2a phase 4:
        // `monte_carlo_metric` has no Rho block of its own (it never threaded a period schedule
        // through), so a period-block model here contributes an empty Rho diagonal block below,
        // same as every other block-diagonal-only approximation this function already declares.
        if !config.fixed_effect_metric.is_default() {
            return Err(MantraError::Validation(format!(
                "fixed_effect_metric = {:?} does not apply to a plan whose likelihood has no usable \
                 per-record Fisher weight: its metric is the Monte Carlo score outer product",
                config.fixed_effect_metric
            )));
        }
        let mc = crate::monte_carlo_metric(model, population, policy)?;
        (mc.fixed, mc.omega, mc.pi, Vec::new(), mc.residual, None)
    } else {
        let mut blocks = occasion_expected_information_blocks_cached(
            model,
            population,
            policy,
            config.finite_difference_step,
            cache,
        )?;
        // Issue #191: the same fixed-effect metric selector `mantra_fit::fixed_effect_metric` gives
        // the eta-only Fisher-type optimizers (issue #190). `blocks.fixed` is the `latent = 0`
        // expected block, which is blind to a fixed parameter that acts only through a random-effect
        // distribution — a `random_effect_transforms` shape parameter on an eta *or a kappa*.
        if crate::metric_blocks::fixed_block_is_conditional(
            config.fixed_effect_metric,
            &blocks.fixed,
            model,
        ) {
            blocks.fixed =
                occasion_fixed_information_at_conditional_modes(model, population, policy, cache)?;
        }
        // Issue #278: a covariance coordinate the expected information does not inform (a variance
        // going to zero, in chart units) takes the information its effects would carry if observed,
        // as the single-level Omega block does (issue #280), and the fit reports it: that, not a
        // threshold on the variance's own number, is what "collapsed" means here.
        use crate::chart_units::{chart_units_in, ChartBlock};
        let omega = crate::expected_block_with_uninformed_coordinates_lifted(
            blocks.omega,
            &chart_units_in(model, &[ChartBlock::Omega])?,
            &crate::OMEGA_METRIC_ASSEMBLIES,
            || crate::random_effect_information_diagonal(model, population.subjects.len()),
        )?;
        let pi = crate::expected_block_with_uninformed_coordinates_lifted(
            blocks.pi,
            &chart_units_in(model, &[ChartBlock::Pi])?,
            &crate::PI_METRIC_ASSEMBLIES,
            || crate::metric_blocks::pi_random_effect_information(model, blocks.occasion_groups),
        )?;
        let rho = if model.period_block.is_some() {
            crate::expected_block_with_uninformed_coordinates_lifted(
                blocks.rho,
                &chart_units_in(model, &[ChartBlock::Rho])?,
                &crate::RHO_METRIC_ASSEMBLIES,
                || crate::metric_blocks::rho_random_effect_information(model, blocks.period_groups),
            )?
        } else {
            blocks.rho
        };
        crate::record_uninformed_coordinates(
            &blocks.residual,
            &chart_units_in(model, &[ChartBlock::Residual])?,
            &crate::RESIDUAL_METRIC_ASSEMBLIES,
        );
        let crosses = (density == OccasionMetricDensity::Dense).then_some(OccasionCrossBlocks {
            omega_pi: blocks.omega_pi_cross,
            omega_rho: blocks.omega_rho_cross,
            omega_residual: blocks.omega_residual_cross,
            pi_rho: blocks.pi_rho_cross,
            pi_residual: blocks.pi_residual_cross,
            residual_rho: blocks.residual_rho_cross,
        });
        (blocks.fixed, omega, pi, rho, blocks.residual, crosses)
    };
    // Chart order `[fixed; omega; pi; rho; residual]`.
    let lengths = [
        fixed_block.len(),
        omega_block.len(),
        pi_block.len(),
        rho_block.len(),
        residual_block.len(),
    ];
    let mut g = place_blocks(&[
        fixed_block,
        omega_block,
        pi_block,
        rho_block,
        residual_block,
    ]);
    // The dense metric's cross blocks, after each diagonal block's uninformed coordinates were
    // lifted (a larger diagonal keeps the matrix positive semidefinite) and before the prior.
    if let Some(crosses) = crosses {
        crosses.place(&mut g, lengths);
    }
    // Each coordinate's ridge floor in its own chart unit (issue #278).
    let units = {
        use crate::chart_units::{chart_units_in, ChartBlock};
        chart_units_in(
            model,
            &[
                ChartBlock::Fixed,
                ChartBlock::Omega,
                ChartBlock::Pi,
                ChartBlock::Rho,
                ChartBlock::Residual,
            ],
        )?
    };
    let point = match prior {
        Some(_) => read_coordinates(model)?.to_vec(),
        None => Vec::new(),
    };
    crate::metric_assembly::factor_fit_metric(
        g,
        &units,
        model,
        prior.map(|prior| (prior, point.as_slice())),
        config.metric_ridge,
        "occasion-aware Riemannian metric tensor",
    )
}

/// How each subject's `[eta; kappa]` mode search is treated inside the outer loop — issue #21's
/// arms, on one outer loop.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OccasionInnerTreatment {
    /// Every mode search starts from zero (nested profiling as every Stage 2 evaluation ran it).
    ColdStart,
    /// Every mode search starts from the subject's last accepted mode.
    WarmStart,
    /// Warm start, and each trial's seed is the first-order implicit-function-theorem prediction
    /// `x_hat + d(x_hat)/d(theta) · delta_theta` from the last accepted point: the latent row of
    /// the joint Newton step, used as a seed.
    WarmStartWithPredictor,
    /// The joint (`theta`, `x`) Newton step with the inner search capped at
    /// `max_inner_iterations` when the closure is evaluated: the population gradient carries the
    /// arrow correction `-Q_thetax H_xx^-1 g_x` for the unconverged latent residual, and the seed is
    /// the predicted latent row. Acceptance still re-converges every mode against the exact
    /// objective (the marginal objective is only defined at converged modes), so this is a
    /// simultaneous *direction*, not a simultaneous estimator.
    InexactInner { max_inner_iterations: usize },
}

impl OccasionInnerTreatment {
    fn label(self) -> String {
        match self {
            Self::ColdStart => "cold_start".into(),
            Self::WarmStart => "warm_start".into(),
            Self::WarmStartWithPredictor => "warm_start_with_predictor".into(),
            Self::InexactInner {
                max_inner_iterations,
            } => format!("inexact_inner_{max_inner_iterations}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OccasionFitConfig {
    pub fit: FitConfig,
    pub inner: OccasionInnerTreatment,
    pub logdet_gradient: LogdetGradientCandidate,
    /// Which cross blocks the trust region's metric keeps (issue #185). Absent from a written
    /// configuration when it is the default.
    #[serde(default, skip_serializing_if = "OccasionMetricDensity::is_default")]
    pub metric_density: OccasionMetricDensity,
}

/// The occasion fit's metric: its diagonal blocks alone, or with the cross blocks among the
/// covariance and residual coordinates that the expected information already computes (issue
/// #185). Neither has a block between the fixed effects and a covariance: the expected
/// information at `latent = 0` has none.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum OccasionMetricDensity {
    /// `[fixed; omega; pi; rho; residual]`, every cross block dropped.
    #[default]
    BlockDiagonal,
    /// The fixed block, and one dense block over `[omega; pi; rho; residual]` with the six cross
    /// blocks among them. Refused on a plan whose metric is a Monte Carlo score outer product,
    /// which keeps only its diagonal blocks.
    Dense,
}

impl OccasionMetricDensity {
    pub fn is_default(&self) -> bool {
        *self == Self::BlockDiagonal
    }

    /// The name a command line and a request use.
    pub fn name(self) -> &'static str {
        match self {
            Self::BlockDiagonal => "block-diagonal",
            Self::Dense => "dense",
        }
    }
}

/// Work counters an outer-loop comparison reads (issue #21's cost metrics).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct OccasionFitCounters {
    /// Population objective evaluations (each one mode search per subject).
    pub objective_evaluations: usize,
    /// Gradient/Hessian closure evaluations (each one mode search per subject plus, under the
    /// finite-difference log-determinant candidate, `2 theta_dim` warm re-solves per subject).
    pub closure_evaluations: usize,
    /// Newton iterations summed over every mode search the fit ran, objective and closure alike.
    pub inner_newton_iterations: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OccasionFitResult {
    pub optimizer: String,
    pub metric: String,
    pub model: ScientificModel,
    pub objective: f64,
    pub converged: bool,
    pub iterations: Vec<FitIteration>,
    pub boundary_diagnostics: Vec<String>,
    /// How the fit's own metric, the preconditioner it stepped with, was built where that is
    /// worth saying (issue #390): a Monte Carlo score outer product, an empirical block standing in
    /// for an expected one, a damped block, an `Auto` fixed-effect switch. These describe the path
    /// the fit took, not the point it reports, so unlike `boundary_diagnostics` they never
    /// unqualify an uncertainty report. Omitted when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fit_metric_provenance: Vec<String>,
    pub counters: OccasionFitCounters,
    /// Subjects whose mode search had not converged at the final point.
    pub non_converged_subjects: usize,
    pub total_subjects: usize,
    /// The full occasion-aware population evaluation at the final accepted point (issue #52 Stage
    /// 4) — computed as part of the fit's own objective/gradient loop, so surfacing it here is
    /// free; a caller wanting per-subject kappa modes, provenance, or carry-over diagnostics no
    /// longer has to re-run `evaluate_population_occasion_aware` separately.
    pub occasion_population_evaluation:
        mantra_engine::occasion_population::OccasionPopulationEvaluation,
    /// Kappa shrinkage/EBE diagnostics at the fitted point (issue #52 Stage 4), computed under
    /// [`mantra_engine::OccasionDiagnosticsRequest::default`]. `None` only if that computation
    /// itself errors — a diagnostics failure never fails the fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<mantra_engine::PopulationDiagnostics>,
    /// Why `diagnostics` is absent, as [`crate::FitResult::diagnostics_unavailable`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostics_unavailable: Option<String>,
    /// Populated by an uncertainty orchestration layer, mirroring [`crate::FitResult::uncertainty`]
    /// — `mantra fit` adds this by calling
    /// [`crate::occasion_uncertainty::estimate_occasion_parameter_uncertainty`] unless
    /// `--no-uncertainty` is passed. `None` on a fit result that has not yet had uncertainty
    /// estimated against it, including every result produced before issue #52 Stage 4's Gate B
    /// follow-on (`#[serde(default)]` keeps older bundled `OccasionFitResult` JSON deserializing).
    #[serde(default)]
    pub uncertainty: Option<crate::occasion_uncertainty::OccasionParameterUncertaintyReport>,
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
    /// read by the occasion fitter under issue #325), reconstructed from the fitted plan's own held
    /// annotations; `None` for a fit that held nothing, so such a result is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<mantra_model::held::HeldParameterRequest>,
    /// The audit of every subject's conditional Hessian at the fitted point (issue #271): the
    /// blocks whose Hessian is nearly singular against the random-effect prior, or not positive
    /// definite, where the Laplace term is unreliable, and the blocks that could not be audited.
    /// Omitted when every evaluated block was audited and none was flagged, so such a fit's
    /// result is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_hessian_audit: Option<crate::ConditionalHessianAudit>,
    /// What the evaluations this fit used said of each subject's block on the way to the fitted
    /// point (issue #276): each subject whose mode search stopped short, or whose latent vector
    /// a closure eliminated through a shifted factor, in an objective evaluation (the start and
    /// every trial, refused ones included) or a gradient/Hessian closure (the start and every
    /// adopted point). An evaluation with a subject whose Hessian has no Cholesky factor where
    /// its search ended has no value: it is a refused trial, named in the trace, and is not
    /// counted here. A closure's searches are not counted as stopped short under an
    /// inexact-inner treatment, which caps them by declaration. Omitted when no evaluation had
    /// either, so such a fit's result is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<crate::BlockEvaluationReport>,
    /// The declared population prior the fit minimized with (issue #202); `objective` is then
    /// the likelihood plus the prior. Omitted for every fit without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_prior: Option<Box<crate::population_prior::PopulationPriorRecord>>,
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
    /// The objective decomposed at the start, at every accepted point and at the final point
    /// (issue #225). Absent on a result written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_decomposition: Option<Box<crate::objective_trace::FitObjectiveDecomposition>>,
}

struct Derivatives {
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
    /// The Laplace log-determinant's gradient alone, in chart order: the secant pair for the
    /// curvature the conditional-term `hessian` omits (issue #246).
    logdet_gradient: Vec<f64>,
    /// Whether `hessian` already holds the log-determinant's exact curvature (the `exact`
    /// candidate, issue #293), so no secant estimate is added to it.
    exact_logdet_curvature: bool,
    /// Per subject: accepted mode and `d(x_hat)/d(theta)` in theta order.
    sensitivities: Vec<(SubjectId, Vec<f64>, Vec<Vec<f64>>)>,
}

/// The occasion-aware population evaluation this fitter accepts every step against: the exact
/// joint Laplace treatment at the policy's mode-search tolerance and budget.
pub fn settings_for(policy: &RuntimePolicy) -> OccasionPopulationSettings {
    OccasionPopulationSettings {
        treatment: OccasionPopulationTreatment::JointLaplace,
        tolerance: policy.eta_tolerance,
        max_iterations: policy.eta_max_iterations,
        generic_ode_solver: policy.generic_ode_solver,
        population_carry_over_budget: None,
    }
}

fn objective_at(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&OccasionSubjectModeCache>,
    counters: &mut OccasionFitCounters,
    evaluations: &mut BlockEvaluations,
) -> Result<(f64, OccasionPopulationEvaluation)> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    let (objective, evaluation) =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
            objective_at_in_region(model, population, policy, cache, counters)
        })??;
    // An evaluation with a value: the one a trial is adopted or refused on.
    evaluations.record(of_occasion_evaluation(&evaluation));
    Ok((objective, evaluation))
}

/// [`objective_at`], inside the region it opened.
fn objective_at_in_region(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&OccasionSubjectModeCache>,
    counters: &mut OccasionFitCounters,
) -> Result<(f64, OccasionPopulationEvaluation)> {
    let evaluation = evaluate_population_occasion_aware_with_cache(
        model,
        population,
        &settings_for(policy),
        cache,
    )?;
    counters.objective_evaluations += 1;
    counters.inner_newton_iterations += evaluation
        .subjects
        .iter()
        .filter_map(|outcome| match outcome {
            mantra_engine::occasion_population::OccasionSubjectOutcome::Evaluated(s) => {
                Some(s.iterations)
            }
            _ => None,
        })
        .sum::<usize>();
    let objective = evaluation.objective.ok_or_else(|| {
        // Which subjects, and why: a trial refused on this error names them in the trace.
        let failed: Vec<String> = evaluation
            .subjects
            .iter()
            .filter_map(|outcome| match outcome {
                mantra_engine::occasion_population::OccasionSubjectOutcome::Failed(failure) => {
                    Some(format!("{} ({})", failure.subject.0, failure.message))
                }
                _ => None,
            })
            .collect();
        MantraError::Numerical(format!(
            "{} of {} subjects failed evaluation at this point: {}",
            evaluation.failed_subjects,
            evaluation.total_subjects,
            crate::conditional_hessian_audit::named(&failed, |failure| failure.clone())
        ))
    })?;
    Ok((objective, evaluation))
}

#[allow(clippy::too_many_arguments)]
fn derivatives_at(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    closure_policy: &RuntimePolicy,
    closure_settings: &OccasionClosureSettings,
    inner: OccasionInnerTreatment,
    coordinates: &JointCoordinates,
    cache: Option<&OccasionSubjectModeCache>,
    counters: &mut OccasionFitCounters,
    evaluations: &mut BlockEvaluations,
) -> Result<(Derivatives, OccasionPopulationClosure)> {
    let closure = population_occasion_laplace_nll_closure(
        model,
        population,
        closure_policy,
        closure_settings,
        cache,
    )?;
    counters.closure_evaluations += 1;
    // Under the inexact-inner treatment the closure's searches are capped by declaration, so
    // one that stopped at its cap is the treatment and not a finding; a damped factor is one
    // under any treatment.
    let capped_by_declaration = matches!(inner, OccasionInnerTreatment::InexactInner { .. });
    evaluations.record(closure.block_evaluations().into_iter().map(|block| {
        if capped_by_declaration {
            block.with_declared_cap()
        } else {
            block
        }
    }));
    counters.inner_newton_iterations +=
        closure.subjects.iter().map(|s| s.iterations).sum::<usize>();
    // The closure's theta is `[fixed; residual; omega; pi; rho]`; the fit's chart keeps residual
    // last.
    let layout = coordinates.layout();
    let d = layout.dimension();
    let theta_index = |i: usize| {
        layout
            .theta_index(i)
            .expect("an occasion fit has no block outside theta")
    };
    let mut theta_gradient = closure.gradient.gradient.values.clone();
    if matches!(inner, OccasionInnerTreatment::InexactInner { .. }) {
        for subject in &closure.subjects {
            for (total, value) in theta_gradient
                .iter_mut()
                .zip(&subject.inexact_inner_correction)
            {
                *total += value;
            }
        }
    }
    let theta_hessian = &closure.conditional_hessian.information.values;
    let logdet_hessian = closure.logdet_hessian.as_ref();
    let mut gradient = vec![0.0; d];
    let mut logdet_gradient = vec![0.0; d];
    let mut hessian = vec![vec![0.0; d]; d];
    for i in 0..d {
        let ti = theta_index(i);
        gradient[i] = theta_gradient[ti];
        logdet_gradient[i] = closure
            .subjects
            .iter()
            .map(|s| s.logdet_gradient[ti])
            .sum::<f64>();
        for j in 0..d {
            let tj = theta_index(j);
            hessian[i][j] = theta_hessian[ti][tj]
                + logdet_hessian.map_or(0.0, |logdet_hessian| logdet_hessian[ti][tj]);
        }
    }
    let sensitivities = closure
        .subjects
        .iter()
        .map(|s| {
            (
                s.subject.clone(),
                s.mode.clone(),
                s.latent_theta_sensitivity.clone(),
            )
        })
        .collect();
    Ok((
        Derivatives {
            gradient,
            hessian,
            logdet_gradient,
            exact_logdet_curvature: logdet_hessian.is_some(),
            sensitivities,
        },
        closure,
    ))
}

/// Adds the population prior's gradient and exact Hessian at `point` (issue #202). The
/// log-determinant gradient the secant model differences is the likelihood's alone.
fn add_prior_derivatives(
    prior: &Option<crate::run_context::RunPopulationPrior>,
    point: &[f64],
    derivatives: &mut Derivatives,
) -> Result<()> {
    let Some(prior) = prior else {
        return Ok(());
    };
    let term = prior.bound.term(point)?;
    for (value, add) in derivatives.gradient.iter_mut().zip(&term.gradient) {
        *value += add;
    }
    for (row, add_row) in derivatives.hessian.iter_mut().zip(&term.hessian) {
        for (value, add) in row.iter_mut().zip(add_row) {
            *value += add;
        }
    }
    Ok(())
}

/// The predicted seeds for a trial at `candidate` from the last accepted point `base`.
fn predicted_cache(
    derivatives: &Derivatives,
    base: &JointCoordinates,
    candidate: &JointCoordinates,
    cache: &OccasionSubjectModeCache,
) -> OccasionSubjectModeCache {
    let delta: Vec<f64> = candidate
        .to_theta_order_vec()
        .iter()
        .zip(base.to_theta_order_vec())
        .map(|(c, b)| c - b)
        .collect();
    let mut predicted = cache.clone();
    for (subject, mode, sensitivity) in &derivatives.sensitivities {
        let seed: Vec<f64> = mode
            .iter()
            .zip(sensitivity)
            .map(|(x, row)| x + row.iter().zip(&delta).map(|(s, d)| s * d).sum::<f64>())
            .collect();
        if seed.iter().all(|v| v.is_finite()) {
            predicted.record(subject.clone(), seed);
        }
    }
    predicted
}

/// The occasion-aware fit as a trust-region problem: the exact conditional-term Hessian plus an
/// SR1 estimate of the log-determinant curvature, under the block-diagonal expected-information
/// metric.
pub(crate) struct OccasionProblem<'a> {
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    config: &'a OccasionFitConfig,
    closure_policy: RuntimePolicy,
    closure_settings: OccasionClosureSettings,
    use_cache: bool,
    counters: OccasionFitCounters,
    cache: OccasionSubjectModeCache,
    model: ExecutableModelPlan,
    coordinates: JointCoordinates,
    point: Vec<f64>,
    objective: f64,
    evaluation: OccasionPopulationEvaluation,
    derivatives: Derivatives,
    logdet_curvature: Vec<Vec<f64>>,
    metric: Vec<Vec<f64>>,
    metric_factor: Vec<Vec<f64>>,
    /// Whether `metric` is the expected information or the identity (issue #314).
    metric_kind: ProblemMetric,
    trace: Vec<FitIteration>,
    /// What every evaluation the fit ran said of each subject's block (issue #276). A log of
    /// evaluations, not part of the point: a commit that fails keeps what it logged.
    evaluations: BlockEvaluations,
    /// The fit's population prior (issue #202), bound to the occasion chart.
    prior: Option<crate::run_context::RunPopulationPrior>,
    /// The objective decomposed at the start and at every committed point (issue #225).
    decompositions: crate::objective_trace::AcceptedDecompositions,
    /// What the next trace entry's iteration is numbered after: a run resumed from lower modes
    /// continues the trace (issue #400).
    iteration_offset: usize,
}

pub(crate) struct OccasionCandidate {
    model: ExecutableModelPlan,
    coordinates: JointCoordinates,
    point: Vec<f64>,
    objective: f64,
    evaluation: OccasionPopulationEvaluation,
}

impl<'a> OccasionProblem<'a> {
    /// The problem a fit under `config` runs, at its start point.
    #[cfg(test)]
    pub(crate) fn for_fit(
        initial: &ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        config: &'a OccasionFitConfig,
    ) -> Result<Self> {
        Self::for_fit_with(
            initial,
            population,
            policy,
            config,
            ProblemMetric::ExpectedInformation,
        )
    }

    /// [`Self::for_fit`] carrying `metric_kind` (issue #314).
    pub(crate) fn for_fit_with(
        initial: &ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        config: &'a OccasionFitConfig,
        metric_kind: ProblemMetric,
    ) -> Result<Self> {
        let use_cache = !matches!(config.inner, OccasionInnerTreatment::ColdStart);
        let closure_policy = match config.inner {
            OccasionInnerTreatment::InexactInner {
                max_inner_iterations,
            } => RuntimePolicy {
                eta_max_iterations: max_inner_iterations,
                ..policy.clone()
            },
            _ => policy.clone(),
        };
        let closure_settings = OccasionClosureSettings {
            logdet_gradient: config.logdet_gradient,
        };
        Self::start(
            initial,
            population,
            policy,
            config,
            closure_policy,
            closure_settings,
            use_cache,
            metric_kind,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn start(
        initial: &ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        config: &'a OccasionFitConfig,
        closure_policy: RuntimePolicy,
        closure_settings: OccasionClosureSettings,
        use_cache: bool,
        metric_kind: ProblemMetric,
    ) -> Result<Self> {
        let mut counters = OccasionFitCounters::default();
        let mut evaluations = BlockEvaluations::default();
        let mut cache = OccasionSubjectModeCache::new();
        let model = initial.clone();
        let coordinates = read_coordinates(&model)?;
        let point = coordinates.to_vec();
        let prior = crate::run_context::RunPopulationPrior::of(&config.fit, &model)?;

        let (objective, evaluation) = objective_at(
            &model,
            population,
            policy,
            None,
            &mut counters,
            &mut evaluations,
        )?;
        let objective = match &prior {
            Some(prior) => objective + prior.value_at(&model)?,
            None => objective,
        };
        if use_cache {
            cache.record_from_evaluation(&evaluation);
        }
        let seeds = use_cache.then(|| cache.clone());
        let (mut derivatives, closure) = derivatives_at(
            &model,
            population,
            &closure_policy,
            &closure_settings,
            config.inner,
            &coordinates,
            seeds.as_ref(),
            &mut counters,
            &mut evaluations,
        )?;
        add_prior_derivatives(&prior, &point, &mut derivatives)?;
        if use_cache && !matches!(config.inner, OccasionInnerTreatment::InexactInner { .. }) {
            closure.record_modes(&mut cache);
        }
        let (metric, metric_factor) = match metric_kind {
            ProblemMetric::ExpectedInformation => {
                let seeds_for_metric = use_cache.then(|| cache.clone());
                assemble_occasion_metric(
                    &model,
                    population,
                    policy,
                    &config.fit,
                    config.metric_density,
                    seeds_for_metric.as_ref(),
                    prior.as_ref().map(|prior| &prior.bound),
                )?
            }
            ProblemMetric::Identity => (identity_metric(point.len()), identity_metric(point.len())),
        };
        let logdet_curvature = vec![vec![0.0; point.len()]; point.len()];
        let start_prior = match &prior {
            Some(prior) => Some(prior.value_at(&model)?),
            None => None,
        };
        let decompositions = crate::objective_trace::AcceptedDecompositions::new(
            crate::objective_trace::occasion_point(&evaluation, start_prior, true),
        );
        Ok(Self {
            decompositions,
            population,
            policy,
            config,
            closure_policy,
            closure_settings,
            use_cache,
            counters,
            cache,
            model,
            coordinates,
            point,
            objective,
            evaluation,
            derivatives,
            logdet_curvature,
            metric,
            metric_factor,
            metric_kind,
            trace: Vec::new(),
            evaluations,
            prior,
            iteration_offset: 0,
        })
    }
}

impl OccasionProblem<'_> {
    /// The current point evaluated with every search started at `seeds`, or at the prior mean with
    /// `None`, and its objective with the population prior: an evaluation the fit ran, so counted
    /// and recorded as a trial's is.
    fn evaluate_current_from(
        &mut self,
        seeds: Option<&OccasionSubjectModeCache>,
    ) -> Result<(f64, OccasionPopulationEvaluation)> {
        let (objective, evaluation) = objective_at(
            &self.model,
            self.population,
            self.policy,
            seeds,
            &mut self.counters,
            &mut self.evaluations,
        )?;
        let objective = match &self.prior {
            Some(prior) => objective + prior.value_at(&self.model)?,
            None => objective,
        };
        Ok((objective, evaluation))
    }

    /// Makes `candidate` the current point, with the derivatives and metric there. `step` is the
    /// step that reached it, or `None` for the current point evaluated afresh (issue #408): the
    /// secant estimate of the log-determinant curvature, which reads a step, is then left as it
    /// is. An error puts back the point and the cache.
    fn adopt(&mut self, candidate: OccasionCandidate, step: Option<&[f64]>) -> Result<()> {
        let previous = OccasionCandidate {
            model: std::mem::replace(&mut self.model, candidate.model),
            coordinates: std::mem::replace(&mut self.coordinates, candidate.coordinates),
            point: std::mem::replace(&mut self.point, candidate.point),
            objective: std::mem::replace(&mut self.objective, candidate.objective),
            evaluation: std::mem::replace(&mut self.evaluation, candidate.evaluation),
        };
        let previous_cache = self.cache.clone();
        if self.use_cache {
            self.cache.record_from_evaluation(&self.evaluation);
        }
        let refreshed = self.refresh_at_adopted_point(step);
        if refreshed.is_err() {
            self.model = previous.model;
            self.coordinates = previous.coordinates;
            self.point = previous.point;
            self.objective = previous.objective;
            self.evaluation = previous.evaluation;
            self.cache = previous_cache;
        } else {
            if step.is_none() {
                self.decompositions
                    .next_is(crate::objective_trace::AcceptanceCause::ColdReevaluation);
            }
            let point = self.point_decomposition(false);
            self.decompositions.accept(point);
        }
        refreshed
    }

    /// The derivatives, the log-determinant curvature estimate and the metric at the point
    /// [`Self::adopt`] just adopted, reached by `step`. Nothing of the previous point's is
    /// replaced until all of them exist; the mode cache is the caller's to put back.
    fn refresh_at_adopted_point(&mut self, step: Option<&[f64]>) -> Result<()> {
        let seeds = self.use_cache.then(|| self.cache.clone());
        let (mut next, closure) = derivatives_at(
            &self.model,
            self.population,
            &self.closure_policy,
            &self.closure_settings,
            self.config.inner,
            &self.coordinates,
            seeds.as_ref(),
            &mut self.counters,
            &mut self.evaluations,
        )?;
        add_prior_derivatives(&self.prior, &self.point, &mut next)?;
        if self.use_cache
            && !matches!(
                self.config.inner,
                OccasionInnerTreatment::InexactInner { .. }
            )
        {
            closure.record_modes(&mut self.cache);
        }
        #[cfg(test)]
        refresh_fault::check(refresh_fault::Stage::Derivatives)?;
        let metric = match self.metric_kind {
            ProblemMetric::ExpectedInformation => {
                let seeds_for_metric = self.use_cache.then(|| self.cache.clone());
                Some(assemble_occasion_metric(
                    &self.model,
                    self.population,
                    self.policy,
                    &self.config.fit,
                    self.config.metric_density,
                    seeds_for_metric.as_ref(),
                    self.prior.as_ref().map(|prior| &prior.bound),
                )?)
            }
            ProblemMetric::Identity => None,
        };
        #[cfg(test)]
        refresh_fault::check(refresh_fault::Stage::Metric)?;
        // Under the exact candidate the Hessian already carries this curvature (issue #293).
        if let (Some(step), false) = (step, next.exact_logdet_curvature) {
            let logdet_change: Vec<f64> = next
                .logdet_gradient
                .iter()
                .zip(&self.derivatives.logdet_gradient)
                .map(|(n, o)| n - o)
                .collect();
            sr1_update(&mut self.logdet_curvature, step, &logdet_change);
        }
        self.derivatives = next;
        if let Some(metric) = metric {
            (self.metric, self.metric_factor) = metric;
        }
        Ok(())
    }
}

#[cfg(test)]
impl CommitProbe for OccasionProblem<'_> {
    fn hidden_state(&self) -> String {
        format!(
            "{:?}",
            (
                &self.model.model,
                self.coordinates.to_vec(),
                &self.evaluation,
                &self.cache,
                &self.derivatives.logdet_gradient,
                &self.derivatives.sensitivities,
                &self.logdet_curvature,
            )
        )
    }
    fn trial(candidate: &OccasionCandidate) -> String {
        format!("{:?}", (&candidate.evaluation, candidate.objective))
    }
    fn trace(&self) -> &[FitIteration] {
        &self.trace
    }
}

impl TrustRegionProblem for OccasionProblem<'_> {
    type Candidate = OccasionCandidate;

    fn conventional_geometry(
        &self,
        request: &crate::ConventionalTrustRegion,
    ) -> Result<crate::StepGeometry> {
        crate::trust_region::plan_chart_geometry(
            mantra_engine::LatentStructure::Occasion,
            &self.model,
            &self.point,
            request,
        )
    }

    fn point(&self) -> &[f64] {
        &self.point
    }
    fn objective(&self) -> f64 {
        self.objective
    }
    fn gradient(&self) -> &[f64] {
        &self.derivatives.gradient
    }
    fn metric(&self) -> &[Vec<f64>] {
        &self.metric
    }
    fn metric_factor(&self) -> &[Vec<f64>] {
        &self.metric_factor
    }
    fn hessian(&self) -> Box<dyn MatrixFreeOperator + '_> {
        Box::new(model_hessian(
            &self.derivatives.hessian,
            &self.logdet_curvature,
        ))
    }

    fn evaluate(&mut self, mut point: Vec<f64>) -> Result<OccasionCandidate> {
        crate::canonicalize_fixed_coordinates(&self.model, &mut point);
        let coordinates = self.coordinates.with_vec(&point);
        let trial_cache = match self.config.inner {
            OccasionInnerTreatment::ColdStart => None,
            OccasionInnerTreatment::WarmStart => Some(self.cache.clone()),
            OccasionInnerTreatment::WarmStartWithPredictor
            | OccasionInnerTreatment::InexactInner { .. } => Some(predicted_cache(
                &self.derivatives,
                &self.coordinates,
                &coordinates,
                &self.cache,
            )),
        };
        let model = apply_coordinates(&self.model, &coordinates)?;
        crate::chart::require_covariance_pivots_above_floor(
            &model,
            self.config.fit.covariance_pivot_floor()?,
        )?;
        let (objective, evaluation) = objective_at(
            &model,
            self.population,
            self.policy,
            trial_cache.as_ref(),
            &mut self.counters,
            &mut self.evaluations,
        )?;
        let objective = match &self.prior {
            Some(prior) => objective + prior.value_at(&model)?,
            None => objective,
        };
        Ok(OccasionCandidate {
            model,
            coordinates,
            point,
            objective,
            evaluation,
        })
    }
    fn actual_reduction(&self, candidate: &OccasionCandidate) -> Option<f64> {
        Some(self.objective - candidate.objective)
    }
    fn commit(&mut self, candidate: OccasionCandidate, _iteration: usize) -> Result<()> {
        let step_vec: Vec<f64> = candidate
            .point
            .iter()
            .zip(&self.point)
            .map(|(c, x)| c - x)
            .collect();
        self.adopt(candidate, Some(&step_vec))
    }
    fn reevaluate_cold(&mut self) -> Result<Option<f64>> {
        use crate::structured_two_start::{compare, kept_from_warm_start};
        if self.has_no_latent_vector() {
            return Ok(None);
        }
        let (fresh, cold) = self.evaluate_current_from(None)?;
        let modes = compare(
            &occasion_searches(&self.evaluation),
            &occasion_searches(&cold),
        );
        let kept = kept_from_warm_start(&modes);
        let (objective, evaluation) = if kept.is_empty() {
            (fresh, cold)
        } else {
            let seeds = modes_with(&cold, &self.evaluation, &kept);
            self.evaluate_current_from(Some(&seeds))?
        };
        let candidate = OccasionCandidate {
            model: self.model.clone(),
            coordinates: self.coordinates.clone(),
            point: self.point.clone(),
            objective,
            evaluation,
        };
        self.adopt(candidate, None)?;
        Ok(Some(fresh))
    }
    fn reevaluated_block(&self) -> &'static str {
        crate::structured_two_start::StructuredTwoStart::block_kind(self).noun(1)
    }
    fn record(&mut self, entry: FitIteration) {
        let entry = FitIteration {
            iteration: entry.iteration + self.iteration_offset,
            ..entry
        };
        self.decompositions.label(&entry);
        self.trace.push(crate::run_context::stamped(entry));
    }
    fn block_curvatures(&self) -> Vec<mantra_engine::prior_whitened_curvature::BlockCurvature> {
        mantra_engine::prior_whitened_curvature::occasion_block_curvatures(
            &self.model,
            self.population,
            &self.evaluation,
            self.policy.generic_ode_solver,
        )
    }
}

/// Each evaluated subject's `[eta; kappa]` search (issue #400).
fn occasion_searches(
    evaluation: &OccasionPopulationEvaluation,
) -> Vec<crate::structured_two_start::UnitSearch> {
    evaluation
        .subjects
        .iter()
        .filter_map(|outcome| match outcome {
            mantra_engine::occasion_population::OccasionSubjectOutcome::Evaluated(subject) => {
                Some(crate::structured_two_start::UnitSearch {
                    label: subject.subject.0.clone(),
                    class: None,
                    joint_objective: subject.conditional_nll,
                    term: subject.laplace_nll,
                    converged: subject.converged,
                })
            }
            _ => None,
        })
        .collect()
}

/// `base`'s modes, with `other`'s for the subjects in `kept`.
fn modes_with(
    base: &OccasionPopulationEvaluation,
    other: &OccasionPopulationEvaluation,
    kept: &std::collections::BTreeSet<(String, Option<String>)>,
) -> OccasionSubjectModeCache {
    let mut seeds = OccasionSubjectModeCache::new();
    seeds.record_from_evaluation(base);
    for outcome in &other.subjects {
        if let mantra_engine::occasion_population::OccasionSubjectOutcome::Evaluated(subject) =
            outcome
        {
            if kept.contains(&(subject.subject.0.clone(), None)) {
                seeds.record(subject.subject.clone(), subject.mode.clone());
            }
        }
    }
    seeds
}

impl crate::structured_two_start::StructuredTwoStart for OccasionProblem<'_> {
    fn block_kind(&self) -> crate::BlockKind {
        crate::BlockKind::SubjectWithOccasions
    }
    fn closing_comparison(
        &mut self,
    ) -> Result<crate::structured_two_start::ClosingComparison<OccasionCandidate>> {
        use crate::structured_two_start::{compare, kept_from_prior_mean, ClosingComparison};
        if self.has_no_latent_vector() {
            return Ok(ClosingComparison::unchanged(Vec::new()));
        }
        // Every subject from the prior mean.
        let Ok((_, cold)) = self.evaluate_current_from(None) else {
            return Ok(ClosingComparison::unchanged(Vec::new()));
        };
        let modes = compare(
            &occasion_searches(&self.evaluation),
            &occasion_searches(&cold),
        );
        let kept = kept_from_prior_mean(&modes);
        if kept.is_empty() {
            return Ok(ClosingComparison::unchanged(modes));
        }
        let seeds = modes_with(&self.evaluation, &cold, &kept);
        let Ok((objective, evaluation)) = self.evaluate_current_from(Some(&seeds)) else {
            return Ok(ClosingComparison::unchanged(modes));
        };
        Ok(ClosingComparison {
            modes,
            kept: Some((
                OccasionCandidate {
                    model: self.model.clone(),
                    coordinates: self.coordinates.clone(),
                    point: self.point.clone(),
                    objective,
                    evaluation,
                },
                objective,
            )),
        })
    }
    fn iterations_recorded(&self) -> usize {
        self.trace.len()
    }
    fn set_iteration_offset(&mut self, offset: usize) {
        self.iteration_offset = offset;
    }
    fn next_is_lower_modes(&mut self) {
        self.decompositions
            .next_is(crate::objective_trace::AcceptanceCause::LowerModes);
    }
    #[cfg(test)]
    fn model_id_for_test(&self) -> String {
        self.model.model.id.0.clone()
    }
    #[cfg(test)]
    fn rewarm_for_test(&mut self, value: f64) -> Result<()> {
        let mut seeds = OccasionSubjectModeCache::new();
        for outcome in &self.evaluation.subjects {
            if let mantra_engine::occasion_population::OccasionSubjectOutcome::Evaluated(subject) =
                outcome
            {
                seeds.record(subject.subject.clone(), vec![value; subject.mode.len()]);
            }
        }
        let (objective, evaluation) = objective_at(
            &self.model,
            self.population,
            self.policy,
            Some(&seeds),
            &mut self.counters,
            &mut self.evaluations,
        )?;
        self.objective = match &self.prior {
            Some(prior) => objective + prior.value_at(&self.model)?,
            None => objective,
        };
        self.cache = OccasionSubjectModeCache::new();
        self.cache.record_from_evaluation(&evaluation);
        self.evaluation = evaluation;
        Ok(())
    }
}

impl OccasionProblem<'_> {
    /// Whether the plan has no random effect at any level, so no mode search to start twice.
    fn has_no_latent_vector(&self) -> bool {
        self.model.eta_dimension() == 0 && self.model.occasion_block.is_none()
    }

    /// The current point decomposed, with the population prior's term (issue #225).
    fn point_decomposition(
        &self,
        with_units: bool,
    ) -> Option<crate::objective_trace::PointDecomposition> {
        let prior = match &self.prior {
            Some(prior) => Some(prior.value_at(&self.model).ok()?),
            None => None,
        };
        crate::objective_trace::occasion_point(&self.evaluation, prior, with_units)
    }
}

impl crate::structured_line_search::StructuredLineSearchProblem for OccasionProblem<'_> {
    fn line_search_noise_floor(&self) -> f64 {
        // The prior is computed in closed form: only the likelihood carries evaluation noise.
        mantra_engine::population_objective_noise_floor(
            &self.model,
            self.policy,
            self.evaluation.objective.unwrap_or(self.objective),
        )
    }
    fn fixed_effect_count(&self) -> usize {
        self.coordinates.fixed().len()
    }
    fn chart_units(&self) -> Result<Vec<crate::chart_units::ChartUnit>> {
        use crate::chart_units::{chart_units_in, ChartBlock};
        chart_units_in(
            &self.model,
            &[
                ChartBlock::Fixed,
                ChartBlock::Omega,
                ChartBlock::Pi,
                ChartBlock::Rho,
                ChartBlock::Residual,
            ],
        )
    }
    fn coordinate_name(&self, index: usize) -> String {
        crate::trust_region::plan_coordinate_name(
            mantra_engine::LatentStructure::Occasion,
            &self.model,
            &self.point,
            index,
        )
    }
    fn chart_coordinates(&self) -> Result<Vec<mantra_model::chart_coordinate::ChartCoordinate>> {
        crate::trust_region::plan_chart_coordinates(
            mantra_engine::LatentStructure::Occasion,
            &self.model,
            &self.point,
        )
    }
}

/// Fits a model with an occasion-level random-effect block (see the module doc).
pub fn fit_trust_region_occasion(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &OccasionFitConfig,
) -> Result<OccasionFitResult> {
    fit_occasion(
        crate::OptimizerKind::Rtr,
        initial,
        population,
        policy,
        config,
    )
}

/// [`fit_trust_region_occasion`]'s plan fitted with `optimizer`: `rtr`'s trust region or a
/// line-search optimizer stepping the same exact objective under the same inner treatment (issue
/// #314, `structured_line_search.rs`).
pub fn fit_occasion(
    optimizer: crate::OptimizerKind,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &OccasionFitConfig,
) -> Result<OccasionFitResult> {
    let driver = StructuredDriver::of(
        optimizer,
        mantra_engine::LatentStructure::Occasion,
        "fit_occasion",
    )?;
    fit_occasion_driven(driver, initial, population, policy, config)
}

/// [`fit_occasion`] under `driver`.
pub(crate) fn fit_occasion_driven(
    driver: StructuredDriver,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &OccasionFitConfig,
) -> Result<OccasionFitResult> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        fit_occasion_in_region(driver, initial, population, policy, config)
    })?
}

/// [`fit_occasion_driven`], inside the region it opened.
fn fit_occasion_in_region(
    driver: StructuredDriver,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &OccasionFitConfig,
) -> Result<OccasionFitResult> {
    // Per-thread counters outlive a fit; start this one's trace from zero.
    mantra_engine::eval_counts::reset();
    config
        .fit
        .validate_for(driver.family(), "fit_trust_region_occasion")?;
    config.fit.conditional_hessian_flag_below()?;
    crate::marginal_approximation::reject_for_entry_point(
        config.fit.marginal_approximation,
        "fit_trust_region_occasion",
    )?;
    crate::saddle_audit::reject_for_entry_point(&config.fit, "fit_trust_region_occasion")?;
    if initial.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "fit_trust_region_occasion needs an occasion-level random-effect block; \
             use fit_with_optimizer for an eta-only model"
                .into(),
        ));
    }
    initial.reject_structured_omega("fit_trust_region_occasion")?;
    // Issue #81 axis 3 phase 8d: `occasion_expected_information_blocks_cached`/
    // `conditional_nll_occasion_aware_joint_gradient_hessian_and_period`/
    // `evaluate_subject_occasion_aware_laplace_detailed_and_period` all now resolve a Subject-,
    // Occasion-, or Period-level residual-effect binding correctly (phases 8b/8d); Group still
    // needs its own block-elimination-aware structure (phase 9), so it stays rejected by name here.
    mantra_engine::reject_group_residual_effect_bindings(initial, "fit_trust_region_occasion")?;
    let fit = &config.fit;
    crate::clear_closure_cache();
    let metric_kind = if driver.needs_expected_metric(true) {
        ProblemMetric::ExpectedInformation
    } else {
        ProblemMetric::Identity
    };
    let mut problem =
        OccasionProblem::for_fit_with(initial, population, policy, config, metric_kind)?;
    // The shared plateau rule, with its tiny-step gate (issue #246: a relative-reduction rule
    // with no step gate declared convergence at gradient norm ~0.1 against a 1e-3 tolerance,
    // stopping along the CL-Omega valley at start-dependent objectives).
    let (outcome, closing) =
        crate::structured_line_search::drive_with_two_starts(&mut problem, driver, fit)?;
    let converged = outcome.converged;
    let final_point = problem.point_decomposition(true);
    let OccasionProblem {
        model,
        objective: current_obj,
        evaluation: current_eval,
        counters,
        trace,
        evaluations,
        prior,
        decompositions,
        ..
    } = problem;
    let objective_decomposition = Some(Box::new(decompositions.finish(
        mantra_model::LAPLACE_CONTINUOUS_NAME,
        driver.trace_kind(),
        final_point,
    )));
    // A maximum a posteriori fit (issue #202): the objective's parts, and the prior's record.
    let population_prior = match &prior {
        Some(prior) => {
            let values = prior.resolved.factor_values_at_plan(&model)?;
            let likelihood = current_eval.objective.ok_or_else(|| {
                MantraError::Numerical("the fitted point has no likelihood value".into())
            })?;
            Some(Box::new(prior.resolved.record(
                mantra_model::LAPLACE_CONTINUOUS_NAME,
                likelihood,
                &values,
            )))
        }
        None => None,
    };

    let mut boundary_diagnostics = crate::finalize::structured_fitted_point_diagnostics(
        &model,
        outcome
            .stopped_at_noise_floor
            .then(|| crate::acceptance::resolution_stop_diagnostic(driver.resolution_stop())),
        crate::finalize::non_converged_modes_line(
            current_eval.non_converged_subjects,
            current_eval.total_subjects,
            "subjects",
            "[eta; kappa]",
            false,
        ),
        crate::finalize::uninformed_occasion_block_diagnostics,
        fit.covariance_pivot_floor()?,
    )?;
    // How the fit's own metric was built (issue #390): never a boundary finding.
    let mut fit_metric_provenance = Vec::new();
    let (eta_zero_assemblies, conditional_assemblies) = crate::auto_fixed_metric_assemblies();
    if fit.fixed_effect_metric == FixedEffectMetric::Auto && conditional_assemblies > 0 {
        fit_metric_provenance.push(format!(
            "fixed_effect_metric = Auto replaced the latent=0 expected-information fixed-effect \
             metric block with conditional Gauss-Newton at each subject's joint [eta; kappa] mode \
             in {conditional_assemblies} of {} metric assemblies, because the latent=0 block was \
             numerically rank-deficient there (a fixed parameter the latent=0 linearization \
             carries no information on, e.g. a random_effect_transforms shape parameter on an \
             eta or a kappa; issues #190/#191)",
            eta_zero_assemblies + conditional_assemblies
        ));
    }
    let (monte_carlo_assemblies, monte_carlo_failed) = crate::monte_carlo_metric_counts();
    if monte_carlo_assemblies > 0 {
        fit_metric_provenance.push(format!(
            "the metric came from the Monte Carlo score outer product of the occasion-aware closure in \
             {monte_carlo_assemblies} assemblies ({} simulated population replicates each, seed {}): \
             the likelihood has no usable per-record Fisher weight (a latent chain, or a family with \
             no closed form); the fixed, Omega, Pi and residual blocks are the diagonal blocks of that \
             estimate, a noisy preconditioner, not an exact expected information",
            crate::MONTE_CARLO_METRIC_SAMPLES,
            crate::MONTE_CARLO_METRIC_SEED
        ));
    }
    if monte_carlo_failed > 0 {
        fit_metric_provenance.push(format!(
            "{monte_carlo_failed} simulated subject evaluation(s) failed while assembling the Monte \
             Carlo metric and were left out of its averages"
        ));
    }
    let fixed_metric_note = match fit.fixed_effect_metric {
        FixedEffectMetric::EtaZeroExpected => String::new(),
        FixedEffectMetric::ConditionalGaussNewton => {
            "; fixed-effect block: conditional Gauss-Newton at each subject's joint [eta; kappa] \
             mode"
                .to_string()
        }
        FixedEffectMetric::Auto if conditional_assemblies > 0 => {
            "; fixed-effect block: auto (latent=0 expected block, replaced by conditional \
             Gauss-Newton at each subject's joint [eta; kappa] mode where rank-deficient)"
                .to_string()
        }
        FixedEffectMetric::Auto => String::new(),
    };
    let logdet = match config.logdet_gradient {
        LogdetGradientCandidate::Excluded => "excluded".to_string(),
        LogdetGradientCandidate::CentralFiniteDifference { step } => {
            format!("central finite difference (step {step:e}) with re-solved modes")
        }
        LogdetGradientCandidate::LinearizedModeCentralFiniteDifference { step } => {
            format!(
                "central finite difference (step {step:e}) along the implicit-function-theorem \
                 mode path, no mode re-solve"
            )
        }
        LogdetGradientCandidate::OccasionBlockDirectionalContraction { fallback_step } => {
            format!(
                "occasion-block directional contraction (approximate, not validated as a \
default; omega/pi fallback step {fallback_step:e})"
            )
        }
        LogdetGradientCandidate::Exact => {
            "exact gradient and Hessian (fourth-order pass at the global width)".to_string()
        }
    };
    let block_evaluations = crate::block_evaluations::report(
        &evaluations,
        crate::BlockKind::SubjectWithOccasions,
        current_eval.total_subjects,
        &of_occasion_evaluation(&current_eval),
        &mut boundary_diagnostics,
    );
    let conditional_hessian_audit = crate::conditional_hessian_audit::attach(
        crate::conditional_hessian_audit::audit_blocks(
            &mantra_engine::prior_whitened_curvature::occasion_block_curvatures(
                &model,
                population,
                &current_eval,
                policy.generic_ode_solver,
            ),
            &crate::conditional_hessian_audit::AuditContext::structured(
                crate::BlockKind::SubjectWithOccasions,
                "fit_trust_region_occasion",
                current_eval.failed_subjects,
            )
            .with_start_dependent_modes(closing.modes.clone()),
            fit.conditional_hessian_flag_below()?,
        ),
        &mut boundary_diagnostics,
    );
    boundary_diagnostics.extend(closing.boundary_lines());
    let fitted_hash = mantra_model::scientific_model_semantic_hash(&model.model)?;
    let diagnostics = mantra_engine::compute_population_diagnostics_for_occasion_block(
        &model,
        population,
        &fitted_hash,
        &current_eval,
        &mantra_engine::OccasionDiagnosticsRequest::default(),
        policy,
        &mantra_engine::DiagnosticsConfig::default(),
    );
    let (diagnostics, diagnostics_unavailable) = match diagnostics {
        Ok(report) => (Some(report), None),
        Err(error) => (None, Some(error.to_string())),
    };
    let metric_shape = {
        let rho = if model.period_block.is_some() {
            "; rho"
        } else {
            ""
        };
        let kind = if monte_carlo_assemblies > 0 {
            "Monte Carlo score outer product"
        } else {
            "expected-information"
        };
        match config.metric_density {
            OccasionMetricDensity::BlockDiagonal => format!(
                "block-diagonal [fixed; omega; pi{rho}; residual] {kind} metric, cross blocks dropped"
            ),
            OccasionMetricDensity::Dense => format!(
                "[fixed] and dense [omega; pi{rho}; residual] {kind} metric, every cross block among \
                 the covariance and residual coordinates kept, none with the fixed effects"
            ),
        }
    };
    let method = driver.method(&metric_shape).map(|method| {
        format!(
            "{method} under exact joint_laplace over [eta; kappa{}]; log-determinant gradient: \
             {logdet}; inner treatment: {}{fixed_metric_note}",
            if model.period_block.is_some() {
                "; period_kappa"
            } else {
                ""
            },
            config.inner.label()
        )
    });
    let (objective, group_lasso) = crate::group_lasso::structured::report(
        closing.penalized,
        current_obj,
        &mut boundary_diagnostics,
    );
    let mut result = OccasionFitResult {
        objective_decomposition,
        optimizer: format!(
            "{}[occasion; {}]",
            driver.optimizer().name(),
            config.inner.label()
        ),
        metric: method.unwrap_or_else(|| {
            format!(
                "riemannian trust region ({metric_shape}) on log-fixed x log-Cholesky-Omega \
             x log-Cholesky-Pi{} x log-residual; objective: LaplaceContinuous under exact \
             joint_laplace over [eta; kappa{}]; model Hessian: exact conditional-term \
             implicit-function-theorem curvature plus {}; log-determinant gradient: {logdet}; inner \
             treatment: {}{fixed_metric_note}",
                if model.period_block.is_some() {
                    " x log-Cholesky-Rho"
                } else {
                    ""
                },
                if model.period_block.is_some() {
                    "; period_kappa"
                } else {
                    ""
                },
                if config.logdet_gradient == LogdetGradientCandidate::Exact {
                    "the exact Laplace log-determinant curvature"
                } else {
                    "a symmetric-rank-one secant estimate of the Laplace log-determinant curvature"
                },
                config.inner.label()
            )
        }),
        held: model.held_parameter_request(),
        model: model.model.clone(),
        objective,
        converged,
        iterations: trace,
        boundary_diagnostics,
        fit_metric_provenance,
        counters,
        stopped_at_noise_floor: outcome.stopped_at_noise_floor,
        non_converged_subjects: current_eval.non_converged_subjects,
        total_subjects: current_eval.total_subjects,
        occasion_population_evaluation: current_eval,
        diagnostics,
        diagnostics_unavailable,
        uncertainty: None,
        uncertainty_unavailable: None,
        uncertainty_not_applicable: None,
        stopping_policy: config.fit.stopping.recorded(),
        conditional_hessian_audit,
        block_evaluations,
        population_prior,
        global_search: None,
        group_lasso,
    };
    if result.population_prior.is_some() {
        result.metric.push_str(crate::population_prior::METRIC_NOTE);
    }
    Ok(result)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use mantra_data::{compile_events, EventKind, EventRecord, SubjectEvents};
    use mantra_engine::occasion_execution::simulate_subject_occasion_aware;
    use mantra_engine::occasions::build_subject_schedule;
    use mantra_model::{load_model_package, GenericOdeSolverPolicy};
    use mantra_types::SemanticId;
    use serde_json::json;

    /// One-compartment IV bolus, `CL_i = CL exp(ETA_CL + KAPPA_CL)`, additive error, every-dose
    /// independent occasions — the smallest model with every population block (fixed, Omega, Pi,
    /// residual) live.
    pub(crate) fn iov_plan(
        cl: f64,
        v: f64,
        omega_variance: f64,
        pi_variance: f64,
        sigma_add: f64,
    ) -> ExecutableModelPlan {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "occasion-fit-test",
                "parameters": [
                    {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega_variance]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi_variance]],
                     "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                               "before_first_boundary": "own_occasion"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA_CL"},
                            {"op": "random_effect", "id": "KAPPA_CL"}
                        ]}}
                    ]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
                ]
            },
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    pub(crate) const TRUTH: (f64, f64, f64, f64, f64) = (4.0, 20.0, 0.09, 0.04, 0.2);
    pub(crate) const START: (f64, f64, f64, f64, f64) = (3.0, 24.0, 0.04, 0.01, 0.4);

    /// `iov_plan`'s model, with a genuinely-wired (not synthetic no-op) period-level block:
    /// `CL_i` gains an additive `KAPPA_PERIOD` term. The period trigger is "every dose" — the
    /// same as `iov_plan`'s own occasion trigger — so each single-dose occasion instance nests
    /// exactly one period group (`M == K` per subject, issue #81 Stage 2a phase 4).
    pub(crate) fn period_iov_plan(
        cl: f64,
        v: f64,
        omega_variance: f64,
        pi_variance: f64,
        rho_variance: f64,
        sigma_add: f64,
    ) -> ExecutableModelPlan {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "occasion-fit-period-test",
                "parameters": [
                    {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega_variance]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi_variance]],
                     "level": {"occasion": {"trigger": {"kind": "dose", "every_nth": 2}, "sharing": {"mode": "independent"},
                               "before_first_boundary": "own_occasion"}}},
                    {"id": "IOP", "effects": ["KAPPA_PERIOD"], "covariance": [[rho_variance]],
                     "level": {"period": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                               "before_first_boundary": "own_occasion"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "add", "args": [
                                {"op": "random_effect", "id": "ETA_CL"},
                                {"op": "random_effect", "id": "KAPPA_CL"}]},
                            {"op": "random_effect", "id": "KAPPA_PERIOD"}]}}
                    ]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
                ]
            },
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// [`period_iov_plan`] with two effects on each of the occasion and period levels, both reaching
    /// `CL_i` and `V_i`, so that Pi and Rho each have an interior cell to hold (issue #325). `pi`
    /// and `rho` are `[variance_1, covariance, variance_2]`.
    pub(crate) fn two_effect_period_iov_plan(
        cl: f64,
        v: f64,
        omega_variance: f64,
        pi: [f64; 3],
        rho: [f64; 3],
        sigma_add: f64,
    ) -> ExecutableModelPlan {
        let base = period_iov_plan(cl, v, omega_variance, pi[0], rho[0], sigma_add);
        let mut value = serde_json::to_value(&base.model).unwrap();
        for block in value["random_effects"].as_array_mut().unwrap() {
            match block["id"].as_str().unwrap() {
                "IOV" => {
                    block["effects"] = json!(["KAPPA_CL", "KAPPA_V"]);
                    block["covariance"] = json!([[pi[0], pi[1]], [pi[1], pi[2]]]);
                }
                "IOP" => {
                    block["effects"] = json!(["KAPPA_PERIOD", "KAPPA_PERIOD_V"]);
                    block["covariance"] = json!([[rho[0], rho[1]], [rho[1], rho[2]]]);
                }
                _ => {}
            }
        }
        value["individual_parameters"][1]["expression"] = json!({
            "op": "multiply", "args": [
                {"op": "fixed", "id": "V"},
                {"op": "exp", "arg": {"op": "add", "args": [
                    {"op": "random_effect", "id": "KAPPA_V"},
                    {"op": "random_effect", "id": "KAPPA_PERIOD_V"}]}}]
        });
        serde_json::from_value::<ScientificModel>(value)
            .unwrap()
            .compile()
            .unwrap()
    }

    pub(crate) const PERIOD_TRUTH: (f64, f64, f64, f64, f64, f64) =
        (4.0, 20.0, 0.09, 0.04, 0.05, 0.2);
    pub(crate) const PERIOD_START: (f64, f64, f64, f64, f64, f64) =
        (3.0, 24.0, 0.04, 0.01, 0.01, 0.4);

    /// On a [`period_iov_plan`] truth: 4 doses at 0, 12, 24, 36h, one observation after each.
    /// `every_nth: 2` occasion boundaries on doses 1 and 3 give 2 occasion instances of 2 doses
    /// each; the period block's plain "every dose" trigger then opens a *second*, mid-occasion
    /// period group inside each instance — `M == 2*K == 4` per subject, a genuine nesting (period
    /// strictly finer than occasion) rather than the coincident-boundary design that would leave
    /// Pi and Rho statistically unidentifiable from each other.
    pub(crate) fn period_synthetic_cohort(
        truth: &ExecutableModelPlan,
        n: usize,
    ) -> SegmentedPopulation {
        let etas = [
            -0.30, -0.15, -0.05, 0.05, 0.10, 0.20, 0.30, -0.20, 0.15, -0.10,
        ];
        let kappas = [
            (0.10, -0.20),
            (-0.15, 0.25),
            (0.05, 0.05),
            (-0.25, 0.10),
            (0.20, -0.05),
            (-0.10, -0.15),
            (0.30, 0.15),
            (0.00, -0.30),
            (-0.05, 0.20),
            (0.15, 0.00),
        ];
        let period_kappas = [
            (0.08, -0.12),
            (-0.06, 0.14),
            (0.03, 0.02),
            (-0.11, 0.05),
            (0.09, -0.03),
            (-0.05, -0.07),
            (0.12, 0.06),
            (0.00, -0.14),
            (-0.02, 0.09),
            (0.07, 0.00),
        ];
        period_synthetic_cohort_with(truth, n, |i| {
            vec![
                etas[i % etas.len()],
                kappas[i % kappas.len()].0,
                kappas[i % kappas.len()].1,
                period_kappas[i % period_kappas.len()].0,
                period_kappas[i % period_kappas.len()].1,
                period_kappas[(i + 1) % period_kappas.len()].0,
                period_kappas[(i + 1) % period_kappas.len()].1,
            ]
        })
    }

    /// [`period_synthetic_cohort`] with the latent vector of subject `i` given by `latent_of`:
    /// `[eta; occasion 1; occasion 2; period 1..4]`, each effect block at the plan's width.
    pub(crate) fn period_synthetic_cohort_with(
        truth: &ExecutableModelPlan,
        n: usize,
        latent_of: impl Fn(usize) -> Vec<f64>,
    ) -> SegmentedPopulation {
        let noise = [-0.6, 0.3, 0.5, -0.3, 0.2, 0.1, -0.4];
        let sigma = PERIOD_TRUTH.5;
        let rule = &truth
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap();
        let period_rule = &truth.period_block.as_ref().unwrap().rule;
        let mut records = Vec::new();
        let mut noise_index = 0;
        for i in 0..n {
            let subject = SubjectId(format!("subject-{i:02}"));
            let design: [(f64, Option<f64>); 8] = [
                (0.0, Some(100.0)),
                (1.0, None),
                (12.0, Some(100.0)),
                (13.0, None),
                (24.0, Some(100.0)),
                (25.0, None),
                (36.0, Some(100.0)),
                (37.0, None),
            ];
            let template: Vec<EventRecord> = design
                .iter()
                .enumerate()
                .map(|(row, &(time, amount))| EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: subject.clone(),
                    time,
                    order: None,
                    source_row: records.len() + row,
                    event: match amount {
                        Some(amount) => EventKind::Dose {
                            administration: mantra_data::DoseAdministration::Iv,
                            amount: Some(amount),
                            rate: None,
                            duration: None,
                            lag: None,
                            bioavailability: None,
                            tags: Default::default(),
                        },
                        None => EventKind::Observation { value: 0.0 },
                    },
                })
                .collect();
            let subject_events = SubjectEvents {
                subject: subject.clone(),
                events: template.clone(),
            };
            let occasion_schedule = build_subject_schedule(rule, &subject_events).unwrap();
            assert_eq!(occasion_schedule.group_count(), 2);
            let period_schedule = mantra_engine::occasions::build_subject_period_schedule(
                &occasion_schedule,
                period_rule,
                &subject_events,
            )
            .unwrap();
            assert_eq!(period_schedule.group_count(), 4);
            let latent = latent_of(i);
            let predictions =
                mantra_engine::occasion_execution::simulate_subject_occasion_aware_with_period(
                    truth,
                    &subject_events,
                    &occasion_schedule,
                    Some(&period_schedule),
                    &latent,
                    GenericOdeSolverPolicy::default(),
                )
                .unwrap();
            let mut predicted = predictions.iter();
            for record in template {
                let event = match record.event {
                    EventKind::Observation { .. } => {
                        let prediction = predicted.next().unwrap().prediction;
                        let value = prediction + sigma * noise[noise_index % noise.len()];
                        noise_index += 1;
                        EventKind::Observation { value }
                    }
                    other => other,
                };
                records.push(EventRecord {
                    endpoint: None,
                    event,
                    ..record
                });
            }
        }
        compile_events(&records).unwrap()
    }

    /// `n` subjects, two IV occasions each (doses at 0 and 24 h, three samples per occasion),
    /// observations simulated at the truth from deterministic latent draws plus a fixed noise
    /// pattern — no RNG, so the cohort is reproducible by construction.
    pub(crate) fn synthetic_cohort(truth: &ExecutableModelPlan, n: usize) -> SegmentedPopulation {
        synthetic_cohort_with_occasion_effects(truth, n, 1.0)
    }

    /// [`synthetic_cohort`] with every occasion-level draw multiplied by `occasion_scale`: at
    /// zero, a cohort with no occasion-to-occasion variability at all.
    pub(crate) fn synthetic_cohort_with_occasion_effects(
        truth: &ExecutableModelPlan,
        n: usize,
        occasion_scale: f64,
    ) -> SegmentedPopulation {
        let etas = [
            -0.30, -0.15, -0.05, 0.05, 0.10, 0.20, 0.30, -0.20, 0.15, -0.10,
        ];
        let kappas = [
            (0.10, -0.20),
            (-0.15, 0.25),
            (0.05, 0.05),
            (-0.25, 0.10),
            (0.20, -0.05),
            (-0.10, -0.15),
            (0.30, 0.15),
            (0.00, -0.30),
            (-0.05, 0.20),
            (0.15, 0.00),
        ];
        let noise = [-0.6, 0.3, 0.5, -0.3, 0.2, 0.1, -0.4];
        let sigma = TRUTH.4;
        let rule = &truth
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap();
        let mut records = Vec::new();
        let mut noise_index = 0;
        for i in 0..n {
            let subject = SubjectId(format!("subject-{i:02}"));
            let design: [(f64, Option<f64>); 8] = [
                (0.0, Some(100.0)),
                (1.0, None),
                (3.0, None),
                (8.0, None),
                (24.0, Some(100.0)),
                (25.0, None),
                (27.0, None),
                (32.0, None),
            ];
            let template: Vec<EventRecord> = design
                .iter()
                .enumerate()
                .map(|(row, &(time, amount))| EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: subject.clone(),
                    time,
                    order: None,
                    source_row: records.len() + row,
                    event: match amount {
                        // A unified dose record: the occasion rule triggers on these, before
                        // lowering to `BolusDose`.
                        Some(amount) => EventKind::Dose {
                            administration: mantra_data::DoseAdministration::Iv,
                            amount: Some(amount),
                            rate: None,
                            duration: None,
                            lag: None,
                            bioavailability: None,
                            tags: Default::default(),
                        },
                        None => EventKind::Observation { value: 0.0 },
                    },
                })
                .collect();
            let subject_events = SubjectEvents {
                subject: subject.clone(),
                events: template.clone(),
            };
            let schedule = build_subject_schedule(rule, &subject_events).unwrap();
            assert_eq!(schedule.group_count(), 2);
            let latent = vec![
                etas[i % etas.len()],
                occasion_scale * kappas[i % kappas.len()].0,
                occasion_scale * kappas[i % kappas.len()].1,
            ];
            let predictions = simulate_subject_occasion_aware(
                truth,
                &subject_events,
                &schedule,
                &latent,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
            let mut predicted = predictions.iter();
            for record in template {
                let event = match record.event {
                    EventKind::Observation { .. } => {
                        let prediction = predicted.next().unwrap().prediction;
                        let value = prediction + sigma * noise[noise_index % noise.len()];
                        noise_index += 1;
                        EventKind::Observation { value }
                    }
                    other => other,
                };
                records.push(EventRecord {
                    endpoint: None,
                    event,
                    ..record
                });
            }
        }
        compile_events(&records).unwrap()
    }

    pub(crate) fn fit_config(inner: OccasionInnerTreatment) -> OccasionFitConfig {
        OccasionFitConfig {
            fit: FitConfig {
                max_iterations: 40,
                gradient_tolerance: 1e-4,
                ..FitConfig::default()
            },
            inner,
            logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                step: 1e-4,
            },
            metric_density: Default::default(),
        }
    }

    fn policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_tolerance: 1e-7,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        }
    }

    fn parameter(model: &ScientificModel, id: &str) -> f64 {
        model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    }

    /// [`iov_plan`]'s model with a Subject-level residual-effect binding added
    /// (`SIGMA_ADD` bound to `ETA_CL`).
    pub(crate) fn iov_plan_with_residual_binding(
        cl: f64,
        v: f64,
        omega_variance: f64,
        pi_variance: f64,
        sigma_add: f64,
    ) -> ExecutableModelPlan {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "occasion-fit-residual-binding-test",
                "parameters": [
                    {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega_variance]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi_variance]],
                     "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                               "before_first_boundary": "own_occasion"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA_CL"},
                            {"op": "random_effect", "id": "KAPPA_CL"}
                        ]}}
                    ]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
                ],
                "residual_effects": [
                    {"id": "ROG_SIGMA_ADD", "scale": "SIGMA_ADD", "effect": "ETA_CL"}
                ]
            },
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// Issue #81 axis 3 phase 8d: a Subject-level residual-effect binding now fits end to end
    /// through this experimental fitter (phase 5 only proved it was rejected rather than silently
    /// unapplied; phase 8b/8d built the real support).
    #[test]
    fn fits_a_subject_level_residual_effect_binding() {
        let plan = iov_plan_with_residual_binding(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&plan, 8);
        let config = OccasionFitConfig {
            fit: FitConfig {
                max_iterations: 100,
                ..fit_config(OccasionInnerTreatment::WarmStart).fit
            },
            ..fit_config(OccasionInnerTreatment::WarmStart)
        };
        let result = fit_trust_region_occasion(&plan, &population, &policy(), &config)
            .expect("a Subject-level residual-effect binding should fit end to end");
        assert!(
            result.converged,
            "fit did not converge: {:?}",
            result.iterations.last()
        );
    }

    /// The `Occasion`-level sibling of the test above (`SIGMA_ADD` bound to the occasion-level
    /// `KAPPA_CL`) — the genuinely new capability this phase adds, verified end to end through the
    /// real fitter, not just the engine-level closure it's built on.
    #[test]
    fn fits_an_occasion_level_residual_effect_binding() {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "occasion-fit-occasion-level-residual-binding-test",
                "parameters": [
                    {"id": "CL", "value": TRUTH.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": TRUTH.1, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": TRUTH.4, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[TRUTH.2]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[TRUTH.3]],
                     "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                               "before_first_boundary": "own_occasion"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA_CL"},
                            {"op": "random_effect", "id": "KAPPA_CL"}
                        ]}}
                    ]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
                ],
                "residual_effects": [
                    {"id": "ROG_SIGMA_ADD", "scale": "SIGMA_ADD", "effect": "KAPPA_CL"}
                ]
            },
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        });
        let plan = load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        assert_eq!(
            plan.residual_effect_bindings[0].level,
            mantra_model::ResidualEffectLevel::Occasion
        );
        let population = synthetic_cohort(&plan, 8);
        let result = fit_trust_region_occasion(
            &plan,
            &population,
            &policy(),
            &fit_config(OccasionInnerTreatment::WarmStart),
        )
        .expect("an Occasion-level residual-effect binding should fit end to end");
        assert!(
            result.converged,
            "fit did not converge: {:?}",
            result.iterations.last()
        );
    }

    /// A population prior on the occasion covariance (issue #202): an inverse-Wishart on Pi and
    /// a normal on CL move the fit to a minimum of likelihood plus prior, recorded with its parts,
    /// where the likelihood alone is not stationary.
    #[test]
    fn an_inverse_wishart_on_pi_moves_the_occasion_fit_to_the_posterior_mode() {
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&truth, 8);
        let start = iov_plan(START.0, START.1, START.2, START.3, START.4);
        let document: crate::population_prior::PopulationPriorDocument =
            serde_json::from_value(json!({
                "schema_version": crate::population_prior::POPULATION_PRIOR_SCHEMA,
                "factors": [
                    {"kind": "inverse_wishart", "block": "IOV", "effects": ["KAPPA_CL"],
                     "input": {"convention": "mode", "matrix": [[0.25]], "df": 40.0}},
                    {"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive",
                     "family": {"kind": "normal", "mean": 1.0, "dispersion": {"sd": 0.05}}}
                ]
            }))
            .unwrap();
        let mut config = fit_config(OccasionInnerTreatment::WarmStart);
        config.fit.population_prior = Some(Box::new(document.clone()));
        config.fit.gradient_tolerance = 1e-6;
        config.fit.max_iterations = 100;
        let result = fit_trust_region_occasion(&start, &population, &policy(), &config).unwrap();
        assert!(result.converged, "{:?}", result.iterations.last());
        let record = result.population_prior.as_ref().unwrap();
        assert_eq!(record.components.total, result.objective);
        assert!(result.metric.contains("population prior"));
        // The value of likelihood and prior along CL and the Pi variance, about the fit.
        let parameter = |id: &str| {
            result
                .model
                .parameters
                .iter()
                .find(|p| p.id.0 == id)
                .unwrap()
                .value
        };
        let covariance = |id: &str| {
            result
                .model
                .random_effects
                .iter()
                .find(|b| b.id.0 == id)
                .unwrap()
                .covariance[0][0]
        };
        let fitted = (
            parameter("CL"),
            parameter("V"),
            covariance("IIV"),
            covariance("IOV"),
            parameter("SIGMA_ADD"),
        );
        let settings = settings_for(&policy());
        let at = |p: (f64, f64, f64, f64, f64)| {
            let plan = iov_plan(p.0, p.1, p.2, p.3, p.4);
            let likelihood =
                evaluate_population_occasion_aware_with_cache(&plan, &population, &settings, None)
                    .unwrap()
                    .objective
                    .unwrap();
            let prior = crate::population_prior::population_prior_value(&document, &plan).unwrap();
            (likelihood + prior, likelihood)
        };
        let (centre, centre_likelihood) = at(fitted);
        let moves = [
            (fitted.0 * 1.01, fitted.1, fitted.2, fitted.3, fitted.4),
            (fitted.0 / 1.01, fitted.1, fitted.2, fitted.3, fitted.4),
            (fitted.0, fitted.1, fitted.2, fitted.3 * 1.05, fitted.4),
            (fitted.0, fitted.1, fitted.2, fitted.3 / 1.05, fitted.4),
        ];
        let mut likelihood_improves = false;
        for p in moves {
            let (value, likelihood) = at(p);
            assert!(
                value >= centre - 1e-6,
                "J fell from {centre} to {value} at {p:?}"
            );
            likelihood_improves |= likelihood < centre_likelihood - 1e-3;
        }
        assert!(
            likelihood_improves,
            "the prior did not move the fit off the likelihood's optimum"
        );
    }

    /// Every inner treatment is a different path to the same objective: all four converge, agree
    /// on the optimum, and the warm-started ones do less inner Newton work than the cold start.
    #[test]
    fn inner_treatments_agree_on_the_optimum_and_warm_starts_cut_inner_work() {
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&truth, 8);
        let start = iov_plan(START.0, START.1, START.2, START.3, START.4);
        let policy = policy();
        let variants = [
            OccasionInnerTreatment::ColdStart,
            OccasionInnerTreatment::WarmStart,
            OccasionInnerTreatment::WarmStartWithPredictor,
            OccasionInnerTreatment::InexactInner {
                max_inner_iterations: 1,
            },
        ];
        let results: Vec<OccasionFitResult> = variants
            .iter()
            .map(|&inner| {
                fit_trust_region_occasion(&start, &population, &policy, &fit_config(inner)).unwrap()
            })
            .collect();
        for result in &results {
            assert!(
                result.converged,
                "{}: {:?}",
                result.optimizer,
                result.iterations.last()
            );
            let mut last = f64::INFINITY;
            for iteration in &result.iterations {
                assert!(
                    iteration.objective <= last + 1e-9,
                    "{}: objective rose",
                    result.optimizer
                );
                last = iteration.objective;
            }
            assert_eq!(
                result.non_converged_subjects, 0,
                "{}: a subject's mode search did not converge at the fitted point",
                result.optimizer
            );
            eprintln!(
                "{}: objective {:.6}, outer iterations {}, objective evaluations {}, closure \
                 evaluations {}, inner Newton iterations {}",
                result.optimizer,
                result.objective,
                result.iterations.len(),
                result.counters.objective_evaluations,
                result.counters.closure_evaluations,
                result.counters.inner_newton_iterations
            );
        }
        let cold = &results[0];
        for other in &results[1..] {
            assert!(
                (other.objective - cold.objective).abs() < 1e-3,
                "{}: {} vs {}",
                other.optimizer,
                other.objective,
                cold.objective
            );
            for id in ["CL", "V", "SIGMA_ADD"] {
                let a = parameter(&other.model, id);
                let b = parameter(&cold.model, id);
                assert!(
                    (a - b).abs() < 1e-3 * b.abs(),
                    "{}: {id} {a} vs {b}",
                    other.optimizer
                );
            }
            assert!(
                other.counters.inner_newton_iterations < cold.counters.inner_newton_iterations,
                "{}: {} inner iterations vs cold {}",
                other.optimizer,
                other.counters.inner_newton_iterations,
                cold.counters.inner_newton_iterations
            );
        }
    }

    /// From a start perturbed on every block, every block moves toward the truth it was simulated
    /// from — the occasion-level covariance included.
    #[test]
    fn moves_every_block_toward_truth() {
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&truth, 8);
        let start = iov_plan(START.0, START.1, START.2, START.3, START.4);
        let result = fit_trust_region_occasion(
            &start,
            &population,
            &policy(),
            &fit_config(OccasionInnerTreatment::WarmStart),
        )
        .unwrap();
        assert!(result.converged);
        let fitted = load_model_package(
            &serde_json::to_vec(&json!({
                "schema_version": "mantra.model-package/v1alpha5",
                "scientific_model": result.model,
                "data_bindings": [],
                "capability_requirements": [],
                "extensions": {}
            }))
            .unwrap(),
        )
        .unwrap()
        .package
        .compile()
        .unwrap();
        let closer =
            |fitted: f64, start: f64, truth: f64| (fitted - truth).abs() < (start - truth).abs();
        assert!(closer(parameter(&result.model, "CL"), START.0, TRUTH.0));
        assert!(closer(parameter(&result.model, "V"), START.1, TRUTH.1));
        assert!(
            closer(fitted.omega[0][0], START.2, TRUTH.2),
            "omega {}",
            fitted.omega[0][0]
        );
        let pi = fitted.occasion_block.as_ref().unwrap().pi[0][0];
        assert!(closer(pi, START.3, TRUTH.3), "pi {pi}");
        assert!(closer(
            parameter(&result.model, "SIGMA_ADD"),
            START.4,
            TRUTH.4
        ));
        assert!(result.metric.contains("log-Cholesky-Pi"));
        assert!(result
            .metric
            .contains("secant estimate of the Laplace log-determinant curvature"));
    }

    /// Issue #293: the exact log-determinant candidate replaces the secant curvature with the
    /// exact one. It reaches the default fit's optimum (the objective is the same function; only
    /// the model Hessian and the log-determinant gradient's error differ) and says so in its
    /// metric. How many outer iterations each takes is evidence, not an invariant
    /// (`validation/occasion_exact_closure`).
    #[test]
    fn the_exact_logdet_candidate_reaches_the_secant_fit_optimum() {
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&truth, 8);
        let start = iov_plan(START.0, START.1, START.2, START.3, START.4);
        let fit = |logdet_gradient| {
            fit_trust_region_occasion(
                &start,
                &population,
                &policy(),
                &OccasionFitConfig {
                    logdet_gradient,
                    ..fit_config(OccasionInnerTreatment::WarmStart)
                },
            )
            .unwrap()
        };
        let secant =
            fit(LogdetGradientCandidate::LinearizedModeCentralFiniteDifference { step: 1e-4 });
        let exact = fit(LogdetGradientCandidate::Exact);
        assert!(secant.converged && exact.converged);
        assert!(
            (exact.objective - secant.objective).abs() < 1e-5 * secant.objective.abs().max(1.0),
            "exact {} vs secant {}",
            exact.objective,
            secant.objective
        );
        assert!(exact
            .metric
            .contains("plus the exact Laplace log-determinant curvature"));
    }

    /// Issue #325: an occasion fit reads a held request. Held at the value the all-free fit
    /// estimates, each of a structural parameter, the residual scale, an Omega group and a Pi group
    /// leaves the optimum on the slice, so the held fit must reach the free fit's objective with the
    /// held number untouched; a closure that still differentiated the held coordinate, or sized a
    /// block by the whole dimension, would misalign a slice and fail one of the two.
    #[test]
    fn a_held_parameter_leaves_the_occasion_optimum_where_the_free_fit_found_it() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&truth, 8);
        let config = OccasionFitConfig {
            fit: FitConfig {
                max_iterations: 120,
                gradient_tolerance: 1e-5,
                ..FitConfig::default()
            },
            ..fit_config(OccasionInnerTreatment::WarmStart)
        };
        let free_start = iov_plan(START.0, START.1, START.2, START.3, START.4);
        let free = fit_trust_region_occasion(&free_start, &population, &policy(), &config)
            .expect("the all-free control fits");
        assert!(free.converged, "the control must converge");
        let id = |name: &str| SemanticId(name.into());
        let value = |name: &str| parameter(&free.model, name);
        let omega = free.model.random_effects[0].covariance[0][0];
        let pi = free.model.random_effects[1].covariance[0][0];
        // (what is held, the start with that number at the free optimum, where the fit reports it)
        type Reader = fn(&OccasionFitResult) -> f64;
        let read_v: Reader = |r| parameter(&r.model, "V");
        let read_sigma: Reader = |r| parameter(&r.model, "SIGMA_ADD");
        let read_omega: Reader = |r| r.model.random_effects[0].covariance[0][0];
        let read_pi: Reader = |r| r.model.random_effects[1].covariance[0][0];
        let cases: [(HeldTarget, ExecutableModelPlan, Reader, f64); 4] = [
            (
                HeldTarget::Parameter { id: id("V") },
                iov_plan(START.0, value("V"), START.2, START.3, START.4),
                read_v,
                value("V"),
            ),
            (
                HeldTarget::Parameter {
                    id: id("SIGMA_ADD"),
                },
                iov_plan(START.0, START.1, START.2, START.3, value("SIGMA_ADD")),
                read_sigma,
                value("SIGMA_ADD"),
            ),
            (
                HeldTarget::RandomEffectGroup {
                    block: id("IIV"),
                    effects: vec![id("ETA_CL")],
                },
                iov_plan(START.0, START.1, omega, START.3, START.4),
                read_omega,
                omega,
            ),
            (
                HeldTarget::RandomEffectGroup {
                    block: id("IOV"),
                    effects: vec![id("KAPPA_CL")],
                },
                iov_plan(START.0, START.1, START.2, pi, START.4),
                read_pi,
                pi,
            ),
        ];
        for (target, start, read, declared) in cases {
            let label = format!("{target:?}");
            let request = HeldParameterRequest::new(vec![target]);
            let held = start
                .with_held_parameters(&resolve_held_parameters(&start.model, &request).unwrap())
                .unwrap();
            let result = fit_trust_region_occasion(&held, &population, &policy(), &config)
                .unwrap_or_else(|error| {
                    panic!("{label}: the occasion fit must read the hold: {error}")
                });
            assert!(result.converged, "{label}: did not converge");
            assert_eq!(read(&result), declared, "{label}: the held number moved");
            assert!(
                (result.objective - free.objective).abs() <= 1e-6 * free.objective.abs().max(1.0),
                "{label}: objective {} against the free optimum {}",
                result.objective,
                free.objective
            );
        }
    }

    /// Issue #325: a held period-level (Rho) group on the occasion fit, as the occasion-level one
    /// above: held at the free fit's estimate it leaves the optimum where it was.
    #[test]
    fn a_held_rho_group_leaves_the_period_optimum_where_the_free_fit_found_it() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;
        let truth = period_iov_plan(
            PERIOD_TRUTH.0,
            PERIOD_TRUTH.1,
            PERIOD_TRUTH.2,
            PERIOD_TRUTH.3,
            PERIOD_TRUTH.4,
            PERIOD_TRUTH.5,
        );
        let population = period_synthetic_cohort(&truth, 8);
        let config = OccasionFitConfig {
            fit: FitConfig {
                max_iterations: 300,
                gradient_tolerance: 1e-3,
                ..fit_config(OccasionInnerTreatment::WarmStart).fit
            },
            ..fit_config(OccasionInnerTreatment::WarmStart)
        };
        let start = |rho: f64| {
            period_iov_plan(
                PERIOD_START.0,
                PERIOD_START.1,
                PERIOD_START.2,
                PERIOD_START.3,
                rho,
                PERIOD_START.5,
            )
        };
        let free =
            fit_trust_region_occasion(&start(PERIOD_START.4), &population, &policy(), &config)
                .unwrap();
        assert!(free.converged, "the control must converge");
        let rho = free.model.random_effects[2].covariance[0][0];
        let held_start = start(rho);
        let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
            block: SemanticId("IOP".into()),
            effects: vec![SemanticId("KAPPA_PERIOD".into())],
        }]);
        let held = held_start
            .with_held_parameters(&resolve_held_parameters(&held_start.model, &request).unwrap())
            .unwrap();
        let result = fit_trust_region_occasion(&held, &population, &policy(), &config)
            .expect("the occasion fit reads a held Rho group");
        assert!(result.converged);
        assert_eq!(result.model.random_effects[2].covariance[0][0], rho);
        // The gradient tolerance of this fit is the looser `1e-3`, so the objective is to its
        // order, not to rounding.
        assert!(
            (result.objective - free.objective).abs() <= 1e-3 * free.objective.abs().max(1.0),
            "{} against the free optimum {}",
            result.objective,
            free.objective
        );
    }

    /// Issue #325: a held interior Pi cell, a held Rho cell and a held Pi correlation on the occasion
    /// fit. Held at the number the all-free fit estimates, each leaves the optimum on the slice, so
    /// the held fit reaches the free fit's objective with the number untouched; a closure that
    /// read the dropped coordinate, or sized a block by the whole of its dimension, would not.
    #[test]
    fn a_held_pi_or_rho_cell_leaves_the_occasion_optimum_where_the_free_fit_found_it() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;
        let id = |name: &str| SemanticId(name.into());
        let truth = two_effect_period_iov_plan(
            PERIOD_TRUTH.0,
            PERIOD_TRUTH.1,
            PERIOD_TRUTH.2,
            [0.04, 0.015, 0.03],
            [0.05, 0.02, 0.04],
            PERIOD_TRUTH.5,
        );
        // Two correlated effects per occasion and per period: the second is the first scaled plus
        // an independent draw, so each covariance is informed, not a boundary.
        let draws = [
            (0.10, -0.20),
            (-0.15, 0.25),
            (0.05, 0.05),
            (-0.25, 0.10),
            (0.20, -0.05),
            (-0.10, -0.15),
            (0.30, 0.15),
            (0.00, -0.30),
            (-0.05, 0.20),
            (0.15, 0.00),
            (-0.20, 0.10),
            (0.25, -0.25),
        ];
        let pair = |k: usize| {
            let (x, z) = draws[k % draws.len()];
            [x, 0.7 * x + 0.6 * z]
        };
        let data = period_synthetic_cohort_with(&truth, 12, |i| {
            let mut latent = vec![[-0.3, -0.15, -0.05, 0.05, 0.1, 0.2][i % 6]];
            for k in [i, i + 5, i + 1, i + 3, i + 7, i + 2] {
                latent.extend(pair(k));
            }
            latent
        });
        let config = OccasionFitConfig {
            fit: FitConfig {
                max_iterations: 300,
                gradient_tolerance: 1e-3,
                ..fit_config(OccasionInnerTreatment::WarmStart).fit
            },
            ..fit_config(OccasionInnerTreatment::WarmStart)
        };
        let start = |pi: [f64; 3], rho: [f64; 3]| {
            two_effect_period_iov_plan(
                PERIOD_TRUTH.0,
                PERIOD_TRUTH.1,
                PERIOD_TRUTH.2,
                pi,
                rho,
                PERIOD_TRUTH.5,
            )
        };
        let pi0 = [0.04, 0.015, 0.03];
        let rho0 = [0.05, 0.02, 0.04];
        // Twelve subjects with four records each carry thirteen random effects apiece, so the
        // residual scale collapses on this design (the fit's own boundary diagnostics say so):
        // every fit below holds it, the free control too, and the covariances are what is fit.
        let sigma = HeldTarget::Parameter {
            id: id("SIGMA_ADD"),
        };
        let fit_with =
            |plan: &ExecutableModelPlan, targets: Vec<HeldTarget>, config: &OccasionFitConfig| {
                let mut targets = targets;
                targets.push(sigma.clone());
                let request = HeldParameterRequest::new(targets);
                let held = plan
                    .with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
                    .unwrap();
                fit_trust_region_occasion(&held, &data, &policy(), config).unwrap()
            };
        let fit =
            |plan: &ExecutableModelPlan, targets: Vec<HeldTarget>| fit_with(plan, targets, &config);
        let mut tight = config.clone();
        tight.fit.gradient_tolerance = 1e-5;
        let free = fit(&start(pi0, rho0), Vec::new());
        assert!(
            free.converged,
            "the control must converge: {} iterations, objective {}, {:?}",
            free.iterations.len(),
            free.objective,
            free.boundary_diagnostics
        );
        let block = |name: &str| {
            free.model
                .random_effects
                .iter()
                .find(|b| b.id.0 == name)
                .unwrap()
                .covariance
                .clone()
        };
        let (pi, rho) = (block("IOV"), block("IOP"));
        let cases = [
            (
                "a Pi cell",
                HeldTarget::CovarianceCell {
                    block: id("IOV"),
                    effects: [id("KAPPA_CL"), id("KAPPA_V")],
                },
                "IOV",
                pi[1][0],
            ),
            (
                "a Rho cell",
                HeldTarget::CovarianceCell {
                    block: id("IOP"),
                    effects: [id("KAPPA_PERIOD"), id("KAPPA_PERIOD_V")],
                },
                "IOP",
                rho[1][0],
            ),
        ];
        let closure_settings = OccasionClosureSettings::default();
        let gradient_of = |plan: &ExecutableModelPlan| {
            population_occasion_laplace_nll_closure(plan, &data, &policy(), &closure_settings, None)
                .unwrap()
                .gradient
                .gradient
                .values
        };
        for (label, target, block_id, free_cell) in cases {
            // The cell held at 0.6 of what the free fit estimates, the rest of the fit's model
            // where the free fit left it: a start off the slice's own optimum.
            let held_value = 0.6 * free_cell;
            let mut model = free.model.clone();
            let block = model
                .random_effects
                .iter_mut()
                .find(|b| b.id.0 == block_id)
                .unwrap();
            block.covariance[1][0] = held_value;
            block.covariance[0][1] = held_value;
            block.covariance_cholesky = None;
            let held_start = model.compile().unwrap();
            let result = fit_with(&held_start, vec![target.clone()], &tight);
            assert!(result.converged, "{label}: did not converge");
            let after = result
                .model
                .random_effects
                .iter()
                .find(|b| b.id.0 == block_id)
                .unwrap();
            assert_eq!(
                after.covariance[1][0], held_value,
                "{label}: the number moved"
            );
            assert!(
                result.objective > free.objective + 1e-6,
                "{label}: the held cell binds, so the objective {} is above the free optimum {}",
                result.objective,
                free.objective
            );
            // Stationary on the slice, by a route that does not use the fit's chart: the all-free
            // closure's gradient at the result, against the tangents of the slice, which are
            // central differences of the free coordinates the held plan's coordinates write.
            let held_plan = {
                let request = HeldParameterRequest::new(vec![target, sigma.clone()]);
                let plan = result.model.compile().unwrap();
                plan.with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
                    .unwrap()
            };
            let unheld_gradient = gradient_of(&result.model.compile().unwrap());
            let theta = mantra_information::occasion_theta_coordinates(&held_plan).unwrap();
            let free_theta_at = |held_theta: &[f64]| {
                let moved =
                    mantra_information::occasion_model_at_theta(&held_plan, held_theta).unwrap();
                mantra_information::occasion_theta_coordinates(&moved.model.compile().unwrap())
                    .unwrap()
            };
            let h = 1e-6;
            for k in 0..theta.len() {
                let (mut up, mut down) = (theta.clone(), theta.clone());
                up[k] += h;
                down[k] -= h;
                let (up, down) = (free_theta_at(&up), free_theta_at(&down));
                let along: f64 = (0..up.len())
                    .map(|c| unheld_gradient[c] * (up[c] - down[c]) / (2.0 * h))
                    .sum();
                assert!(
                    along.abs() <= 1e-3,
                    "{label}: the gradient along the slice's tangent {k} is {along} at the held optimum"
                );
            }
        }
    }

    /// Issue #325: the period tier's report of a held Rho cell, on the same `CovarianceTier` the
    /// occasion tier is: its natural Jacobian over the free coordinates against central
    /// differences of the natural cells the chart writes, its square block's rows the entries that
    /// own a coordinate, and the cell tagged held (a correlation, held-correlation) beside free
    /// variances.
    #[test]
    fn a_held_rho_cell_has_the_natural_jacobian_of_its_chart_on_the_period_tier() {
        use crate::geometric_uncertainty::{covariance_tiers, ParameterDerivation};
        use mantra_manifolds::CovarianceChart;
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;
        let id = |name: &str| SemanticId(name.into());
        let base = two_effect_period_iov_plan(
            PERIOD_TRUTH.0,
            PERIOD_TRUTH.1,
            PERIOD_TRUTH.2,
            [0.04, 0.015, 0.03],
            [0.05, 0.02, 0.04],
            PERIOD_TRUTH.5,
        );
        for correlation in [false, true] {
            let effects = [id("KAPPA_PERIOD"), id("KAPPA_PERIOD_V")];
            let block = id("IOP");
            let request = HeldParameterRequest::new(vec![if correlation {
                HeldTarget::CorrelationCell { block, effects }
            } else {
                HeldTarget::CovarianceCell { block, effects }
            }]);
            let plan = base
                .with_held_parameters(&resolve_held_parameters(&base.model, &request).unwrap())
                .unwrap();
            let tiers = covariance_tiers(&plan);
            let tier = tiers.iter().find(|tier| !tier.is_occasion()).unwrap();
            let coordinates = plan.free_rho_chart_point().unwrap().coordinates().unwrap();
            assert_eq!(coordinates.len(), 2, "the cell has no coordinate");
            assert_eq!(tier.coordinate_count(), 2);
            assert_eq!(
                tier.coordinate_names(),
                vec![
                    "rho_variance[KAPPA_PERIOD]".to_string(),
                    "rho_variance[KAPPA_PERIOD_V]".to_string()
                ]
            );
            let natural_at = |at: &[f64]| {
                let moved = plan.with_free_rho_coordinates(at).unwrap();
                let rho = &moved.period_block.as_ref().unwrap().rho;
                vec![rho[0][0], rho[1][0], rho[1][1]]
            };
            let (mut natural, mut jacobian, mut square) =
                (Vec::new(), vec![vec![0.0; 2]; 3], vec![vec![0.0; 2]; 2]);
            tier.place(0, 0, &mut natural, &mut jacobian, &mut square)
                .unwrap();
            let h = 1e-6;
            for c in 0..2 {
                let (mut up, mut down) = (coordinates.clone(), coordinates.clone());
                up[c] += h;
                down[c] -= h;
                let (up, down) = (natural_at(&up), natural_at(&down));
                for row in 0..3 {
                    let fd = (up[row] - down[row]) / (2.0 * h);
                    assert!(
                        (fd - jacobian[row][c]).abs() <= 1e-6 * (1.0 + fd.abs()),
                        "correlation {correlation}: d natural[{row}] / d c{c}: {fd} against {}",
                        jacobian[row][c]
                    );
                }
                // The square block's rows are the variances, which own the two coordinates.
                assert_eq!(square[0][c], jacobian[0][c]);
                assert_eq!(square[1][c], jacobian[2][c]);
            }
            let descriptors = tier.descriptors();
            let tags: Vec<&ParameterDerivation> = descriptors
                .iter()
                .map(|descriptor| &descriptor.derivation)
                .collect();
            match (tags[1], correlation) {
                (ParameterDerivation::HeldCorrelation { .. }, true)
                | (ParameterDerivation::HeldFixed { .. }, false) => {}
                other => panic!("correlation {correlation}: the cell is tagged {other:?}"),
            }
            assert!(
                matches!(tags[0], ParameterDerivation::Independent)
                    && matches!(tags[2], ParameterDerivation::Independent),
                "the variances stay free"
            );
        }
    }

    /// `assemble_occasion_metric` places each block at the offset `JointCoordinates::block_lengths`
    /// (`p, o, k, r` — fixed, omega, pi, residual) implies, and every cross-block cell stays exactly
    /// zero — catches an indexing bug that overlaps two blocks or silently smuggles a cross term in.
    #[test]
    fn metric_places_blocks_at_the_right_offsets_and_stays_block_diagonal() {
        let model = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&model, 8);
        let policy = policy();
        let fit = FitConfig::default();
        let blocks = mantra_information::occasion_expected_information_blocks_cached(
            &model,
            &population,
            &policy,
            fit.finite_difference_step,
            None,
        )
        .unwrap();
        let (g, lower) = assemble_occasion_metric(
            &model,
            &population,
            &policy,
            &fit,
            OccasionMetricDensity::BlockDiagonal,
            None,
            None,
        )
        .unwrap();

        let p = blocks.fixed.len();
        let o = blocks.omega.len();
        let k = blocks.pi.len();
        let r = blocks.residual.len();
        let d = p + o + k + r;
        assert_eq!(g.len(), d);
        assert_eq!(lower.len(), d);

        let ridge_bound = |value: f64| fit.metric_ridge * value.abs().max(1.0) * 10.0;
        for i in 0..p {
            for j in 0..p {
                let tol = if i == j {
                    ridge_bound(blocks.fixed[i][j])
                } else {
                    0.0
                };
                assert!((g[i][j] - blocks.fixed[i][j]).abs() <= tol.max(1e-9));
            }
        }
        for i in 0..o {
            for j in 0..o {
                let tol = if i == j {
                    ridge_bound(blocks.omega[i][j])
                } else {
                    0.0
                };
                assert!((g[p + i][p + j] - blocks.omega[i][j]).abs() <= tol.max(1e-9));
            }
        }
        for i in 0..k {
            for j in 0..k {
                let tol = if i == j {
                    ridge_bound(blocks.pi[i][j])
                } else {
                    0.0
                };
                assert!((g[p + o + i][p + o + j] - blocks.pi[i][j]).abs() <= tol.max(1e-9));
            }
        }
        for i in 0..r {
            for j in 0..r {
                let tol = if i == j {
                    ridge_bound(blocks.residual[i][j])
                } else {
                    0.0
                };
                assert!(
                    (g[p + o + k + i][p + o + k + j] - blocks.residual[i][j]).abs()
                        <= tol.max(1e-9)
                );
            }
        }
        // Every cross-block cell is exactly zero (never written).
        for i in 0..p {
            for j in p..d {
                assert_eq!(g[i][j], 0.0, "fixed x other at ({i},{j})");
                assert_eq!(g[j][i], 0.0, "other x fixed at ({j},{i})");
            }
        }
        for i in p..p + o {
            for j in p + o..d {
                assert_eq!(g[i][j], 0.0, "omega x other at ({i},{j})");
                assert_eq!(g[j][i], 0.0, "other x omega at ({j},{i})");
            }
        }
        for i in p + o..p + o + k {
            for j in p + o + k..d {
                assert_eq!(g[i][j], 0.0, "pi x residual at ({i},{j})");
                assert_eq!(g[j][i], 0.0, "residual x pi at ({j},{i})");
            }
        }
    }

    /// The dense metric (issue #185) is the block-diagonal one with the cross blocks among Omega,
    /// Pi and the residual written into both triangles at their offsets, oriented as the
    /// expected-information blocks give them, and still nothing between the fixed effects and
    /// another block: checked against a hand-assembled `[omega; pi; residual]` matrix.
    #[test]
    fn dense_metric_writes_every_covariance_and_residual_cross_block_and_none_with_the_fixed_effects(
    ) {
        let model = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&model, 8);
        let policy = policy();
        let fit = FitConfig::default();
        let blocks = mantra_information::occasion_expected_information_blocks_cached(
            &model,
            &population,
            &policy,
            fit.finite_difference_step,
            None,
        )
        .unwrap();
        let assemble = |density| {
            assemble_occasion_metric(&model, &population, &policy, &fit, density, None, None)
                .unwrap()
                .0
        };
        let diagonal = assemble(OccasionMetricDensity::BlockDiagonal);
        let dense = assemble(OccasionMetricDensity::Dense);
        let (p, o, k, r) = (
            blocks.fixed.len(),
            blocks.omega.len(),
            blocks.pi.len(),
            blocks.residual.len(),
        );
        assert!(blocks.rho.is_empty());
        let d = p + o + k + r;
        assert_eq!(dense.len(), d);
        // `[omega; pi; residual]` by hand, from the blocks' own orientation.
        let mut expected = vec![vec![0.0; o + k + r]; o + k + r];
        let mut put = |rows: usize, columns: usize, block: &[Vec<f64>], mirror: bool| {
            for (i, row) in block.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    expected[rows + i][columns + j] = *value;
                    if mirror {
                        expected[columns + j][rows + i] = *value;
                    }
                }
            }
        };
        put(0, 0, &blocks.omega, false);
        put(o, o, &blocks.pi, false);
        put(o + k, o + k, &blocks.residual, false);
        put(0, o, &blocks.omega_pi_cross, true);
        put(0, o + k, &blocks.omega_residual_cross, true);
        put(o, o + k, &blocks.pi_residual_cross, true);
        assert!(
            blocks.omega_pi_cross[0][0].abs() > 0.0,
            "the fixture must have an Omega x Pi cross term for the check to bite"
        );
        for i in 0..d {
            for j in 0..d {
                if i < p || j < p {
                    // The fixed block is the block-diagonal metric's, and nothing joins it to
                    // another block.
                    assert_eq!(
                        dense[i][j], diagonal[i][j],
                        "fixed row or column at ({i},{j})"
                    );
                    if (i < p) != (j < p) {
                        assert_eq!(dense[i][j], 0.0, "fixed x other at ({i},{j})");
                    }
                } else if i == j {
                    // The diagonal is the block-diagonal metric's (lift and ridge included).
                    assert_eq!(dense[i][j], diagonal[i][j], "diagonal at {i}");
                } else {
                    assert_eq!(
                        dense[i][j],
                        expected[i - p][j - p],
                        "covariance and residual block at ({i},{j})"
                    );
                }
            }
        }
    }

    /// [`iov_plan`] with the occasion-level effect written in units of `unit`: `Pi` is `unit^2`
    /// times as large and the model reads the effect divided by `unit`. The same model exactly
    /// for a power of two.
    fn iov_plan_in_occasion_units(
        (cl, v, omega_variance, pi_variance, sigma_add): (f64, f64, f64, f64, f64),
        unit: f64,
    ) -> ExecutableModelPlan {
        fn rescale(value: &mut serde_json::Value, factor: f64) {
            match value {
                serde_json::Value::Object(map) => {
                    let hit = map.get("op").and_then(serde_json::Value::as_str)
                        == Some("random_effect")
                        && map.get("id").and_then(serde_json::Value::as_str) == Some("KAPPA_CL");
                    if hit {
                        let original = value.take();
                        *value = json!({"op": "multiply", "args": [
                            original, {"op": "constant", "value": factor}
                        ]});
                    } else {
                        map.values_mut().for_each(|inner| rescale(inner, factor));
                    }
                }
                serde_json::Value::Array(items) => {
                    items.iter_mut().for_each(|inner| rescale(inner, factor))
                }
                _ => {}
            }
        }
        let plan = iov_plan(cl, v, omega_variance, pi_variance * unit * unit, sigma_add);
        let mut model = serde_json::to_value(&plan.model).unwrap();
        rescale(&mut model["individual_parameters"], 1.0 / unit);
        load_model_package(
            &serde_json::to_vec(&json!({
                "schema_version": "mantra.model-package/v1alpha5",
                "scientific_model": model,
                "data_bindings": [],
                "capability_requirements": [],
                "extensions": {}
            }))
            .unwrap(),
        )
        .unwrap()
        .package
        .compile()
        .unwrap()
    }

    fn reports_an_uninformed_pi(result: &OccasionFitResult) -> bool {
        result.boundary_diagnostics.iter().any(|line| {
            line.starts_with(
                "the Pi expected-information metric block had a coordinate with negligible \
                 information",
            )
        })
    }

    /// Issue #278: whether an occasion-level variance has collapsed is what the data say about
    /// it, not the size of its number. The same fit with the occasion effect written in units of
    /// `2^-12` has a `Pi` of `1e-9`, which a threshold of `1e-6` on its eigenvalue called
    /// "collapsed toward zero" although the fit, the data and the estimate are the same; and a
    /// cohort with no occasion-to-occasion variability, where the variance does go to zero, is
    /// reported in either units, from the coordinate's expected information.
    #[test]
    fn a_collapsed_pi_is_what_the_data_do_not_inform_whatever_its_units() {
        let config = OccasionFitConfig {
            fit: FitConfig {
                max_iterations: 200,
                ..fit_config(OccasionInnerTreatment::WarmStart).fit
            },
            ..fit_config(OccasionInnerTreatment::WarmStart)
        };
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let informed = synthetic_cohort(&truth, 8);
        let uninformed = synthetic_cohort_with_occasion_effects(&truth, 8, 0.0);
        let fit = |population: &SegmentedPopulation, unit: f64| {
            fit_trust_region_occasion(
                &iov_plan_in_occasion_units(START, unit),
                population,
                &policy(),
                &config,
            )
            .unwrap()
        };
        let small = 2.0_f64.powi(-12);
        for (population, collapses) in [(&informed, false), (&uninformed, true)] {
            let reference = fit(population, 1.0);
            let rescaled = fit(population, small);
            for (result, unit) in [(&reference, 1.0), (&rescaled, small)] {
                assert!(result.converged, "unit {unit}");
                assert_eq!(
                    reports_an_uninformed_pi(result),
                    collapses,
                    "unit {unit}: {:#?}",
                    result.boundary_diagnostics
                );
                assert!(
                    !result
                        .boundary_diagnostics
                        .iter()
                        .any(|line| line.contains("collapsed toward zero")),
                    "unit {unit}: {:#?}",
                    result.boundary_diagnostics
                );
            }
            assert_eq!(reference.iterations.len(), rescaled.iterations.len());
            assert!(
                (reference.objective - rescaled.objective).abs() < 1e-6,
                "{} vs {}",
                reference.objective,
                rescaled.objective
            );
        }
    }

    /// The entry an uninformed `Pi` coordinate takes is the information its effects would carry
    /// if observed, `2 K` for one logged variance and `K` occasions (issue #278), not the metric
    /// ridge, which left the coordinate's vanishing gradient to set the Riemannian gradient norm
    /// (issue #280's finding for Omega).
    #[test]
    fn an_uninformed_pi_coordinate_takes_its_effects_information() {
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&truth, 8);
        let model = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, 1e-12, TRUTH.4);
        let policy = policy();
        let fit = FitConfig::default();
        let blocks = mantra_information::occasion_expected_information_blocks_cached(
            &model,
            &population,
            &policy,
            fit.finite_difference_step,
            None,
        )
        .unwrap();
        assert_eq!(blocks.occasion_groups, 16);
        assert!(blocks.pi[0][0] < 1e-12, "{}", blocks.pi[0][0]);
        crate::clear_closure_cache();
        let (g, _) = assemble_occasion_metric(
            &model,
            &population,
            &policy,
            &fit,
            OccasionMetricDensity::BlockDiagonal,
            None,
            None,
        )
        .unwrap();
        let at = blocks.fixed.len() + blocks.omega.len();
        let expected = 2.0 * blocks.occasion_groups as f64;
        assert!(
            (g[at][at] - expected).abs() <= 1e-5 * expected,
            "{} vs {expected}",
            g[at][at]
        );
        assert_eq!(
            crate::PI_METRIC_ASSEMBLIES.with(|c| *c.borrow()),
            crate::BlockMetricAssemblies {
                expected_uninformed: 1,
                ..crate::BlockMetricAssemblies::NONE
            }
        );
        assert_eq!(
            crate::OMEGA_METRIC_ASSEMBLIES.with(|c| *c.borrow()),
            crate::BlockMetricAssemblies {
                expected: 1,
                ..crate::BlockMetricAssemblies::NONE
            }
        );
    }

    #[test]
    fn rejects_an_eta_only_model() {
        let model = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let population = SegmentedPopulation {
            total_records: 0,
            subjects: Vec::new(),
            declarations: Default::default(),
        };
        let error = fit_trust_region_occasion(
            &model,
            &population,
            &policy(),
            &fit_config(OccasionInnerTreatment::WarmStart),
        )
        .unwrap_err();
        assert!(
            matches!(error, MantraError::Validation(message) if message.contains("occasion-level"))
        );
    }
    /// `iov_plan` with `transform` declared on `KAPPA_CL`; its shape parameters are appended.
    fn kappa_transformed_plan(
        start: (f64, f64, f64, f64, f64),
        transform: mantra_model::RandomEffectTransform,
        shape: &[(&str, f64, mantra_model::ParameterDomain)],
    ) -> ExecutableModelPlan {
        use mantra_model::{ParameterRole, PopulationParameter, RandomEffectTransformDeclaration};
        let mut model = iov_plan(start.0, start.1, start.2, start.3, start.4)
            .model
            .clone();
        for (id, value, domain) in shape {
            model.parameters.push(PopulationParameter {
                id: SemanticId((*id).into()),
                value: *value,
                unit: mantra_types::Unit::new("1").unwrap(),
                domain: *domain,
                role: ParameterRole::Structural,
            });
        }
        model.random_effect_transforms = vec![RandomEffectTransformDeclaration {
            id: SemanticId("KAPPA_CL_TRANSFORM".into()),
            effect: SemanticId("KAPPA_CL".into()),
            transform,
        }];
        model.compile().unwrap()
    }

    pub(crate) fn box_cox_on_kappa(start: (f64, f64, f64, f64, f64)) -> ExecutableModelPlan {
        kappa_transformed_plan(
            start,
            mantra_model::RandomEffectTransform::BoxCox {
                lambda: SemanticId("KAPPA_LAMBDA".into()),
            },
            &[("KAPPA_LAMBDA", 0.3, mantra_model::ParameterDomain::Real)],
        )
    }

    /// Issue #191: at `latent = 0` a kappa `box_cox` shape parameter has an exactly-zero fixed
    /// block row (`T(0) = 0` for every `lambda`), which is the rank deficiency `Auto` switches on;
    /// at each subject's conditional mode the same parameter is informed.
    #[test]
    fn a_kappa_transform_shape_is_invisible_at_latent_zero_and_informed_at_the_conditional_mode() {
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&truth, 8);
        let model = box_cox_on_kappa(START);
        let policy = policy();
        let lambda = model
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "KAPPA_LAMBDA")
            .unwrap();
        let at_zero =
            occasion_expected_information_blocks_cached(&model, &population, &policy, 1e-4, None)
                .unwrap()
                .fixed;
        assert!(at_zero[lambda].iter().all(|value| *value == 0.0));
        assert!(crate::fixed_effect_metric_is_degenerate(
            &at_zero,
            &crate::chart_units::fixed_chart_units(&model)
        ));
        let at_modes =
            occasion_fixed_information_at_conditional_modes(&model, &population, &policy, None)
                .unwrap();
        assert!(
            at_modes[lambda][lambda] > 1e-6,
            "{}",
            at_modes[lambda][lambda]
        );
        assert!(!crate::fixed_effect_metric_is_degenerate(
            &at_modes,
            &crate::chart_units::fixed_chart_units(&model)
        ));
        // An untransformed model is unaffected by the selector: the latent=0 block has full rank.
        let plain = iov_plan(START.0, START.1, START.2, START.3, START.4);
        let plain_zero =
            occasion_expected_information_blocks_cached(&plain, &population, &policy, 1e-4, None)
                .unwrap()
                .fixed;
        assert!(!crate::fixed_effect_metric_is_degenerate(
            &plain_zero,
            &crate::chart_units::fixed_chart_units(&plain)
        ));
    }

    /// Issue #191: `Auto` must not change an ordinary occasion model's metric, and on a kappa
    /// `box_cox` it must switch (and say so) and fit.
    ///
    /// The latent=0 block it replaces has an entry of exactly zero for the transform's shape
    /// parameter. That parameter is on the identity chart, which has no unit, so no ridge can
    /// lift the entry (issue #278): asked for by name, that block is refused by name. It used to
    /// be lifted by an absolute `1e-6`, and the fit on that placeholder ended more than `1e-3`
    /// above `Auto`'s, which is what this test compared.
    #[test]
    fn auto_fixed_metric_switches_only_for_a_blind_kappa_transform_and_fits_better() {
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&truth, 8);
        let policy = policy();
        let attempt = |model: &ExecutableModelPlan, metric: FixedEffectMetric| {
            let mut config = fit_config(OccasionInnerTreatment::WarmStartWithPredictor);
            config.fit.fixed_effect_metric = metric;
            config.fit.max_iterations = 25;
            fit_trust_region_occasion(model, &population, &policy, &config)
        };
        let run = |model: &ExecutableModelPlan, metric: FixedEffectMetric| {
            attempt(model, metric).unwrap()
        };
        let switched = |result: &OccasionFitResult| {
            result
                .fit_metric_provenance
                .iter()
                .any(|line| line.contains("fixed_effect_metric = Auto replaced"))
        };
        // Ordinary model: Auto never switches, and equals an explicit latent=0 metric bit for bit.
        let plain = iov_plan(START.0, START.1, START.2, START.3, START.4);
        let auto_plain = run(&plain, FixedEffectMetric::Auto);
        let zero_plain = run(&plain, FixedEffectMetric::EtaZeroExpected);
        assert!(!switched(&auto_plain));
        assert_eq!(
            auto_plain.objective.to_bits(),
            zero_plain.objective.to_bits()
        );
        assert_eq!(auto_plain.metric, zero_plain.metric);
        // Blind transform: Auto switches, reports it, and beats the latent=0 block.
        let declared = box_cox_on_kappa(START);
        let auto = run(&declared, FixedEffectMetric::Auto);
        assert!(switched(&auto), "{:?}", auto.boundary_diagnostics);
        assert!(auto.metric.contains("conditional Gauss-Newton"));
        let start = auto.iterations.first().map(|i| i.objective).unwrap();
        assert!(
            auto.objective < start - 1e-3,
            "auto {} from {start}",
            auto.objective
        );
        let zero = attempt(&declared, FixedEffectMetric::EtaZeroExpected)
            .expect_err("the latent=0 block has no information on the shape parameter")
            .to_string();
        assert!(
            zero.contains("carries no information on `KAPPA_LAMBDA`"),
            "{zero}"
        );
    }

    /// Issue #81 Stage 2a phase 4: from a start perturbed on every block including Rho, every
    /// block moves toward the truth it was simulated from — the period-level covariance included.
    /// The positive-path replacement for the rejection this test used to lock in before phase 4
    /// landed; mirrors `moves_every_block_toward_truth` one tier deeper.
    #[test]
    fn moves_every_block_toward_truth_with_a_period_block() {
        let truth = period_iov_plan(
            PERIOD_TRUTH.0,
            PERIOD_TRUTH.1,
            PERIOD_TRUTH.2,
            PERIOD_TRUTH.3,
            PERIOD_TRUTH.4,
            PERIOD_TRUTH.5,
        );
        let population = period_synthetic_cohort(&truth, 8);
        let start = period_iov_plan(
            PERIOD_START.0,
            PERIOD_START.1,
            PERIOD_START.2,
            PERIOD_START.3,
            PERIOD_START.4,
            PERIOD_START.5,
        );
        // One more block to move than `moves_every_block_toward_truth`'s occasion-only case (Rho,
        // alongside CL/V/omega/pi/sigma) converges more slowly from an equally-perturbed start —
        // a larger iteration budget and a looser gradient tolerance than the occasion-only case.
        let config = OccasionFitConfig {
            fit: FitConfig {
                max_iterations: 300,
                gradient_tolerance: 1e-3,
                ..fit_config(OccasionInnerTreatment::WarmStart).fit
            },
            ..fit_config(OccasionInnerTreatment::WarmStart)
        };
        let result = fit_trust_region_occasion(&start, &population, &policy(), &config).unwrap();
        assert!(result.converged);
        let fitted = load_model_package(
            &serde_json::to_vec(&json!({
                "schema_version": "mantra.model-package/v1alpha5",
                "scientific_model": result.model,
                "data_bindings": [],
                "capability_requirements": [],
                "extensions": {}
            }))
            .unwrap(),
        )
        .unwrap()
        .package
        .compile()
        .unwrap();
        let closer =
            |fitted: f64, start: f64, truth: f64| (fitted - truth).abs() < (start - truth).abs();
        assert!(closer(
            parameter(&result.model, "CL"),
            PERIOD_START.0,
            PERIOD_TRUTH.0
        ));
        assert!(closer(
            parameter(&result.model, "V"),
            PERIOD_START.1,
            PERIOD_TRUTH.1
        ));
        assert!(
            closer(fitted.omega[0][0], PERIOD_START.2, PERIOD_TRUTH.2),
            "omega {}",
            fitted.omega[0][0]
        );
        let pi = fitted.occasion_block.as_ref().unwrap().pi[0][0];
        assert!(closer(pi, PERIOD_START.3, PERIOD_TRUTH.3), "pi {pi}");
        let rho = fitted.period_block.as_ref().unwrap().rho[0][0];
        assert!(closer(rho, PERIOD_START.4, PERIOD_TRUTH.4), "rho {rho}");
        assert!(closer(
            parameter(&result.model, "SIGMA_ADD"),
            PERIOD_START.5,
            PERIOD_TRUTH.5
        ));
        assert!(result.metric.contains("log-Cholesky-Rho"));
    }

    /// Issue #81 Stage 2a phase 4: `assemble_occasion_metric` places the Rho block right after Pi
    /// and before residual, and every cross-block cell touching it stays exactly zero — the Rho
    /// analogue of `metric_places_blocks_at_the_right_offsets_and_stays_block_diagonal`.
    #[test]
    fn metric_places_the_rho_block_after_pi_and_stays_block_diagonal() {
        let model = period_iov_plan(
            PERIOD_TRUTH.0,
            PERIOD_TRUTH.1,
            PERIOD_TRUTH.2,
            PERIOD_TRUTH.3,
            PERIOD_TRUTH.4,
            PERIOD_TRUTH.5,
        );
        let population = period_synthetic_cohort(&model, 8);
        let policy = policy();
        let fit = FitConfig::default();
        let blocks = mantra_information::occasion_expected_information_blocks_cached(
            &model,
            &population,
            &policy,
            fit.finite_difference_step,
            None,
        )
        .unwrap();
        let (g, lower) = assemble_occasion_metric(
            &model,
            &population,
            &policy,
            &fit,
            OccasionMetricDensity::BlockDiagonal,
            None,
            None,
        )
        .unwrap();

        let p = blocks.fixed.len();
        let o = blocks.omega.len();
        let k = blocks.pi.len();
        let u = blocks.rho.len();
        let r = blocks.residual.len();
        let d = p + o + k + u + r;
        assert_eq!(g.len(), d);
        assert_eq!(lower.len(), d);
        assert!(u > 0, "this model has a period block");

        let ridge_bound = |value: f64| fit.metric_ridge * value.abs().max(1.0) * 10.0;
        for i in 0..u {
            for j in 0..u {
                let tol = if i == j {
                    ridge_bound(blocks.rho[i][j])
                } else {
                    0.0
                };
                assert!(
                    (g[p + o + k + i][p + o + k + j] - blocks.rho[i][j]).abs() <= tol.max(1e-9)
                );
            }
        }
        for i in 0..r {
            for j in 0..r {
                let tol = if i == j {
                    ridge_bound(blocks.residual[i][j])
                } else {
                    0.0
                };
                assert!(
                    (g[p + o + k + u + i][p + o + k + u + j] - blocks.residual[i][j]).abs()
                        <= tol.max(1e-9)
                );
            }
        }
        // Every cross-block cell touching Rho is exactly zero (never written).
        for i in p + o + k..p + o + k + u {
            for j in 0..d {
                if j >= p + o + k && j < p + o + k + u {
                    continue;
                }
                assert_eq!(g[i][j], 0.0, "rho x other at ({i},{j})");
                assert_eq!(g[j][i], 0.0, "other x rho at ({j},{i})");
            }
        }
    }
}
