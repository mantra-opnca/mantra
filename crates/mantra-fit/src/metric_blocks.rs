//! The blocks a Fisher-type metric is assembled from, the closure memo they share with the
//! gradient, and the per-fit records of what was damped, switched or left out.

use crate::chart_units::ChartUnit;
use crate::*;
use mantra_data::SegmentedPopulation;
use mantra_engine::{
    evaluate_population_with_approximation, PopulationEvaluation, SubjectModeCache,
};
use mantra_information::{
    conditional_gauss_newton_at_modes, expected_fim_eta_zero,
    expected_information_omega_log_cholesky_metric_cached,
    expected_information_residual_log_positive_metric_cached, monte_carlo_score_information,
    population_mixture_agq_nll_closure_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_cached,
    MonteCarloMetricBlocks,
};
use mantra_manifolds::CovarianceChart;
use mantra_model::MarginalApproximation;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};

use std::cell::RefCell;
use std::collections::BTreeSet;

/// One memoized closure result: the exact coordinates, the marginal approximation it was computed
/// under, the gradient decomposition and the Hessian with its per-subject contributions (see
/// `CLOSURE_CACHE`). No per-record report entries: a fit reads numbers.
pub(crate) type ClosureCacheEntry = (
    Vec<f64>,
    mantra_model::MarginalApproximation,
    mantra_information::PopulationGradientDecomposition,
    mantra_information::SubjectLevelInformation,
);

thread_local! {
    /// Exact-coordinate memo for `population_laplace_nll_implicit_function_theorem_closure`'s
    /// `(gradient, hessian)` result. This is *not* subsumed by `SubjectModeCache`'s warm-starting
    /// (issue #118): `full_gradient` and `omega_and_residual_diagonal_curvature`/
    /// `block_diagonal_curvature` are called at the identical coordinate within one outer
    /// iteration (`fit_natural_gradient`'s `direction_of`), and each call redoes the full
    /// higher-order joint-derivative tensor assembly, not just the (cheap, warm-started)
    /// conditional-mode search — measured regression without this: Tier 6 wall time rose ~39%
    /// (15.3s -> 21.3s) when this memo was first replaced by warm-starting alone, because the
    /// second call's tensor work was no longer free, only cheaper. Keep both: this memo removes
    /// the redundant call entirely on a hit; `SubjectModeCache` warm-starts the miss path (a
    /// genuinely new coordinate) instead of restarting the eta search from zero. The key carries the
    /// marginal approximation (issue #252): a Laplace gradient is never served to an adaptive
    /// Gauss-Hermite request at the same coordinate, or the reverse.
    pub(crate) static CLOSURE_CACHE: RefCell<Option<ClosureCacheEntry>> = const { RefCell::new(None) };

    /// Subjects whose conditional-mode search did not converge in *any* IFT closure/implicit-adjoint
    /// evaluation performed during the current `fit_*` call, across every outer iteration — not
    /// just the final reported point (which `evaluate_population_with_cache`/`boundary_diagnostics`
    /// already re-checks independently in `finalize_result`). Gradients/Hessians computed from an
    /// unconverged `eta_hat` are still used as step directions (nothing here excludes them, per
    /// AGENTS.md's "failures stay in reports, not silently dropped"), but callers of `finalize_result`
    /// need to know it happened. Cleared alongside `CLOSURE_CACHE` at the start of every optimizer
    /// entry point; read once by `finalize_result` (issue #154).
    pub(crate) static UNCONVERGED_CLOSURE_SUBJECTS: RefCell<BTreeSet<SubjectId>> = const { RefCell::new(BTreeSet::new()) };

    /// Subjects whose joint `eta`-`eta` Hessian block needed damping to stay positive definite in
    /// *any* IFT closure/implicit-adjoint evaluation performed during the current `fit_*` call,
    /// across every outer iteration — mirrors `UNCONVERGED_CLOSURE_SUBJECTS` exactly, but for an
    /// orthogonal fact (a subject can be damped, unconverged, both, or neither). This block is
    /// mathematically guaranteed positive definite at a genuine conditional-mode minimum; a
    /// nonzero damping means floating-point error, not a genuinely indefinite curvature, forced a
    /// regularized approximation instead of the exact factor (issue #143).
    pub(crate) static DAMPED_CLOSURE_SUBJECTS: RefCell<BTreeSet<SubjectId>> = const { RefCell::new(BTreeSet::new()) };

    /// The #157 analog of `UNCONVERGED_CLOSURE_SUBJECTS`/`DAMPED_CLOSURE_SUBJECTS`: subjects whose
    /// per-subject evaluation returned a hard error (`InformationDecomposition.failed_subjects` /
    /// `PopulationLaplaceAdjointGradient.failed_subjects`) in *any* IFT closure/implicit-adjoint
    /// evaluation performed during the current `fit_*` call, across every outer iteration.
    /// Gradients/Hessians computed at a step where a subject hard-errored still proceed using the
    /// remaining subjects (nothing here blocks that — that's `capture_subject_failures`'s whole
    /// point), but callers of `finalize_result` need to know it happened, per AGENTS.md's
    /// "failures stay in reports, not silently dropped." Distinct from `UNCONVERGED_CLOSURE_SUBJECTS`:
    /// this is failure accounting only, not a soft non-convergence in an otherwise-successful
    /// evaluation. Cleared alongside the others at the start of every `fit_*` entry point; read
    /// once by `finalize_result`.
    pub(crate) static FAILED_CLOSURE_SUBJECTS: RefCell<BTreeSet<SubjectId>> = const { RefCell::new(BTreeSet::new()) };

    /// The #155 analog of `DAMPED_CLOSURE_SUBJECTS`, one level up the stack: not a per-subject
    /// closure evaluation, but the per-outer-iteration Omega/residual expected-information metric
    /// (`variance_component_information_contribution`, called via `assemble_metric`'s Riemannian
    /// preconditioner and `fit_fisher`'s natural-gradient metric) needing
    /// `cholesky_with_damping_floor` regularization to stay numerically positive definite.
    /// Records `(block name, regularization magnitude)` pairs; cleared alongside the others at
    /// the start of every `fit_*` entry point.
    pub(crate) static DAMPED_METRIC_BLOCKS: RefCell<Vec<(&'static str, f64)>> = const { RefCell::new(Vec::new()) };

    /// `(eta-zero assemblies, conditional-Gauss-Newton assemblies)` of the fixed-effect metric
    /// block under `FixedEffectMetric::Auto` during the current `fit_*` call (issue #190), so a
    /// switch away from the default block is reported in `finalize_result` rather than silent.
    /// Cleared alongside the others at the start of every `fit_*` entry point.
    pub(crate) static AUTO_FIXED_METRIC_ASSEMBLIES: RefCell<(usize, usize)> = const { RefCell::new((0, 0)) };

    /// Where the residual-error metric block came from in each assembly of the current `fit_*`
    /// call (issue #200), so a switch away from the expected-information block, or a degenerate
    /// block that was kept, is reported in `finalize_result` rather than silent. Cleared alongside
    /// the others at the start of every `fit_*` entry point.
    pub(crate) static RESIDUAL_METRIC_ASSEMBLIES: RefCell<BlockMetricAssemblies> = const { RefCell::new(BlockMetricAssemblies::NONE) };

    /// The identical bookkeeping for the Omega metric block (issue #81 axis 3 phase 11): a random
    /// effect referenced only by a residual-effect binding has zero mean sensitivity, making
    /// `omega_expected_information_metric`'s own mean-sensitivity sandwich degenerate for that
    /// coordinate the same way a shape-independent residual family degenerates the residual
    /// block. Cleared alongside the others.
    pub(crate) static OMEGA_METRIC_ASSEMBLIES: RefCell<BlockMetricAssemblies> = const { RefCell::new(BlockMetricAssemblies::NONE) };

    /// The same bookkeeping for the occasion fitter's Pi and Rho metric blocks (issue #278): how
    /// many assemblies found a coordinate the expected information does not inform, which is
    /// where that fit reports an occasion- or period-level variance as collapsed. Cleared
    /// alongside the others.
    pub(crate) static PI_METRIC_ASSEMBLIES: RefCell<BlockMetricAssemblies> = const { RefCell::new(BlockMetricAssemblies::NONE) };
    pub(crate) static RHO_METRIC_ASSEMBLIES: RefCell<BlockMetricAssemblies> = const { RefCell::new(BlockMetricAssemblies::NONE) };

    /// The last Monte Carlo metric evaluation (issue #82, stage 7), keyed by the exact iterate and
    /// population it was computed at, so the fixed, Omega and residual metric blocks of one
    /// assembly share one set of simulated replicates instead of paying for it three times.
    pub(crate) static MONTE_CARLO_METRIC: RefCell<Option<(Vec<u64>, MonteCarloMetricBlocks)>> = const { RefCell::new(None) };

    /// Metric assemblies that came from the Monte Carlo score outer product (a likelihood with no
    /// per-record Fisher weight), so `finalize_result` reports the metric's source.
    pub(crate) static MONTE_CARLO_METRIC_ASSEMBLIES: RefCell<usize> = const { RefCell::new(0) };

    /// Subject evaluations that failed on simulated data across the Monte Carlo metric assemblies of
    /// the current fit (counted, left out of the averages, and reported).
    pub(crate) static MONTE_CARLO_METRIC_FAILED_DRAWS: RefCell<usize> = const { RefCell::new(0) };
    /// What the Monte Carlo informations read on this thread since the last
    /// [`take_monte_carlo_block_record`] said of their replicates' Laplace blocks (issue #283),
    /// with the block kind and count of the first.
    static MONTE_CARLO_BLOCKS: RefCell<(
        mantra_information::BlockEvaluations,
        Option<(mantra_information::BlockKind, usize)>,
    )> = RefCell::new(Default::default());
}

/// Adds a Monte Carlo information's record of its replicates' blocks to this thread's (issue #283).
pub(crate) fn record_monte_carlo_blocks(
    information: &mantra_information::monte_carlo::MonteCarloScoreInformation,
) {
    if let Some(record) = &information.block_evaluations {
        MONTE_CARLO_BLOCKS.with(|c| {
            let mut blocks = c.borrow_mut();
            blocks.0.merge_report(record);
            blocks
                .1
                .get_or_insert((record.block_kind, record.total_blocks));
        });
    }
}

/// The record of every Monte Carlo information read on this thread since the last call, worded
/// as the information's own; the thread's record starts again empty.
pub(crate) fn take_monte_carlo_block_record() -> Option<mantra_information::BlockEvaluationReport> {
    let (evaluations, shape) = MONTE_CARLO_BLOCKS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let (kind, total_blocks) = shape?;
    mantra_information::block_evaluations::report(
        &evaluations,
        kind,
        total_blocks,
        &[],
        mantra_information::BlockReader::MonteCarloInformation,
    )
}

/// `(assemblies, failed subject draws)` of the Monte Carlo metric during the current fit.
pub(crate) fn monte_carlo_metric_counts() -> (usize, usize) {
    (
        MONTE_CARLO_METRIC_ASSEMBLIES.with(|c| *c.borrow()),
        MONTE_CARLO_METRIC_FAILED_DRAWS.with(|c| *c.borrow()),
    )
}

/// Population replicates simulated per Monte Carlo metric assembly. Each replicate gives one
/// independent score per subject, so a metric averages `samples * subjects` scores.
pub const MONTE_CARLO_METRIC_SAMPLES: usize = 16;
/// The fixed keyed-RNG seed of the Monte Carlo metric: the same iterate always gets the same metric.
pub const MONTE_CARLO_METRIC_SEED: u64 = 20_260_921;

/// The fixed, Omega and residual blocks of the Monte Carlo score-outer-product metric at `model`
/// (issue #82, stage 7), for a plan whose likelihood has no per-record Fisher weight.
pub(crate) fn monte_carlo_metric(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<MonteCarloMetricBlocks> {
    // The score is read through the closures, whose theta holds the free coordinates only, and
    // `monte_carlo_metric_blocks` slices it by the free counts (issues #199, #325), so a held
    // parameter or covariance cell reaches this metric as a coordinate it does not have. An
    // occasion plan's score comes through a closure that still refuses a held request by name.
    let mut key: Vec<u64> = model
        .fixed_log_coordinates()
        .into_iter()
        .chain(model.residual_log_coordinates())
        .chain(model.omega.iter().flatten().copied())
        .chain(
            model
                .occasion_block
                .iter()
                .flat_map(|block| block.pi.iter().flatten().copied()),
        )
        .map(f64::to_bits)
        .collect();
    key.push(population.subjects.len() as u64);
    key.push(population.total_records as u64);
    if let Some(blocks) = MONTE_CARLO_METRIC.with(|c| {
        c.borrow()
            .as_ref()
            .filter(|(cached, _)| *cached == key)
            .map(|(_, blocks)| blocks.clone())
    }) {
        return Ok(blocks);
    }
    let estimate = if model.occasion_block.is_some() {
        mantra_information::monte_carlo_occasion_score_information
    } else {
        monte_carlo_score_information
    };
    // Under an origin-population entry law a draw is kept only if it survives to entry, which a
    // trial point can make rare without bound; the metric is read from the same subjects drawn as
    // entrants, of whom none is refused (issue #401).
    let entrants = mantra_engine::time_to_event::as_entrants(model, population);
    let information = estimate(
        model,
        &entrants,
        policy,
        MONTE_CARLO_METRIC_SAMPLES,
        MONTE_CARLO_METRIC_SEED,
    )?;
    let blocks = mantra_information::monte_carlo_metric_blocks(model, &information);
    MONTE_CARLO_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() += 1);
    MONTE_CARLO_METRIC_FAILED_DRAWS.with(|c| *c.borrow_mut() += information.failed_subject_draws);
    record_monte_carlo_blocks(&information);
    MONTE_CARLO_METRIC.with(|c| *c.borrow_mut() = Some((key, blocks.clone())));
    Ok(blocks)
}

pub(crate) fn clear_closure_cache() {
    CLOSURE_CACHE.with(|c| *c.borrow_mut() = None);
    UNCONVERGED_CLOSURE_SUBJECTS.with(|c| c.borrow_mut().clear());
    DAMPED_CLOSURE_SUBJECTS.with(|c| c.borrow_mut().clear());
    FAILED_CLOSURE_SUBJECTS.with(|c| c.borrow_mut().clear());
    DAMPED_METRIC_BLOCKS.with(|c| c.borrow_mut().clear());
    AUTO_FIXED_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = (0, 0));
    RESIDUAL_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = BlockMetricAssemblies::NONE);
    OMEGA_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = BlockMetricAssemblies::NONE);
    PI_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = BlockMetricAssemblies::NONE);
    RHO_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = BlockMetricAssemblies::NONE);
    MONTE_CARLO_METRIC.with(|c| *c.borrow_mut() = None);
    MONTE_CARLO_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = 0);
    MONTE_CARLO_METRIC_FAILED_DRAWS.with(|c| *c.borrow_mut() = 0);
    take_monte_carlo_block_record();
    crate::chart::reset_pivot_floor_refusals();
}

/// The per-fit records of how metric blocks were assembled (damped blocks, Auto switches, which
/// block a replaced coordinate took), taken so an assembly made outside the fit's own iterations
/// (a saddle audit's, issue #286) can be put back out of them.
pub(crate) struct MetricAssemblyRecords {
    damped: Vec<(&'static str, f64)>,
    auto_fixed: (usize, usize),
    residual: BlockMetricAssemblies,
    omega: BlockMetricAssemblies,
    pi: BlockMetricAssemblies,
    rho: BlockMetricAssemblies,
}

impl MetricAssemblyRecords {
    pub(crate) fn take() -> Self {
        Self {
            damped: DAMPED_METRIC_BLOCKS.with(|c| c.borrow().clone()),
            auto_fixed: AUTO_FIXED_METRIC_ASSEMBLIES.with(|c| *c.borrow()),
            residual: RESIDUAL_METRIC_ASSEMBLIES.with(|c| *c.borrow()),
            omega: OMEGA_METRIC_ASSEMBLIES.with(|c| *c.borrow()),
            pi: PI_METRIC_ASSEMBLIES.with(|c| *c.borrow()),
            rho: RHO_METRIC_ASSEMBLIES.with(|c| *c.borrow()),
        }
    }

    /// What was recorded since `self` was taken, in words; the records are put back as they
    /// were.
    pub(crate) fn restore(self) -> Vec<String> {
        let now = Self::take();
        let mut notes = Vec::new();
        for (block, ridge) in now.damped.iter().skip(self.damped.len()) {
            notes.push(format!("{block} was damped by {ridge:e}"));
        }
        let switched = now.auto_fixed.1 - self.auto_fixed.1;
        let kept = now.auto_fixed.0 - self.auto_fixed.0;
        if switched > 0 {
            notes.push(
                "fixed-effect block: fixed_effect_metric auto switched to the conditional                  Gauss-Newton block (issue #190)"
                    .into(),
            );
        } else if kept > 0 {
            notes.push(
                "fixed-effect block: fixed_effect_metric auto kept the eta-zero block".into(),
            );
        }
        for (name, before, after) in [
            ("residual", self.residual, now.residual),
            ("Omega", self.omega, now.omega),
        ] {
            if after.empirical > before.empirical {
                notes.push(format!(
                    "{name} block: the empirical-score block, which informs a coordinate the                      expected block does not (issue #272)"
                ));
            } else if after.expected_uninformed > before.expected_uninformed {
                notes.push(format!(
                    "{name} block: expected information with an uninformed coordinate"
                ));
            } else if after.expected > before.expected {
                notes.push(format!("{name} block: expected information"));
            }
        }
        DAMPED_METRIC_BLOCKS.with(|c| *c.borrow_mut() = self.damped);
        AUTO_FIXED_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = self.auto_fixed);
        RESIDUAL_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = self.residual);
        OMEGA_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = self.omega);
        PI_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = self.pi);
        RHO_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = self.rho);
        notes
    }
}

/// Whether a structured fit's fixed-effect metric block is the conditional Gauss-Newton one at
/// the latent modes rather than `fixed`, the `latent = 0` expected block, under `selection`
/// (issues #190/#191). `Auto` switches where `fixed` is numerically rank-deficient in chart
/// units, and the switch is counted for the fit's report.
pub(crate) fn fixed_block_is_conditional(
    selection: crate::FixedEffectMetric,
    fixed: &[Vec<f64>],
    model: &mantra_model::ExecutableModelPlan,
) -> bool {
    match selection {
        crate::FixedEffectMetric::EtaZeroExpected => false,
        crate::FixedEffectMetric::ConditionalGaussNewton => true,
        crate::FixedEffectMetric::Auto => {
            let switched = crate::fixed_effect_metric_is_degenerate(
                fixed,
                &crate::chart_units::fixed_chart_units(model),
            );
            record_auto_fixed_metric_assembly(switched);
            switched
        }
    }
}

pub(crate) fn record_auto_fixed_metric_assembly(switched: bool) {
    AUTO_FIXED_METRIC_ASSEMBLIES.with(|c| {
        let mut counts = c.borrow_mut();
        if switched {
            counts.1 += 1;
        } else {
            counts.0 += 1;
        }
    });
}

pub(crate) fn auto_fixed_metric_assemblies() -> (usize, usize) {
    AUTO_FIXED_METRIC_ASSEMBLIES.with(|c| *c.borrow())
}

/// The fixed-effect block of the Fisher-type metric, per `config.fixed_effect_metric` (issue
/// #190) — shared by `assemble_metric` (R-BFGS/RTR) and `fit_natural_gradient`/`fit_fisher`.
/// `evaluation` is the population evaluation at `model` itself (the accepted iterate) and
/// supplies the conditional modes the Gauss-Newton block linearizes at; entry points that
/// cannot supply one pass `None` and must reject a non-default `fixed_effect_metric` up front.
pub(crate) fn fixed_effect_metric(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    evaluation: Option<&PopulationEvaluation>,
) -> Result<Vec<Vec<f64>>> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        fixed_effect_metric_in_region(model, population, policy, config, evaluation)
    })?
}

/// [`fixed_effect_metric`], inside the region it opened.
fn fixed_effect_metric_in_region(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    evaluation: Option<&PopulationEvaluation>,
) -> Result<Vec<Vec<f64>>> {
    // A FREM cell table (issue #302): the complete-data block over its cells.
    if let Some(parts) = crate::frem_cells::cell_parts(model, population)? {
        return crate::frem_cells::weighted_block(&parts, |plan, cell_population| {
            let part = parts
                .iter()
                .find(|part| std::ptr::eq(&part.population, cell_population))
                .expect("a part's own population");
            let cell_evaluation =
                evaluation.map(|evaluation| crate::frem_cells::cell_evaluation(evaluation, part));
            fixed_effect_metric_in_region(
                plan,
                cell_population,
                policy,
                config,
                cell_evaluation.as_ref(),
            )
        });
    }
    if model.uses_monte_carlo_information() {
        if !config.fixed_effect_metric.is_default() {
            return Err(MantraError::Validation(format!(
                "fixed_effect_metric = {:?} does not apply to a plan whose likelihood has no \
                 usable per-record Fisher weight: its metric is the Monte Carlo score outer product",
                config.fixed_effect_metric
            )));
        }
        return Ok(monte_carlo_metric(model, population, policy)?.fixed);
    }
    let eta_zero = || {
        // A plan with process noise (issue #22): its records are one Kalman law, whose exact
        // conditional information at eta = 0 takes `J^T R^-1 J`'s place, with no simulation.
        let mut values = if mantra_engine::sde_kalman::applies(model) {
            mantra_information::kalman_information::conditional_fixed_information(
                model,
                population,
                policy,
                mantra_information::kalman_information::ConditionalPoint::Zero,
            )?
        } else {
            expected_fim_eta_zero(
                model,
                population,
                config.finite_difference_step,
                policy.generic_ode_solver,
            )?
            .values
        };
        // A relation between effects' scale (issue #98) is informed as a covariance coordinate.
        crate::relation_rows::add_effect_scale_information(
            model,
            population.subjects.len(),
            &mut values,
        );
        Ok(values)
    };
    match config.fixed_effect_metric {
        FixedEffectMetric::EtaZeroExpected => eta_zero(),
        FixedEffectMetric::ConditionalGaussNewton => {
            conditional_gauss_newton_fixed_metric(model, population, policy, config, evaluation)
        }
        FixedEffectMetric::Auto => {
            let values = eta_zero()?;
            let switched = fixed_effect_metric_is_degenerate(
                &values,
                &crate::chart_units::fixed_chart_units(model),
            );
            record_auto_fixed_metric_assembly(switched);
            if switched {
                conditional_gauss_newton_fixed_metric(model, population, policy, config, evaluation)
            } else {
                Ok(values)
            }
        }
    }
}

pub(crate) fn conditional_gauss_newton_fixed_metric(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    evaluation: Option<&PopulationEvaluation>,
) -> Result<Vec<Vec<f64>>> {
    let evaluation = evaluation.ok_or_else(|| {
        MantraError::Unsupported(
            "the conditional Gauss-Newton fixed-effect metric needs the accepted iterate's \
             conditional modes, which this entry point does not supply"
                .into(),
        )
    })?;
    let modes: std::collections::BTreeMap<SubjectId, Vec<f64>> = evaluation
        .subjects
        .iter()
        .map(|subject| (subject.subject.clone(), subject.eta.clone()))
        .collect();
    // A subject with no mode at this iterate failed evaluation here; it is already carried by
    // the fit's own failure accounting (`evaluation.failures`, `permanently_excluded`) and has no
    // conditional mode to linearize at, so it contributes nothing to this preconditioner.
    let with_modes = population.filter_subjects(|subject| modes.contains_key(&subject.subject));
    // A plan with process noise (issue #22): the Kalman law's exact conditional information at
    // the modes.
    if mantra_engine::sde_kalman::applies(model) {
        return mantra_information::kalman_information::conditional_fixed_information(
            model,
            &with_modes,
            policy,
            mantra_information::kalman_information::ConditionalPoint::Modes(&modes),
        );
    }
    Ok(conditional_gauss_newton_at_modes(
        model,
        &with_modes,
        &modes,
        config.finite_difference_step,
        policy.generic_ode_solver,
    )?
    .values)
}

/// Rejects a non-default `FitConfig::fixed_effect_metric` for an optimizer that has no
/// Fisher-type fixed-effect metric block for it to select (issue #190) — never silently ignored.
pub(crate) fn validate_fixed_effect_metric(optimizer: &str, config: &FitConfig) -> Result<()> {
    if config.fixed_effect_metric.is_default() {
        return Ok(());
    }
    Err(MantraError::Validation(format!(
        "fixed_effect_metric = {:?} has no effect under {optimizer}: only {} use a Fisher-type \
         fixed-effect metric block (issue #190)",
        config.fixed_effect_metric,
        catalog::fisher_metric_optimizer_names()
    )))
}

pub(crate) fn record_unconverged_closure_subjects(subjects: &[SubjectId]) {
    if subjects.is_empty() {
        return;
    }
    UNCONVERGED_CLOSURE_SUBJECTS.with(|c| {
        c.borrow_mut().extend(subjects.iter().cloned());
    });
}

pub(crate) fn closure_unconverged_subjects() -> Vec<SubjectId> {
    UNCONVERGED_CLOSURE_SUBJECTS.with(|c| c.borrow().iter().cloned().collect())
}

pub(crate) fn record_damped_closure_subjects(subjects: &[SubjectId]) {
    if subjects.is_empty() {
        return;
    }
    DAMPED_CLOSURE_SUBJECTS.with(|c| {
        c.borrow_mut().extend(subjects.iter().cloned());
    });
}

pub(crate) fn closure_damped_subjects() -> Vec<SubjectId> {
    DAMPED_CLOSURE_SUBJECTS.with(|c| c.borrow().iter().cloned().collect())
}

pub(crate) fn record_failed_closure_subjects(subjects: &[SubjectId]) {
    if subjects.is_empty() {
        return;
    }
    FAILED_CLOSURE_SUBJECTS.with(|c| {
        c.borrow_mut().extend(subjects.iter().cloned());
    });
}

pub(crate) fn closure_failed_subjects() -> Vec<SubjectId> {
    FAILED_CLOSURE_SUBJECTS.with(|c| c.borrow().iter().cloned().collect())
}

pub(crate) fn record_damped_metric_block(block: &'static str, regularization: f64) {
    if regularization <= 0.0 {
        return;
    }
    DAMPED_METRIC_BLOCKS.with(|c| c.borrow_mut().push((block, regularization)));
}

pub(crate) fn damped_metric_blocks() -> Vec<(&'static str, f64)> {
    DAMPED_METRIC_BLOCKS.with(|c| c.borrow().clone())
}

/// `expected_information_omega_log_cholesky_cached`'s `.values`, plus recording any damping
/// (issue #155) `InformationMatrix.regularization` reports into `DAMPED_METRIC_BLOCKS` before it
/// is discarded — shared by `assemble_metric` (R-BFGS/RTR's Riemannian metric) and `fit_fisher`'s
/// natural-gradient metric, the two independent per-outer-iteration call sites for this block.
pub(crate) fn omega_expected_information_metric(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    step: f64,
    cache: Option<&SubjectModeCache>,
) -> Result<Vec<Vec<f64>>> {
    // A FREM cell table (issue #302): the complete-data block over its cells.
    if let Some(parts) = crate::frem_cells::cell_parts(model, population)? {
        return crate::frem_cells::weighted_block(&parts, |plan, cell_population| {
            omega_expected_information_metric(
                plan,
                cell_population,
                policy,
                approximation,
                step,
                None,
            )
        });
    }
    if model.uses_monte_carlo_information() {
        return Ok(monte_carlo_metric(model, population, policy)?.omega);
    }
    // A plan with process noise (issue #22): the same linearized marginal law at the modes, with
    // the Kalman law's record covariance `S` in place of the working variance `R`.
    let (info_values, regularization) = if mantra_engine::sde_kalman::applies(model) {
        let blocks = mantra_information::kalman_information::linearized_marginal_blocks(
            model, population, policy, cache,
        )?;
        (blocks.omega, blocks.regularization)
    } else {
        let info = expected_information_omega_log_cholesky_metric_cached(
            model, population, policy, step, cache,
        )?;
        (info.values, info.regularization)
    };
    record_damped_metric_block("Omega expected-information metric", regularization);
    // Issue #81 axis 3 phase 11: a random effect referenced only by a residual-effect binding has
    // zero mean sensitivity, so `expected_information_omega_log_cholesky_cached`'s `J * dOmega *
    // J^T` sandwich is exactly zero for any Omega coordinate touching it — the identical
    // degenerate-block pathology `residual_expected_information_metric` already handles for a
    // shape-independent residual family (issue #200), one block over. Same diagnosis, same
    // empirical-score-outer-product fallback, through the same chooser.
    // Issue #278: a strict-lower coordinate is in the units of its row's random effect, and the
    // block's entries are compared in chart units.
    let units = crate::chart_units::omega_chart_units(model);
    let mut values =
        expected_block_or_empirical_repair(info_values, &units, &OMEGA_METRIC_ASSEMBLIES, || {
            empirical_score_omega_metric(model, population, policy, approximation, step, cache)
        })?;
    // Issue #280: a coordinate neither block informs — a variance going to zero — takes the
    // information the random effects themselves would carry if they were observed.
    let uninformed = uninformed_coordinates(&values, &units);
    if !uninformed.is_empty() {
        let complete = random_effect_information_diagonal(model, population.subjects.len())?;
        for c in uninformed {
            values[c][c] = complete[c];
        }
    }
    Ok(values)
}

/// The diagonal of the information `N` observed random-effect vectors would carry about Omega's
/// log-Cholesky coordinates: `(N/2) tr(Omega^-1 dOmega_c Omega^-1 dOmega_c)`, which in the basis
/// where Omega is the identity is `(N/2) tr(S_c S_c)` with `S_c = L^-1 dOmega_c L^-T` (issue
/// #280). It is the affine-invariant metric of the covariance manifold scaled by `N/2`, of order
/// `N` whatever Omega is, and an upper bound on what data that only see the random effects
/// through a model can hold. It is the metric entry of an Omega coordinate the data do not inform
/// at all: with the bare ridge there (`1e-6`), that coordinate's vanishing gradient dominated both
/// the Riemannian gradient norm and the trust-region step, and a fit whose optimum has a zero
/// variance followed it until the chart could no longer represent Omega.
pub(crate) fn random_effect_information_diagonal(
    model: &ExecutableModelPlan,
    subjects: usize,
) -> Result<Vec<f64>> {
    let precomputed = mantra_information::OmegaPrecomputedDerivatives::for_omega(model)?;
    // `d1_omega_inv[c]` of the whitened set is `-S_c`.
    Ok(precomputed
        .whitening()?
        .derivatives
        .d1_omega_inv
        .iter()
        .map(|s| {
            let squared: f64 = s.iter().flatten().map(|v| v * v).sum();
            0.5 * subjects as f64 * squared
        })
        .collect())
}

/// [`random_effect_information_diagonal`] for any covariance carried by its factor: the diagonal
/// of the information `count` observed effect vectors would carry about the log-Cholesky
/// coordinates of `L L^T` (row-major lower triangle, the diagonal logged), `(count/2) tr(S_c S_c)`
/// with `S_c = L^-1 d(L L^T)_c L^-T`. With `u = L^-1 e_i` for a strict-lower coordinate `(i, j)`,
/// and `L_ii` times that for row `i`'s diagonal, `S_c = u e_j' + e_j u'` and the trace is
/// `2 |u|^2 + 2 u_j^2`: at least `4` for a diagonal coordinate and `2 / L_ii^2` for a strict-lower
/// one, so of order `count` in chart units whatever the covariance is (issue #278: the occasion
/// fitter's Pi and Rho blocks, which no `OmegaPrecomputedDerivatives` covers).
pub(crate) fn covariance_random_effect_information(lower: &[Vec<f64>], count: usize) -> Vec<f64> {
    let n = lower.len();
    let mut diagonal = Vec::with_capacity(n * (n + 1) / 2);
    for i in 0..n {
        // Column `i` of `L^-1` by forward substitution; its first `i` entries are zero.
        let mut u = vec![0.0; n];
        u[i] = 1.0 / lower[i][i];
        for row in (i + 1)..n {
            let partial: f64 = (i..row).map(|k| lower[row][k] * u[k]).sum();
            u[row] = -partial / lower[row][row];
        }
        let squared: f64 = u.iter().map(|v| v * v).sum();
        for j in 0..=i {
            let trace = if i == j {
                let scale = lower[i][i] * lower[i][i];
                2.0 * scale * squared + 2.0 * scale * u[i] * u[i]
            } else {
                // `u_j` is zero above the row.
                2.0 * squared
            };
            diagonal.push(0.5 * count as f64 * trace);
        }
    }
    diagonal
}

/// A covariance metric block of the occasion fitter (issue #278): the expected-information block
/// with each coordinate it does not inform ([`uninformed_coordinates`]) given the information the
/// effects themselves would carry if observed, as [`omega_expected_information_metric`] gives an
/// Omega coordinate neither of its blocks informs (issue #280). There is no empirical-score block
/// to consult here, so the count in `assemblies` is of assemblies where the expectation alone
/// found a coordinate uninformed, and the fit's diagnostics say so.
pub(crate) fn expected_block_with_uninformed_coordinates_lifted(
    mut values: Vec<Vec<f64>>,
    units: &[ChartUnit],
    assemblies: &'static std::thread::LocalKey<RefCell<BlockMetricAssemblies>>,
    complete: impl FnOnce() -> Result<Vec<f64>>,
) -> Result<Vec<Vec<f64>>> {
    let uninformed = uninformed_coordinates(&values, units);
    if uninformed.is_empty() {
        assemblies.with(|c| c.borrow_mut().expected += 1);
        return Ok(values);
    }
    assemblies.with(|c| c.borrow_mut().expected_uninformed += 1);
    let complete = complete()?;
    for c in uninformed {
        values[c][c] = complete[c];
    }
    Ok(values)
}

/// In a dense metric, gives each coordinate of the covariance block over `range` that the expected
/// information does not inform ([`uninformed_coordinates`], in chart units) the information its
/// effects would carry if observed (`complete`, one entry per coordinate of the block): the rule
/// [`expected_block_with_uninformed_coordinates_lifted`] applies to the occasion fitter's blocks
/// (issue #278), for the group-level fits' expected metric (issue #314). `units` are the whole
/// metric's.
pub(crate) fn lift_uninformed_in_block(
    metric: &mut [Vec<f64>],
    range: std::ops::Range<usize>,
    units: &[ChartUnit],
    complete: impl FnOnce() -> Result<Vec<f64>>,
) -> Result<()> {
    if range.is_empty() {
        return Ok(());
    }
    let block: Vec<Vec<f64>> = range
        .clone()
        .map(|i| range.clone().map(|j| metric[i][j]).collect())
        .collect();
    let uninformed = uninformed_coordinates(&block, &units[range.clone()]);
    if uninformed.is_empty() {
        return Ok(());
    }
    let complete = complete()?;
    for c in uninformed {
        metric[range.start + c][range.start + c] = complete[c];
    }
    Ok(())
}

/// [`covariance_random_effect_information`] on a chart that holds a cell (issue #325), one entry per
/// chart coordinate: `(count/2) tr(S_c S_c)` with `S_c = L^-1 (d Omega / d c) L^-T`, the natural
/// derivative read off the chart's own Jacobian, as [`random_effect_information_diagonal`] reads
/// Omega's. The closed form of [`covariance_random_effect_information`] is one entry per cell of the
/// whole triangle, which no longer lines up with the coordinates once a cell has none.
#[allow(clippy::needless_range_loop)]
fn chart_random_effect_information(
    point: &mantra_manifolds::SpdPoint,
    lower: &[Vec<f64>],
    count: usize,
) -> Result<Vec<f64>> {
    let n = lower.len();
    // `L^-1` by forward substitution, column by column.
    let mut inverse = vec![vec![0.0; n]; n];
    for column in 0..n {
        inverse[column][column] = 1.0 / lower[column][column];
        for row in (column + 1)..n {
            let partial: f64 = (column..row)
                .map(|k| lower[row][k] * inverse[k][column])
                .sum();
            inverse[row][column] = -partial / lower[row][row];
        }
    }
    let (_, jacobian) = point.natural_lower_triangle_and_coordinate_jacobian()?;
    let coordinates = jacobian.first().map_or(0, Vec::len);
    Ok((0..coordinates)
        .map(|c| {
            let mut derivative = vec![vec![0.0; n]; n];
            let mut row = 0;
            for i in 0..n {
                for j in 0..=i {
                    derivative[i][j] = jacobian[row][c];
                    derivative[j][i] = jacobian[row][c];
                    row += 1;
                }
            }
            // `S = L^-1 D L^-T`.
            let mut squared = 0.0;
            for a in 0..n {
                for b in 0..n {
                    let mut value = 0.0;
                    for k in 0..n {
                        for l in 0..n {
                            value += inverse[a][k] * derivative[k][l] * inverse[b][l];
                        }
                    }
                    squared += value * value;
                }
            }
            0.5 * count as f64 * squared
        })
        .collect())
}

/// The information `count` observed effect vectors would carry about the coordinates of a tier's free
/// sub-block, `lower` its factor and `point` its chart (issue #325): the closed form where the chart
/// holds no cell, and the chart's own derivatives where it does.
fn free_tier_random_effect_information(
    holds_cell: bool,
    point: impl FnOnce() -> Result<mantra_manifolds::SpdPoint>,
    lower: &[Vec<f64>],
    count: usize,
) -> Result<Vec<f64>> {
    if lower.is_empty() {
        return Ok(Vec::new());
    }
    if holds_cell {
        chart_random_effect_information(&point()?, lower, count)
    } else {
        Ok(covariance_random_effect_information(lower, count))
    }
}

/// [`covariance_random_effect_information`] for Pi's free sub-block, one entry per chart coordinate
/// (issue #325).
pub(crate) fn pi_random_effect_information(
    model: &ExecutableModelPlan,
    count: usize,
) -> Result<Vec<f64>> {
    use mantra_manifolds::CovarianceChart;
    free_tier_random_effect_information(
        !model.pi_held_cells.is_empty(),
        || model.free_pi_chart_point(),
        model.free_pi_lower()?,
        count,
    )
}

/// [`pi_random_effect_information`] for Rho.
pub(crate) fn rho_random_effect_information(
    model: &ExecutableModelPlan,
    count: usize,
) -> Result<Vec<f64>> {
    use mantra_manifolds::CovarianceChart;
    free_tier_random_effect_information(
        !model.rho_held_cells.is_empty(),
        || model.free_rho_chart_point(),
        model.free_rho_lower()?,
        count,
    )
}

/// [`pi_random_effect_information`] for group tier `tier`'s `Sigma_group`.
pub(crate) fn group_random_effect_information(
    model: &ExecutableModelPlan,
    tier: usize,
    count: usize,
) -> Result<Vec<f64>> {
    use mantra_manifolds::CovarianceChart;
    if tier >= model.group_chain.len() {
        return Err(MantraError::Validation(
            "the plan has no such group tier".into(),
        ));
    }
    free_tier_random_effect_information(
        model
            .group_held
            .get(&tier)
            .is_some_and(|held| !held.cells.is_empty()),
        || model.free_group_chart_point(tier),
        &model.free_group_lower(tier)?,
        count,
    )
}

/// How many group effect vectors each tier of `model`'s group chain has in `population`.
pub(crate) fn group_tier_counts(
    model: &ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
) -> Result<Vec<usize>> {
    Ok(
        mantra_engine::group_membership::resolve_group_membership(model, population)?
            .tier_labels
            .iter()
            .map(Vec::len)
            .collect(),
    )
}

/// How many occasion and period effect vectors `population` carries under `model`'s rules.
pub(crate) fn occasion_and_period_counts(
    model: &ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
) -> Result<(usize, usize)> {
    let (mut occasions, mut periods) = (0, 0);
    for subject in &population.subjects {
        let (schedule, period) =
            mantra_engine::occasions::build_subject_schedules_with_period(model, subject)?;
        occasions += schedule.groups.len();
        if let Some(period) = period {
            periods += period
                .by_occasion
                .iter()
                .map(|occasion| occasion.groups.len())
                .sum::<usize>();
        }
    }
    Ok((occasions, periods))
}

/// Counts in `assemblies` whether a block the occasion fitter leaves to the metric ridge (its
/// residual block) has a coordinate the expected information does not inform.
pub(crate) fn record_uninformed_coordinates(
    values: &[Vec<f64>],
    units: &[ChartUnit],
    assemblies: &'static std::thread::LocalKey<RefCell<BlockMetricAssemblies>>,
) {
    let uninformed = !uninformed_coordinates(values, units).is_empty();
    assemblies.with(|c| {
        let mut counts = c.borrow_mut();
        if uninformed {
            counts.expected_uninformed += 1;
        } else {
            counts.expected += 1;
        }
    });
}

/// Omega analog of [`empirical_score_residual_metric`]: perturbs each free Omega log-Cholesky
/// coordinate (via [`omega_chart_point`]/`CovarianceChart::with_free_omega_coordinates`, the same
/// chart every other Omega consumer in this crate goes through) and sums the outer product of each
/// subject's own central-difference Laplace-NLL score.
pub(crate) fn empirical_score_omega_metric(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    step: f64,
    cache: Option<&SubjectModeCache>,
) -> Result<Vec<Vec<f64>>> {
    let coordinates = omega_chart_point(model)?.coordinates()?;
    let dimension = coordinates.len();
    let mut scores: Vec<std::collections::BTreeMap<SubjectId, f64>> = Vec::with_capacity(dimension);
    for b in 0..dimension {
        let mut plus = coordinates.clone();
        let mut minus = coordinates.clone();
        plus[b] += step;
        minus[b] -= step;
        let model_plus = model.with_free_omega_coordinates(&plus)?;
        let model_minus = model.with_free_omega_coordinates(&minus)?;
        let nll_plus = evaluate_population_with_approximation(
            &model_plus,
            population,
            policy,
            approximation,
            cache,
            None,
        )?;
        let nll_minus = evaluate_population_with_approximation(
            &model_minus,
            population,
            policy,
            approximation,
            cache,
            None,
        )?;
        let minus_nll: std::collections::BTreeMap<_, _> = nll_minus
            .subjects
            .iter()
            .map(|s| (&s.subject, s.laplace_nll))
            .collect();
        scores.push(
            nll_plus
                .subjects
                .iter()
                .filter_map(|s| {
                    minus_nll
                        .get(&s.subject)
                        .map(|m| (s.subject.clone(), (s.laplace_nll - m) / (2.0 * step)))
                })
                .collect(),
        );
    }
    let mut values = vec![vec![0.0; dimension]; dimension];
    for a in 0..dimension {
        for b in 0..dimension {
            values[a][b] = scores[a]
                .iter()
                .filter_map(|(subject, sa)| scores[b].get(subject).map(|sb| sa * sb))
                .sum();
        }
    }
    Ok(values)
}

/// An expected-information metric block is degenerate when some diagonal entry is non-finite,
/// non-positive or negligible next to the block's largest (or next to 1, for a single coordinate).
/// Issue #200: the distribution families whose prediction-bound Fisher weight does not depend on a
/// shape parameter (`weibull_ph`'s `k`, `gompertz`'s `gamma`) give that residual coordinate an
/// exactly-zero expected-information entry, which the metric ridge turns into a `~1/metric_ridge`
/// inverse metric that swallows the whole trust region. Issue #81 axis 3 phase 11: an Omega
/// coordinate for a random effect referenced *only* by a residual-effect binding (zero mean
/// sensitivity) is the identical pathology one block over — `omega_expected_information_metric`'s
/// mean-sensitivity sandwich (`J * dOmega * J^T`) is exactly zero for any direction touching that
/// coordinate, since it has no way to see the (real) information the binding's own residual-scale
/// dependence carries. Shared by both blocks rather than duplicated, since the diagnosis and the
/// fallback it triggers are identical in mechanism, not merely similar in shape.
pub fn expected_information_metric_is_degenerate(values: &[Vec<f64>], units: &[ChartUnit]) -> bool {
    !uninformed_coordinates(values, units).is_empty()
}

/// The coordinates [`expected_information_metric_is_degenerate`] flags: a diagonal entry that is
/// non-finite, non-positive or negligible next to the block's largest (or next to 1).
///
/// "Next to" is in chart units (`chart_units`, issue #278): each entry is the information of a
/// step of one unit of its own coordinate, which is what makes two entries, or an entry and one,
/// comparable. A coordinate with no unit of its own is flagged only where its entry is not a
/// positive number.
pub(crate) fn uninformed_coordinates(values: &[Vec<f64>], units: &[ChartUnit]) -> Vec<usize> {
    let n = values.len();
    debug_assert_eq!(units.len(), n, "one chart unit per coordinate");
    let in_units: Vec<Option<f64>> = (0..n)
        .map(|i| units[i].in_chart_units(values[i][i]))
        .collect();
    let floor = AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR
        * in_units
            .iter()
            .flatten()
            .copied()
            .filter(|v| v.is_finite())
            .fold(1.0_f64, f64::max);
    (0..n)
        .filter(|&i| match in_units[i] {
            Some(value) => !value.is_finite() || value <= floor,
            None => !values[i][i].is_finite() || values[i][i] <= 0.0,
        })
        .collect()
}

/// Where one metric block came from, counted over the assemblies of a fit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BlockMetricAssemblies {
    /// The expected-information block, with every coordinate informed.
    pub(crate) expected: usize,
    /// The empirical-score block, which informs a coordinate the expected block does not.
    pub(crate) empirical: usize,
    /// The expected-information block although it has an uninformed coordinate, because the
    /// empirical-score block informs none of those coordinates either.
    pub(crate) expected_uninformed: usize,
}

impl BlockMetricAssemblies {
    pub(crate) const NONE: Self = Self {
        expected: 0,
        empirical: 0,
        expected_uninformed: 0,
    };

    pub(crate) fn total(&self) -> usize {
        self.expected + self.empirical + self.expected_uninformed
    }
}

/// The one rule the Omega and residual metric blocks choose their source by (issue #272).
///
/// The expected-information block is the metric unless it has an uninformed coordinate
/// ([`uninformed_coordinates`]). The empirical-score block replaces it only where that is a
/// repair: where the observed scores inform at least one coordinate the expectation does not,
/// which is the case the fallback exists for (a quantity the mean-sensitivity sandwich or the
/// prediction-bound Fisher weight cannot see). Where the scores inform none of them, the data
/// hold no information about that direction at all — a variance or residual scale collapsing to
/// zero in its log chart, where both blocks decay together — and the expected block stays: the
/// replacement would repair nothing while exchanging every other entry of the block for an outer
/// product of a few subjects' scores, which is not the expected information of a misspecified
/// model. Either way the choice is counted in `assemblies`: a replacement is reported in
/// `FitResult::fit_metric_provenance` (how the fit's metric was built, issue #390), a block kept
/// with an uninformed coordinate in `FitResult::boundary_diagnostics` (a finding about the data).
/// What an uninformed coordinate's own entry then is belongs
/// to the block: the Omega block gives it the random effects' own information
/// ([`random_effect_information_diagonal`], issue #280), the residual block leaves it to the
/// metric ridge.
pub(crate) fn expected_block_or_empirical_repair(
    expected: Vec<Vec<f64>>,
    units: &[ChartUnit],
    assemblies: &'static std::thread::LocalKey<RefCell<BlockMetricAssemblies>>,
    empirical: impl FnOnce() -> Result<Vec<Vec<f64>>>,
) -> Result<Vec<Vec<f64>>> {
    let uninformed = uninformed_coordinates(&expected, units);
    if uninformed.is_empty() {
        assemblies.with(|c| c.borrow_mut().expected += 1);
        return Ok(expected);
    }
    let empirical = empirical()?;
    let still_uninformed = uninformed_coordinates(&empirical, units);
    if uninformed.iter().any(|c| !still_uninformed.contains(c)) {
        assemblies.with(|c| c.borrow_mut().empirical += 1);
        Ok(empirical)
    } else {
        assemblies.with(|c| c.borrow_mut().expected_uninformed += 1);
        Ok(expected)
    }
}

/// Residual analog of [`omega_expected_information_metric`].
///
/// The expected-information block is used unchanged unless it is degenerate
/// ([`expected_information_metric_is_degenerate`]) and the empirical block repairs it
/// ([`expected_block_or_empirical_repair`]); then the whole block is replaced by the empirical
/// (outer-product-of-scores) information `S_ab = sum_i s_ia s_ib`, with `s_ia` the central
/// finite-difference derivative of subject `i`'s Laplace NLL in residual log-coordinate `a`.
/// It is positive semidefinite, a property of the observed data rather than an expectation, and
/// every switch is counted and reported in `FitResult::fit_metric_provenance`.
pub(crate) fn residual_expected_information_metric(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    step: f64,
    cache: Option<&SubjectModeCache>,
) -> Result<Vec<Vec<f64>>> {
    // A FREM cell table (issue #302): the complete-data block over its cells.
    if let Some(parts) = crate::frem_cells::cell_parts(model, population)? {
        return crate::frem_cells::weighted_block(&parts, |plan, cell_population| {
            residual_expected_information_metric(
                plan,
                cell_population,
                policy,
                approximation,
                step,
                None,
            )
        });
    }
    if model.uses_monte_carlo_information() {
        return Ok(monte_carlo_metric(model, population, policy)?.residual);
    }
    // A plan with process noise (issue #22): the same linearized marginal law at the modes, with
    // the Kalman law's record covariance `S` in place of the working variance `R`.
    let (info_values, regularization) = if mantra_engine::sde_kalman::applies(model) {
        let blocks = mantra_information::kalman_information::linearized_marginal_blocks(
            model, population, policy, cache,
        )?;
        (blocks.residual, blocks.regularization)
    } else {
        let info = expected_information_residual_log_positive_metric_cached(
            model, population, policy, step, cache,
        )?;
        (info.values, info.regularization)
    };
    record_damped_metric_block("residual-error expected-information metric", regularization);
    // A log residual scale is unit-free.
    let units = crate::chart_units::unit_free(info_values.len());
    expected_block_or_empirical_repair(info_values, &units, &RESIDUAL_METRIC_ASSEMBLIES, || {
        empirical_score_residual_metric(model, population, policy, approximation, step, cache)
    })
}

pub(crate) fn empirical_score_residual_metric(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    step: f64,
    cache: Option<&SubjectModeCache>,
) -> Result<Vec<Vec<f64>>> {
    // Issue #199: perturb and size by the free residual coordinates only, matching
    // `residual_expected_information_metric`'s own primary block.
    let coordinates = model.free_residual_log_coordinates();
    let dimension = coordinates.len();
    let mut scores: Vec<std::collections::BTreeMap<SubjectId, f64>> = Vec::with_capacity(dimension);
    for b in 0..dimension {
        let mut plus = coordinates.clone();
        let mut minus = coordinates.clone();
        plus[b] += step;
        minus[b] -= step;
        let nll_plus = evaluate_population_with_approximation(
            &model.with_free_residual_log_coordinates(&plus)?,
            population,
            policy,
            approximation,
            cache,
            None,
        )?;
        let nll_minus = evaluate_population_with_approximation(
            &model.with_free_residual_log_coordinates(&minus)?,
            population,
            policy,
            approximation,
            cache,
            None,
        )?;
        let minus_nll: std::collections::BTreeMap<_, _> = nll_minus
            .subjects
            .iter()
            .map(|s| (&s.subject, s.laplace_nll))
            .collect();
        scores.push(
            nll_plus
                .subjects
                .iter()
                .filter_map(|s| {
                    minus_nll
                        .get(&s.subject)
                        .map(|m| (s.subject.clone(), (s.laplace_nll - m) / (2.0 * step)))
                })
                .collect(),
        );
    }
    let mut values = vec![vec![0.0; dimension]; dimension];
    for a in 0..dimension {
        for b in 0..dimension {
            values[a][b] = scores[a]
                .iter()
                .filter_map(|(subject, sa)| scores[b].get(subject).map(|sb| sa * sb))
                .sum();
        }
    }
    Ok(values)
}

/// Issue #175: the `MixtureWeights::Fit` simplex block's Riemannian metric, for `Rbfgs`/`Rtr`'s
/// `assemble_metric` and `NaturalGradient`/`Fisher`'s weight-block direction. A BHHH/empirical-
/// score-outer-product estimator — `sum_i s_i s_i^T`, `s_i` each subject's own additive-log-ratio-
/// chart weight score (`PopulationMixtureWeightBlock::subject_scores`, already computed inside the
/// class-marginalized closure, no extra evaluation here) — in the same style as
/// `empirical_score_residual_metric` above, and consistent with `population_mixture` already being
/// declared `ExpectedInformationSupport::MonteCarloScore` (`uses_monte_carlo_information()`): there
/// is no closed-form expected Fisher information for a K-way class marginal in general, so this is
/// the documented treatment for this block, not a stopgap. Distinct in mechanism from
/// `monte_carlo_score_information`'s own mixture branch, which estimates the fixed/omega/residual
/// blocks' metric from **simulated replicates** of the data (a genuine Monte Carlo expectation);
/// this is instead an **observed-data** BHHH estimator (no simulation, built entirely from the
/// realized data's own per-subject scores) — both are legitimate `MonteCarloScore`-family
/// estimators of the same underlying object, via different mechanisms, and should not be conflated.
///
/// `approximation` (issue #252): the per-subject weight scores are those of the objective that was
/// fitted (the class-marginalized adaptive Gauss-Hermite term for a multi-node request), never the
/// Laplace scores beside an adaptive fit.
pub(crate) fn mixture_weight_bhhh_metric_for(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
) -> Result<Vec<Vec<f64>>> {
    if model.population_mixture.is_none() {
        return Err(MantraError::Unsupported(
            "mixture_weight_bhhh_metric needs a population_mixture-bearing plan".into(),
        ));
    }
    let closure = match crate::adaptive_closure::mixture_grid(approximation)? {
        Some(nodes) => {
            population_mixture_agq_nll_closure_cached(model, population, policy, nodes, None)?
        }
        None => population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            model, population, policy, None,
        )?,
    };
    let weight = closure.weight.ok_or_else(|| {
        MantraError::Numerical(
            "mixture_weight_bhhh_metric: population_mixture plan has no weight block — \
mixture.weights must be MixtureWeights::Fit"
                .into(),
        )
    })?;
    let dimension = weight.gradient.len();
    let mut values = vec![vec![0.0; dimension]; dimension];
    for contribution in &weight.subject_scores {
        for (row, sa) in values.iter_mut().zip(&contribution.values) {
            for (cell, sb) in row.iter_mut().zip(&contribution.values) {
                *cell += sa * sb;
            }
        }
    }
    Ok(values)
}

#[cfg(test)]
mod monte_carlo_block_tests {
    use super::*;
    use mantra_information::monte_carlo::MonteCarloScoreInformation;
    use mantra_information::{BlockEvaluation, BlockEvaluations, BlockKind, BlockReader};

    fn information(unconverged: &[&str]) -> MonteCarloScoreInformation {
        let mut evaluations = BlockEvaluations::default();
        evaluations.record(["s1", "s2"].map(|subject| BlockEvaluation {
            block: subject.into(),
            damping: 0.0,
            unconverged: unconverged.contains(&subject),
        }));
        MonteCarloScoreInformation {
            parameters: Vec::new(),
            values: Vec::new(),
            mean_gradient: Vec::new(),
            samples: 1,
            seed: 0,
            subject_draws: 2,
            failed_subject_draws: 0,
            block_evaluations: mantra_information::block_evaluations::report(
                &evaluations,
                BlockKind::Subject,
                2,
                &[],
                BlockReader::MonteCarloInformation,
            ),
        }
    }

    /// The thread's record sums every Monte Carlo information read since it was last taken,
    /// says it in the information's own words, and starts again empty (issue #283).
    #[test]
    fn the_monte_carlo_record_sums_every_assembly_and_is_taken_once() {
        take_monte_carlo_block_record();
        record_monte_carlo_blocks(&information(&[]));
        assert_eq!(take_monte_carlo_block_record(), None);
        record_monte_carlo_blocks(&information(&["s1"]));
        record_monte_carlo_blocks(&information(&["s1", "s2"]));
        let record = take_monte_carlo_block_record().unwrap();
        assert_eq!(
            (
                record.total_blocks,
                record.block_evaluations,
                record.unconverged_block_evaluations
            ),
            (2, 4, 3)
        );
        assert!(record.messages[0].starts_with(
            "2 of 2 subjects had at least one unconverged conditional-mode search during an \
             evaluation of a simulated replicate's score for the Monte Carlo information: s1 (2 \
             evaluations), s2 (1 evaluation); 3 of 4 block evaluations in all"
        ));
        assert_eq!(take_monte_carlo_block_record(), None);
    }
}
