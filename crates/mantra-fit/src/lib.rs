//! Natural-gradient fitting on the product manifold: log-positive fixed effects, dense
//! log-Cholesky-chart Omega, and log-positive residual-error scales, jointly optimized every
//! iteration with a block-diagonal metric.

mod bfgs;
#[doc(hidden)]
pub mod fixed_point;
#[doc(hidden)]
pub mod geometric_uncertainty;
#[doc(hidden)]
pub mod geometric_uncertainty_group;
pub mod geometric_uncertainty_group_chain;
#[doc(hidden)]
pub mod geometric_uncertainty_group_occasion;
#[doc(hidden)]
pub mod geometric_uncertainty_occasion;
#[doc(hidden)]
pub mod group_chain_fit;
pub mod group_chain_uncertainty;
pub mod group_fit;
pub mod group_occasion_fit;
pub mod group_occasion_uncertainty;
pub mod group_uncertainty;
#[doc(hidden)]
pub mod intrinsic_hessian;
#[doc(hidden)]
pub mod joint_simultaneous;
pub mod occasion_fit;
pub mod occasion_uncertainty;
mod rbfgs;
mod rtr;
pub mod rtr_core;
mod simulate_occasion_uncertainty;
mod simulate_uncertainty;
pub mod sir;
pub mod uncertainty;

pub use bfgs::{fit_bfgs, fit_lbfgs};
pub use group_occasion_uncertainty::{
    estimate_group_occasion_parameter_uncertainty, GroupOccasionFitQualification,
    GroupOccasionParameterSummary, GroupOccasionParameterUncertaintyReport,
    GroupOccasionParameterUncertaintyRequest, GroupOccasionUncertaintyProvenance,
    GroupOccasionUncertaintyQualification, GROUP_OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA,
    GROUP_OCCASION_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA,
};
pub use group_uncertainty::{
    estimate_group_parameter_uncertainty, GroupFitQualification, GroupParameterSummary,
    GroupParameterUncertaintyReport, GroupParameterUncertaintyRequest, GroupUncertaintyProvenance,
    GroupUncertaintyQualification, GROUP_PARAMETER_UNCERTAINTY_REPORT_SCHEMA,
    GROUP_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA,
};
pub use intrinsic_hessian::fit_rtr_intrinsic_experimental;
pub use occasion_uncertainty::{
    estimate_occasion_parameter_uncertainty, OccasionFitQualification, OccasionParameterSummary,
    OccasionParameterUncertaintyReport, OccasionParameterUncertaintyRequest,
    OccasionUncertaintyProvenance, OccasionUncertaintyQualification,
    OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA, OCCASION_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA,
};
pub use rbfgs::fit_rbfgs;
pub use rtr::fit_rtr;
#[doc(hidden)]
pub use rtr::fit_rtr_block_diagonal_masked_experimental;
pub use simulate_occasion_uncertainty::{
    simulate_occasion_population_with_uncertainty_report, OccasionUncertaintySimulationConfig,
    OccasionUncertaintySimulationReport, OccasionUncertaintySimulationSource,
    OCCASION_PARAMETER_UNCERTAINTY_SIMULATION_REPORT_SCHEMA,
};
pub use simulate_uncertainty::{
    parameter_draws_from_uncertainty_report, simulate_population_with_uncertainty_report,
    ConsumedUncertaintyDraw, UncertaintySimulationConfig, UncertaintySimulationReport,
    UncertaintySimulationSource, PARAMETER_UNCERTAINTY_SIMULATION_REPORT_SCHEMA,
};
pub use sir::{
    estimate_sir_uncertainty, SirAdaptation, SirCandidate, SirCandidateCounts,
    SirCandidateDisposition, SirFirstProposalPolicy, SirIteration, SirMeasure, SirProposalSource,
    SirProposalWidthPolicy, SirReport, SirRequest, SirResampling, SirScreeningAttempt, SirStage,
    SirStopping, SirTypeInflation, SIR_REPORT_SCHEMA, SIR_REQUEST_SCHEMA,
};
pub use uncertainty::{
    compile_fitted_plan, estimate_parameter_uncertainty, fitted_output_trace, DofvQualification,
    DofvQualificationPolicy, DrawConstruction, DrawCounts, DrawQualification, FitQualification,
    MatrixSummary, MetricOperator, MetricRegularizationPolicy, ParameterChart, ParameterSummary,
    ParameterUncertaintyReport, ParameterUncertaintyRequest, QuantileValue, ScaleSummary,
    UncertaintyDraw, UncertaintyDrawRequest, UncertaintyProvenance, UncertaintyProvider,
    UncertaintyQualification, PARAMETER_UNCERTAINTY_REPORT_SCHEMA,
    PARAMETER_UNCERTAINTY_REQUEST_SCHEMA,
};

use mantra_data::SegmentedPopulation;
use mantra_engine::{
    compute_population_diagnostics, evaluate_population, evaluate_population_with_cache,
    evaluate_population_with_predicted_seed, solve_cholesky, DiagnosticsConfig, MixtureModeCache,
    PopulationDiagnostics, PopulationEvaluation, SubjectModeCache,
};
use mantra_information::{
    conditional_gauss_newton_at_modes_decomposition, expected_fim_eta_zero,
    expected_information_omega_log_cholesky_metric_cached,
    expected_information_residual_log_positive_metric_cached, monte_carlo_score_information,
    population_laplace_nll_implicit_adjoint_gradient_cached_shared,
    population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged,
    population_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached,
    population_mixture_laplace_nll_implicit_adjoint_gradient_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached,
    population_observed_hessian_decomposition, MonteCarloMetricBlocks, SubjectSensitivityMap,
};
use mantra_manifolds::{symmetric_eigenvalues, SpdPoint};
use mantra_model::{
    cholesky, EtaPredictorMode, ExecutableModelPlan, LaplaceGradientBackend, ParameterDomain,
    RuntimePolicy, ScientificModel,
};
use mantra_types::{MantraError, Result, SemanticId, SubjectId};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitConfig {
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub initial_step: f64,
    pub objective_tolerance: f64,
    pub metric_ridge: f64,
    pub finite_difference_step: f64,
    /// Objective-plateau convergence (`diff <= objective_tolerance * (1 + |obj|)`) may only set
    /// `converged = true` if the gradient norm at that point is also below
    /// `gradient_tolerance * plateau_gradient_multiplier` — a looser sanity bound than the
    /// primary stationarity certificate (`gradient_norm < gradient_tolerance`), not a second
    /// exact-stationarity claim. Issue #114: without this, a heavily Armijo-backtracked tiny
    /// step can trip the plateau branch with a genuinely large gradient in a poorly
    /// preconditioned direction.
    pub plateau_gradient_multiplier: f64,
    /// Which operator supplies the fixed-effect block of the Fisher-type metric
    /// (`NaturalGradient`, `Fisher`, `Rbfgs`, `Rtr` only; issue #190). The default `Auto` is every
    /// prior release's eta=0 behavior, bit for bit, on any model whose eta=0 fixed block has full
    /// numerical rank (`validation/random_effect_transforms/metric_degeneracy/README.md` §3.5), and
    /// switches to conditional Gauss-Newton only where it does not. A non-default value is
    /// rejected (not silently ignored) for any optimizer without that metric block.
    #[serde(default, skip_serializing_if = "FixedEffectMetric::is_default")]
    pub fixed_effect_metric: FixedEffectMetric,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            max_iterations: 30,
            gradient_tolerance: 1e-5,
            initial_step: 1.0,
            objective_tolerance: 1e-4,
            metric_ridge: 1e-6,
            finite_difference_step: 1e-4,
            plateau_gradient_multiplier: 100.0,
            fixed_effect_metric: FixedEffectMetric::default(),
        }
    }
}

/// The fixed-effect block of the block-diagonal Fisher-type metric (issue #190).
///
/// `EtaZeroExpected` (`individual_expected_fim_at_eta_zero`) linearizes every subject at eta=0.
/// That point is structurally blind to any fixed parameter that acts only through the
/// random-effect distribution: a declared `random_effect_transforms` shape parameter has an
/// exactly-zero row there (`box_cox`, `heavy_tail`, `heavy_tail_t_dist`, `tukey_gh` are all the
/// identity-at-zero map `T(0) = 0` for every shape value) or one exactly collinear with the
/// typical value (`shash`, whose shape parameters only shift `T(0)`). The ridge then turns that
/// null direction into a ~`1/metric_ridge` inverse-metric blow-up. See
/// `validation/random_effect_transforms/metric_degeneracy/README.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FixedEffectMetric {
    /// `individual_expected_fim_at_eta_zero` for every iteration — every release before issue
    /// #190's gate decision, unconditionally.
    EtaZeroExpected,
    /// Conditional (FOCE-style) Gauss–Newton `Jᵀ W J` at each subject's conditional mode at the
    /// accepted iterate (`conditional_gauss_newton_at_modes_decomposition`), for every iteration.
    ConditionalGaussNewton,
    /// `EtaZeroExpected`, except at an iterate where that block is numerically rank-deficient
    /// ([`fixed_effect_metric_is_degenerate`]), where the whole block is replaced by
    /// `ConditionalGaussNewton` — never a per-coordinate mix of the two sources. Identical to the
    /// historical eta=0 metric bit for bit wherever the eta=0 block has full numerical rank;
    /// every switch is counted and reported in `FitResult::boundary_diagnostics`. The default
    /// since issue #190's decision gate.
    #[default]
    Auto,
}

impl FixedEffectMetric {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    fn description(&self) -> &'static str {
        match self {
            Self::EtaZeroExpected => "individual_expected_fim_at_eta_zero",
            Self::ConditionalGaussNewton => {
                "conditional_gauss_newton at each subject's accepted-iterate conditional mode"
            }
            Self::Auto => {
                "auto: individual_expected_fim_at_eta_zero unless numerically rank-deficient \
                 (min correlation-Cholesky pivot below AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR), \
                 then conditional_gauss_newton at each subject's accepted-iterate conditional mode \
                 for the whole block"
            }
        }
    }
}

impl std::str::FromStr for FixedEffectMetric {
    type Err = MantraError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "eta-zero" | "eta-zero-expected" | "eta_zero_expected" => Ok(Self::EtaZeroExpected),
            "conditional-gauss-newton" | "conditional_gauss_newton" => {
                Ok(Self::ConditionalGaussNewton)
            }
            "auto" => Ok(Self::Auto),
            _ => Err(MantraError::Validation(format!(
                "unknown fixed-effect metric '{s}'; expected one of 'eta-zero', \
                 'conditional-gauss-newton', 'auto'"
            ))),
        }
    }
}

/// `FixedEffectMetric::Auto`'s rank-deficiency threshold on the eta=0 block's correlation-matrix
/// Cholesky pivots. Each pivot is `1 - R²` of that coordinate regressed on the preceding ones, and
/// their product is the correlation matrix's determinant, so an exactly rank-deficient block has a
/// pivot at rounding-error level (`shash`'s `CL`/`epsilon`/`delta` collinearity measures ~`1e-16`)
/// while a full-rank but ill-conditioned block stays far above it. `1e-10` flags only numerical
/// rank deficiency — a direction the eta=0 metric carries essentially no information on — not
/// ordinary ill-conditioning, so `Auto` leaves every ordinary model on the default metric.
pub const AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR: f64 = 1e-10;

/// Whether a fixed-effect metric block is numerically rank-deficient in the sense
/// `FixedEffectMetric::Auto` switches on: a non-finite or non-positive diagonal, a diagonal
/// entry below `AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR` relative to the largest (a coordinate the
/// block carries no information on), or a correlation-matrix Cholesky pivot below that floor (a
/// coordinate the block cannot distinguish from a combination of the others). Scale-invariant:
/// it looks at correlations, not raw magnitudes.
pub fn fixed_effect_metric_is_degenerate(values: &[Vec<f64>]) -> bool {
    let rank = fixed_effect_metric_rank_diagnostic(values);
    rank.min_relative_diagonal <= AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR
        || rank.min_correlation_pivot < AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR
}

/// The two scale-invariant quantities [`fixed_effect_metric_is_degenerate`] thresholds, exposed
/// so evidence harnesses report exactly what `FixedEffectMetric::Auto` decides on.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FixedEffectMetricRankDiagnostic {
    /// Smallest diagonal entry relative to the largest (`0` for an exactly uninformed
    /// coordinate; `0` also when no diagonal entry is finite and positive).
    pub min_relative_diagonal: f64,
    /// Smallest Cholesky pivot of the correlation matrix — `1 - R²` of a coordinate regressed on
    /// the preceding ones. `0` when the correlation matrix cannot be formed or factored.
    pub min_correlation_pivot: f64,
}

pub fn fixed_effect_metric_rank_diagnostic(values: &[Vec<f64>]) -> FixedEffectMetricRankDiagnostic {
    let n = values.len();
    let degenerate = FixedEffectMetricRankDiagnostic {
        min_relative_diagonal: 0.0,
        min_correlation_pivot: 0.0,
    };
    if n == 0 {
        return FixedEffectMetricRankDiagnostic {
            min_relative_diagonal: 1.0,
            min_correlation_pivot: 1.0,
        };
    }
    let max_diagonal = (0..n).map(|i| values[i][i]).fold(0.0_f64, f64::max);
    if !max_diagonal.is_finite() || max_diagonal <= 0.0 {
        return degenerate;
    }
    if (0..n).any(|i| !values[i][i].is_finite() || values[i][i] <= 0.0) {
        return degenerate;
    }
    let min_relative_diagonal = (0..n)
        .map(|i| values[i][i] / max_diagonal)
        .fold(f64::INFINITY, f64::min);
    let scale: Vec<f64> = (0..n).map(|i| values[i][i].sqrt()).collect();
    let correlation: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| values[i][j] / (scale[i] * scale[j]))
                .collect()
        })
        .collect();
    let min_correlation_pivot = match cholesky(&correlation) {
        Ok(lower) => (0..n)
            .map(|i| lower[i][i] * lower[i][i])
            .fold(f64::INFINITY, f64::min),
        Err(_) => 0.0,
    };
    FixedEffectMetricRankDiagnostic {
        min_relative_diagonal,
        min_correlation_pivot,
    }
}

/// Supported population optimizer algorithms for fitting NLME models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OptimizerKind {
    NaturalGradient,
    Fisher,
    Euclidean,
    Bfgs,
    Lbfgs,
    Rbfgs,
    Rtr,
    /// The simultaneous joint `(theta, eta_1..N)` Newton step (issue #21), opt-in only — `Rtr`
    /// remains the default. On Tier-2-like regimes (correlated multi-eta Omega combined with
    /// sparse per-subject sampling, roughly ≤3 observations/subject) this method has a measured
    /// convergence-budget gap `Rtr` does not share; see
    /// `validation/joint_simultaneous_step/README.md` §§8-12 before choosing it for that regime.
    JointSimultaneous,
}

impl std::str::FromStr for OptimizerKind {
    type Err = MantraError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "natural-gradient" | "natural_gradient" => Ok(Self::NaturalGradient),
            "fisher" => Ok(Self::Fisher),
            "euclidean" => Ok(Self::Euclidean),
            "bfgs" => Ok(Self::Bfgs),
            "lbfgs" | "l-bfgs" => Ok(Self::Lbfgs),
            "rbfgs" | "riemannian-bfgs" | "riemannian_bfgs" => Ok(Self::Rbfgs),
            "rtr" | "riemannian-trust-region" | "riemannian_trust_region" => Ok(Self::Rtr),
            "joint-simultaneous" | "joint_simultaneous" => Ok(Self::JointSimultaneous),
            _ => Err(MantraError::Validation(format!(
                "unknown optimizer '{s}'; expected one of 'natural-gradient', 'fisher', 'euclidean', 'bfgs', 'lbfgs', 'rbfgs', 'rtr', 'riemannian-trust-region', 'joint-simultaneous'"
            ))),
        }
    }
}

/// The fixed `JointSimultaneousConfig` knobs `OptimizerKind::JointSimultaneous` ships with
/// (issue #21 round 6 decision, `validation/joint_simultaneous_step/README.md` §12): round 2's
/// established `TrustRegion`/`Secant`/`ConditionalModes`/`BlockJacobi`/`LaplaceAtCurrentEta`, plus
/// round 5's `PerSubjectSafeguard::Enabled` (measured zero-cost on every ladder tier in
/// `TrustRegion` mode, and the method's only mitigation for Tier 2's eta-runaway failure mode).
/// The full knob surface (including the disqualified `LevenbergMarquardt`/`JointPenalized`
/// choices) stays reachable only through the research harness
/// (`crates/mantra-fit/examples/calibration_ladder.rs`), never at this production entry point.
fn joint_simultaneous_production_config(
    fit: FitConfig,
) -> joint_simultaneous::JointSimultaneousConfig {
    joint_simultaneous::JointSimultaneousConfig {
        fit,
        merit: joint_simultaneous::SimultaneousMerit::LaplaceAtCurrentEta,
        eta_initialization: joint_simultaneous::EtaInitialization::ConditionalModes,
        logdet_curvature: joint_simultaneous::LogDetCurvature::Secant,
        step_control: joint_simultaneous::JointStepControl::TrustRegion,
        trust_region_metric: joint_simultaneous::TrustRegionMetric::BlockJacobi,
        per_subject_safeguard: joint_simultaneous::PerSubjectSafeguard::Enabled,
    }
}

/// The concrete gradient backend a fit runs with (issue #253). An explicit
/// `FullImplicitClosure`/`ImplicitAdjoint` is returned untouched; `Auto` becomes `ImplicitAdjoint`
/// exactly where it was measured faster and is supported (a `generic_ode` plan under
/// `bfgs`/`lbfgs`/`rbfgs`, without `eta_predictor`, without a `population_mixture` — `rbfgs`
/// rejects the adjoint for one) and `FullImplicitClosure` everywhere else, so every other kernel
/// and optimizer — `rtr` above all, whose matrix-free Hessian action makes the adjoint 3.5-4x slower
/// — runs as it did before `Auto` existed.
pub fn resolve_gradient_backend(
    plan: &ExecutableModelPlan,
    optimizer: OptimizerKind,
    policy: &RuntimePolicy,
) -> LaplaceGradientBackend {
    if policy.laplace_gradient_backend != LaplaceGradientBackend::Auto {
        return policy.laplace_gradient_backend;
    }
    let gradient_only = matches!(
        optimizer,
        OptimizerKind::Bfgs | OptimizerKind::Lbfgs | OptimizerKind::Rbfgs
    );
    if gradient_only
        && matches!(plan.kernel, mantra_model::CompiledComponent::GenericOde(_))
        && plan.population_mixture.is_none()
        && policy.eta_predictor == EtaPredictorMode::Off
    {
        LaplaceGradientBackend::ImplicitAdjoint
    } else {
        LaplaceGradientBackend::FullImplicitClosure
    }
}

/// Dispatches to the chosen population optimizer algorithm.
pub fn fit_with_optimizer(
    optimizer: OptimizerKind,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    policy.generic_ode_solver.tolerances.validate()?;
    mantra_engine::reject_occasion_level_random_effects(initial, "fit_with_optimizer")?;
    mantra_engine::reject_group_level_random_effects(initial, "fit_with_optimizer")?;
    // Issue #81 axis 3 phase 4b: relaxed to the narrower guard so `OptimizerKind::Rtr`'s default
    // path (the only one with real Subject-level-binding support) can reach it; every other
    // optimizer keeps its own independent blanket guard below, so a non-`Rtr` choice still fails
    // by name rather than silently fitting against a wrong objective.
    mantra_engine::reject_non_subject_residual_effect_bindings(initial, "fit_with_optimizer")?;
    // Issue #175: every `OptimizerKind` is now wired for `population_mixture` fitting, under
    // both `MixtureWeights::Fixed` and `Fit` — `JointSimultaneous`'s own weight-simplex hub
    // block is `combine_mixture_classes_with_weight_block`'s own doc comment
    // (`crates/mantra-fit/src/joint_simultaneous.rs`); the other seven support the default
    // `FullImplicitClosure`/`eta_predictor::Off` policy combination with either weight kind
    // (each of their own entry points rejects the rest). The blanket
    // `reject_population_mixture_for_fitting` this used to call for `JointSimultaneous` has no
    // remaining callers reaching it through this function.
    // Issues #199/#210: held-nonzero structural/residual/Omega/Pi parameters are supported end to
    // end for every `OptimizerKind` below, including `JointSimultaneous` (routing through the
    // free-coordinate-aware exact closure in `mantra-information`); a held-zero Omega group, and
    // the narrower combinations the closure extension didn't reach (the `ImplicitAdjoint` +
    // matrix-free Hessian backend, and a plan whose likelihood needs the Monte Carlo information
    // metric), each reject explicitly at their own entry point instead of a single blanket check
    // here.
    let resolved_backend = resolve_gradient_backend(initial, optimizer, policy);
    let resolved_policy = RuntimePolicy {
        laplace_gradient_backend: resolved_backend,
        ..policy.clone()
    };
    let policy = &resolved_policy;
    validate_eta_predictor_policy(optimizer, policy)?;
    validate_rtr_curvature_policy(optimizer, initial, policy)?;
    let run_optimizer = || match optimizer {
        OptimizerKind::NaturalGradient => fit_natural_gradient(initial, population, policy, config),
        OptimizerKind::Fisher => fit_fisher(initial, population, policy, config),
        OptimizerKind::Euclidean => fit_euclidean(initial, population, policy, config),
        OptimizerKind::Bfgs => fit_bfgs(initial, population, policy, config),
        OptimizerKind::Lbfgs => fit_lbfgs(initial, population, policy, config),
        OptimizerKind::Rbfgs => fit_rbfgs(initial, population, policy, config),
        OptimizerKind::Rtr => fit_rtr(initial, population, policy, config),
        OptimizerKind::JointSimultaneous => {
            let joint_config = joint_simultaneous_production_config(config.clone());
            let result = joint_simultaneous::fit_joint_simultaneous_experimental(
                initial,
                population,
                policy,
                &joint_config,
            )?;
            let mut fit = result.fit;
            fit.optimizer = result.optimizer;
            fit.metric = result.metric;
            Ok(fit)
        }
    };

    // Counters are per thread and `pool.install` may hop threads: reset inside the closure that
    // actually runs the fit.
    let run = || {
        mantra_engine::eval_counts::reset();
        run_optimizer().map(|mut fit| {
            fit.laplace_gradient_backend = Some(resolved_backend);
            fit
        })
    };
    if let Some(threads) = policy.num_threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| {
                MantraError::Numerical(format!("failed to initialize thread pool: {e}"))
            })?;
        pool.install(run)
    } else {
        run()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FitIteration {
    pub iteration: usize,
    pub objective: f64,
    pub gradient_norm: f64,
    pub step: f64,
    /// Present only for optimizers that maintain an adaptive trust-region radius distinct from
    /// the accepted step length (`OptimizerKind::Rtr`); `None` for line-search-based optimizers
    /// where `step` already fully characterizes the move attempted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trust_region_radius: Option<f64>,
    /// Why this iteration did not accept a step (`step == 0.0`), or `None` when a step was
    /// accepted. Added for issue #115: distinguishes "genuinely stuck" from "already converged"
    /// from "a subject failed to evaluate at the candidate point" from "the candidate model
    /// itself failed to construct/evaluate" — cases previously indistinguishable in the trace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection_reason: Option<IterationRejectionReason>,
    /// `Some(true)`/`Some(false)` for `OptimizerKind::Rtr` iterations that attempted a step:
    /// whether this iteration used the curvature-disagreement Cauchy-point fallback (issue #144)
    /// instead of the full Steihaug-Toint tCG subproblem, because the Rayleigh quotient of
    /// `G^{-1} H_euc` along the steepest-descent direction signaled that G and H_euc disagree
    /// sharply. `None` for other optimizers and for iterations where no step was attempted (e.g.
    /// already converged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_curvature_fallback: Option<bool>,
    /// The (truncated) error behind a candidate that failed to build or evaluate: which stage
    /// failed and why. Issue #200: [`IterationRejectionReason::CandidateEvaluationError`] alone
    /// could not tell a coordinate overflow from a non-finite subject evaluation. `None` for an
    /// iteration that accepted a step or whose candidate evaluated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection_detail: Option<String>,
    /// Evaluations performed since the previous trace entry (or since the fit started, for the
    /// first): objective/trial/gradient/metric counts from `mantra_engine::eval_counts`. Issue
    /// #42: bookkeeping only, deterministic and independent of the rayon thread count.
    #[serde(
        default,
        skip_serializing_if = "mantra_engine::eval_counts::EvalCounts::is_zero"
    )]
    pub evaluations: mantra_engine::eval_counts::EvalCounts,
}

/// Longest `FitIteration::rejection_detail` kept, in characters.
const REJECTION_DETAIL_MAX_CHARS: usize = 300;

pub(crate) fn rejection_detail(error: &MantraError) -> String {
    let message = error.to_string();
    match message.char_indices().nth(REJECTION_DETAIL_MAX_CHARS) {
        Some((end, _)) => format!("{}...", &message[..end]),
        None => message,
    }
}

/// Why an `OptimizerKind::Rtr` iteration did not accept a step. See [`FitIteration::rejection_reason`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum IterationRejectionReason {
    /// The trust-region agreement ratio `rho` was too low (`<= 1e-4`) to accept the step.
    PoorModelAgreement,
    /// A subject that evaluated successfully at the current iterate failed to evaluate at the
    /// candidate point, so the step was rejected regardless of the agreement ratio.
    SubjectEvaluationDropout,
    /// `fit_joint_simultaneous_experimental`'s per-subject safeguard (issue #21 round 5): the
    /// aggregate agreement ratio looked fine, but the candidate left one subject's own eta gradient
    /// norm above its ceiling and no smaller than it already was, so the step was rejected
    /// regardless of the aggregate ratio.
    SubjectStepDisagreement,
    /// The candidate model itself failed to construct or evaluate.
    CandidateEvaluationError,
    /// The gradient norm was already below tolerance when this (synthetic, trailing) iteration
    /// was recorded.
    AlreadyConverged,
    /// The trust-region radius collapsed to its floor with no accepted step and no radius resets
    /// remaining — a genuine terminal stall, distinct from ordinary convergence.
    TrustRegionCollapsed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitResult {
    pub optimizer: String,
    pub metric: String,
    pub model: ScientificModel,
    pub objective: f64,
    pub converged: bool,
    pub iterations: Vec<FitIteration>,
    /// Populated by an uncertainty orchestration layer. The CLI `fit` command adds the default
    /// geometric covariance/SE/RSE report; optional draws and dOFV assessment remain explicit.
    #[serde(default)]
    pub uncertainty: Option<uncertainty::ParameterUncertaintyReport>,
    pub boundary_diagnostics: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<PopulationDiagnostics>,
    pub population_evaluation: PopulationEvaluation,
    /// Which parameters/random-effect groups this fit held at their declared value (issue #199),
    /// reconstructed from `initial`'s own held annotations
    /// (`ExecutableModelPlan::held_parameter_request`) — `None` for an ordinary fit with nothing
    /// held. Reported explicitly, not folded into `boundary_diagnostics`'s free text, and reused
    /// as-is by `mantra uncertainty` (via `estimate_parameter_uncertainty`) to re-apply the same
    /// holding to the fitted model before building its own metric field — `fit.model` itself
    /// (`ScientificModel`) never carries a held annotation; only the sidecar request does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<mantra_model::held::HeldParameterRequest>,
    /// The concrete gradient backend `fit_with_optimizer` ran with after resolving
    /// `LaplaceGradientBackend::Auto` (issue #253); `None` when the optimizer was entered
    /// directly rather than through `fit_with_optimizer`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laplace_gradient_backend: Option<LaplaceGradientBackend>,
    /// The outer line search stopped because no further step could be told apart from
    /// `generic_ode` solver error (issue #254); `converged` is then `true` and
    /// `boundary_diagnostics` says so. Always `false` off `generic_ode`, whose objective has no
    /// numerical floor, and omitted from the serialized result then.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stopped_at_noise_floor: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct LegacyParameterUncertainty {
    pub parameter: String,
    pub estimate: f64,
    pub standard_error: f64,
    pub relative_standard_error_percent: Option<f64>,
    pub provenance: LegacyUncertaintyProvenance,
}

/// Declares the statistical target, coordinate system, random-effect handling, and numerical
/// approximation behind a reported standard error. These fields are deliberately structured:
/// an uncertainty value without this context is not a scientifically portable quantity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct LegacyUncertaintyProvenance {
    pub information_kind: String,
    pub objective: String,
    pub source_chart: String,
    pub random_effect_treatment: String,
    pub approximation: String,
    pub report_scale: String,
    pub transformation: String,
}

#[allow(dead_code)]
fn observed_uncertainty_provenance(
    source_chart: &str,
    approximation: &str,
    report_scale: &str,
    transformation: &str,
) -> LegacyUncertaintyProvenance {
    LegacyUncertaintyProvenance {
        information_kind: "population observed Hessian".into(),
        objective: "LaplaceContinuous".into(),
        source_chart: source_chart.into(),
        random_effect_treatment:
            "conditional eta modes profiled per subject; Laplace log-determinant included".into(),
        approximation: approximation.into(),
        report_scale: report_scale.into(),
        transformation: transformation.into(),
    }
}

#[allow(dead_code)]
pub(crate) fn objective(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<f64> {
    evaluate_population(model, population, policy)?.objective_value()
}

/// A point on the product manifold this optimizer fits: log-positive fixed effects, the
/// log-Cholesky chart on the SPD Omega block, and log-positive residual-error scales.
/// `pub(crate)` (rather than private) so `simulate_uncertainty` can share this coordinate
/// representation and its `apply_coordinates`/`block_diagonal_curvature` machinery instead of
/// duplicating it.
#[derive(Debug, Clone)]
pub(crate) struct JointCoordinates {
    fixed: Vec<f64>,
    omega: Vec<f64>,
    /// The occasion-level covariance `Pi`'s log-Cholesky coordinates (issue #52 Stage 4); empty
    /// for a plan without an occasion block, so every eta-only fit is unchanged bit for bit.
    pi: Vec<f64>,
    /// The period-level covariance `Rho`'s log-Cholesky coordinates (issue #81 Stage 2a phase 4);
    /// empty for a plan without a period block, the same "empty when absent" convention `pi`
    /// established. Always immediately after `pi` in both `to_vec`/`to_theta_order_vec`, matching
    /// `theta_parameter_names`'s own `rho_log_cholesky` placement right after `pi_log_cholesky`.
    rho: Vec<f64>,
    /// The group-level covariance `Sigma_group`'s log-Cholesky coordinates (issue #81 axis 1
    /// phase 4b-ii-E); empty for a plan without a group-level block, the same "empty when absent"
    /// convention `pi`/`rho` established. Always immediately after `rho` in both `to_vec`/
    /// `to_theta_order_vec`, matching `theta_parameter_names`'s own `sigma_group_log_cholesky`
    /// placement right after `rho_log_cholesky`.
    sigma_group: Vec<f64>,
    residual: Vec<f64>,
    /// `population_mixture`'s `MixtureWeights::Fit` additive-log-ratio (`K - 1`) coordinates,
    /// via `mantra_manifolds::ProbabilitySimplexPoint` (issue #175); empty for `Fixed` weights or
    /// no mixture at all, so every non-weight-fitting plan is unchanged bit for bit — the same
    /// "optional, empty-when-absent block" convention `pi` established for issue #52 Stage 4.
    /// Always appended last in both [`Self::to_vec`] and [`Self::to_theta_order_vec`]: unlike
    /// `omega`/`pi`/`residual`, there is no corresponding slot in `mantra-information`'s own
    /// `theta` order (a mixture's weights are not part of `theta` at all), so there is nothing to
    /// interleave with.
    weights: Vec<f64>,
}

/// The two blocks `block_diagonal_curvature` is still called with directly (`Fixed` now goes
/// through `population_observed_hessian_decomposition` instead, since `fixed_effect_uncertainty`
/// never needed the diagonal-only restriction the other two blocks use).
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub(crate) enum Block {
    Omega,
    Residual,
}

#[allow(dead_code)]
impl JointCoordinates {
    fn block(&self, block: Block) -> &[f64] {
        match block {
            Block::Omega => &self.omega,
            Block::Residual => &self.residual,
        }
    }

    /// `[fixed; omega; pi; rho; sigma_group; residual; weights]` — `pi`/`rho`/`sigma_group`/
    /// `weights` are empty without an occasion block / period block / group block / `Fit`-weighted
    /// mixture, so this is the historical `[fixed; omega; residual]` for every eta-only,
    /// non-mixture plan.
    pub(crate) fn to_vec(&self) -> Vec<f64> {
        let mut flat = Vec::with_capacity(
            self.fixed.len()
                + self.omega.len()
                + self.pi.len()
                + self.rho.len()
                + self.sigma_group.len()
                + self.residual.len()
                + self.weights.len(),
        );
        flat.extend_from_slice(&self.fixed);
        flat.extend_from_slice(&self.omega);
        flat.extend_from_slice(&self.pi);
        flat.extend_from_slice(&self.rho);
        flat.extend_from_slice(&self.sigma_group);
        flat.extend_from_slice(&self.residual);
        flat.extend_from_slice(&self.weights);
        flat
    }

    pub(crate) fn with_vec(&self, flat: &[f64]) -> Self {
        let p = self.fixed.len();
        let o = self.omega.len();
        let k = self.pi.len();
        let u = self.rho.len();
        let t = self.sigma_group.len();
        let r = self.residual.len();
        let w = self.weights.len();
        assert_eq!(
            flat.len(),
            p + o + k + u + t + r + w,
            "flat vector length must match coordinates"
        );
        JointCoordinates {
            fixed: flat[..p].to_vec(),
            omega: flat[p..p + o].to_vec(),
            pi: flat[p + o..p + o + k].to_vec(),
            rho: flat[p + o + k..p + o + k + u].to_vec(),
            sigma_group: flat[p + o + k + u..p + o + k + u + t].to_vec(),
            residual: flat[p + o + k + u + t..p + o + k + u + t + r].to_vec(),
            weights: flat[p + o + k + u + t + r..].to_vec(),
        }
    }

    /// Flattens into `mantra-information`'s IFT closure order — `[fixed_log; residual_log;
    /// omega_log_cholesky; pi_log_cholesky; rho_log_cholesky; sigma_group_log_cholesky]`
    /// (`theta_parameter_names`/`eta_theta_sensitivity` column order), followed by `weights` —
    /// deliberately *not* [`Self::to_vec`]'s `[fixed; omega; residual]` order for the theta
    /// portion. Issue #138's predictor-corrector multiplies `eta_theta_sensitivity` against a
    /// `theta` in this order; using `to_vec`'s order here would silently swap the omega and
    /// residual sensitivity blocks. `weights` has no corresponding `theta` slot at all (see this
    /// struct's own doc comment), so it is simply appended.
    pub(crate) fn to_theta_order_vec(&self) -> Vec<f64> {
        let mut flat = Vec::with_capacity(
            self.fixed.len()
                + self.residual.len()
                + self.omega.len()
                + self.pi.len()
                + self.rho.len()
                + self.sigma_group.len()
                + self.weights.len(),
        );
        flat.extend_from_slice(&self.fixed);
        flat.extend_from_slice(&self.residual);
        flat.extend_from_slice(&self.omega);
        flat.extend_from_slice(&self.pi);
        flat.extend_from_slice(&self.rho);
        flat.extend_from_slice(&self.sigma_group);
        flat.extend_from_slice(&self.weights);
        flat
    }
}

/// Builds the log-Cholesky chart `SpdPoint` for `model`'s subject-level Omega block, restricted to
/// its free (non-replica) sub-matrix (issues #98/#186). Every consumer that reads/writes Omega
/// through the log-Cholesky chart must go through this (or [`omega_from_free_coordinates`]) rather
/// than calling `SpdPoint::new(model.omega...)`/`SpdPoint::from_coordinates(model.eta_dimension()...)`
/// directly, or a "same"-tied coordinate silently stays free. A no-op on every model without
/// `same` declarations: `model.free_omega_matrix()` equals `model.omega` exactly when
/// `omega_replicas` is empty.
pub(crate) fn omega_chart_point(model: &ExecutableModelPlan) -> Result<SpdPoint> {
    SpdPoint::new(model.free_omega_matrix())
}

/// Inverse of [`omega_chart_point`]'s coordinates: retracts `coordinates` (length
/// `model.omega_coordinate_dimension()`) back to the full `eta_dimension()`-square natural Omega
/// matrix, expanding replica sub-blocks via `expand_omega_like` (issues #98/#186).
pub(crate) fn omega_from_free_coordinates(
    model: &ExecutableModelPlan,
    coordinates: &[f64],
) -> Result<Vec<Vec<f64>>> {
    let free = SpdPoint::from_coordinates(model.omega_free_dimension(), coordinates)?;
    Ok(model.expand_omega_like(&free.matrix))
}

/// The occasion-level (Pi) analogue of [`omega_chart_point`] (issue #199): the log-Cholesky chart
/// built on `pi_free_dimension()` rather than the full `kappa_dimension()`, so a held Pi group is
/// excluded from the fitting chart exactly like a held Omega group. A no-op on every model without
/// a held Pi group: `model.free_pi_matrix()` equals the occasion block's `pi` exactly when
/// `pi_held` is empty. Returns `None` for a model with no occasion block, matching
/// `read_coordinates`'s existing `coordinates.pi.is_empty()` convention.
pub(crate) fn pi_chart_point(model: &ExecutableModelPlan) -> Result<Option<SpdPoint>> {
    if model.occasion_block.is_none() {
        return Ok(None);
    }
    Ok(Some(SpdPoint::new(model.free_pi_matrix())?))
}

/// Inverse of [`pi_chart_point`]'s coordinates: retracts `coordinates` (length
/// `model.pi_coordinate_dimension()`) back to the full `kappa_dimension()`-square natural Pi
/// matrix, expanding a held Pi group's cell verbatim from the model's own declared value via
/// `expand_pi_like` (issue #199) — the occasion-level analogue of `omega_from_free_coordinates`.
pub(crate) fn pi_from_free_coordinates(
    model: &ExecutableModelPlan,
    coordinates: &[f64],
) -> Result<Vec<Vec<f64>>> {
    let free = SpdPoint::from_coordinates(model.pi_free_dimension(), coordinates)?;
    Ok(model.expand_pi_like(&free.matrix))
}

/// The period-level (Rho) analogue of [`pi_chart_point`] (issue #81 Stage 2a phase 5f): held/free
/// Rho bookkeeping (`rho_held`/`rho_free_dimension`, the analogue of issue #199's `pi_held`/
/// `pi_free_dimension`) is now real, mirroring `pi_chart_point` exactly. Returns `None` for a
/// model with no period block, matching `pi_chart_point`'s convention.
pub(crate) fn rho_chart_point(model: &ExecutableModelPlan) -> Result<Option<SpdPoint>> {
    if model.period_block.is_none() {
        return Ok(None);
    }
    Ok(Some(SpdPoint::new(model.free_rho_matrix())?))
}

/// Inverse of [`rho_chart_point`]'s coordinates: retracts `coordinates` (length
/// `model.rho_coordinate_dimension()`) back to the full `period_dimension()`-square natural Rho
/// matrix, expanding a held Rho group's cell verbatim from the model's own declared value via
/// `expand_rho_like` (issue #81 Stage 2a phase 5f) — the period-level analogue of
/// `pi_from_free_coordinates`.
pub(crate) fn rho_from_free_coordinates(
    model: &ExecutableModelPlan,
    coordinates: &[f64],
) -> Result<Vec<Vec<f64>>> {
    let free = SpdPoint::from_coordinates(model.rho_free_dimension(), coordinates)?;
    Ok(model.expand_rho_like(&free.matrix))
}

/// The group-level (Sigma_group) analogue of [`pi_chart_point`] (issue #81 axis 1 phase 4b-ii-E):
/// the log-Cholesky chart on a single, unparented group tier's own `Sigma_group` covariance. No
/// held-parameter reduction (unlike `pi_chart_point`'s `free_pi_matrix`) — held-parameter requests
/// already reject a group-bearing plan explicitly (`mantra_model::held::resolve_held_parameters`),
/// so there is no held-group case for this chart to reduce. Returns `None` for a model with no
/// group-level block, matching `pi_chart_point`'s own convention.
pub(crate) fn sigma_group_chart_point(model: &ExecutableModelPlan) -> Result<Option<SpdPoint>> {
    if model.group_chain.is_empty() {
        return Ok(None);
    }
    Ok(Some(SpdPoint::new(
        model.group_chain[0].sigma_group.clone(),
    )?))
}

/// Inverse of [`sigma_group_chart_point`]'s coordinates: retracts `coordinates` (length
/// `t * (t + 1) / 2`, `t = model.group_dimension()`) back to the full `t`-square natural
/// `Sigma_group` matrix.
pub(crate) fn sigma_group_from_free_coordinates(
    model: &ExecutableModelPlan,
    coordinates: &[f64],
) -> Result<Vec<Vec<f64>>> {
    let point = SpdPoint::from_coordinates(model.group_dimension(), coordinates)?;
    Ok(point.matrix)
}

/// The `population_mixture` analogue of [`omega_chart_point`]/[`pi_chart_point`] (issue #175):
/// the additive-log-ratio chart point on `mixture.weights.values()`, when weights are `Fit`.
/// `Fixed` weights (including `gauss_hermite_cohort`'s own quadrature weights) return `None`, same
/// convention as `pi_chart_point`'s "no occasion block" case — a fitter never touches them (see
/// `MixtureWeights::values`'s own doc).
pub(crate) fn mixture_weight_chart_point(
    model: &ExecutableModelPlan,
) -> Result<Option<mantra_manifolds::ProbabilitySimplexPoint>> {
    match &model.population_mixture {
        Some(mixture) if matches!(mixture.weights, mantra_model::MixtureWeights::Fit { .. }) => {
            Ok(Some(mantra_manifolds::ProbabilitySimplexPoint::new(
                mixture.weights.values().to_vec(),
            )?))
        }
        _ => Ok(None),
    }
}

pub(crate) fn read_coordinates(model: &ExecutableModelPlan) -> Result<JointCoordinates> {
    let pi = match pi_chart_point(model)? {
        Some(point) => point.coordinates()?,
        None => Vec::new(),
    };
    let rho = match rho_chart_point(model)? {
        Some(point) => point.coordinates()?,
        None => Vec::new(),
    };
    let sigma_group = match sigma_group_chart_point(model)? {
        Some(point) => point.coordinates()?,
        None => Vec::new(),
    };
    let weights = match mixture_weight_chart_point(model)? {
        Some(point) => point.coordinates()?,
        None => Vec::new(),
    };
    Ok(JointCoordinates {
        fixed: model.free_fixed_coordinates(),
        omega: omega_chart_point(model)?.coordinates()?,
        pi,
        rho,
        sigma_group,
        residual: model.free_residual_log_coordinates(),
        weights,
    })
}

/// Replaces every fixed-effect coordinate in `fixed` (a `[fixed; ...]`-ordered vector — both
/// `JointCoordinates::to_vec` and the theta order put the fixed block first) with its canonical
/// representative (`ParameterDomain::canonical_fixed_coordinate`). Only `nonnegative`'s
/// two-to-one square chart has a non-trivial one: an optimizer step can cross `theta = 0`, but
/// the chain rule everywhere downstream sees only the natural value and so differentiates at
/// `|theta|`. Reflecting the candidate keeps the optimizer's own coordinates and the gradients it
/// is given consistent; the reflected point is the same natural point, so its objective is
/// unchanged (issue #190).
pub(crate) fn canonicalize_fixed_coordinates(model: &ExecutableModelPlan, fixed: &mut [f64]) {
    for (coordinate, id) in fixed.iter_mut().zip(&model.free_fixed_parameter_ids()) {
        if let Some(parameter) = model.model.parameters.iter().find(|p| p.id == *id) {
            *coordinate = parameter.domain.canonical_fixed_coordinate(*coordinate);
        }
    }
}

pub(crate) fn apply_coordinates(
    model: &ExecutableModelPlan,
    coordinates: &JointCoordinates,
) -> Result<ExecutableModelPlan> {
    let with_fixed = model.with_free_fixed_coordinates(&coordinates.fixed)?;
    let omega_matrix = omega_from_free_coordinates(model, &coordinates.omega).map_err(|error| {
        MantraError::Numerical(format!(
            "Omega log-Cholesky retraction failed at coordinates {:?}: {error}",
            coordinates.omega
        ))
    })?;
    let with_omega = with_fixed.with_omega(&omega_matrix)?;
    let with_pi = if coordinates.pi.is_empty() {
        with_omega
    } else {
        let pi_matrix = pi_from_free_coordinates(model, &coordinates.pi).map_err(|error| {
            MantraError::Numerical(format!(
                "Pi log-Cholesky retraction failed at coordinates {:?}: {error}",
                coordinates.pi
            ))
        })?;
        with_omega.with_pi(&pi_matrix)?
    };
    let with_rho = if coordinates.rho.is_empty() {
        with_pi
    } else {
        let rho_matrix = rho_from_free_coordinates(model, &coordinates.rho).map_err(|error| {
            MantraError::Numerical(format!(
                "Rho log-Cholesky retraction failed at coordinates {:?}: {error}",
                coordinates.rho
            ))
        })?;
        with_pi.with_rho(&rho_matrix)?
    };
    let with_sigma_group = if coordinates.sigma_group.is_empty() {
        with_rho
    } else {
        let sigma_group_matrix = sigma_group_from_free_coordinates(model, &coordinates.sigma_group)
            .map_err(|error| {
                MantraError::Numerical(format!(
                    "Sigma_group log-Cholesky retraction failed at coordinates {:?}: {error}",
                    coordinates.sigma_group
                ))
            })?;
        with_rho.with_sigma_group(&sigma_group_matrix)?
    };
    let with_residual =
        with_sigma_group.with_free_residual_log_coordinates(&coordinates.residual)?;
    if coordinates.weights.is_empty() {
        Ok(with_residual)
    } else {
        let num_classes = coordinates.weights.len() + 1;
        let point = mantra_manifolds::ProbabilitySimplexPoint::from_coordinates(
            num_classes,
            &coordinates.weights,
        )
        .map_err(|error| {
            MantraError::Numerical(format!(
                "mixture weight simplex retraction failed at coordinates {:?}: {error}",
                coordinates.weights
            ))
        })?;
        with_residual.with_mixture_weights(point.probabilities)
    }
}

fn axpy(base: &[f64], direction: &[f64], alpha: f64) -> Vec<f64> {
    base.iter()
        .zip(direction)
        .map(|(x, d)| x - alpha * d)
        .collect()
}

fn step_joint(
    base: &JointCoordinates,
    direction: &JointCoordinates,
    alpha: f64,
) -> JointCoordinates {
    JointCoordinates {
        fixed: axpy(&base.fixed, &direction.fixed, alpha),
        omega: axpy(&base.omega, &direction.omega, alpha),
        pi: axpy(&base.pi, &direction.pi, alpha),
        rho: axpy(&base.rho, &direction.rho, alpha),
        sigma_group: axpy(&base.sigma_group, &direction.sigma_group, alpha),
        residual: axpy(&base.residual, &direction.residual, alpha),
        weights: axpy(&base.weights, &direction.weights, alpha),
    }
}

fn joint_norm(coordinates: &JointCoordinates) -> f64 {
    coordinates
        .fixed
        .iter()
        .chain(&coordinates.omega)
        .chain(&coordinates.pi)
        .chain(&coordinates.rho)
        .chain(&coordinates.residual)
        .chain(&coordinates.weights)
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt()
}

/// Euclidean inner product of two `JointCoordinates` in the identical `[fixed; omega; residual;
/// weights]` chart — used by `run_descent`'s Armijo check to evaluate the raw-gradient directional
/// derivative `g^T p` along a (possibly metric-preconditioned) direction `p`, the same role
/// `bfgs.rs`/`rbfgs.rs` compute inline for their own (flat-vector) coordinate representation.
/// `weights` (issue #175's `population_mixture` simplex block) is included on the same footing as
/// `pi`/`rho` (occasion/period blocks): all are empty for every non-mixture/non-occasion plan, so
/// this is a no-op there.
fn joint_dot(a: &JointCoordinates, b: &JointCoordinates) -> f64 {
    a.fixed
        .iter()
        .chain(&a.omega)
        .chain(&a.pi)
        .chain(&a.rho)
        .chain(&a.residual)
        .chain(&a.weights)
        .zip(
            b.fixed
                .iter()
                .chain(&b.omega)
                .chain(&b.pi)
                .chain(&b.rho)
                .chain(&b.residual)
                .chain(&b.weights),
        )
        .map(|(x, y)| x * y)
        .sum()
}

/// `(p, r)`: the *free* (non-held) fixed-effect and residual-parameter block sizes (issue #199),
/// needed to slice `theta = [fixed_log; residual_log; omega_log_cholesky]`-ordered exact closure
/// output — which `theta_parameter_names`/`subject_joint_blocks_at` size identically, by the same
/// free counts — into this module's `[fixed; omega; residual]`-ordered `JointCoordinates` blocks.
fn block_offsets(model: &ExecutableModelPlan) -> (usize, usize) {
    (
        model.free_fixed_parameter_ids().len(),
        model.free_residual_parameter_ids().len(),
    )
}

/// Exact gradient of the population `laplace_nll` objective, split into `JointCoordinates`'s three
/// blocks, via a *single* `population_laplace_nll_implicit_function_theorem_closure` call (issue
/// #27) — the exact closed-form replacement for this function's former finite-difference body
/// (which separately central-differenced each block). `base` is applied to `model` first since the
/// closure evaluates at a single point, not perturbations of it.
use std::cell::RefCell;
use std::collections::BTreeSet;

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
    /// genuinely new coordinate) instead of restarting the eta search from zero.
    static CLOSURE_CACHE: RefCell<Option<(Vec<f64>, mantra_information::PopulationGradientDecomposition, mantra_information::InformationDecomposition)>> = const { RefCell::new(None) };

    /// Subjects whose conditional-mode search did not converge in *any* IFT closure/implicit-adjoint
    /// evaluation performed during the current `fit_*` call, across every outer iteration — not
    /// just the final reported point (which `evaluate_population_with_cache`/`boundary_diagnostics`
    /// already re-checks independently in `finalize_result`). Gradients/Hessians computed from an
    /// unconverged `eta_hat` are still used as step directions (nothing here excludes them, per
    /// AGENTS.md's "failures stay in reports, not silently dropped"), but callers of `finalize_result`
    /// need to know it happened. Cleared alongside `CLOSURE_CACHE` at the start of every optimizer
    /// entry point; read once by `finalize_result` (issue #154).
    static UNCONVERGED_CLOSURE_SUBJECTS: RefCell<BTreeSet<SubjectId>> = const { RefCell::new(BTreeSet::new()) };

    /// Subjects whose joint `eta`-`eta` Hessian block needed damping to stay positive definite in
    /// *any* IFT closure/implicit-adjoint evaluation performed during the current `fit_*` call,
    /// across every outer iteration — mirrors `UNCONVERGED_CLOSURE_SUBJECTS` exactly, but for an
    /// orthogonal fact (a subject can be damped, unconverged, both, or neither). This block is
    /// mathematically guaranteed positive definite at a genuine conditional-mode minimum; a
    /// nonzero damping means floating-point error, not a genuinely indefinite curvature, forced a
    /// regularized approximation instead of the exact factor (issue #143).
    static DAMPED_CLOSURE_SUBJECTS: RefCell<BTreeSet<SubjectId>> = const { RefCell::new(BTreeSet::new()) };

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
    static FAILED_CLOSURE_SUBJECTS: RefCell<BTreeSet<SubjectId>> = const { RefCell::new(BTreeSet::new()) };

    /// The #155 analog of `DAMPED_CLOSURE_SUBJECTS`, one level up the stack: not a per-subject
    /// closure evaluation, but the per-outer-iteration Omega/residual expected-information metric
    /// (`variance_component_information_contribution`, called via `assemble_metric`'s Riemannian
    /// preconditioner and `fit_fisher`'s natural-gradient metric) needing
    /// `cholesky_with_damping_floor` regularization to stay numerically positive definite.
    /// Records `(block name, regularization magnitude)` pairs; cleared alongside the others at
    /// the start of every `fit_*` entry point.
    static DAMPED_METRIC_BLOCKS: RefCell<Vec<(&'static str, f64)>> = const { RefCell::new(Vec::new()) };

    /// `(eta-zero assemblies, conditional-Gauss-Newton assemblies)` of the fixed-effect metric
    /// block under `FixedEffectMetric::Auto` during the current `fit_*` call (issue #190), so a
    /// switch away from the default block is reported in `finalize_result` rather than silent.
    /// Cleared alongside the others at the start of every `fit_*` entry point.
    static AUTO_FIXED_METRIC_ASSEMBLIES: RefCell<(usize, usize)> = const { RefCell::new((0, 0)) };

    /// `(expected-information assemblies, empirical-score assemblies)` of the residual-error
    /// metric block during the current `fit_*` call (issue #200), so a switch away from the
    /// expected-information block is reported in `finalize_result` rather than silent. Cleared
    /// alongside the others at the start of every `fit_*` entry point.
    static RESIDUAL_METRIC_ASSEMBLIES: RefCell<(usize, usize)> = const { RefCell::new((0, 0)) };

    /// The identical `(expected-information, empirical-score)` bookkeeping for the Omega metric
    /// block (issue #81 axis 3 phase 11): a random effect referenced only by a residual-effect
    /// binding has zero mean sensitivity, making `omega_expected_information_metric`'s own
    /// mean-sensitivity sandwich degenerate for that coordinate the same way a shape-independent
    /// residual family degenerates the residual block. Cleared alongside the others.
    static OMEGA_METRIC_ASSEMBLIES: RefCell<(usize, usize)> = const { RefCell::new((0, 0)) };

    /// The last Monte Carlo metric evaluation (issue #82, stage 7), keyed by the exact iterate and
    /// population it was computed at, so the fixed, Omega and residual metric blocks of one
    /// assembly share one set of simulated replicates instead of paying for it three times.
    static MONTE_CARLO_METRIC: RefCell<Option<(Vec<u64>, MonteCarloMetricBlocks)>> = const { RefCell::new(None) };

    /// Metric assemblies that came from the Monte Carlo score outer product (a likelihood with no
    /// per-record Fisher weight), so `finalize_result` reports the metric's source.
    static MONTE_CARLO_METRIC_ASSEMBLIES: RefCell<usize> = const { RefCell::new(0) };

    /// Subject evaluations that failed on simulated data across the Monte Carlo metric assemblies of
    /// the current fit (counted, left out of the averages, and reported).
    static MONTE_CARLO_METRIC_FAILED_DRAWS: RefCell<usize> = const { RefCell::new(0) };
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
    // Issue #199: `mantra_information::monte_carlo_metric_blocks` sizes/indexes its fixed and
    // residual blocks by the full parameter counts, not the free ones — unlike the Fisher-type
    // metric blocks this function's callers fall back to otherwise, this path has not been
    // extended. Reject explicitly rather than silently misalign.
    model.reject_any_held("the Monte Carlo score-outer-product metric")?;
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
    let information = estimate(
        model,
        population,
        policy,
        MONTE_CARLO_METRIC_SAMPLES,
        MONTE_CARLO_METRIC_SEED,
    )?;
    let blocks = mantra_information::monte_carlo_metric_blocks(model, &information);
    MONTE_CARLO_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() += 1);
    MONTE_CARLO_METRIC_FAILED_DRAWS.with(|c| *c.borrow_mut() += information.failed_subject_draws);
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
    RESIDUAL_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = (0, 0));
    OMEGA_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = (0, 0));
    MONTE_CARLO_METRIC.with(|c| *c.borrow_mut() = None);
    MONTE_CARLO_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = 0);
    MONTE_CARLO_METRIC_FAILED_DRAWS.with(|c| *c.borrow_mut() = 0);
}

fn record_auto_fixed_metric_assembly(switched: bool) {
    AUTO_FIXED_METRIC_ASSEMBLIES.with(|c| {
        let mut counts = c.borrow_mut();
        if switched {
            counts.1 += 1;
        } else {
            counts.0 += 1;
        }
    });
}

fn auto_fixed_metric_assemblies() -> (usize, usize) {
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
        Ok(expected_fim_eta_zero(
            model,
            population,
            config.finite_difference_step,
            policy.generic_ode_solver,
        )?
        .values)
    };
    match config.fixed_effect_metric {
        FixedEffectMetric::EtaZeroExpected => eta_zero(),
        FixedEffectMetric::ConditionalGaussNewton => {
            conditional_gauss_newton_fixed_metric(model, population, policy, config, evaluation)
        }
        FixedEffectMetric::Auto => {
            let values = eta_zero()?;
            let switched = fixed_effect_metric_is_degenerate(&values);
            record_auto_fixed_metric_assembly(switched);
            if switched {
                conditional_gauss_newton_fixed_metric(model, population, policy, config, evaluation)
            } else {
                Ok(values)
            }
        }
    }
}

fn conditional_gauss_newton_fixed_metric(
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
    Ok(conditional_gauss_newton_at_modes_decomposition(
        model,
        &with_modes,
        &modes,
        config.finite_difference_step,
        policy.generic_ode_solver,
    )?
    .information
    .values)
}

/// Rejects a non-default `FitConfig::fixed_effect_metric` for an optimizer that has no
/// Fisher-type fixed-effect metric block for it to select (issue #190) — never silently ignored.
pub(crate) fn validate_fixed_effect_metric(optimizer: &str, config: &FitConfig) -> Result<()> {
    if config.fixed_effect_metric.is_default() {
        return Ok(());
    }
    Err(MantraError::Validation(format!(
        "fixed_effect_metric = {:?} has no effect under {optimizer}: only natural-gradient, \
         fisher, rbfgs, and rtr use a Fisher-type fixed-effect metric block (issue #190)",
        config.fixed_effect_metric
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
    step: f64,
    cache: Option<&SubjectModeCache>,
) -> Result<Vec<Vec<f64>>> {
    if model.uses_monte_carlo_information() {
        return Ok(monte_carlo_metric(model, population, policy)?.omega);
    }
    let info = expected_information_omega_log_cholesky_metric_cached(
        model, population, policy, step, cache,
    )?;
    record_damped_metric_block("Omega expected-information metric", info.regularization);
    // Issue #81 axis 3 phase 11: a random effect referenced only by a residual-effect binding has
    // zero mean sensitivity, so `expected_information_omega_log_cholesky_cached`'s `J * dOmega *
    // J^T` sandwich is exactly zero for any Omega coordinate touching it — the identical
    // degenerate-block pathology `residual_expected_information_metric` already handles for a
    // shape-independent residual family (issue #200), one block over. Same diagnosis, same
    // empirical-score-outer-product fallback.
    let switched = expected_information_metric_is_degenerate(&info.values);
    OMEGA_METRIC_ASSEMBLIES.with(|c| {
        let mut counts = c.borrow_mut();
        if switched {
            counts.1 += 1;
        } else {
            counts.0 += 1;
        }
    });
    if switched {
        empirical_score_omega_metric(model, population, policy, step, cache)
    } else {
        Ok(info.values)
    }
}

/// Omega analog of [`empirical_score_residual_metric`]: perturbs each free Omega log-Cholesky
/// coordinate (via [`omega_chart_point`]/[`omega_from_free_coordinates`]/`with_omega`, the same
/// chart every other Omega consumer in this crate goes through) and sums the outer product of each
/// subject's own central-difference Laplace-NLL score.
fn empirical_score_omega_metric(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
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
        let model_plus = model.with_omega(&omega_from_free_coordinates(model, &plus)?)?;
        let model_minus = model.with_omega(&omega_from_free_coordinates(model, &minus)?)?;
        let nll_plus = evaluate_population_with_cache(&model_plus, population, policy, cache)?;
        let nll_minus = evaluate_population_with_cache(&model_minus, population, policy, cache)?;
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
pub fn expected_information_metric_is_degenerate(values: &[Vec<f64>]) -> bool {
    let n = values.len();
    if n == 0 {
        return false;
    }
    let floor = AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR
        * (0..n)
            .map(|i| values[i][i])
            .filter(|v| v.is_finite())
            .fold(1.0_f64, f64::max);
    (0..n).any(|i| !values[i][i].is_finite() || values[i][i] <= floor)
}

/// Residual analog of [`omega_expected_information_metric`].
///
/// The expected-information block is used unchanged unless it is degenerate
/// ([`expected_information_metric_is_degenerate`]); then the whole block is replaced by the empirical
/// (outer-product-of-scores) information `S_ab = sum_i s_ia s_ib`, with `s_ia` the central
/// finite-difference derivative of subject `i`'s Laplace NLL in residual log-coordinate `a`.
/// It is positive semidefinite, a property of the observed data rather than an expectation, and
/// every switch is counted and reported in `FitResult::boundary_diagnostics`.
pub(crate) fn residual_expected_information_metric(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
    cache: Option<&SubjectModeCache>,
) -> Result<Vec<Vec<f64>>> {
    if model.uses_monte_carlo_information() {
        return Ok(monte_carlo_metric(model, population, policy)?.residual);
    }
    let info = expected_information_residual_log_positive_metric_cached(
        model, population, policy, step, cache,
    )?;
    record_damped_metric_block(
        "residual-error expected-information metric",
        info.regularization,
    );
    let switched = expected_information_metric_is_degenerate(&info.values);
    RESIDUAL_METRIC_ASSEMBLIES.with(|c| {
        let mut counts = c.borrow_mut();
        if switched {
            counts.1 += 1;
        } else {
            counts.0 += 1;
        }
    });
    if switched {
        empirical_score_residual_metric(model, population, policy, step, cache)
    } else {
        Ok(info.values)
    }
}

fn empirical_score_residual_metric(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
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
        let nll_plus = evaluate_population_with_cache(
            &model.with_free_residual_log_coordinates(&plus)?,
            population,
            policy,
            cache,
        )?;
        let nll_minus = evaluate_population_with_cache(
            &model.with_free_residual_log_coordinates(&minus)?,
            population,
            policy,
            cache,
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
fn mixture_weight_bhhh_metric(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<Vec<Vec<f64>>> {
    if model.population_mixture.is_none() {
        return Err(MantraError::Unsupported(
            "mixture_weight_bhhh_metric needs a population_mixture-bearing plan".into(),
        ));
    }
    let closure = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
        model, population, policy, None,
    )?;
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

fn evaluate_cached_closure(
    candidate: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
) -> Result<(
    mantra_information::PopulationGradientDecomposition,
    mantra_information::InformationDecomposition,
)> {
    let flat = base.to_vec();
    let cached = CLOSURE_CACHE.with(|c| {
        if let Some((cached_coords, grad, hess)) = &*c.borrow() {
            if cached_coords == &flat {
                return Some((grad.clone(), hess.clone()));
            }
        }
        None
    });
    if let Some((grad, hess)) = cached {
        return Ok((grad, hess));
    }
    let (gradient, hessian, unconverged_subjects, damped_subjects) =
        population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged(
            candidate, population, policy, cache,
        )?;
    record_unconverged_closure_subjects(&unconverged_subjects);
    record_damped_closure_subjects(&damped_subjects);
    record_failed_closure_subjects(&hessian.failed_subjects);
    CLOSURE_CACHE.with(|c| {
        *c.borrow_mut() = Some((flat, gradient.clone(), hessian.clone()));
    });
    Ok((gradient, hessian))
}

/// Exact gradient of the population `laplace_nll` objective, split into `JointCoordinates`'s three
/// blocks, via a *single* `population_laplace_nll_implicit_function_theorem_closure` call (issue
/// #27) — the exact closed-form replacement for this function's former finite-difference body
/// (which separately central-differenced each block). `base` is applied to `model` first since the
/// closure evaluates at a single point, not perturbations of it.
///
/// `cache`, when present, warm-starts each subject's conditional-mode search on a
/// `CLOSURE_CACHE` miss (issue #118), instead of it restarting from zero. `mixture_cache`, when the
/// plan is a `population_mixture` plan, gives each class's own conditional-mode search the same
/// cross-outer-iteration warm start under `FullImplicitClosure` (issue #175 — previously always
/// cold-started every class on every call, even outside the `eta_predictor` extension this
/// threading was added for); unused under `ImplicitAdjoint`, which never accepts a cache at all.
pub(crate) fn full_gradient(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
) -> Result<JointCoordinates> {
    full_gradient_sharing_jets(model, population, policy, base, cache, mixture_cache, None)
}

/// [`full_gradient`] whose `ImplicitAdjoint` (non-mixture) branch shares each subject's
/// third-order jet through `jets` with a Hessian-vector operator built at the same point
/// (issue #254). `jets` must be scoped to the point `base` describes.
pub(crate) fn full_gradient_sharing_jets(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
    jets: Option<&mantra_information::ThirdOrderJetMemo>,
) -> Result<JointCoordinates> {
    mantra_engine::eval_counts::bump_gradient();
    let candidate = apply_coordinates(model, base)?;
    let (p, r) = block_offsets(&candidate);
    // Issue #175: `Bfgs`/`Lbfgs` (via `run_quasi_newton`) also support `ImplicitAdjoint` for a
    // `population_mixture` plan now (gradient-only, via `population_mixture_laplace_nll_implicit_adjoint_gradient_cached`
    // — no Hessian, since this backend never forms one); `Rtr`'s own guard still restricts it to
    // `FullImplicitClosure` (needs a mixture-aware Hessian-vector operator this backend doesn't
    // have yet). Unlike `rtr::full_gradient_and_hessian`, no `coord_to_closure` permutation is
    // needed here: this function's own final field slicing already reads `theta` in the closure's
    // native `[fixed; residual; omega; pi]` order (matching the non-mixture branch below), rather
    // than the dense-Hessian-matrix order Rtr's trust-region metric requires.
    let (theta, weight): (Vec<f64>, Option<Vec<f64>>) = if candidate.population_mixture.is_some() {
        match policy.laplace_gradient_backend {
            LaplaceGradientBackend::Auto | LaplaceGradientBackend::FullImplicitClosure => {
                let closure =
                    population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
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
                    closure.weight.map(|w| w.gradient),
                )
            }
            LaplaceGradientBackend::ImplicitAdjoint => {
                let adjoint = population_mixture_laplace_nll_implicit_adjoint_gradient_cached(
                    &candidate, population, policy,
                )?;
                record_unconverged_closure_subjects(&adjoint.unconverged_subjects);
                record_damped_closure_subjects(&adjoint.damped_subjects);
                (
                    adjoint.gradient.gradient.values,
                    adjoint.weight.map(|w| w.gradient),
                )
            }
        }
    } else {
        let theta = match policy.laplace_gradient_backend {
            LaplaceGradientBackend::Auto | LaplaceGradientBackend::FullImplicitClosure => {
                let (gradient_decomposition, _) =
                    evaluate_cached_closure(&candidate, population, policy, base, cache)?;
                gradient_decomposition.gradient.values
            }
            LaplaceGradientBackend::ImplicitAdjoint => {
                let adjoint = population_laplace_nll_implicit_adjoint_gradient_cached_shared(
                    &candidate, population, policy, cache, jets,
                )?;
                record_unconverged_closure_subjects(&adjoint.unconverged_subjects);
                record_damped_closure_subjects(&adjoint.damped_subjects);
                record_failed_closure_subjects(&adjoint.failed_subjects);
                adjoint.gradient.gradient.values
            }
        };
        (theta, None)
    };
    if !base.weights.is_empty() && weight.is_none() {
        return Err(MantraError::Numerical(
            "full_gradient: JointCoordinates carries mixture weight coordinates but the closure \
returned no weight block (issue #175)"
                .into(),
        ));
    }
    let o = base.omega.len();
    let k = base.pi.len();
    Ok(JointCoordinates {
        fixed: theta[..p].to_vec(),
        residual: theta[p..p + r].to_vec(),
        omega: theta[p + r..p + r + o].to_vec(),
        pi: theta[p + r + o..p + r + o + k].to_vec(),
        rho: theta[p + r + o + k..].to_vec(),
        // This closure family (`population_laplace_nll_implicit_*`) never produces a group-bearing
        // `theta` -- `fit_with_optimizer` rejects a group-bearing plan before any optimizer using
        // `full_gradient` is ever reached, so `base.sigma_group` is always empty here.
        sigma_group: Vec::new(),
        weights: weight.unwrap_or_default(),
    })
}

/// Same as [`full_gradient`], but also returns each subject's `d(eta_hat)/d(theta)` mode
/// sensitivity from the *same* closure evaluation (issue #138's predictor-corrector) — no second
/// solve. Requires `policy.laplace_gradient_backend == FullImplicitClosure` (enforced by
/// [`validate_eta_predictor_policy`] before any optimizer entry point calls this); the
/// `ImplicitAdjoint` backend never forms this sensitivity by design. Also refreshes
/// `CLOSURE_CACHE` with this call's `(gradient, hessian)` result, exactly as
/// `evaluate_cached_closure` would, so a same-iteration `omega_and_residual_diagonal_curvature`/
/// `block_diagonal_curvature` call at the identical coordinate still hits the memo instead of
/// redoing the third/fourth-order tensor assembly (see `CLOSURE_CACHE`'s doc comment).
///
/// Issue #175: for a `population_mixture` plan, returns [`SensitivityRecord::Mixture`] instead —
/// each class's own `d(eta_hat)/d(theta)` from
/// [`mantra_information::population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached`],
/// mirroring `rtr::full_gradient_and_hessian_with_sensitivities`'s identical mixture branch (the
/// two exist separately only because this crate's dense-Hessian-matrix order needs
/// `coord_to_closure`'s permutation and RTR's own file does, while this function returns no
/// Hessian at all). `MixtureWeights::Fit`'s weight block has no `d(eta_hat)/d(theta)` sensitivity
/// of its own (a class's own conditional mode is independent of the mixture weight by the
/// envelope theorem — `mixture_information.rs`'s own doc comment); it is carried through exactly
/// like `full_gradient`'s own `weight` handling, appended as `JointCoordinates.weights`, with no
/// sensitivity recorded for it (`record_sensitivity` already strips exactly this many trailing
/// coordinates before recording into `mixture_cache`).
fn full_gradient_with_sensitivities(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
) -> Result<(JointCoordinates, SensitivityRecord)> {
    let candidate = apply_coordinates(model, base)?;
    let (p, r) = block_offsets(&candidate);
    let o = base.omega.len();

    if candidate.population_mixture.is_some() {
        let (closure, sensitivities, eta_hat) =
            population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached(
                &candidate, population, policy, mixture_cache,
            )?;
        record_unconverged_closure_subjects(&closure.unconverged_subjects);
        record_damped_closure_subjects(&closure.damped_subjects);
        record_failed_closure_subjects(&closure.hessian.failed_subjects);
        if !base.weights.is_empty() && closure.weight.is_none() {
            return Err(MantraError::Numerical(
                "full_gradient_with_sensitivities: JointCoordinates carries mixture weight \
coordinates but the closure returned no weight block (issue #175)"
                    .into(),
            ));
        }
        let weight = closure.weight.map(|w| w.gradient);
        let theta = closure.gradient.gradient.values;
        let k = base.pi.len();
        return Ok((
            JointCoordinates {
                fixed: theta[..p].to_vec(),
                residual: theta[p..p + r].to_vec(),
                omega: theta[p + r..p + r + o].to_vec(),
                pi: theta[p + r + o..p + r + o + k].to_vec(),
                rho: theta[p + r + o + k..].to_vec(),
                sigma_group: Vec::new(),
                weights: weight.unwrap_or_default(),
            },
            SensitivityRecord::Mixture {
                sensitivities,
                eta_hat,
            },
        ));
    }

    let flat = base.to_vec();
    let (
        gradient_decomposition,
        hessian_decomposition,
        sensitivities,
        unconverged_subjects,
        damped_subjects,
    ) = population_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached(
        &candidate, population, policy, cache,
    )?;
    record_unconverged_closure_subjects(&unconverged_subjects);
    record_damped_closure_subjects(&damped_subjects);
    record_failed_closure_subjects(&hessian_decomposition.failed_subjects);
    CLOSURE_CACHE.with(|c| {
        *c.borrow_mut() = Some((
            flat,
            gradient_decomposition.clone(),
            hessian_decomposition.clone(),
        ));
    });
    let theta = gradient_decomposition.gradient.values;
    let k = base.pi.len();
    Ok((
        JointCoordinates {
            fixed: theta[..p].to_vec(),
            residual: theta[p..p + r].to_vec(),
            omega: theta[p + r..p + r + o].to_vec(),
            pi: theta[p + r + o..p + r + o + k].to_vec(),
            rho: theta[p + r + o + k..].to_vec(),
            sigma_group: Vec::new(),
            // Issue #175: unreachable with a nonempty weights block — the eta-predictor path is
            // explicitly rejected for a population_mixture plan (fit_rtr's own guard).
            weights: Vec::new(),
        },
        SensitivityRecord::Single(sensitivities),
    ))
}

/// Either the non-mixture per-subject `d(eta_hat)/d(theta)` sensitivity map, or (issue #175) its
/// per-class analogue for a `population_mixture` plan — returned by
/// [`full_gradient_with_sensitivities`]/`rtr::full_gradient_and_hessian_with_sensitivities` for
/// every predictor-wired optimizer's accept-commit points to record into the right cache.
pub(crate) enum SensitivityRecord {
    Single(SubjectSensitivityMap),
    Mixture {
        sensitivities: std::collections::BTreeMap<SemanticId, SubjectSensitivityMap>,
        eta_hat:
            std::collections::BTreeMap<SemanticId, std::collections::BTreeMap<SubjectId, Vec<f64>>>,
    },
}

/// Records a [`SensitivityRecord`] into the right cache(s) at an accept-commit point — the mixture
/// analogue of `cache.record_predictor_state(theta_base, sensitivities)` also updates each class's
/// own accepted `eta_hat` first, since (unlike the non-mixture path, which gets `eta_hat` from
/// `cache.record_from_population(&current_eval)` on the trial-evaluation's own reporting path) the
/// per-class `eta_hat` is only available from this same sensitivities closure call.
///
/// `weight_len` (issue #175, `MixtureWeights::Fit` + `eta_predictor`): `theta_base` is
/// `coordinates.to_theta_order_vec()`, which appends the mixture weight simplex block after
/// `[fixed; residual; omega]` whenever the plan fits its weights (`JointCoordinates::to_theta_order_vec`).
/// Each class's own recorded sensitivity has no weight column — a class's conditional mode is
/// independent of the mixture weight by the envelope theorem (`mixture_information.rs`'s own doc
/// comment) — so the `Mixture` branch strips exactly `weight_len` trailing coordinates from
/// `theta_base` before recording, keeping `SubjectModeCache::try_predict`'s own `target_theta.len()
/// == theta_base.len()` check meaningful rather than accidentally satisfied by two mismatched
/// lengths that happen to agree. Callers pass `coordinates.weights.len()` (always `0` outside a
/// `MixtureWeights::Fit` plan, so this is a no-op everywhere else); the `Single` branch never has
/// weight coordinates to strip regardless of what's passed.
pub(crate) fn record_sensitivity(
    record: SensitivityRecord,
    theta_base: Vec<f64>,
    weight_len: usize,
    cache: &mut SubjectModeCache,
    mixture_cache: &mut MixtureModeCache,
) {
    match record {
        SensitivityRecord::Single(sensitivities) => {
            cache.record_predictor_state(theta_base, sensitivities);
        }
        SensitivityRecord::Mixture {
            sensitivities,
            eta_hat,
        } => {
            for (class_id, class_eta_hat) in eta_hat {
                let class_cache = mixture_cache.class_mut(&class_id);
                for (subject, eta) in class_eta_hat {
                    class_cache.record(subject, eta);
                }
            }
            let theta_base_for_classes = &theta_base[..theta_base.len() - weight_len];
            for (class_id, class_sensitivities) in sensitivities {
                mixture_cache
                    .class_mut(&class_id)
                    .record_predictor_state(theta_base_for_classes.to_vec(), class_sensitivities);
            }
        }
    }
}

/// Rejects `RuntimePolicy` combinations issue #138's predictor-corrector can't honor rather than
/// silently no-op'ing them (CLAUDE.md's "no silent shortcuts" convention): `ImplicitAdjoint`
/// deliberately never forms `d(eta_hat)/d(theta)` (that's the entire point of the adjoint trick —
/// see `subject_laplace_implicit_adjoint_gradient_with_precomputed_cached`). Issue #142 extended
/// the two scopes (originally only `run_descent`'s optimizer family and `bfgs.rs`) into `rtr.rs`/
/// `rbfgs.rs` as well, so every `OptimizerKind` now supports `eta_predictor`; this backend check
/// is the only remaining restriction.
pub(crate) fn validate_eta_predictor_backend(policy: &RuntimePolicy) -> Result<()> {
    if policy.eta_predictor != EtaPredictorMode::Off
        && policy.laplace_gradient_backend == LaplaceGradientBackend::ImplicitAdjoint
    {
        return Err(MantraError::Validation(
            "eta_predictor requires laplace_gradient_backend = full_implicit_closure; \
             implicit_adjoint deliberately never forms d(eta_hat)/d(theta) (issue #138)"
                .into(),
        ));
    }
    Ok(())
}

/// Issue #142: every `OptimizerKind` now wires `eta_predictor` (see `rtr.rs`/`rbfgs.rs`), so this
/// reduces to the shared backend check. Kept as its own named function — rather than inlining
/// `validate_eta_predictor_backend` at each call site — so a future optimizer addition has an
/// obvious, single place to add a deliberate restriction rather than falling through silently.
///
/// `JointSimultaneous` (issue #21) is exactly that future case: it carries `eta` as shared joint
/// iteration state rather than re-profiling each subject's conditional mode independently every
/// outer iteration, so there is no per-subject warm-start for a predictor to accelerate — a
/// non-default `eta_predictor` would be silently ignored rather than doing anything, which
/// CLAUDE.md's "no silent shortcuts" convention rules out.
pub(crate) fn validate_eta_predictor_policy(
    optimizer: OptimizerKind,
    policy: &RuntimePolicy,
) -> Result<()> {
    if optimizer == OptimizerKind::JointSimultaneous
        && policy.eta_predictor != EtaPredictorMode::Off
    {
        return Err(MantraError::Validation(
            "eta_predictor has no effect under OptimizerKind::JointSimultaneous: it carries eta \
             as shared joint iteration state instead of re-profiling per-subject conditional \
             modes each outer iteration, so there is no predictor warm-start to accelerate \
             (issue #21)"
                .into(),
        ));
    }
    validate_eta_predictor_backend(policy)
}

/// Issue #256 gate A: `RtrCurvature::Adaptive` is read only by the dense `FullImplicitClosure` Hessian of
/// `OptimizerKind::Rtr`, so any other combination is rejected rather than silently running the exact Hessian.
pub(crate) fn validate_rtr_curvature_policy(
    optimizer: OptimizerKind,
    initial: &ExecutableModelPlan,
    policy: &RuntimePolicy,
) -> Result<()> {
    if policy.rtr_curvature == mantra_model::RtrCurvature::Exact {
        return Ok(());
    }
    let reason = if optimizer != OptimizerKind::Rtr {
        "only OptimizerKind::Rtr builds a trust-region Hessian from the closure"
    } else if policy.laplace_gradient_backend == LaplaceGradientBackend::ImplicitAdjoint {
        "the implicit-adjoint backend applies the Hessian matrix-free and has no dense closure Hessian to approximate"
    } else if initial.population_mixture.is_some() {
        "the population_mixture closure assembles its own Hessian"
    } else {
        return Ok(());
    };
    Err(MantraError::Validation(format!(
        "rtr_curvature = adaptive is not supported here: {reason} (issue #256)"
    )))
}

/// Diagonal (cross-coordinate terms within the block ignored) of the exact population `laplace_nll`
/// Hessian, restricted to one block, via `population_laplace_nll_implicit_function_theorem_closure`
/// (issue #27) — the exact closed-form replacement for this function's former finite-difference
/// body. Used both as the natural-gradient preconditioner for the Omega/residual blocks and,
/// inverted, as their observed-information standard errors, so the optimizer and the reported
/// uncertainty never diverge. Only the diagonal is *used*; the full exact off-diagonal curvature is
/// available from the same closure call should a future block-dense metric want it.
#[allow(dead_code)]
pub(crate) fn block_diagonal_curvature(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    base: &JointCoordinates,
    block: Block,
    cache: Option<&SubjectModeCache>,
) -> Result<Vec<f64>> {
    let candidate = apply_coordinates(model, base)?;
    let (p, r) = block_offsets(&candidate);
    let (_, hessian_decomposition) =
        evaluate_cached_closure(&candidate, population, policy, base, cache)?;
    let hessian = &hessian_decomposition.information.values;
    let offset = match block {
        Block::Residual => p,
        Block::Omega => p + r,
    };
    let dimension = base.block(block).len();
    Ok((0..dimension)
        .map(|i| hessian[offset + i][offset + i])
        .collect())
}

/// The Omega and residual diagonal curvature blocks together, via a *single*
/// `population_laplace_nll_implicit_function_theorem_closure` call — used by
/// `fit_natural_gradient`'s per-iteration direction computation instead of two separate
/// `block_diagonal_curvature` calls, halving the number of exact-closure evaluations in that hot
/// loop (the closure itself does third/fourth-order tensor work per subject, so avoiding redundant
/// calls materially matters for fit performance, unlike the one-off uncertainty-reporting callers
/// of `block_diagonal_curvature`, which stay as separate calls for clarity).
fn omega_and_residual_diagonal_curvature(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let candidate = apply_coordinates(model, base)?;
    let (p, r) = block_offsets(&candidate);
    // Issue #175: `fit_natural_gradient`'s Omega/residual blocks use *observed* diagonal curvature
    // (unlike `fit_fisher`'s dense expected-information blocks); for a `population_mixture` plan,
    // that's the already-FD-validated class-marginalized Hessian's own diagonal (Louis' identity),
    // not a new derivation — it's not routed through `CLOSURE_CACHE` (that cache is keyed for the
    // non-mixture closure only), so this always recomputes for a mixture plan.
    let hessian_values = if candidate.population_mixture.is_some() {
        population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &candidate, population, policy, None,
        )?
        .hessian
        .information
        .values
    } else {
        evaluate_cached_closure(&candidate, population, policy, base, cache)?
            .1
            .information
            .values
    };
    let residual = (0..r).map(|i| hessian_values[p + i][p + i]).collect();
    let omega = (0..base.omega.len())
        .map(|i| hessian_values[p + r + i][p + r + i])
        .collect();
    Ok((omega, residual))
}

/// Regularized Newton-like step for a diagonal metric: the curvature magnitude is floored and
/// ridge-inflated exactly like the dense fixed-effect metric's diagonal, so a locally flat or
/// slightly non-convex coordinate still yields a bounded, descent-compatible direction (the
/// backtracking line search is what actually guarantees descent, not the sign of the curvature
/// estimate itself).
fn diagonal_direction(gradient: &[f64], curvature: &[f64], ridge: f64) -> Vec<f64> {
    gradient
        .iter()
        .zip(curvature)
        .map(|(g, h)| {
            let magnitude = h.abs().max(1e-8);
            g / (magnitude + ridge * magnitude.max(1.0))
        })
        .collect()
}

#[allow(dead_code)]
fn fixed_effect_uncertainty(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<Vec<LegacyParameterUncertainty>> {
    // The observed Hessian is the typed `PopulationObservedHessian` information operator;
    // fitting and information analysis share this one exact algorithm (issue #27) rather than
    // each keeping their own derivative implementation.
    let hessian = population_observed_hessian_decomposition(model, population, policy, step)?
        .information
        .values;
    let lower = cholesky(&hessian).map_err(|_| {
        MantraError::Numerical("observed fixed-effect Hessian is not positive definite".into())
    })?;
    let named_estimates = model.fixed_parameter_values();
    let estimates: Vec<_> = named_estimates.iter().map(|(_, value)| *value).collect();
    let mut result = Vec::with_capacity(estimates.len());
    for i in 0..estimates.len() {
        let mut basis = vec![0.0; estimates.len()];
        basis[i] = 1.0;
        let coord_variance = solve_cholesky(&lower, &basis)?[i];
        if !coord_variance.is_finite() || coord_variance <= 0.0 {
            return Err(MantraError::Numerical(
                "observed covariance has a non-positive diagonal".into(),
            ));
        }
        let coord_se = coord_variance.sqrt();
        let param = model
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == named_estimates[i].0)
            .expect("compiled parameter");
        let (d1, _, _, _) = param.domain.coordinate_derivatives(estimates[i]);
        let standard_error = d1.abs() * coord_se;
        let rse = if estimates[i].abs() > 0.0 {
            Some(100.0 * standard_error / estimates[i].abs())
        } else {
            None
        };
        result.push(LegacyParameterUncertainty {
            parameter: named_estimates[i].0.clone(),
            estimate: estimates[i],
            standard_error,
            relative_standard_error_percent: rse,
            provenance: observed_uncertainty_provenance(
                "parameter domain chart coordinates",
                "dense fixed-effect block; exact curvature via the implicit function theorem (issue #27)",
                "natural fixed-effect parameter",
                "first-order delta method",
            ),
        });
    }
    Ok(result)
}

/// Labels the natural-scale lower triangle of Omega in row-major order, matching
/// `SpdPoint::natural_lower_triangle_and_coordinate_jacobian`.
#[allow(dead_code)]
fn omega_natural_labels(eta_ids: &[SemanticId]) -> Vec<String> {
    let mut labels = Vec::new();
    for i in 0..eta_ids.len() {
        for j in 0..=i {
            if i == j {
                labels.push(format!("omega_variance[{}]", eta_ids[i].0));
            } else {
                labels.push(format!(
                    "omega_covariance[{},{}]",
                    eta_ids[i].0, eta_ids[j].0
                ));
            }
        }
    }
    labels
}

/// Reports natural-scale variance/covariance uncertainty for Omega. The source covariance is
/// the inverse of the per-coordinate diagonal observed curvature retained by this vertical
/// slice. The full Jacobian through `Omega = L L^T` is nevertheless applied, so every natural
/// entry receives every applicable log-Cholesky-coordinate contribution. Cross-coordinate
/// curvature remains an explicit approximation in the returned provenance.
#[allow(dead_code)]
fn omega_uncertainty(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<Vec<LegacyParameterUncertainty>> {
    let coordinates = read_coordinates(model)?;
    let curvature =
        block_diagonal_curvature(model, population, policy, &coordinates, Block::Omega, None)?;
    let mut coordinate_variances = Vec::with_capacity(curvature.len());
    for (index, value) in curvature.iter().enumerate() {
        let variance = 1.0 / value;
        if !variance.is_finite() || variance <= 0.0 {
            return Err(MantraError::Numerical(format!(
                "non-positive observed curvature for Omega log-Cholesky coordinate {index}"
            )));
        }
        coordinate_variances.push(variance);
    }

    let point = SpdPoint::new(model.omega.clone())?;
    let (estimates, jacobian) = point.natural_lower_triangle_and_coordinate_jacobian()?;
    let labels = omega_natural_labels(&model.eta_ids);
    let mut result = Vec::with_capacity(estimates.len());
    for (row, (label, estimate)) in labels.into_iter().zip(estimates).enumerate() {
        let variance = jacobian[row]
            .iter()
            .zip(&coordinate_variances)
            .map(|(derivative, coordinate_variance)| derivative * derivative * coordinate_variance)
            .sum::<f64>();
        if !variance.is_finite() || variance < 0.0 {
            return Err(MantraError::Numerical(format!(
                "invalid delta-method variance for {label}"
            )));
        }
        let standard_error = variance.sqrt();
        result.push(LegacyParameterUncertainty {
            parameter: label,
            estimate,
            standard_error,
            relative_standard_error_percent: if estimate != 0.0 {
                Some(100.0 * standard_error / estimate.abs())
            } else {
                None
            },
            provenance: observed_uncertainty_provenance(
                "row-major log-Cholesky Omega coordinates",
                "exact diagonal Omega-coordinate curvature (issue #27; cross-coordinate observed curvature still omitted)",
                "natural Omega variance/covariance entry",
                "first-order delta method through Omega = L L^T using the full coordinate-to-entry Jacobian",
            ),
        });
    }
    Ok(result)
}

#[allow(dead_code)]
fn residual_uncertainty(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<Vec<LegacyParameterUncertainty>> {
    let coordinates = read_coordinates(model)?;
    let curvature = block_diagonal_curvature(
        model,
        population,
        policy,
        &coordinates,
        Block::Residual,
        None,
    )?;
    let ids = model.residual_parameter_ids();
    let mut result = Vec::with_capacity(ids.len());
    for (i, id) in ids.into_iter().enumerate() {
        let variance = 1.0 / curvature[i];
        if !variance.is_finite() || variance <= 0.0 {
            return Err(MantraError::Numerical(format!(
                "non-positive observed curvature for residual parameter {}",
                id.0
            )));
        }
        // First-order delta method through the residual's own chart: `dσ/dθ` is `σ` on the log
        // chart but the logit/identity/shifted-log Jacobian for other declared domains.
        let coordinate_se = variance.sqrt();
        let estimate = model.residual_parameter_values()[i].1;
        let standard_error = model.residual_chart_derivatives()[i].0 * coordinate_se;
        result.push(LegacyParameterUncertainty {
            parameter: id.0,
            estimate,
            standard_error,
            relative_standard_error_percent: (estimate != 0.0)
                .then(|| 100.0 * standard_error / estimate.abs()),
            provenance: observed_uncertainty_provenance(
                "residual coordinates on each parameter's declared chart",
                "exact diagonal residual-coordinate curvature (issue #27; cross-coordinate observed curvature still omitted)",
                "natural residual-scale parameter",
                "first-order delta method",
            ),
        });
    }
    Ok(result)
}

/// Boundary diagnostics for the fitted product-manifold point. The log-Cholesky and
/// log-positive charts make Omega SPD and the residual scales positive by construction — they
/// cannot land exactly on the boundary — so what is checked here is *practical* proximity to a
/// degenerate covariance structure (a near-singular Omega, a near-perfect IIV correlation, a
/// residual scale that has collapsed toward zero, or conditional modes that failed to converge
/// at the reported point, which is usually the first symptom of a genuinely degenerate
/// Omega/residual combination rather than an isolated per-subject numerical fluke), the
/// situations that make NONMEM-style boundary warnings useful in practice. Thresholds are
/// heuristic and documented inline.
fn boundary_diagnostics(
    model: &ExecutableModelPlan,
    population_evaluation: &PopulationEvaluation,
) -> Result<Vec<String>> {
    let mut diagnostics = Vec::new();
    let unconverged = population_evaluation
        .subjects
        .iter()
        .filter(|s| !s.converged)
        .count();
    let total_unconverged = if population_evaluation.subjects.is_empty() {
        population_evaluation.failed_subjects
    } else {
        unconverged
    };
    if total_unconverged > 0 {
        diagnostics.push(format!(
            "{} of {} subjects' conditional mode did not converge at the fitted point; Omega, \
             residual, and their uncertainty may reflect an unstable region rather than a stable optimum",
            total_unconverged,
            population_evaluation.subjects.len()
        ));
    }
    let noise_floor = population_evaluation.noise_floor_subjects();
    if noise_floor > 0 {
        diagnostics.push(format!(
            "{} of {} subjects' conditional mode stopped at the objective's numerical resolution \
             (generic_ode solver tolerance) with the gradient norm still above eta_tolerance; the \
             mode is as precise as the objective allows and is reported as converged",
            noise_floor,
            population_evaluation.subjects.len()
        ));
    }
    if !population_evaluation.failures.is_empty() {
        diagnostics.push(format!(
            "{} of {} subjects failed numerical evaluation at the fitted point ({}); Omega, \
             residual, and their uncertainty reflect only the accepted subset of the population",
            population_evaluation.failures.len(),
            population_evaluation.total_subjects,
            population_evaluation
                .failures
                .iter()
                .map(|f| f.subject.0.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    diagnostics.extend(covariance_boundary_diagnostics(model)?);
    Ok(diagnostics)
}

/// The model-only half of [`boundary_diagnostics`] (Omega, Pi, and residual-scale boundary
/// checks), shared with the occasion-aware fitter, whose population evaluation is a different
/// type.
pub(crate) fn covariance_boundary_diagnostics(model: &ExecutableModelPlan) -> Result<Vec<String>> {
    let mut diagnostics = Vec::new();
    let eigenvalues = symmetric_eigenvalues(&model.omega)?;
    let max_eigenvalue = eigenvalues.iter().cloned().fold(f64::MIN, f64::max);
    let min_eigenvalue = eigenvalues.iter().cloned().fold(f64::MAX, f64::min);
    if min_eigenvalue <= 0.0 {
        diagnostics.push(format!(
            "Omega is at the boundary of the positive-definite cone: minimum eigenvalue {min_eigenvalue:.3e} is non-positive"
        ));
    } else if max_eigenvalue / min_eigenvalue > 1e4 {
        diagnostics.push(format!(
            "Omega is near-singular: eigenvalue ratio {:.3e} exceeds 1e4 (min {min_eigenvalue:.3e}, max {max_eigenvalue:.3e})",
            max_eigenvalue / min_eigenvalue
        ));
    }
    for i in 0..model.eta_dimension() {
        for j in (i + 1)..model.eta_dimension() {
            let correlation =
                model.omega[i][j] / (model.omega[i][i].sqrt() * model.omega[j][j].sqrt());
            if correlation.abs() > 0.95 {
                diagnostics.push(format!(
                    "near-boundary IIV correlation {correlation:.3} between {} and {}",
                    model.eta_ids[i].0, model.eta_ids[j].0
                ));
            }
        }
    }
    for (id, value) in model.residual_parameter_values() {
        // Distance to the nearest declared-domain boundary: the scale collapsing to zero for a
        // `positive`/`nonnegative` residual, the lower bound for a `greater_than` one, either end
        // for a `bounded` one; a `real` residual has no boundary to collapse onto.
        let domain = model
            .model
            .parameters
            .iter()
            .find(|parameter| parameter.id.0 == id)
            .map(|parameter| parameter.domain);
        let collapsed = match domain {
            Some(ParameterDomain::Positive | ParameterDomain::Nonnegative) => value < 1e-6,
            Some(ParameterDomain::GreaterThan { lower }) => value - lower < 1e-6,
            Some(ParameterDomain::LessThan { upper }) => upper - value < 1e-6,
            Some(ParameterDomain::Bounded { lower, upper }) => {
                let tolerance = 1e-6 * (upper - lower);
                value - lower < tolerance || upper - value < tolerance
            }
            Some(ParameterDomain::Real) | None => false,
        };
        if collapsed {
            diagnostics.push(match domain {
                Some(ParameterDomain::Positive | ParameterDomain::Nonnegative) => {
                    format!("residual-error scale {id} has collapsed toward zero ({value:.3e})")
                }
                _ => format!(
                    "residual parameter {id} has collapsed onto its domain boundary ({value:.3e})"
                ),
            });
        }
    }
    if let Some(block) = model.occasion_block.as_ref() {
        // The same three checks over the occasion-level covariance `Pi` (issue #52 Stage 4),
        // plus the boundary the Stage 2 variance-component estimator hit most often: `Pi`
        // collapsing toward zero, where the IOV block contributes nothing and the likelihood-ratio
        // limit is the 50:50 chi-square mixture, not the nominal one.
        let eigenvalues = symmetric_eigenvalues(&block.pi)?;
        let max_eigenvalue = eigenvalues.iter().cloned().fold(f64::MIN, f64::max);
        let min_eigenvalue = eigenvalues.iter().cloned().fold(f64::MAX, f64::min);
        if min_eigenvalue <= 0.0 {
            diagnostics.push(format!(
                "Pi is at the boundary of the positive-definite cone: minimum eigenvalue {min_eigenvalue:.3e} is non-positive"
            ));
        } else if min_eigenvalue < 1e-6 {
            diagnostics.push(format!(
                "Pi has collapsed toward zero: minimum eigenvalue {min_eigenvalue:.3e}; the occasion-level \
                 block is at its lower boundary and its likelihood-ratio test is the 50:50 chi-square mixture"
            ));
        } else if max_eigenvalue / min_eigenvalue > 1e4 {
            diagnostics.push(format!(
                "Pi is near-singular: eigenvalue ratio {:.3e} exceeds 1e4 (min {min_eigenvalue:.3e}, max {max_eigenvalue:.3e})",
                max_eigenvalue / min_eigenvalue
            ));
        }
        for i in 0..block.kappa_ids.len() {
            for j in (i + 1)..block.kappa_ids.len() {
                let correlation = block.pi[i][j] / (block.pi[i][i].sqrt() * block.pi[j][j].sqrt());
                if correlation.abs() > 0.95 {
                    diagnostics.push(format!(
                        "near-boundary IOV correlation {correlation:.3} between {} and {}",
                        block.kappa_ids[i].0, block.kappa_ids[j].0
                    ));
                }
            }
        }
    }
    Ok(diagnostics)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_result(
    method: (&str, &str),
    model: ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    converged: bool,
    iterations: Vec<FitIteration>,
    permanently_excluded: &std::collections::BTreeMap<
        mantra_types::SubjectId,
        mantra_engine::SubjectFailure,
    >,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
) -> Result<FitResult> {
    // Issue #175: this final re-evaluation of the fitted model, for the returned `FitResult`'s own
    // reporting, must warm-start each mixture class from *its own* recorded mode too — `cache` (the
    // flat, non-mixture `SubjectModeCache`) only ever holds each subject's *MAP*-class eta (the
    // outer `SubjectEvaluation.eta` `record_from_population` records), which is a class-mismatched,
    // sometimes numerically bad seed for every other class. Without `mixture_cache` here, a
    // well-separated fitted mixture's non-MAP classes cold-started from that mismatched seed could
    // fail to reach a positive-definite mode outright at this last, otherwise-unguarded evaluation.
    let (active_population, population_evaluation) = if !policy.capture_subject_failures
        || policy.retry_captured_subjects
        || permanently_excluded.is_empty()
    {
        let eval = evaluate_population_with_predicted_seed(
            &model,
            population,
            policy,
            cache,
            None,
            mixture_cache,
        )?;
        (population.clone(), eval)
    } else {
        let active = population.filter_subjects(|s| !permanently_excluded.contains_key(&s.subject));
        let mut eval = evaluate_population_with_predicted_seed(
            &model,
            &active,
            policy,
            cache,
            None,
            mixture_cache,
        )?;
        eval.total_subjects = population.subjects.len();
        for failure in permanently_excluded.values() {
            eval.failures.push(failure.clone());
        }
        eval.failures.sort_by(|a, b| a.subject.cmp(&b.subject));
        eval.failed_subjects = eval.failures.len();
        if !eval.failures.is_empty() {
            eval.status = mantra_engine::PopulationStatus::Failed;
        }
        (active, eval)
    };

    let mut boundary_diagnostics = boundary_diagnostics(&model, &population_evaluation)
        .unwrap_or_else(|error| vec![format!("boundary diagnostics unavailable: {error}")]);
    let closure_unconverged = closure_unconverged_subjects();
    if !closure_unconverged.is_empty() {
        boundary_diagnostics.push(format!(
            "{} subject(s) had at least one unconverged conditional-mode solve during an \
             intermediate gradient/Hessian evaluation while fitting ({}); step directions computed \
             from those evaluations may be inexact even where the final point above converged",
            closure_unconverged.len(),
            closure_unconverged
                .iter()
                .map(|s| s.0.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let closure_damped = closure_damped_subjects();
    if !closure_damped.is_empty() {
        boundary_diagnostics.push(format!(
            "{} subject(s) required damping to keep the joint eta-Hessian numerically positive \
             definite during an intermediate gradient/Hessian evaluation while fitting ({}); this \
             subject's curvature contribution to that step was regularized rather than exact",
            closure_damped.len(),
            closure_damped
                .iter()
                .map(|s| s.0.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let closure_failed = closure_failed_subjects();
    if !closure_failed.is_empty() {
        boundary_diagnostics.push(format!(
            "{} subject(s) failed evaluation entirely (not merely non-convergence) during an \
             intermediate gradient/Hessian evaluation while fitting ({}); that subject's \
             contribution was dropped from that step's gradient/Hessian, though the final \
             reported point above is checked independently",
            closure_failed.len(),
            closure_failed
                .iter()
                .map(|s| s.0.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let metric_damped = damped_metric_blocks();
    if !metric_damped.is_empty() {
        let max_regularization = metric_damped
            .iter()
            .map(|(_, r)| *r)
            .fold(0.0_f64, f64::max);
        let blocks: std::collections::BTreeSet<&str> =
            metric_damped.iter().map(|(b, _)| *b).collect();
        boundary_diagnostics.push(format!(
            "{} required damping to keep numerically positive definite while assembling the \
             expected-information metric during fitting (max regularization {:.3e}); the \
             affected block's metric contribution to the preconditioner was regularized rather \
             than exact",
            blocks.into_iter().collect::<Vec<_>>().join(", "),
            max_regularization
        ));
    }
    let (residual_expected, residual_switched) = RESIDUAL_METRIC_ASSEMBLIES.with(|c| *c.borrow());
    if residual_switched > 0 {
        boundary_diagnostics.push(format!(
            "the residual-error metric block was replaced by the empirical outer-product-of-scores \
             information in {residual_switched} of {} metric assemblies, because its \
             expected-information block was numerically degenerate there (a residual parameter, \
             e.g. a survival-family shape, the prediction-bound Fisher weight does not depend on; \
             issue #200); that block is an observed-data quantity, not an expectation",
            residual_expected + residual_switched
        ));
    }
    let (omega_expected, omega_switched) = OMEGA_METRIC_ASSEMBLIES.with(|c| *c.borrow());
    if omega_switched > 0 {
        boundary_diagnostics.push(format!(
            "the Omega metric block was replaced by the empirical outer-product-of-scores \
             information in {omega_switched} of {} metric assemblies, because its expected-\
             information block was numerically degenerate there (a random effect referenced only \
             by a residual-effect binding has zero mean sensitivity; issue #81 axis 3 phase 11); \
             that block is an observed-data quantity, not an expectation",
            omega_expected + omega_switched
        ));
    }
    if config.fixed_effect_metric == FixedEffectMetric::Auto {
        let (eta_zero, switched) = auto_fixed_metric_assemblies();
        if switched > 0 {
            boundary_diagnostics.push(format!(
                "fixed_effect_metric = Auto replaced the eta=0 expected-FIM fixed-effect metric \
                 block with conditional Gauss-Newton at the accepted iterate's conditional modes \
                 in {switched} of {} metric assemblies, because the eta=0 block was numerically \
                 rank-deficient there (a fixed parameter the eta=0 linearization carries no \
                 information on, e.g. a random_effect_transforms shape parameter; issue #190)",
                eta_zero + switched
            ));
        }
    }
    // The historical metric description is kept byte-for-byte whenever the eta=0 fixed block was
    // the one actually used throughout (`EtaZeroExpected`, or `Auto` without a switch).
    let used_eta_zero_throughout = match config.fixed_effect_metric {
        FixedEffectMetric::EtaZeroExpected => true,
        FixedEffectMetric::ConditionalGaussNewton => false,
        FixedEffectMetric::Auto => auto_fixed_metric_assemblies().1 == 0,
    };
    let monte_carlo_assemblies = MONTE_CARLO_METRIC_ASSEMBLIES.with(|c| *c.borrow());
    if monte_carlo_assemblies > 0 {
        boundary_diagnostics.push(format!(
            "the metric came from the Monte Carlo score outer product in {monte_carlo_assemblies} \
             assemblies ({MONTE_CARLO_METRIC_SAMPLES} simulated population replicates each, seed \
             {MONTE_CARLO_METRIC_SEED}): the likelihood has no usable per-record Fisher weight (a \
             latent chain, or a family with no closed form); the fixed, Omega and residual blocks \
             are the diagonal blocks of that estimate (cross-block information dropped), a noisy \
             preconditioner, not an exact expected information"
        ));
    }
    let failed_draws = MONTE_CARLO_METRIC_FAILED_DRAWS.with(|c| *c.borrow());
    if failed_draws > 0 {
        boundary_diagnostics.push(format!(
            "{failed_draws} simulated subject evaluation(s) failed while assembling the Monte Carlo \
             metric and were left out of its averages (a conditional-mode search that diverged on \
             simulated data); the metric is a preconditioner, so the fit itself is unaffected"
        ));
    }
    let metric = if monte_carlo_assemblies > 0 {
        format!(
            "block_diagonal: Monte Carlo score outer product ({MONTE_CARLO_METRIC_SAMPLES} \
             simulated population replicates per assembly) for fixed effects, Omega \
             (log-Cholesky) and residual coordinates; cross-block information dropped"
        )
    } else if used_eta_zero_throughout {
        method.1.to_string()
    } else {
        format!(
            "{}; fixed-effect metric block overridden by FitConfig::fixed_effect_metric: {}",
            method.1,
            config.fixed_effect_metric.description()
        )
    };
    let diag_config = DiagnosticsConfig::default();
    let model_id = model.model.id.0.clone();
    let diagnostics = compute_population_diagnostics(
        &model,
        &active_population,
        &model_id,
        policy,
        &population_evaluation,
        &diag_config,
    )
    .ok();
    let held = model.held_parameter_request();
    Ok(FitResult {
        optimizer: method.0.into(),
        metric,
        objective: population_evaluation.objective_value()?,
        model: model.model,
        converged,
        iterations,
        uncertainty: None,
        boundary_diagnostics,
        diagnostics,
        population_evaluation,
        held,
        laplace_gradient_backend: None,
        stopped_at_noise_floor: false,
    })
}

/// Decides when an outer backtracking line search has stopped being able to tell a step from
/// solver error (issue #254). `generic_ode` objectives carry error of order `rtol`, so once the
/// decrease Armijo predicts, `-alpha * g.p`, is below `population_objective_noise_floor` the
/// halvings that remain cannot change the verdict, and the 20-25 whole-population evaluations
/// they cost are pure waste (outer `lbfgs` on `mm_oral_ode` spent them and still reported
/// `converged=no`). The floor is exactly `0.0` off `generic_ode`, so every other kernel's search
/// is untouched.
///
/// Engaged only when every trial before it was a resolved evaluation (a finite objective that
/// merely failed Armijo): a trial that errored is a different failure and keeps its explicit
/// non-convergence.
pub(crate) struct NoiseFloorStop {
    floor: f64,
    resolved: bool,
    engaged: bool,
}

impl NoiseFloorStop {
    pub(crate) fn new(model: &ExecutableModelPlan, policy: &RuntimePolicy, objective: f64) -> Self {
        Self {
            floor: mantra_engine::population_objective_noise_floor(model, policy, objective),
            resolved: true,
            engaged: false,
        }
    }

    /// Whether the search should stop before evaluating trial `trial` at step `alpha`. The first
    /// trial is always evaluated: a step the objective accepts is taken whatever its size.
    pub(crate) fn unresolvable(&mut self, trial: usize, alpha: f64, g_dot_p: f64) -> bool {
        if trial > 0 && self.resolved && -alpha * g_dot_p < self.floor {
            self.engaged = true;
        }
        self.engaged
    }

    /// Records a trial that evaluated to `objective`; a non-finite one is unresolved.
    pub(crate) fn observe(&mut self, objective: f64) {
        if !objective.is_finite() {
            self.resolved = false;
        }
    }

    /// Records a trial whose model or evaluation errored.
    pub(crate) fn failed(&mut self) {
        self.resolved = false;
    }

    pub(crate) fn engaged(&self) -> bool {
        self.engaged
    }
}

/// Stamps a finished result with the outer noise-floor stop (issue #254), adding the explicit
/// boundary diagnostic that says why `converged` is `true` with the gradient still large.
pub(crate) fn with_noise_floor_stop(
    mut result: FitResult,
    stopped_at_noise_floor: bool,
) -> Result<FitResult> {
    if stopped_at_noise_floor {
        result.stopped_at_noise_floor = true;
        result.boundary_diagnostics.push(
            "the outer line search stopped at the objective's numerical resolution (generic_ode \
             solver tolerance): the step it predicted could no longer be told apart from solver \
             error, so the fit is reported as converged although the gradient norm is above \
             gradient_tolerance"
                .into(),
        );
    }
    Ok(result)
}

pub(crate) fn is_step_acceptable_armijo(
    current_eval: &PopulationEvaluation,
    candidate_eval: &PopulationEvaluation,
    current_obj: f64,
    candidate_obj: f64,
    arm_threshold: f64,
) -> bool {
    if !candidate_obj.is_finite() {
        return false;
    }

    if current_eval.failures.is_empty() && candidate_eval.failures.is_empty() {
        return candidate_obj <= arm_threshold;
    }

    let current_set: std::collections::BTreeSet<_> =
        current_eval.subjects.iter().map(|s| &s.subject).collect();
    let cand_map: std::collections::BTreeMap<_, _> = candidate_eval
        .subjects
        .iter()
        .map(|s| (&s.subject, s.laplace_nll))
        .collect();

    for curr_subj in &current_set {
        if !cand_map.contains_key(curr_subj) {
            return false;
        }
    }

    let curr_common_obj: f64 = current_eval.subjects.iter().map(|s| s.laplace_nll).sum();
    let cand_common_obj: f64 = current_set.iter().map(|s| cand_map.get(s).unwrap()).sum();
    let reduction_target = arm_threshold - current_obj;

    cand_common_obj <= curr_common_obj + reduction_target
}

/// Shared damped-descent loop for both comparators below: they differ only in how a joint
/// direction is built from the current point and its joint gradient.
fn run_descent(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    method: (&str, &str),
    direction_of: impl Fn(
        &ExecutableModelPlan,
        &JointCoordinates,
        &JointCoordinates,
        &SegmentedPopulation,
        &SubjectModeCache,
        &PopulationEvaluation,
    ) -> Result<JointCoordinates>,
) -> Result<FitResult> {
    validate_eta_predictor_backend(policy)?;
    clear_closure_cache();
    let mut cache = SubjectModeCache::new();
    let mut mixture_cache = MixtureModeCache::new();

    // Omega's log-Cholesky block has eta_dimension * (eta_dimension + 1) / 2 free coordinates;
    // with fewer subjects than that, population covariance estimation is not well-posed (the
    // objective has an unbounded ascent direction shrinking some Cholesky diagonal to zero) and
    // fails downstream with an opaque numerical error instead of this explicit one.
    let omega_dimension = initial.omega_coordinate_dimension();
    if population.subjects.len() < omega_dimension {
        return Err(MantraError::Validation(format!(
            "Omega has {omega_dimension} free log-Cholesky coordinates (eta dimension {}) but the \
             population has only {} subjects; population Omega/residual estimation is not \
             well-posed with fewer subjects than Omega has free parameters",
            initial.eta_dimension(),
            population.subjects.len()
        )));
    }
    let mut model = initial.clone();
    let mut trace = Vec::new();
    let mut converged = false;
    let mut stopped_at_noise_floor = false;

    let mut permanently_excluded: std::collections::BTreeMap<
        mantra_types::SubjectId,
        mantra_engine::SubjectFailure,
    > = std::collections::BTreeMap::new();

    let mut active_population =
        if !policy.capture_subject_failures || policy.retry_captured_subjects {
            population.clone()
        } else {
            population.filter_subjects(|s| !permanently_excluded.contains_key(&s.subject))
        };

    let mut current_eval =
        evaluate_population_with_cache(&model, &active_population, policy, Some(&cache))?;
    let mut current = current_eval.objective_value()?;

    if !policy.retry_captured_subjects {
        for failure in &current_eval.failures {
            permanently_excluded.insert(failure.subject.clone(), failure.clone());
        }
    }

    if current_eval.evaluated_subjects < omega_dimension {
        return Err(MantraError::Numerical(format!(
            "only {} subjects successfully evaluated, but Omega estimation requires at least {omega_dimension} subjects",
            current_eval.evaluated_subjects
        )));
    }

    for iteration in 0..config.max_iterations {
        let coordinates = read_coordinates(&model)?;
        // Issue #138: when the predictor is on, also pull each subject's `d(eta_hat)/d(theta)`
        // sensitivity out of this same closure evaluation (no second solve), and record it as
        // the accepted base for this iteration's line-search trials below — `coordinates` here
        // *is* the last accepted point (either `initial` or last iteration's accepted candidate),
        // so this is exactly the "retain each subject's mode sensitivity at the accepted outer
        // point" the issue describes.
        let gradient = if policy.eta_predictor != EtaPredictorMode::Off {
            let (gradient, sensitivities) = full_gradient_with_sensitivities(
                &model,
                &active_population,
                policy,
                &coordinates,
                Some(&cache),
                Some(&mixture_cache),
            )?;
            record_sensitivity(
                sensitivities,
                coordinates.to_theta_order_vec(),
                coordinates.weights.len(),
                &mut cache,
                &mut mixture_cache,
            );
            gradient
        } else {
            full_gradient(
                &model,
                &active_population,
                policy,
                &coordinates,
                Some(&cache),
                Some(&mixture_cache),
            )?
        };
        let norm = joint_norm(&gradient);
        if norm < config.gradient_tolerance {
            converged = true;
            trace.push(FitIteration {
                evaluations: mantra_engine::eval_counts::take_delta(),
                iteration,
                objective: current,
                gradient_norm: norm,
                step: 0.0,
                ..Default::default()
            });
            break;
        }

        mantra_engine::eval_counts::bump_metric();
        let direction = direction_of(
            &model,
            &coordinates,
            &gradient,
            &active_population,
            &cache,
            &current_eval,
        )?;
        // Found while investigating issue #133: `run_descent` was the one production line search
        // still accepting any decrease at all, unlike `bfgs.rs`/`rbfgs.rs`'s Armijo-gated search.
        // Bringing it in line is a correct, theoretically-motivated hardening on its own (a large,
        // badly-scaled trial step can otherwise claim credit for a decrease far smaller than its
        // step size predicts) — measured against #133's own Tier 6 replicates, it left every
        // outcome unchanged (the accepted-but-barely-decreasing steps observed there came from
        // truly large absolute objective drops that already satisfy a c1=1e-4 Armijo bound, not
        // from marginal ones this guards against), so it is not itself a #133 fix; kept as a
        // correctness improvement in its own right, independent of that issue's resolution below.
        // Does not touch #114 (the `converged` flag's own false-positive/false-negative
        // criteria), which this change leaves exactly as before.
        //
        // `step_joint` computes `coordinates - alpha * direction` (an implicit-Newton-style
        // convention: `direction = M^{-1} gradient` from an SPD `M`, not the actual move applied),
        // so the move actually taken is `p = -direction` and the directional derivative to check
        // is `g^T p = -(g^T direction)`.
        let g_dot_p = -joint_dot(&gradient, &direction);
        let (direction, g_dot_p) = if g_dot_p >= 0.0 {
            // `direction_of` should always return a descent direction for an SPD-regularized
            // metric (`g^T M^{-1} g > 0`); this fallback is the same safety net `bfgs.rs` uses for
            // its own quasi-Newton direction, not an expected steady-state path here. The
            // fallback direction is `gradient` itself (not `-gradient`): `step_joint` will negate
            // it, giving the standard steepest-descent move `coordinates - alpha * gradient`.
            let fallback_dot = -joint_dot(&gradient, &gradient);
            (gradient.clone(), fallback_dot)
        } else {
            (direction, g_dot_p)
        };
        let c1 = 1e-4;
        let mut alpha = config.initial_step;
        let mut accepted = None;
        // Issue #254: see `NoiseFloorStop`.
        let mut noise_stop = NoiseFloorStop::new(&model, policy, current);

        for trial in 0..20 {
            if noise_stop.unresolvable(trial, alpha, g_dot_p) {
                break;
            }
            let mut candidate_coordinates = step_joint(&coordinates, &direction, alpha);
            canonicalize_fixed_coordinates(&model, &mut candidate_coordinates.fixed);
            // `AcceptedStep` only predicts the first (undamped) trial each outer iteration — the
            // one most likely to actually move the mode appreciably; backtracked trials fall back
            // to the plain last-accepted `eta_hat` seed, same as issue #118. `AcceptedStepAndLineSearch`
            // predicts every serial trial from the same accepted base (issue #138's "line-search
            // continuation" scope) — never from a rejected trial, since `target_theta` is always
            // computed relative to the accepted `coordinates`/`cache`'s recorded predictor state,
            // not to any prior trial in this loop.
            let predict_this_trial = match policy.eta_predictor {
                EtaPredictorMode::AcceptedStepAndLineSearch => true,
                EtaPredictorMode::AcceptedStep => trial == 0,
                EtaPredictorMode::Off => false,
            };
            let target_theta =
                predict_this_trial.then(|| candidate_coordinates.to_theta_order_vec());
            if let Ok(candidate) = apply_coordinates(&model, &candidate_coordinates) {
                mantra_engine::eval_counts::bump_trial();
                if let Ok(candidate_eval) = evaluate_population_with_predicted_seed(
                    &candidate,
                    &active_population,
                    policy,
                    Some(&cache),
                    target_theta.as_deref(),
                    Some(&mixture_cache),
                ) {
                    if let Ok(candidate_objective) = candidate_eval.objective_value() {
                        noise_stop.observe(candidate_objective);
                        let arm_threshold = current + c1 * alpha * g_dot_p;
                        if is_step_acceptable_armijo(
                            &current_eval,
                            &candidate_eval,
                            current,
                            candidate_objective,
                            arm_threshold,
                        ) {
                            accepted = Some((candidate, candidate_objective, candidate_eval));
                            break;
                        }
                    } else {
                        noise_stop.failed();
                    }
                } else {
                    noise_stop.failed();
                }
            } else {
                noise_stop.failed();
            }
            alpha *= 0.5;
        }

        trace.push(FitIteration {
            evaluations: mantra_engine::eval_counts::take_delta(),
            iteration,
            objective: current,
            gradient_norm: norm,
            step: if accepted.is_some() { alpha } else { 0.0 },
            ..Default::default()
        });

        if let Some((candidate, candidate_objective, candidate_eval)) = accepted {
            let current_common_obj: f64 = current_eval.subjects.iter().map(|s| s.laplace_nll).sum();
            let current_set: std::collections::BTreeSet<_> =
                current_eval.subjects.iter().map(|s| &s.subject).collect();
            let cand_common_obj: f64 = candidate_eval
                .subjects
                .iter()
                .filter(|s| current_set.contains(&s.subject))
                .map(|s| s.laplace_nll)
                .sum();
            let diff = current_common_obj - cand_common_obj;

            model = candidate;
            current = candidate_objective;
            cache.record_from_population(&candidate_eval);

            if !policy.retry_captured_subjects {
                for failure in &candidate_eval.failures {
                    permanently_excluded.insert(failure.subject.clone(), failure.clone());
                }
            }

            active_population =
                if !policy.capture_subject_failures || policy.retry_captured_subjects {
                    population.clone()
                } else {
                    population.filter_subjects(|s| !permanently_excluded.contains_key(&s.subject))
                };

            current_eval = candidate_eval;

            if diff <= config.objective_tolerance * (1.0 + current_common_obj.abs())
                && norm < config.gradient_tolerance * config.plateau_gradient_multiplier
            {
                converged = true;
                break;
            }
        } else {
            if noise_stop.engaged() {
                converged = true;
                stopped_at_noise_floor = true;
            }
            break;
        }
    }
    with_noise_floor_stop(
        finalize_result(
            method,
            model,
            population,
            policy,
            config,
            converged,
            trace,
            &permanently_excluded,
            Some(&cache),
            Some(&mixture_cache),
        )?,
        stopped_at_noise_floor,
    )
}

/// Ridge-regularizes a dense expected-information metric and solves for the natural-gradient
/// direction against `gradient` — shared by every dense (non-diagonal) block across
/// `fit_natural_gradient` and `fit_fisher`.
fn dense_natural_gradient_direction(
    mut metric: Vec<Vec<f64>>,
    gradient: &[f64],
    ridge: f64,
) -> Result<Vec<f64>> {
    for (i, row) in metric.iter_mut().enumerate() {
        row[i] += ridge * row[i].abs().max(1.0);
    }
    let lower = cholesky(&metric).map_err(|_| {
        MantraError::Numerical("regularized expected-information metric is not SPD".into())
    })?;
    solve_cholesky(&lower, gradient)
}

/// Jointly fits fixed effects, dense Omega, and residual-error scales with a block-diagonal
/// natural-gradient metric: the dense individual-expected-FIM-at-eta-zero block for fixed
/// effects (unchanged from the original fixed-effect-only slice), and a diagonal
/// observed-curvature block each for Omega (log-Cholesky chart) and residual scales
/// (log-positive chart). Cross-block curvature is approximated as zero.
pub fn fit_natural_gradient(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    mantra_engine::reject_occasion_level_random_effects(initial, "fit_natural_gradient")?;
    mantra_engine::reject_group_level_random_effects(initial, "fit_natural_gradient")?;
    // Issue #81 axis 3 phase 6: `omega_and_residual_diagonal_curvature`'s non-mixture branch
    // reads `evaluate_cached_closure`'s Hessian diagonal directly — the same phase-4a-verified
    // engine IFT closure `full_gradient`/`fit_rtr` already use, with no separate residual-binding
    // machinery of its own.
    mantra_engine::reject_non_subject_residual_effect_bindings(initial, "fit_natural_gradient")?;
    run_descent(
        initial,
        population,
        policy,
        config,
        (
            "damped_natural_gradient_product_manifold",
            "block_diagonal: individual_expected_fim_at_eta_zero (fixed effects, dense) + \
             diagonal observed curvature (Omega, log-Cholesky) + diagonal observed curvature \
             (residual, log-positive) + BHHH weight-block metric for a population_mixture plan \
             (issue #175); cross-block curvature approximated as zero",
        ),
        |model, coordinates, gradient, active_population, cache, evaluation| {
            let fixed_metric =
                fixed_effect_metric(model, active_population, policy, config, Some(evaluation))?;
            let fixed_direction = dense_natural_gradient_direction(
                fixed_metric,
                &gradient.fixed,
                config.metric_ridge,
            )?;
            let (omega_curvature, residual_curvature) = omega_and_residual_diagonal_curvature(
                model,
                active_population,
                policy,
                coordinates,
                Some(cache),
            )?;
            let omega_direction =
                diagonal_direction(&gradient.omega, &omega_curvature, config.metric_ridge);
            let residual_direction =
                diagonal_direction(&gradient.residual, &residual_curvature, config.metric_ridge);
            debug_assert!(
                gradient.pi.is_empty()
                    && gradient.rho.is_empty()
                    && gradient.sigma_group.is_empty(),
                "descent optimizers reject occasion/period/group blocks"
            );
            // Issue #175: `mixture_weight_bhhh_metric`'s own doc comment explains why this is the
            // documented treatment rather than a closed-form expected-information block.
            let weight_direction = if gradient.weights.is_empty() {
                Vec::new()
            } else {
                let weight_metric = mixture_weight_bhhh_metric(model, active_population, policy)?;
                dense_natural_gradient_direction(
                    weight_metric,
                    &gradient.weights,
                    config.metric_ridge,
                )?
            };
            Ok(JointCoordinates {
                fixed: fixed_direction,
                omega: omega_direction,
                pi: Vec::new(),
                rho: Vec::new(),
                sigma_group: Vec::new(),
                residual: residual_direction,
                weights: weight_direction,
            })
        },
    )
}

/// Euclidean steepest-descent comparator over the identical product-manifold chart: no metric
/// preconditioning in any block, just the joint gradient normalized by its own norm.
pub fn fit_euclidean(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    mantra_engine::reject_occasion_level_random_effects(initial, "fit_euclidean")?;
    mantra_engine::reject_group_level_random_effects(initial, "fit_euclidean")?;
    // Issue #81 axis 3 phase 6: `full_gradient` already carries a Subject-level residual-effect
    // binding's correct gradient (phase 4a's engine work), and this comparator consumes that
    // gradient directly with no separate curvature/metric machinery of its own — the exact
    // `d2f5671`-style guard-lift precedent for `population_mixture`'s weight block.
    mantra_engine::reject_non_subject_residual_effect_bindings(initial, "fit_euclidean")?;
    validate_fixed_effect_metric("fit_euclidean", config)?;
    run_descent(
        initial,
        population,
        policy,
        config,
        (
            "euclidean_steepest_descent_product_manifold",
            "identity in the product-manifold chart (log-fixed-effect x log-Cholesky-Omega x log-residual x mixture-weight simplex)",
        ),
        |_model, _coordinates, gradient, _active_population, _cache, _evaluation| {
            let scale = joint_norm(gradient).max(1.0);
            Ok(JointCoordinates {
                fixed: gradient.fixed.iter().map(|value| value / scale).collect(),
                omega: gradient.omega.iter().map(|value| value / scale).collect(),
                pi: gradient.pi.iter().map(|value| value / scale).collect(),
                rho: gradient.rho.iter().map(|value| value / scale).collect(),
                sigma_group: gradient
                    .sigma_group
                    .iter()
                    .map(|value| value / scale)
                    .collect(),
                residual: gradient
                    .residual
                    .iter()
                    .map(|value| value / scale)
                    .collect(),
                // Issue #175: `full_gradient` already populates `gradient.weights` from the
                // class-marginalized closure's weight block for a `population_mixture` plan (empty
                // otherwise); normalized identically to the other three blocks.
                weights: gradient
                    .weights
                    .iter()
                    .map(|value| value / scale)
                    .collect(),
            })
        },
    )
}

/// Comparator/ablation of `fit_natural_gradient` that is fully Fisher-preconditioned in every
/// block rather than only the fixed-effect one: the dense individual-expected-FIM-at-eta-zero
/// block for fixed effects (identical to `fit_natural_gradient`), and the dense linearized
/// (REML-style) expected-information block each for Omega (log-Cholesky chart) and
/// residual-error scales (log-positive chart) — replacing `fit_natural_gradient`'s diagonal
/// *observed*-curvature approximation for those two blocks with `mantra-information`'s
/// `expected_information_omega_log_cholesky`/`expected_information_residual_log_positive`.
/// Cross-block curvature is still approximated as zero, matching every other comparator here.
///
/// Callers should also pass a `RuntimePolicy` with `eta_optimizer: FisherScoring` to get genuine
/// Fisher-preconditioning end to end: the conditional-mode (EBE) solves nested inside every
/// objective/gradient evaluation this function performs otherwise stay on the damped-Newton
/// observed-Hessian path regardless of which of these two fitters is called.
pub fn fit_fisher(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    mantra_engine::reject_occasion_level_random_effects(initial, "fit_fisher")?;
    mantra_engine::reject_group_level_random_effects(initial, "fit_fisher")?;
    // Issue #81 axis 3 phase 6: `fixed_effect_metric`/`omega_expected_information_metric`/
    // `residual_expected_information_metric` all now resolve a Subject-level residual-effect
    // binding at each subject's own eta (`weighted_jacobian_decomposition`/
    // `subject_linearization`'s phase-6 fix in `mantra-information`) — this was a real,
    // independently-verified gap, not a mechanical guard-lift like the other three optimizers.
    mantra_engine::reject_non_subject_residual_effect_bindings(initial, "fit_fisher")?;
    run_descent(
        initial,
        population,
        policy,
        config,
        (
            "damped_natural_gradient_product_manifold_fisher",
            "block_diagonal: individual_expected_fim_at_eta_zero (fixed effects, dense) + \
             linearized expected information (Omega, log-Cholesky, dense) + linearized expected \
             information (residual, log-positive, dense) + BHHH weight-block metric for a \
             population_mixture plan (issue #175); cross-block curvature approximated as zero",
        ),
        |model, _coordinates, gradient, active_population, cache, evaluation| {
            let step = config.finite_difference_step;
            let fixed_metric =
                fixed_effect_metric(model, active_population, policy, config, Some(evaluation))?;
            let fixed_direction = dense_natural_gradient_direction(
                fixed_metric,
                &gradient.fixed,
                config.metric_ridge,
            )?;
            // Issue #175: for a `population_mixture` plan, `model.uses_monte_carlo_information()`
            // is already true, so both of these already dispatch to `monte_carlo_metric`'s own
            // mixture-aware branch — no new code needed for the fixed/omega/residual blocks.
            let omega_metric = omega_expected_information_metric(
                model,
                active_population,
                policy,
                step,
                Some(cache),
            )?;
            let omega_direction = dense_natural_gradient_direction(
                omega_metric,
                &gradient.omega,
                config.metric_ridge,
            )?;
            let residual_metric = residual_expected_information_metric(
                model,
                active_population,
                policy,
                step,
                Some(cache),
            )?;
            let residual_direction = dense_natural_gradient_direction(
                residual_metric,
                &gradient.residual,
                config.metric_ridge,
            )?;
            debug_assert!(
                gradient.pi.is_empty()
                    && gradient.rho.is_empty()
                    && gradient.sigma_group.is_empty(),
                "descent optimizers reject occasion/period/group blocks"
            );
            let weight_direction = if gradient.weights.is_empty() {
                Vec::new()
            } else {
                let weight_metric = mixture_weight_bhhh_metric(model, active_population, policy)?;
                dense_natural_gradient_direction(
                    weight_metric,
                    &gradient.weights,
                    config.metric_ridge,
                )?
            };
            Ok(JointCoordinates {
                fixed: fixed_direction,
                omega: omega_direction,
                pi: Vec::new(),
                rho: Vec::new(),
                sigma_group: Vec::new(),
                residual: residual_direction,
                weights: weight_direction,
            })
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, EventKind, EventRecord};
    use mantra_model::{
        load_model_package, AdministrationRoute, GenericOdeDosing, ObservationLikelihood,
        StructuralComponent,
    };
    use mantra_types::SubjectId;

    /// Issue #52: fitting has no Π coordinates, so an occasion-level block is rejected explicitly
    /// by every optimizer, including when an optimizer is called directly.
    #[test]
    fn fitting_rejects_occasion_level_random_effects() {
        let initial = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov.events.json"
        ))
        .unwrap()
        .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        let policy = RuntimePolicy::default();
        let config = FitConfig::default();
        let is_rejection = |error: MantraError| matches!(&error, MantraError::Unsupported(message) if message.contains("issue #52"));
        for optimizer in [
            OptimizerKind::NaturalGradient,
            OptimizerKind::Fisher,
            OptimizerKind::Euclidean,
            OptimizerKind::Bfgs,
            OptimizerKind::Lbfgs,
            OptimizerKind::Rbfgs,
            OptimizerKind::Rtr,
            OptimizerKind::JointSimultaneous,
        ] {
            let error =
                fit_with_optimizer(optimizer, &initial, &population, &policy, &config).unwrap_err();
            assert!(
                matches!(&error, MantraError::Unsupported(m) if m.starts_with("fit_with_optimizer")),
                "{optimizer:?}: {error}"
            );
        }
        assert!(is_rejection(
            fit_euclidean(&initial, &population, &policy, &config).unwrap_err()
        ));
    }

    /// Builds `perturbed_initial_model()` with ETA_CL's own variance held at its declared
    /// (already-correct, `0.02`) value — a genuine held-nonzero declaration, since
    /// `perturbed_initial_model`'s Omega already has zero CL/V cross-covariance.
    fn perturbed_initial_model_with_held_eta_cl() -> ExecutableModelPlan {
        let initial = perturbed_initial_model();
        let block_id = initial.model.random_effects[0].id.clone();
        let eta_cl_id = initial.model.random_effects[0].effects[0].clone();
        let request = mantra_model::held::HeldParameterRequest::new(vec![
            mantra_model::held::HeldTarget::RandomEffectGroup {
                block: block_id,
                effects: vec![eta_cl_id],
            },
        ]);
        let held = mantra_model::held::resolve_held_parameters(&initial.model, &request).unwrap();
        initial.with_held_parameters(&held).unwrap()
    }

    /// Issues #199/#210: every `OptimizerKind`, including `JointSimultaneous`, must reach a
    /// held-nonzero Omega declaration end to end through the exact population closure: the held
    /// cell stays byte-identical to its declared value at the fitted result, and the free
    /// parameters (CL, V, which start perturbed) still converge materially closer to the
    /// generative truth. A plausible wrong implementation that silently misaligned the closure's
    /// reduced theta-space output (rather than genuinely restricting to it) would either panic on
    /// a dimension mismatch or move the held cell away from its declared value; neither happens
    /// here. Note `JointSimultaneous`'s production config fixes `LogDetCurvature::Secant`, so this
    /// loop only exercises `subject_half_logdet_and_gradient_at`'s free-coordinate path — the
    /// `LogDetCurvature::Exact` (Hessian/jet) path is covered separately in
    /// `joint_simultaneous::tests`.
    #[test]
    fn holding_a_nonzero_omega_group_converges_free_parameters_on_every_supported_optimizer() {
        let initial = perturbed_initial_model_with_held_eta_cl();
        let held_variance = initial.model.random_effects[0].covariance[0][0];
        let population = truth_population();
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 40,
            ..FitConfig::default()
        };
        let perturbed_cl = initial
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "CL")
            .unwrap()
            .value;
        let perturbed_v = initial
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "V")
            .unwrap()
            .value;

        for optimizer in [
            OptimizerKind::NaturalGradient,
            OptimizerKind::Fisher,
            OptimizerKind::Euclidean,
            OptimizerKind::Bfgs,
            OptimizerKind::Lbfgs,
            OptimizerKind::Rbfgs,
            OptimizerKind::Rtr,
            OptimizerKind::JointSimultaneous,
        ] {
            let result = fit_with_optimizer(optimizer, &initial, &population, &policy, &config)
                .unwrap_or_else(|error| {
                    panic!(
                        "optimizer {optimizer:?} must accept a held-nonzero declaration: {error}"
                    )
                });

            let omega = &result.model.random_effects[0].covariance;
            assert_eq!(
                omega[0][0], held_variance,
                "optimizer {optimizer:?} must leave the held ETA_CL variance byte-identical"
            );
            assert_eq!(
                omega[0][1], 0.0,
                "optimizer {optimizer:?} must leave the held cross-covariance byte-identical"
            );
            assert_eq!(
                omega[1][0], 0.0,
                "optimizer {optimizer:?} must leave the held cross-covariance byte-identical"
            );

            let fitted_cl = result
                .model
                .parameters
                .iter()
                .find(|p| p.id.0 == "CL")
                .unwrap()
                .value;
            let fitted_v = result
                .model
                .parameters
                .iter()
                .find(|p| p.id.0 == "V")
                .unwrap()
                .value;
            assert!(
                (fitted_cl - TRUTH_CL).abs() < (perturbed_cl - TRUTH_CL).abs(),
                "optimizer {optimizer:?}: fitted CL {fitted_cl} must move closer to truth {TRUTH_CL} than the perturbed start {perturbed_cl}"
            );
            assert!(
                (fitted_v - TRUTH_V).abs() < (perturbed_v - TRUTH_V).abs(),
                "optimizer {optimizer:?}: fitted V {fitted_v} must move closer to truth {TRUTH_V} than the perturbed start {perturbed_v}"
            );
        }
    }

    /// Issue #210 narrowed `JointSimultaneous`'s held-parameter guard from "reject any held
    /// declaration" to "reject only a held-zero Omega group" — the same population-fitting-wide
    /// boundary every optimizer shares (the deterministic-boundary engine support is
    /// one-compartment-kernel-only). This must still fail, with the held-zero message, not the
    /// old blanket `reject_any_held` "issue #199" message.
    #[test]
    fn joint_simultaneous_still_rejects_a_held_zero_omega_group() {
        let mut initial = perturbed_initial_model();
        initial.model.random_effects[0].covariance[0][0] = 0.0;
        let block_id = initial.model.random_effects[0].id.clone();
        let eta_cl_id = initial.model.random_effects[0].effects[0].clone();
        let request = mantra_model::held::HeldParameterRequest::new(vec![
            mantra_model::held::HeldTarget::RandomEffectGroup {
                block: block_id,
                effects: vec![eta_cl_id],
            },
        ]);
        let held = mantra_model::held::resolve_held_parameters(&initial.model, &request).unwrap();
        let initial = initial.with_held_parameters(&held).unwrap();

        let population = truth_population();
        let policy = RuntimePolicy::default();
        let config = FitConfig::default();
        let error = fit_with_optimizer(
            OptimizerKind::JointSimultaneous,
            &initial,
            &population,
            &policy,
            &config,
        )
        .unwrap_err();
        assert!(
            matches!(&error, MantraError::Unsupported(message) if message.contains("held-zero (deterministic) Omega group")),
            "JointSimultaneous must reject a held-zero Omega group cleanly: {error}"
        );
    }

    /// Issue #199's own headline example: hold a *structural* parameter (CL) at its declared
    /// value while V and the residual/Omega blocks fit around it — the primary motivating use
    /// case ("fix KA while fitting CL/V/IIV covariance/residual error"), as opposed to the
    /// previous test's Omega-group case. Uses the default `Rtr` optimizer.
    #[test]
    #[ignore = "heavy: run with just check-heavy"]
    fn holding_a_structural_parameter_converges_the_remaining_free_parameters() {
        let initial = perturbed_initial_model();
        let cl_id = initial
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "CL")
            .unwrap()
            .id
            .clone();
        let held_cl_value = initial
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "CL")
            .unwrap()
            .value;
        let request = mantra_model::held::HeldParameterRequest::new(vec![
            mantra_model::held::HeldTarget::Parameter { id: cl_id },
        ]);
        let held = mantra_model::held::resolve_held_parameters(&initial.model, &request).unwrap();
        let initial = initial.with_held_parameters(&held).unwrap();

        let population = truth_population();
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 40,
            ..FitConfig::default()
        };
        let perturbed_v = initial
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "V")
            .unwrap()
            .value;

        let result =
            fit_with_optimizer(OptimizerKind::Rtr, &initial, &population, &policy, &config)
                .unwrap();

        let fitted_cl = result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "CL")
            .unwrap()
            .value;
        assert_eq!(
            fitted_cl, held_cl_value,
            "held CL must stay byte-identical to its declared value throughout the fit"
        );
        let fitted_v = result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "V")
            .unwrap()
            .value;
        assert!(
            (fitted_v - TRUTH_V).abs() < (perturbed_v - TRUTH_V).abs(),
            "fitted V {fitted_v} must move closer to truth {TRUTH_V} than the perturbed start {perturbed_v} while CL stays held"
        );
    }

    /// A two-eta (ETA_CL, ETA_V) IV-bolus one-compartment model, built the same way
    /// `mantra-information`'s tests build one: drop the oral/absorption pieces off the shared
    /// v1alpha1 fixture, then overwrite CL/V/Omega/residual to the requested values.
    fn iv_model(cl: f64, v: f64, omega: [[f64; 2]; 2], sigma_add: f64) -> ExecutableModelPlan {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.v1alpha1.json");
        let mut package = load_model_package(bytes).unwrap().package;
        package
            .scientific_model
            .parameters
            .retain(|parameter| parameter.id.0 != "Ka");
        package
            .scientific_model
            .individual_parameters
            .retain(|parameter| parameter.id.0 != "Ka_i");
        package.scientific_model.random_effects[0].effects.pop();
        package.scientific_model.random_effects[0].covariance =
            omega.iter().map(|row| row.to_vec()).collect();
        let StructuralComponent::OneCompartmentLinear {
            administration,
            absorption_rate,
            ..
        } = &mut package.scientific_model.components[0]
        else {
            unreachable!()
        };
        *administration = Some(AdministrationRoute::IvBolus);
        *absorption_rate = None;
        package
            .scientific_model
            .parameters
            .iter_mut()
            .find(|parameter| parameter.id.0 == "CL")
            .unwrap()
            .value = cl;
        package
            .scientific_model
            .parameters
            .iter_mut()
            .find(|parameter| parameter.id.0 == "V")
            .unwrap()
            .value = v;
        package
            .scientific_model
            .parameters
            .retain(|parameter| parameter.id.0 != "SIGMA_PROP");
        package
            .scientific_model
            .parameters
            .iter_mut()
            .find(|parameter| parameter.id.0 == "SIGMA_ADD")
            .unwrap()
            .value = sigma_add;
        package.scientific_model.endpoints[0].likelihood = ObservationLikelihood::AdditiveNormal {
            sigma_add: SemanticId("SIGMA_ADD".into()),
        };
        package.compile().unwrap()
    }

    /// Deterministic multi-subject IV-bolus data generated directly from the closed-form
    /// one-compartment solution at known per-subject etas plus a fixed (non-random) additive
    /// perturbation, so the residual scale is genuinely identifiable from the data rather than
    /// driven to a degenerate near-zero optimum by noiseless observations.
    fn synthetic_population(
        cl: f64,
        v: f64,
        etas: &[(f64, f64)],
        sigma_add: f64,
        noise_units: &[f64],
    ) -> mantra_data::SegmentedPopulation {
        let dose = 100.0;
        let times = [0.5, 1.0, 2.0, 4.0, 8.0];
        let mut records = Vec::new();
        let mut source_row = 0;
        for (subject_index, (eta_cl, eta_v)) in etas.iter().enumerate() {
            let subject = SubjectId(format!("subject-{subject_index:02}"));
            records.push(EventRecord {
                endpoint: None,
                subject: subject.clone(),
                time: 0.0,
                order: Some(0),
                source_row,
                event: EventKind::BolusDose { amount: dose },
            });
            source_row += 1;
            let cl_i = cl * eta_cl.exp();
            let v_i = v * eta_v.exp();
            let k = cl_i / v_i;
            for (time_index, time) in times.iter().enumerate() {
                let prediction = dose / v_i * (-k * time).exp();
                let noise =
                    noise_units[(subject_index * times.len() + time_index) % noise_units.len()];
                records.push(EventRecord {
                    endpoint: None,
                    subject: subject.clone(),
                    time: *time,
                    order: None,
                    source_row,
                    event: EventKind::Observation {
                        value: prediction + sigma_add * noise,
                    },
                });
                source_row += 1;
            }
        }
        compile_events(&records).unwrap()
    }

    const ETAS: [(f64, f64); 6] = [
        (-0.20, 0.10),
        (-0.10, -0.10),
        (0.00, 0.15),
        (0.05, -0.05),
        (0.15, 0.05),
        (0.20, -0.15),
    ];
    const NOISE_UNITS: [f64; 5] = [-0.6, 0.3, 0.5, -0.3, 0.2];
    const TRUTH_CL: f64 = 4.0;
    const TRUTH_V: f64 = 20.0;
    const TRUTH_OMEGA: [[f64; 2]; 2] = [[0.05, 0.01], [0.01, 0.04]];
    const TRUTH_SIGMA_ADD: f64 = 0.1;

    fn truth_population() -> mantra_data::SegmentedPopulation {
        synthetic_population(TRUTH_CL, TRUTH_V, &ETAS, TRUTH_SIGMA_ADD, &NOISE_UNITS)
    }

    fn perturbed_initial_model() -> ExecutableModelPlan {
        iv_model(3.2, 24.0, [[0.02, 0.0], [0.0, 0.02]], 0.4)
    }

    #[test]
    fn fitting_a_dense_omega_from_fewer_subjects_than_free_parameters_is_an_explicit_error() {
        // A 2-eta Omega has 3 free log-Cholesky coordinates; one subject cannot identify them.
        let population =
            synthetic_population(TRUTH_CL, TRUTH_V, &ETAS[..1], TRUTH_SIGMA_ADD, &NOISE_UNITS);
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy::default();
        let config = FitConfig::default();
        let error = fit_natural_gradient(&initial, &population, &policy, &config).unwrap_err();
        assert!(error.to_string().contains("not well-posed"));
        let error = fit_euclidean(&initial, &population, &policy, &config).unwrap_err();
        assert!(error.to_string().contains("not well-posed"));
    }

    #[test]
    fn joint_fit_recovers_fixed_effects_omega_and_residual_towards_truth() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        };
        let result = fit_natural_gradient(&initial, &population, &policy, &config).unwrap();

        let fitted_cl = result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "CL")
            .unwrap()
            .value;
        let fitted_v = result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "V")
            .unwrap()
            .value;
        let fitted_sigma_add = result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "SIGMA_ADD")
            .unwrap()
            .value;
        let fitted_omega = &result.model.random_effects[0].covariance;

        // A plausible wrong implementation that never touches Omega/residual (the original
        // fixed-effect-only slice) would leave these exactly at their perturbed initial
        // values; recovering fixed effects alone is not sufficient evidence this test passes.
        //
        // Omega/residual are checked for material movement away from their perturbed initial
        // values rather than movement towards the generative truth: running this fitter to
        // convergence (well past this 60-iteration budget, on both this exact-derivative engine
        // and, independently, the prior finite-difference-based conditional-mode engine) shows
        // `fit_natural_gradient` settles at one stable fixed point on this fixture with smaller
        // Omega/SIGMA_ADD than the generative truth — a real, reproducible property of this
        // dataset/optimizer combination (a downward-biased variance-component estimate is a
        // known possibility for a Laplace/FOCE objective fit to a small population), not
        // something introduced by exact conditional-mode derivatives; both engines converge to
        // the same fixed point to within floating-point-level agreement. CL/V do reliably
        // converge close to the generative truth on this fixture, so those two checks keep the
        // stronger "moved towards truth" form.
        assert!(
            (fitted_cl - TRUTH_CL).abs() < (3.2_f64 - TRUTH_CL).abs(),
            "CL {fitted_cl} did not move towards truth {TRUTH_CL} from 3.2"
        );
        assert!(
            (fitted_v - TRUTH_V).abs() < (24.0_f64 - TRUTH_V).abs(),
            "V {fitted_v} did not move towards truth {TRUTH_V} from 24.0"
        );
        assert!(
            (fitted_omega[0][0] - 0.02_f64).abs() > 0.001,
            "Omega[0][0] {} did not move materially from its perturbed initial value 0.02",
            fitted_omega[0][0]
        );
        assert!(
            (fitted_omega[1][1] - 0.02_f64).abs() > 0.001,
            "Omega[1][1] {} did not move materially from its perturbed initial value 0.02",
            fitted_omega[1][1]
        );
        assert!(
            (fitted_sigma_add - 0.4_f64).abs() > 0.1,
            "SIGMA_ADD {fitted_sigma_add} did not move materially from its perturbed initial value 0.4"
        );

        assert!(result.uncertainty.is_none());
    }

    /// Regression coverage for issue #114: `run_descent`'s (and `bfgs.rs`'s/`rbfgs.rs`'s)
    /// objective-plateau stopping check used to set `converged = true` from a tiny accepted-step
    /// objective decrease alone, with no requirement that the gradient actually be small — an
    /// Armijo-backtracked tiny step can satisfy the plateau bound while the true gradient remains
    /// large in a poorly-preconditioned direction (measured on an external fixture at gradient
    /// norm ~23 against a `gradient_tolerance` of 1e-5). Reproduce the mechanism by forcing heavy
    /// backtracking (an oversized `initial_step`) against a materially wrong starting point, and
    /// independently recompute the gradient at whatever point is reported converged — via
    /// `full_gradient` on a freshly reconstructed model, not `run_descent`'s own trace bookkeeping
    /// — so the check can't be fooled by internal state the fix itself also touches.
    #[test]
    fn objective_plateau_convergence_requires_a_bounded_gradient() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy::default();
        // Chosen empirically: on the code path *without* this fix's gradient gate, this exact
        // config reproduces the mechanism directly — `converged: true` after 4 iterations with an
        // independently recomputed gradient norm of ~28.9, closely matching Tier 0's originally
        // measured false positive (gradient norm ~23 against the same default `gradient_tolerance`
        // of 1e-5). Confirmed by temporarily reverting the gate in `run_descent` and re-running
        // this test: it fails (the assertion below trips) without the fix, and passes with it.
        let config = FitConfig {
            max_iterations: 5,
            initial_step: 100.0,
            objective_tolerance: 1e-2,
            ..FitConfig::default()
        };

        let result = fit_natural_gradient(&initial, &population, &policy, &config).unwrap();
        let true_norm = independently_recomputed_gradient_norm(&result, &population, &policy);

        if result.converged {
            assert!(
                true_norm < config.gradient_tolerance * config.plateau_gradient_multiplier,
                "converged=true but independently recomputed gradient norm {true_norm} exceeds \
                 the plateau safety bound (issue #114 false-positive regression)"
            );
        }
    }

    /// Same #114 invariant as `objective_plateau_convergence_requires_a_bounded_gradient`, checked
    /// against the two affected code paths whose `gradient_tolerance` check is in the same
    /// (Euclidean) units as `full_gradient`/`joint_norm`'s independent oracle: `run_descent`
    /// (`NaturalGradient`) and `bfgs.rs` (`Bfgs`) both compare a plain `l2_norm`/`joint_norm`
    /// against `config.gradient_tolerance`, so this test's oracle is a fair, apples-to-apples
    /// check for them. `rbfgs.rs` (`Rbfgs`) is fixed identically (same `plateau_gradient_multiplier`
    /// gate, same field), but is deliberately **not** included in this loop: its own
    /// `gradient_tolerance` comparison is against a Riemannian (metric-weighted) norm
    /// (`riemannian_norm`), not a Euclidean one, so comparing it against this test's Euclidean
    /// oracle would produce a false alarm (confirmed while tuning this test: a case existed where
    /// `Rbfgs` legitimately converged with a Riemannian norm under its bound while the Euclidean
    /// `joint_norm` at that same point was ~7 — a real, expected consequence of the metric, not a
    /// defect) rather than a real one.
    #[test]
    fn plateau_gate_holds_across_natural_gradient_and_bfgs_code_paths() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy::default();

        // Each config was chosen (with this fix's gradient gate temporarily reverted, per
        // optimizer) to reproduce a genuine false positive on that optimizer's own code path —
        // `converged: true` with a large independently-recomputed gradient norm.
        let configs: [(OptimizerKind, FitConfig); 2] = [
            (
                OptimizerKind::NaturalGradient,
                FitConfig {
                    max_iterations: 5,
                    initial_step: 100.0,
                    objective_tolerance: 1e-2,
                    ..FitConfig::default()
                },
            ),
            (
                OptimizerKind::Bfgs,
                FitConfig {
                    max_iterations: 8,
                    initial_step: 100.0,
                    objective_tolerance: 1e-1,
                    ..FitConfig::default()
                },
            ),
        ];

        for (optimizer, config) in configs {
            let result =
                fit_with_optimizer(optimizer, &initial, &population, &policy, &config).unwrap();
            let true_norm = independently_recomputed_gradient_norm(&result, &population, &policy);

            if result.converged {
                assert!(
                    true_norm < config.gradient_tolerance * config.plateau_gradient_multiplier,
                    "{optimizer:?}: converged=true but independently recomputed gradient norm \
                     {true_norm} exceeds the plateau safety bound (issue #114 false-positive \
                     regression)"
                );
            }
        }
    }

    /// Rebuilds an `iv_model` at a `FitResult`'s fitted CL/V/Omega/SIGMA_ADD and computes the
    /// exact population gradient there from scratch, independent of whatever gradient value the
    /// optimizer itself last recorded internally.
    fn independently_recomputed_gradient_norm(
        result: &FitResult,
        population: &mantra_data::SegmentedPopulation,
        policy: &RuntimePolicy,
    ) -> f64 {
        let fitted_cl = result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "CL")
            .unwrap()
            .value;
        let fitted_v = result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "V")
            .unwrap()
            .value;
        let fitted_sigma_add = result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "SIGMA_ADD")
            .unwrap()
            .value;
        let cov = &result.model.random_effects[0].covariance;
        let reconstructed = iv_model(
            fitted_cl,
            fitted_v,
            [[cov[0][0], cov[0][1]], [cov[1][0], cov[1][1]]],
            fitted_sigma_add,
        );
        let coordinates = read_coordinates(&reconstructed).unwrap();
        let true_gradient =
            full_gradient(&reconstructed, population, policy, &coordinates, None, None).unwrap();
        joint_norm(&true_gradient)
    }

    /// Issue #138's decision-gate evidence: the predictor only *proposes* a conditional-mode
    /// starting point, so `fit_natural_gradient` (via `run_descent`) with the predictor on must
    /// converge to the same stationary point as with it off — same fixed/Omega/residual
    /// estimates, same objective — not merely "close," since both runs use the identical exact
    /// stationarity/curvature convergence test and share no randomness. A predictor bug that
    /// corrupts the accepted-point sensitivity, the `[fixed;omega;residual]` vs.
    /// `[fixed;residual;omega]` reordering, or the non-finite-rejection fallback would plausibly
    /// still "converge" to a nearby but measurably different point, so this compares tightly, not
    /// just qualitatively.
    #[test]
    fn predictor_corrector_line_search_continuation_matches_baseline_fit() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let config = FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        };

        let baseline_policy = RuntimePolicy::default();
        let baseline =
            fit_natural_gradient(&initial, &population, &baseline_policy, &config).unwrap();

        let predictor_policy = RuntimePolicy {
            eta_predictor: mantra_model::EtaPredictorMode::AcceptedStepAndLineSearch,
            ..RuntimePolicy::default()
        };
        let predicted =
            fit_natural_gradient(&initial, &population, &predictor_policy, &config).unwrap();

        assert!(
            (baseline.objective - predicted.objective).abs() < 1e-6,
            "baseline objective {} vs predictor-corrector objective {} disagree",
            baseline.objective,
            predicted.objective
        );
        for parameter in ["CL", "V", "SIGMA_ADD"] {
            let baseline_value = baseline
                .model
                .parameters
                .iter()
                .find(|p| p.id.0 == parameter)
                .unwrap()
                .value;
            let predicted_value = predicted
                .model
                .parameters
                .iter()
                .find(|p| p.id.0 == parameter)
                .unwrap()
                .value;
            assert!(
                (baseline_value - predicted_value).abs() < 1e-6,
                "{parameter}: baseline {baseline_value} vs predictor-corrector {predicted_value} disagree"
            );
        }
        for (baseline_row, predicted_row) in baseline.model.random_effects[0]
            .covariance
            .iter()
            .zip(&predicted.model.random_effects[0].covariance)
        {
            for (b, p) in baseline_row.iter().zip(predicted_row) {
                assert!((b - p).abs() < 1e-6, "Omega entry {b} vs {p} disagree");
            }
        }
    }

    /// Same comparison as above but for `AcceptedStep` (predicts only the first/undamped trial
    /// each outer iteration) — the cheaper of the two predictor modes must be just as exact.
    #[test]
    fn predictor_corrector_accepted_step_only_matches_baseline_fit() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let config = FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        };

        let baseline =
            fit_natural_gradient(&initial, &population, &RuntimePolicy::default(), &config)
                .unwrap();

        let predictor_policy = RuntimePolicy {
            eta_predictor: mantra_model::EtaPredictorMode::AcceptedStep,
            ..RuntimePolicy::default()
        };
        let predicted =
            fit_natural_gradient(&initial, &population, &predictor_policy, &config).unwrap();

        assert!(
            (baseline.objective - predicted.objective).abs() < 1e-6,
            "baseline objective {} vs predictor-corrector objective {} disagree",
            baseline.objective,
            predicted.objective
        );
    }

    fn generic_ode_fixture() -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
        let model = mantra_model::load_model_package(include_bytes!(
            "../../../fixtures/two_compartment_iv_bolus.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/two_compartment_iv_bolus.events.json"
        ))
        .unwrap()
        .document;
        (
            model,
            mantra_data::compile_event_document(&document).unwrap(),
        )
    }

    /// Issue #251: a tolerance the integrator cannot honour is an explicit error at the fit entry
    /// point, before any solve, not a quietly wrong fit.
    #[test]
    fn fit_rejects_an_invalid_generic_ode_tolerance() {
        let mut policy = RuntimePolicy::default();
        policy.generic_ode_solver.tolerances.rtol = 0.0;
        let error = fit_with_optimizer(
            OptimizerKind::Lbfgs,
            &perturbed_initial_model(),
            &truth_population(),
            &policy,
            &FitConfig::default(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("rtol"), "{error}");
    }

    /// Issue #254: the outer line search's noise-floor stop. The floor is `10 x rtol x max(1,
    /// |objective|)` on `generic_ode` and exactly zero elsewhere; the stop engages only after the
    /// first trial, only while every trial was a resolved evaluation, and only when the predicted
    /// decrease is below the floor. Fails under: a stop that fires on a resolvable decrease
    /// (the control), that also engages on an analytical kernel, that skips the first trial, or
    /// that swallows an errored trial as if it were noise.
    #[test]
    fn noise_floor_stop_engages_only_below_the_floor_after_resolved_trials() {
        let (ode, _) = generic_ode_fixture();
        let analytical = perturbed_initial_model();
        let policy = RuntimePolicy::default();
        let rtol = policy.generic_ode_solver.tolerances.rtol;

        let floor = NoiseFloorStop::new(&ode, &policy, -59.5).floor;
        assert!((floor - 10.0 * rtol * 59.5).abs() < 1e-18, "floor {floor}");
        assert_eq!(NoiseFloorStop::new(&analytical, &policy, -59.5).floor, 0.0);

        // The decrease Armijo predicts at this alpha is 4x the floor: still resolvable.
        let g_dot_p = -4.0 * floor / 0.5;
        let mut stop = NoiseFloorStop::new(&ode, &policy, -59.5);
        assert!(!stop.unresolvable(1, 0.5, g_dot_p), "resolvable decrease");
        // Halved four times it is half the floor: unresolvable, from the second trial on only.
        assert!(
            !stop.unresolvable(0, 0.0625, g_dot_p),
            "first trial is always evaluated"
        );
        assert!(stop.unresolvable(4, 0.0625, g_dot_p));
        assert!(stop.engaged());

        let mut errored = NoiseFloorStop::new(&ode, &policy, -59.5);
        errored.failed();
        assert!(
            !errored.unresolvable(4, 0.0625, g_dot_p),
            "an errored trial is not noise"
        );
        assert!(!errored.engaged());
        let mut non_finite = NoiseFloorStop::new(&ode, &policy, -59.5);
        non_finite.observe(f64::NAN);
        assert!(!non_finite.unresolvable(4, 0.0625, g_dot_p));

        let mut exact = NoiseFloorStop::new(&analytical, &policy, -59.5);
        assert!(
            !exact.unresolvable(20, 1e-12, g_dot_p),
            "no floor off generic_ode"
        );
        assert!(!exact.engaged());
    }

    /// Issue #253: `Auto` resolves to the adjoint exactly where it was measured faster and is
    /// supported, and an explicit choice is never overridden. Each negative row is a wrong
    /// implementation this must fail under: always-adjoint breaks `rtr` (3.5-4x slower) and the
    /// analytical kernels (not bitwise unchanged), always-closure never delivers the speedup.
    #[test]
    fn auto_gradient_backend_resolves_to_the_adjoint_only_where_it_is_faster() {
        use mantra_model::{EtaPredictorMode, LaplaceGradientBackend as B};
        let (ode, _) = generic_ode_fixture();
        let analytical = perturbed_initial_model();
        let auto = RuntimePolicy::default();
        assert_eq!(auto.laplace_gradient_backend, B::Auto);

        for kind in [
            OptimizerKind::Bfgs,
            OptimizerKind::Lbfgs,
            OptimizerKind::Rbfgs,
        ] {
            assert_eq!(
                resolve_gradient_backend(&ode, kind, &auto),
                B::ImplicitAdjoint,
                "{kind:?} on generic_ode"
            );
            assert_eq!(
                resolve_gradient_backend(&analytical, kind, &auto),
                B::FullImplicitClosure,
                "{kind:?} on an analytical kernel"
            );
        }
        for kind in [
            OptimizerKind::Rtr,
            OptimizerKind::NaturalGradient,
            OptimizerKind::Fisher,
            OptimizerKind::Euclidean,
            OptimizerKind::JointSimultaneous,
        ] {
            assert_eq!(
                resolve_gradient_backend(&ode, kind, &auto),
                B::FullImplicitClosure,
                "{kind:?} on generic_ode"
            );
        }
        let predictor = RuntimePolicy {
            eta_predictor: EtaPredictorMode::AcceptedStep,
            ..RuntimePolicy::default()
        };
        assert_eq!(
            resolve_gradient_backend(&ode, OptimizerKind::Lbfgs, &predictor),
            B::FullImplicitClosure,
            "the predictor needs d(eta_hat)/d(theta), which the adjoint never forms"
        );
        for explicit in [B::FullImplicitClosure, B::ImplicitAdjoint] {
            let policy = RuntimePolicy {
                laplace_gradient_backend: explicit,
                ..RuntimePolicy::default()
            };
            for kind in [OptimizerKind::Lbfgs, OptimizerKind::Rtr] {
                assert_eq!(resolve_gradient_backend(&ode, kind, &policy), explicit);
                assert_eq!(
                    resolve_gradient_backend(&analytical, kind, &policy),
                    explicit
                );
            }
        }
    }

    /// Issue #253, end to end: the backend a default fit actually ran with is reported in the
    /// result, and it matches the resolution table (adjoint for `lbfgs` on `generic_ode`, closure
    /// for `rtr` and for an analytical model).
    #[test]
    fn fit_result_reports_the_resolved_gradient_backend() {
        use mantra_model::LaplaceGradientBackend as B;
        let (ode, ode_population) = generic_ode_fixture();
        let config = FitConfig {
            max_iterations: 2,
            ..FitConfig::default()
        };
        let policy = RuntimePolicy::default();
        let backend = |plan: &ExecutableModelPlan, population, kind| {
            fit_with_optimizer(kind, plan, population, &policy, &config)
                .unwrap()
                .laplace_gradient_backend
        };
        assert_eq!(
            backend(&ode, &ode_population, OptimizerKind::Lbfgs),
            Some(B::ImplicitAdjoint)
        );
        assert_eq!(
            backend(&ode, &ode_population, OptimizerKind::Rtr),
            Some(B::FullImplicitClosure)
        );
        assert_eq!(
            backend(
                &perturbed_initial_model(),
                &truth_population(),
                OptimizerKind::Lbfgs
            ),
            Some(B::FullImplicitClosure)
        );
    }

    /// Issue #138's "no silent shortcuts" safeguard: `ImplicitAdjoint` never forms
    /// `d(eta_hat)/d(theta)`, so combining it with a non-`Off` predictor must be an explicit
    /// error, not a quiet no-op.
    #[test]
    fn eta_predictor_with_implicit_adjoint_backend_is_an_explicit_error() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy {
            eta_predictor: mantra_model::EtaPredictorMode::AcceptedStep,
            laplace_gradient_backend: mantra_model::LaplaceGradientBackend::ImplicitAdjoint,
            ..RuntimePolicy::default()
        };
        let config = FitConfig::default();
        let error = fit_natural_gradient(&initial, &population, &policy, &config).unwrap_err();
        assert!(error.to_string().contains("implicit_adjoint"));
    }

    /// Issue #142's decision-gate evidence for RTR, mirroring
    /// `predictor_corrector_line_search_continuation_matches_baseline_fit` above: RTR proposes
    /// exactly one trust-region candidate per outer iteration (no serial backtracking), so
    /// `AcceptedStep` and `AcceptedStepAndLineSearch` are behaviorally identical for RTR — this
    /// single test with `AcceptedStepAndLineSearch` covers both, since there is no separate
    /// "line-search continuation" scope RTR could exercise differently.
    /// Issue #21 Q2 in isolation: with every cross block of the Hessian model zeroed and nothing
    /// else changed, RTR must still reach the same optimum (acceptance is against the same exact
    /// objective); how the *path* differs is the spike's measurement, not this test's.
    #[test]
    fn rtr_block_diagonal_masked_comparator_reaches_the_same_optimum() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let config = FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        };
        let exact = fit_rtr(&initial, &population, &RuntimePolicy::default(), &config).unwrap();
        let masked = fit_rtr_block_diagonal_masked_experimental(
            &initial,
            &population,
            &RuntimePolicy::default(),
            &config,
        )
        .unwrap();
        assert!(
            exact.converged && masked.converged,
            "{} / {}",
            exact.converged,
            masked.converged
        );
        assert!(
            (exact.objective - masked.objective).abs() < 1e-5,
            "{} vs {}",
            exact.objective,
            masked.objective
        );
        eprintln!(
            "rtr exact cross blocks: {} iterations; masked: {} iterations",
            exact.iterations.len(),
            masked.iterations.len()
        );
        let matrix_free = RuntimePolicy {
            laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
            ..RuntimePolicy::default()
        };
        assert!(fit_rtr_block_diagonal_masked_experimental(
            &initial,
            &population,
            &matrix_free,
            &config
        )
        .is_err());
    }

    /// Issue #256 gate A: `RtrCurvature::Adaptive` must reach the optimum `Exact` reaches and say in
    /// `boundary_diagnostics` which curvature it ended on; `Exact` reports nothing of the kind. (That the
    /// cheap Hessian differs from the exact one is the closure test's job in `mantra-information`; on this
    /// fixture the early steps are trust-region-boundary steps that do not depend on the Hessian at all, so the
    /// two fits share their first iterations bit for bit and switch at iteration 2.)
    #[test]
    fn rtr_adaptive_curvature_reaches_the_exact_optimum_and_reports_its_phase() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let config = FitConfig {
            max_iterations: 100,
            ..FitConfig::default()
        };
        let exact = fit_rtr(&initial, &population, &RuntimePolicy::default(), &config).unwrap();
        let adaptive_policy = RuntimePolicy {
            rtr_curvature: mantra_model::RtrCurvature::Adaptive,
            ..RuntimePolicy::default()
        };
        let adaptive = fit_rtr(&initial, &population, &adaptive_policy, &config).unwrap();
        assert!(exact.converged && adaptive.converged);
        assert!(
            (exact.objective - adaptive.objective).abs() < 1e-5,
            "exact {} vs adaptive {}",
            exact.objective,
            adaptive.objective
        );
        assert!(
            adaptive
                .boundary_diagnostics
                .iter()
                .any(|d| d.starts_with("rtr_curvature = adaptive")),
            "{:?}",
            adaptive.boundary_diagnostics
        );
        assert!(!exact
            .boundary_diagnostics
            .iter()
            .any(|d| d.contains("rtr_curvature")));
    }

    /// Issue #256: the IFT predictor (issue #138) now composes with `rtr_curvature = adaptive`: the sensitivity closure assembles
    /// the same cheap Hessian, the fit reaches the optimum the adaptive fit without the predictor reaches, and it still
    /// reports its curvature phase. (The predictor only moves where a trial's mode search starts, so the objectives agree to
    /// the search tolerance, not bit for bit.)
    #[test]
    fn rtr_adaptive_curvature_composes_with_the_eta_predictor() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let config = FitConfig {
            max_iterations: 100,
            ..FitConfig::default()
        };
        let adaptive_policy = RuntimePolicy {
            rtr_curvature: mantra_model::RtrCurvature::Adaptive,
            ..RuntimePolicy::default()
        };
        let predictor_policy = RuntimePolicy {
            eta_predictor: mantra_model::EtaPredictorMode::AcceptedStep,
            ..adaptive_policy.clone()
        };
        let plain = fit_rtr(&initial, &population, &adaptive_policy, &config).unwrap();
        let predicted = fit_rtr(&initial, &population, &predictor_policy, &config).unwrap();
        assert!(plain.converged && predicted.converged);
        assert!(
            (plain.objective - predicted.objective).abs() < 1e-5,
            "adaptive {} vs adaptive with predictor {}",
            plain.objective,
            predicted.objective
        );
        assert!(
            predicted
                .boundary_diagnostics
                .iter()
                .any(|d| d.starts_with("rtr_curvature = adaptive")),
            "{:?}",
            predicted.boundary_diagnostics
        );
    }

    /// Issue #256 gate A: a setting nothing would read is rejected, never silently run as `Exact`.
    #[test]
    fn rtr_adaptive_curvature_is_rejected_where_nothing_would_read_it() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let config = FitConfig {
            max_iterations: 5,
            ..FitConfig::default()
        };
        let adaptive = RuntimePolicy {
            rtr_curvature: mantra_model::RtrCurvature::Adaptive,
            ..RuntimePolicy::default()
        };
        let rejected = |optimizer: OptimizerKind, policy: &RuntimePolicy| -> String {
            fit_with_optimizer(optimizer, &initial, &population, policy, &config)
                .expect_err("must be rejected")
                .to_string()
        };
        assert!(rejected(OptimizerKind::Lbfgs, &adaptive).contains("only OptimizerKind::Rtr"));
        let adjoint = RuntimePolicy {
            laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
            ..adaptive.clone()
        };
        assert!(rejected(OptimizerKind::Rtr, &adjoint).contains("matrix-free"));
        // The default policy still fits.
        assert!(fit_with_optimizer(
            OptimizerKind::Rtr,
            &initial,
            &population,
            &RuntimePolicy::default(),
            &config
        )
        .is_ok());
    }

    #[test]
    fn rtr_predictor_corrector_matches_baseline_fit() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let config = FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        };

        let baseline = fit_rtr(&initial, &population, &RuntimePolicy::default(), &config).unwrap();

        let predictor_policy = RuntimePolicy {
            eta_predictor: mantra_model::EtaPredictorMode::AcceptedStepAndLineSearch,
            ..RuntimePolicy::default()
        };
        let predicted = fit_rtr(&initial, &population, &predictor_policy, &config).unwrap();

        assert!(
            (baseline.objective - predicted.objective).abs() < 1e-6,
            "baseline objective {} vs predictor-corrector objective {} disagree",
            baseline.objective,
            predicted.objective
        );
        for parameter in ["CL", "V", "SIGMA_ADD"] {
            let baseline_value = baseline
                .model
                .parameters
                .iter()
                .find(|p| p.id.0 == parameter)
                .unwrap()
                .value;
            let predicted_value = predicted
                .model
                .parameters
                .iter()
                .find(|p| p.id.0 == parameter)
                .unwrap()
                .value;
            assert!(
                (baseline_value - predicted_value).abs() < 1e-6,
                "{parameter}: baseline {baseline_value} vs predictor-corrector {predicted_value} disagree"
            );
        }
        for (baseline_row, predicted_row) in baseline.model.random_effects[0]
            .covariance
            .iter()
            .zip(&predicted.model.random_effects[0].covariance)
        {
            for (b, p) in baseline_row.iter().zip(predicted_row) {
                assert!((b - p).abs() < 1e-6, "Omega entry {b} vs {p} disagree");
            }
        }
    }

    /// Issue #142's decision-gate evidence for R-BFGS, mirroring
    /// `predictor_corrector_line_search_continuation_matches_baseline_fit`/
    /// `predictor_corrector_accepted_step_only_matches_baseline_fit` above. Unlike RTR, R-BFGS has
    /// a genuine backtracking line search, so both predictor modes are exercised distinctly.
    #[test]
    fn rbfgs_predictor_corrector_line_search_continuation_matches_baseline_fit() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let config = FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        };

        let baseline =
            fit_rbfgs(&initial, &population, &RuntimePolicy::default(), &config).unwrap();

        let predictor_policy = RuntimePolicy {
            eta_predictor: mantra_model::EtaPredictorMode::AcceptedStepAndLineSearch,
            ..RuntimePolicy::default()
        };
        let predicted = fit_rbfgs(&initial, &population, &predictor_policy, &config).unwrap();

        assert!(
            (baseline.objective - predicted.objective).abs() < 1e-6,
            "baseline objective {} vs predictor-corrector objective {} disagree",
            baseline.objective,
            predicted.objective
        );
        for parameter in ["CL", "V", "SIGMA_ADD"] {
            let baseline_value = baseline
                .model
                .parameters
                .iter()
                .find(|p| p.id.0 == parameter)
                .unwrap()
                .value;
            let predicted_value = predicted
                .model
                .parameters
                .iter()
                .find(|p| p.id.0 == parameter)
                .unwrap()
                .value;
            assert!(
                (baseline_value - predicted_value).abs() < 1e-6,
                "{parameter}: baseline {baseline_value} vs predictor-corrector {predicted_value} disagree"
            );
        }
    }

    /// Same comparison as above but for `AcceptedStep` (predicts only the first/undamped trial
    /// each outer iteration) on R-BFGS — the cheaper of the two predictor modes must be just as
    /// exact.
    #[test]
    fn rbfgs_predictor_corrector_accepted_step_only_matches_baseline_fit() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let config = FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        };

        let baseline =
            fit_rbfgs(&initial, &population, &RuntimePolicy::default(), &config).unwrap();

        let predictor_policy = RuntimePolicy {
            eta_predictor: mantra_model::EtaPredictorMode::AcceptedStep,
            ..RuntimePolicy::default()
        };
        let predicted = fit_rbfgs(&initial, &population, &predictor_policy, &config).unwrap();

        assert!(
            (baseline.objective - predicted.objective).abs() < 1e-6,
            "baseline objective {} vs predictor-corrector objective {} disagree",
            baseline.objective,
            predicted.objective
        );
    }

    /// Issue #152: `Rtr` now wires `ImplicitAdjoint` into a matrix-free `RtrHessianAction`
    /// (`rtr.rs`'s `full_gradient_and_hessian_action`), so it is genuinely backend-switchable like
    /// every other optimizer — `Rbfgs` already routed through `full_gradient`. Both must accept
    /// `ImplicitAdjoint` without error (this replaces the former
    /// `laplace_gradient_backend_implicit_adjoint_is_rejected_only_for_rtr`, which asserted the
    /// opposite under issue #89's now-obsolete rejection).
    #[test]
    fn laplace_gradient_backend_implicit_adjoint_is_accepted_by_rtr_and_rbfgs() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy {
            laplace_gradient_backend: mantra_model::LaplaceGradientBackend::ImplicitAdjoint,
            ..RuntimePolicy::default()
        };
        let config = FitConfig {
            max_iterations: 5,
            ..FitConfig::default()
        };

        fit_with_optimizer(OptimizerKind::Rtr, &initial, &population, &policy, &config)
            .expect("Rtr is backend-switchable and must accept implicit_adjoint (issue #152)");

        fit_with_optimizer(
            OptimizerKind::Rbfgs,
            &initial,
            &population,
            &policy,
            &config,
        )
        .expect("Rbfgs is backend-switchable and must accept implicit_adjoint");
    }

    /// Issue #138's single highest-risk implementation detail: `JointCoordinates::to_vec()` is
    /// `[fixed; omega; residual]` order, but the IFT closure's `theta` (and hence
    /// `eta_theta_sensitivity`'s columns) is `[fixed_log; residual_log; omega_log_cholesky]`
    /// order. `to_theta_order_vec` must actually reorder, not just relabel — this test would catch
    /// a copy-paste of `to_vec`'s body that silently kept the wrong order.
    #[test]
    fn to_theta_order_vec_reorders_omega_and_residual_relative_to_to_vec() {
        let coordinates = JointCoordinates {
            fixed: vec![1.0, 2.0],
            omega: vec![30.0, 31.0, 32.0],
            pi: Vec::new(),
            rho: Vec::new(),
            sigma_group: Vec::new(),
            residual: vec![4.0],
            weights: Vec::new(),
        };
        assert_eq!(
            coordinates.to_vec(),
            vec![1.0, 2.0, 30.0, 31.0, 32.0, 4.0],
            "to_vec must stay [fixed; omega; residual] (JointCoordinates::with_vec's own contract)"
        );
        assert_eq!(
            coordinates.to_theta_order_vec(),
            vec![1.0, 2.0, 4.0, 30.0, 31.0, 32.0],
            "to_theta_order_vec must be [fixed; residual; omega], matching \
             mantra-information's theta_parameter_names/eta_theta_sensitivity column order"
        );
        // With an occasion block (issue #52 Stage 4) `pi` follows `omega` in both orders, so the
        // information crate's `[fixed; residual; omega; pi]` theta is one contiguous reorder.
        let with_pi = JointCoordinates {
            pi: vec![50.0],
            ..coordinates.clone()
        };
        assert_eq!(
            with_pi.to_vec(),
            vec![1.0, 2.0, 30.0, 31.0, 32.0, 50.0, 4.0]
        );
        assert_eq!(
            with_pi.to_theta_order_vec(),
            vec![1.0, 2.0, 4.0, 30.0, 31.0, 32.0, 50.0]
        );
        let round_trip = with_pi.with_vec(&with_pi.to_vec());
        assert_eq!(round_trip.pi, vec![50.0]);
        assert_eq!(round_trip.residual, vec![4.0]);
        assert!((joint_dot(&with_pi, &with_pi) - joint_norm(&with_pi).powi(2)).abs() < 1e-9);

        // Issue #81 Stage 2a phase 4: with a period block, `rho` follows `pi` in both orders too.
        let with_pi_and_rho = JointCoordinates {
            rho: vec![70.0],
            ..with_pi.clone()
        };
        assert_eq!(
            with_pi_and_rho.to_vec(),
            vec![1.0, 2.0, 30.0, 31.0, 32.0, 50.0, 70.0, 4.0]
        );
        assert_eq!(
            with_pi_and_rho.to_theta_order_vec(),
            vec![1.0, 2.0, 4.0, 30.0, 31.0, 32.0, 50.0, 70.0]
        );
        let round_trip = with_pi_and_rho.with_vec(&with_pi_and_rho.to_vec());
        assert_eq!(round_trip.pi, vec![50.0]);
        assert_eq!(round_trip.rho, vec![70.0]);
        assert_eq!(round_trip.residual, vec![4.0]);
        assert!(
            (joint_dot(&with_pi_and_rho, &with_pi_and_rho) - joint_norm(&with_pi_and_rho).powi(2))
                .abs()
                < 1e-9
        );

        // Issue #175: `weights` is always appended last, in both orders, with no interleaving.
        let with_weights = JointCoordinates {
            weights: vec![60.0],
            ..coordinates.clone()
        };
        assert_eq!(
            with_weights.to_vec(),
            vec![1.0, 2.0, 30.0, 31.0, 32.0, 4.0, 60.0]
        );
        assert_eq!(
            with_weights.to_theta_order_vec(),
            vec![1.0, 2.0, 4.0, 30.0, 31.0, 32.0, 60.0]
        );
        let weights_round_trip = with_weights.with_vec(&with_weights.to_vec());
        assert_eq!(weights_round_trip.weights, vec![60.0]);
        assert_eq!(weights_round_trip.pi, Vec::<f64>::new());
    }

    /// `read_coordinates`/`apply_coordinates` round-trip the occasion-level covariance through its
    /// log-Cholesky chart, and leave an eta-only plan's coordinates exactly as before.
    #[test]
    fn coordinates_round_trip_the_pi_block_and_stay_empty_without_one() {
        let eta_only = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let plain = read_coordinates(&eta_only).unwrap();
        assert!(plain.pi.is_empty());
        assert_eq!(
            plain.to_vec().len(),
            plain.fixed.len() + plain.omega.len() + plain.residual.len()
        );

        let iov = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let block = iov.occasion_block.as_ref().unwrap();
        let r = block.kappa_ids.len();
        let coordinates = read_coordinates(&iov).unwrap();
        assert_eq!(coordinates.pi.len(), r * (r + 1) / 2);
        let applied = apply_coordinates(&iov, &coordinates).unwrap();
        let applied_pi = &applied.occasion_block.as_ref().unwrap().pi;
        for (row, expected) in applied_pi.iter().zip(&block.pi) {
            for (a, b) in row.iter().zip(expected) {
                assert!((a - b).abs() < 1e-12, "{a} vs {b}");
            }
        }
        // Moving the Pi coordinates moves Pi and nothing else.
        let mut moved = coordinates.clone();
        moved.pi[0] += 0.3;
        let applied = apply_coordinates(&iov, &moved).unwrap();
        let moved_pi = &applied.occasion_block.as_ref().unwrap().pi;
        assert!((moved_pi[0][0] - block.pi[0][0] * (0.6_f64).exp()).abs() < 1e-9);
        for (row, expected) in applied.omega.iter().zip(&iov.omega) {
            for (a, b) in row.iter().zip(expected) {
                assert!((a - b).abs() < 1e-12, "Omega must be untouched: {a} vs {b}");
            }
        }
        assert_eq!(
            applied.residual_log_coordinates(),
            iov.residual_log_coordinates()
        );
    }

    /// `read_coordinates`/`apply_coordinates` round-trip the period-level covariance through its
    /// own log-Cholesky chart the same way the Pi test above does one tier up (issue #81 Stage 2a
    /// phase 4), and leave a period-less plan's coordinates exactly as before.
    #[test]
    fn coordinates_round_trip_the_rho_block_and_stay_empty_without_one() {
        let iov = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let plain = read_coordinates(&iov).unwrap();
        assert!(plain.rho.is_empty());

        let mut value = serde_json::to_value(&iov.model).unwrap();
        value["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOP",
                "effects": ["KAPPA_PERIOD"],
                "covariance": [[0.05]],
                "level": {"period": {
                    "trigger": {"kind": "dose"},
                    "sharing": {"mode": "independent"},
                    "before_first_boundary": "own_occasion"
                }}
            }));
        let period_model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        let period_plan = period_model.compile().unwrap();
        let period_block = period_plan.period_block.as_ref().unwrap();
        let u = period_block.kappa_ids.len();
        let coordinates = read_coordinates(&period_plan).unwrap();
        assert_eq!(coordinates.rho.len(), u * (u + 1) / 2);
        let applied = apply_coordinates(&period_plan, &coordinates).unwrap();
        let applied_rho = &applied.period_block.as_ref().unwrap().rho;
        for (row, expected) in applied_rho.iter().zip(&period_block.rho) {
            for (a, b) in row.iter().zip(expected) {
                assert!((a - b).abs() < 1e-12, "{a} vs {b}");
            }
        }
        // Moving the Rho coordinates moves Rho and nothing else.
        let mut moved = coordinates.clone();
        moved.rho[0] += 0.3;
        let applied = apply_coordinates(&period_plan, &moved).unwrap();
        let moved_rho = &applied.period_block.as_ref().unwrap().rho;
        assert!((moved_rho[0][0] - period_block.rho[0][0] * (0.6_f64).exp()).abs() < 1e-9);
        let applied_pi = &applied.occasion_block.as_ref().unwrap().pi;
        let original_pi = &period_plan.occasion_block.as_ref().unwrap().pi;
        for (row, expected) in applied_pi.iter().zip(original_pi) {
            for (a, b) in row.iter().zip(expected) {
                assert!((a - b).abs() < 1e-12, "Pi must be untouched: {a} vs {b}");
            }
        }
        for (row, expected) in applied.omega.iter().zip(&period_plan.omega) {
            for (a, b) in row.iter().zip(expected) {
                assert!((a - b).abs() < 1e-12, "Omega must be untouched: {a} vs {b}");
            }
        }
    }

    /// Issue #81 Stage 2a phase 5f: a held Rho coordinate is excluded from the chart exactly
    /// like a held Pi coordinate is — `read_coordinates`/`apply_coordinates` round-trip only the
    /// free period effect, and the held one stays exactly at its declared value, never moved by
    /// `apply_coordinates`.
    #[test]
    fn a_held_rho_coordinate_is_excluded_from_the_chart_and_stays_at_its_declared_value() {
        let iov = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let mut value = serde_json::to_value(&iov.model).unwrap();
        value["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOP",
                "effects": ["KAPPA_PERIOD1", "KAPPA_PERIOD2"],
                "covariance": [[0.05, 0.0], [0.0, 0.07]],
                "level": {"period": {
                    "trigger": {"kind": "dose"},
                    "sharing": {"mode": "independent"},
                    "before_first_boundary": "own_occasion"
                }}
            }));
        let period_model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        let period_plan = period_model.compile().unwrap();
        let request = mantra_model::held::HeldParameterRequest::new(vec![
            mantra_model::held::HeldTarget::RandomEffectGroup {
                block: mantra_types::SemanticId("IOP".into()),
                effects: vec![mantra_types::SemanticId("KAPPA_PERIOD1".into())],
            },
        ]);
        let held = mantra_model::held::resolve_held_parameters(&period_model, &request).unwrap();
        let held_plan = period_plan.with_held_parameters(&held).unwrap();
        assert_eq!(held_plan.rho_free_dimension(), 1);

        let coordinates = read_coordinates(&held_plan).unwrap();
        assert_eq!(coordinates.rho.len(), 1);
        let mut moved = coordinates.clone();
        moved.rho[0] += 0.3;
        let applied = apply_coordinates(&held_plan, &moved).unwrap();
        let applied_rho = &applied.period_block.as_ref().unwrap().rho;
        let declared_rho = &held_plan.period_block.as_ref().unwrap().rho;
        // KAPPA_PERIOD1 (index 0) is held: exactly its declared value, untouched by the move.
        assert_eq!(applied_rho[0][0], declared_rho[0][0]);
        // KAPPA_PERIOD2 (index 1) is free: moved by the chart.
        assert!((applied_rho[1][1] - declared_rho[1][1] * (0.6_f64).exp()).abs() < 1e-9);
    }

    #[test]
    fn omega_uncertainty_is_reported_on_the_natural_variance_covariance_scale() {
        let model = perturbed_initial_model();
        let population = truth_population();
        let uncertainty =
            omega_uncertainty(&model, &population, &RuntimePolicy::default()).unwrap();
        assert_eq!(uncertainty.len(), 3);
        assert_eq!(uncertainty[0].parameter, "omega_variance[ETA_CL]");
        assert_eq!(uncertainty[1].parameter, "omega_covariance[ETA_V,ETA_CL]");
        assert_eq!(uncertainty[2].parameter, "omega_variance[ETA_V]");
        assert!((uncertainty[0].estimate - model.omega[0][0]).abs() < 1e-14);
        assert!((uncertainty[1].estimate - model.omega[1][0]).abs() < 1e-14);
        assert!((uncertainty[2].estimate - model.omega[1][1]).abs() < 1e-14);
        assert!(uncertainty.iter().all(|item| item.standard_error > 0.0));
        assert_eq!(uncertainty[1].relative_standard_error_percent, None);
        assert!(uncertainty.iter().all(|item| {
            item.provenance.objective == "LaplaceContinuous"
                && item.provenance.information_kind == "population observed Hessian"
                && item.provenance.source_chart.contains("log-Cholesky")
                && item.provenance.random_effect_treatment.contains("profiled")
                && item.provenance.approximation.contains("cross-coordinate")
                && item.provenance.report_scale.contains("natural Omega")
                && item.provenance.transformation.contains("Omega = L L^T")
        }));
    }

    #[test]
    fn natural_gradient_beats_euclidean_ablation_on_a_fixed_iteration_budget() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 6,
            ..FitConfig::default()
        };
        let natural = fit_natural_gradient(&initial, &population, &policy, &config).unwrap();
        let euclidean = fit_euclidean(&initial, &population, &policy, &config).unwrap();
        assert!(
            natural.objective < euclidean.objective,
            "natural-gradient objective {} should beat the Euclidean ablation's {} on an identical, tight iteration budget",
            natural.objective,
            euclidean.objective
        );
    }

    #[test]
    #[ignore = "heavy: run with just check-heavy"]
    fn fit_fisher_makes_real_progress_on_every_block() {
        // fit_fisher's Omega/residual blocks use a linearized (eta=0) REML-style
        // expected-information metric rather than the observed curvature of the true Laplace
        // population objective. Like `ConditionalGaussNewton`'s documented caveat, this ignores
        // the implicit dependence of each subject's conditional mode on Omega/residual, so on
        // this fixture it converges those two blocks noticeably more slowly than
        // `fit_natural_gradient`'s diagonal-observed-curvature scheme does (see
        // `joint_fit_recovers_fixed_effects_omega_and_residual_towards_truth`, which exercises
        // that scheme's tighter per-parameter convergence within the same budget) — a known,
        // documented property of expected- vs. observed-information preconditioning, not a
        // defect. This test checks `fit_fisher` is a real, working optimizer for every block, not
        // a specific convergence rate: fixed effects (whose metric is identical between both
        // fitters) must move towards truth, the joint objective must improve, and every block's
        // coordinates must move substantially — ruling out a broken implementation that silently
        // left Omega/residual at their perturbed initial values.
        let population = truth_population();
        let initial = perturbed_initial_model();
        let fisher_policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let config = FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        };
        let initial_objective = objective(&initial, &population, &fisher_policy).unwrap();
        let result = fit_fisher(&initial, &population, &fisher_policy, &config).unwrap();

        assert!(
            result.objective < initial_objective,
            "fit_fisher's objective {} should improve on the initial point's {}",
            result.objective,
            initial_objective
        );

        let fitted_cl = result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "CL")
            .unwrap()
            .value;
        let fitted_v = result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "V")
            .unwrap()
            .value;
        assert!(
            (fitted_cl - TRUTH_CL).abs() < (3.2_f64 - TRUTH_CL).abs(),
            "CL {fitted_cl} did not move towards truth {TRUTH_CL} from 3.2"
        );
        assert!(
            (fitted_v - TRUTH_V).abs() < (24.0_f64 - TRUTH_V).abs(),
            "V {fitted_v} did not move towards truth {TRUTH_V} from 24.0"
        );

        let fitted_omega = &result.model.random_effects[0].covariance;
        let fitted_sigma_add = result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "SIGMA_ADD")
            .unwrap()
            .value;
        assert!(
            (fitted_omega[0][0] - 0.02).abs() > 1e-4 || (fitted_omega[1][1] - 0.02).abs() > 1e-4,
            "Omega should have moved substantially from its perturbed initial value \
             [[0.02,0],[0,0.02]], got {fitted_omega:?}"
        );
        assert!(
            (fitted_sigma_add - 0.4).abs() > 1e-3,
            "SIGMA_ADD should have moved substantially from its perturbed initial value 0.4, got {fitted_sigma_add}"
        );
    }

    #[test]
    fn fit_fisher_beats_natural_gradient_ablation_on_a_fixed_iteration_budget() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let fisher_policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 6,
            ..FitConfig::default()
        };
        let natural = fit_natural_gradient(&initial, &population, &policy, &config).unwrap();
        let fisher = fit_fisher(&initial, &population, &fisher_policy, &config).unwrap();
        assert!(
            fisher.objective <= natural.objective,
            "fully Fisher-preconditioned objective {} should be at least as good as the partial \
             natural-gradient ablation's {} on an identical, tight iteration budget",
            fisher.objective,
            natural.objective
        );
    }

    fn converged_population_evaluation() -> PopulationEvaluation {
        PopulationEvaluation {
            objective_name: "test".into(),
            status: mantra_engine::PopulationStatus::Converged,
            objective: Some(0.0),
            total_subjects: 0,
            evaluated_subjects: 0,
            failed_subjects: 0,
            subjects: Vec::new(),
            failures: Vec::new(),
            population_failure: None,
            source: None,
        }
    }

    #[test]
    fn boundary_diagnostics_flag_near_singular_omega_and_collapsed_residual() {
        let model = iv_model(TRUTH_CL, TRUTH_V, [[0.05, 0.0499], [0.0499, 0.05]], 1e-8);
        let diagnostics = boundary_diagnostics(&model, &converged_population_evaluation()).unwrap();
        assert!(diagnostics
            .iter()
            .any(|line| line.contains("near-boundary IIV correlation")));
        assert!(diagnostics
            .iter()
            .any(|line| line.contains("collapsed toward zero")));
    }

    #[test]
    fn boundary_diagnostics_are_silent_for_a_well_conditioned_omega() {
        let model = iv_model(TRUTH_CL, TRUTH_V, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
        let diagnostics = boundary_diagnostics(&model, &converged_population_evaluation()).unwrap();
        assert!(
            diagnostics.is_empty(),
            "expected no boundary diagnostics, got {diagnostics:?}"
        );
    }

    #[test]
    fn boundary_diagnostics_flag_unconverged_conditional_modes() {
        let model = iv_model(TRUTH_CL, TRUTH_V, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
        let mut evaluation = converged_population_evaluation();
        evaluation.failed_subjects = 2;
        let diagnostics = boundary_diagnostics(&model, &evaluation).unwrap();
        assert!(diagnostics
            .iter()
            .any(|line| line.contains("did not converge at the fitted point")));
    }

    /// Issue #154: an unconverged conditional-mode solve inside an *intermediate* outer-iteration
    /// gradient/Hessian evaluation (as opposed to the final reported point, which
    /// `boundary_diagnostics_flag_unconverged_conditional_modes` above already covers) must also
    /// surface in `FitResult.boundary_diagnostics`, not be silently absorbed into the step
    /// direction with no trace. `eta_max_iterations: 1` forces genuine non-convergence throughout
    /// the run.
    #[test]
    fn fit_result_flags_unconverged_closure_subjects_seen_during_optimization() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
            eta_max_iterations: 1,
            ..RuntimePolicy::default()
        };
        let config = FitConfig {
            max_iterations: 3,
            ..FitConfig::default()
        };
        let result = fit_fisher(&initial, &population, &policy, &config).unwrap();
        assert!(
            result.boundary_diagnostics.iter().any(|line| line.contains(
                "unconverged conditional-mode solve during an \
                     intermediate gradient/Hessian evaluation"
            )),
            "expected an intermediate-evaluation unconverged-closure diagnostic, got {:?}",
            result.boundary_diagnostics
        );
    }

    #[test]
    fn fit_result_omits_unconverged_closure_diagnostic_on_a_normal_run() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let config = FitConfig {
            max_iterations: 3,
            ..FitConfig::default()
        };
        let result = fit_fisher(&initial, &population, &policy, &config).unwrap();
        assert!(
            !result
                .boundary_diagnostics
                .iter()
                .any(|line| line.contains("intermediate gradient/Hessian evaluation")),
            "did not expect an intermediate-evaluation unconverged-closure diagnostic, got {:?}",
            result.boundary_diagnostics
        );
    }

    /// Issue #143's damped Cholesky fallback (`crates/mantra-model`'s `cholesky_with_damping_floor`,
    /// exercised directly by `mantra-model`'s own unit tests) must not spuriously report damping
    /// on a normal, well-conditioned run — mirrors the unconverged-closure control test above.
    #[test]
    fn fit_result_omits_damped_closure_diagnostic_on_a_normal_run() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let config = FitConfig {
            max_iterations: 3,
            ..FitConfig::default()
        };
        let result = fit_fisher(&initial, &population, &policy, &config).unwrap();
        assert!(
            !result
                .boundary_diagnostics
                .iter()
                .any(|line| line.contains("required damping to keep the joint eta-Hessian")),
            "did not expect a damped-closure diagnostic on a well-conditioned run, got {:?}",
            result.boundary_diagnostics
        );
    }

    /// Issue #155's damped Cholesky fallback for `variance_component_information_contribution`
    /// (exercised via `omega_expected_information_metric`/`residual_expected_information_metric`,
    /// which `fit_fisher`'s and `assemble_metric`'s per-outer-iteration metric assembly both call)
    /// must not spuriously report damping on a normal, well-conditioned run — mirrors the
    /// closure-level control test above.
    #[test]
    fn fit_result_omits_damped_metric_diagnostic_on_a_normal_run() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let config = FitConfig {
            max_iterations: 3,
            ..FitConfig::default()
        };
        let result = fit_fisher(&initial, &population, &policy, &config).unwrap();
        assert!(
            !result
                .boundary_diagnostics
                .iter()
                .any(|line| line.contains("expected-information metric")),
            "did not expect a damped-metric diagnostic on a well-conditioned run, got {:?}",
            result.boundary_diagnostics
        );
    }

    #[test]
    fn residual_and_omega_coordinate_round_trip_through_the_model_plan() {
        let model = iv_model(TRUTH_CL, TRUTH_V, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
        let coordinates = read_coordinates(&model).unwrap();
        let rebuilt = apply_coordinates(&model, &coordinates).unwrap();
        for (rebuilt_parameter, original_parameter) in
            rebuilt.model.parameters.iter().zip(&model.model.parameters)
        {
            assert_eq!(rebuilt_parameter.id, original_parameter.id);
            assert!((rebuilt_parameter.value - original_parameter.value).abs() < 1e-9);
        }
        for (rebuilt_row, original_row) in rebuilt.omega.iter().zip(&model.omega) {
            for (rebuilt_value, original_value) in rebuilt_row.iter().zip(original_row) {
                assert!((rebuilt_value - original_value).abs() < 1e-9);
            }
        }

        assert_eq!(
            model.residual_parameter_ids(),
            vec![SemanticId("SIGMA_ADD".into())]
        );
        assert!(model.with_omega(&[vec![1.0, 0.0], vec![0.0]]).is_err());
        assert!(model.with_residual_log_coordinates(&[0.0, 0.0]).is_err());
    }

    /// A one-compartment `GenericOde` model (small joint dimension: `p=2` fixed effects, `q=1`
    /// eta), physically identical in structure to `mantra-engine::ode`'s own test fixture — built
    /// independently here since that crate's test helpers are private. Deliberately small (not
    /// the checked-in two-compartment fixture `mantra-information`'s `GenericOde` tests use): a
    /// full fit loop's line search can call the population Laplace closure dozens of times per
    /// outer iteration, and the two-compartment fixture's joint dimension (5) makes each such
    /// call too slow for a fast test suite even with `mantra-engine::ode`'s symmetric-index
    /// packing (issue #30 milestone 3) — this smaller fixture keeps the smoke test's wall-clock
    /// reasonable while still exercising the same `GenericOde` dispatch path end to end.
    fn generic_ode_iv_model(cl: f64, v: f64, omega: f64, sigma_add: f64) -> ExecutableModelPlan {
        use mantra_model::{
            Endpoint, Expression, IndividualParameter, ObservationLikelihood, ParameterDomain,
            ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
            StructuralComponent,
        };
        use mantra_types::Unit;

        let model = ScientificModel {
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: cl,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: v,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: sigma_add,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![omega]],
                same: Vec::new(),
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::GenericOde {
                state_units: Default::default(),
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                compartments: vec![SemanticId("Central".into())],
                derivatives: vec![Expression::Negate {
                    arg: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Divide {
                                numerator: Box::new(Expression::Individual {
                                    id: SemanticId("CL_i".into()),
                                }),
                                denominator: Box::new(Expression::Individual {
                                    id: SemanticId("V_i".into()),
                                }),
                            },
                            Expression::State {
                                id: SemanticId("Central".into()),
                            },
                        ],
                    }),
                }],
                dosing: GenericOdeDosing::Direct {
                    dose_compartment: SemanticId("Central".into()),
                },
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::Compartment {
                    id: SemanticId("Central".into()),
                },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
        };
        model.compile().unwrap()
    }

    /// `generic_ode_iv_model` with `CL` declared `domain: ParameterDomain::Real` instead of
    /// `Positive` — regression coverage for issue #111 (`fit_natural_gradient`'s Fisher-
    /// information metric for `GenericOde` models used a diffsol-native sensitivity path that
    /// hardcoded the log-chart's `dp/dtheta = p` factor for every fixed effect, mis-scaling the
    /// metric for any non-`Positive`/`Nonnegative` domain and, in `Real`'s case, freezing the
    /// optimizer's step for that coordinate).
    fn generic_ode_iv_model_real_cl(
        cl: f64,
        v: f64,
        omega: f64,
        sigma_add: f64,
    ) -> ExecutableModelPlan {
        use mantra_model::{
            Endpoint, Expression, IndividualParameter, ObservationLikelihood, ParameterDomain,
            ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
            StructuralComponent,
        };
        use mantra_types::Unit;

        let model = ScientificModel {
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: cl,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Real,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: v,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: sigma_add,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![omega]],
                same: Vec::new(),
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::GenericOde {
                state_units: Default::default(),
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                compartments: vec![SemanticId("Central".into())],
                derivatives: vec![Expression::Negate {
                    arg: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Divide {
                                numerator: Box::new(Expression::Individual {
                                    id: SemanticId("CL_i".into()),
                                }),
                                denominator: Box::new(Expression::Individual {
                                    id: SemanticId("V_i".into()),
                                }),
                            },
                            Expression::State {
                                id: SemanticId("Central".into()),
                            },
                        ],
                    }),
                }],
                dosing: GenericOdeDosing::Direct {
                    dose_compartment: SemanticId("Central".into()),
                },
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::Compartment {
                    id: SemanticId("Central".into()),
                },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
        };
        model.compile().unwrap()
    }

    /// Deterministic multi-subject population generated directly from the closed-form
    /// one-compartment solution at known per-subject etas plus a fixed additive perturbation —
    /// same rationale as `synthetic_population` above (identifiable residual scale, no RNG).
    fn generic_ode_synthetic_population(
        cl: f64,
        v: f64,
        etas: &[f64],
        sigma_add: f64,
        noise_units: &[f64],
    ) -> mantra_data::SegmentedPopulation {
        let dose = 100.0;
        let times = [0.5, 1.0, 2.0, 4.0];
        let mut records = Vec::new();
        let mut source_row = 0;
        for (subject_index, eta_cl) in etas.iter().enumerate() {
            let subject = SubjectId(format!("subject-{subject_index:02}"));
            records.push(EventRecord {
                endpoint: None,
                subject: subject.clone(),
                time: 0.0,
                order: Some(0),
                source_row,
                event: EventKind::BolusDose { amount: dose },
            });
            source_row += 1;
            let cl_i = cl * eta_cl.exp();
            let k = cl_i / v;
            for (time_index, time) in times.iter().enumerate() {
                let prediction = dose * (-k * time).exp();
                let noise =
                    noise_units[(subject_index * times.len() + time_index) % noise_units.len()];
                records.push(EventRecord {
                    endpoint: None,
                    subject: subject.clone(),
                    time: *time,
                    order: None,
                    source_row,
                    event: EventKind::Observation {
                        value: prediction + sigma_add * noise,
                    },
                });
                source_row += 1;
            }
        }
        compile_events(&records).unwrap()
    }

    /// End-to-end smoke test for issue #30's full scope: `fit_euclidean` — which depends,
    /// through `full_gradient`/`objective`, on `population_laplace_nll_implicit_function_theorem_closure`
    /// (`mantra-information`, itself needing `conditional_nll_joint_higher_order_derivatives`,
    /// milestone 3) — now runs to completion for a `GenericOde`-backed population without any of
    /// the `Unsupported` rejections issue #30 closes. Checks convergence/finiteness, not exact
    /// numerical agreement with an oracle: `mantra-fit`'s own optimizer machinery is already
    /// validated against the analytical kernel elsewhere in this module: this test only confirms
    /// the new `GenericOde` dispatch path is wired correctly through the whole fitting stack.
    #[test]
    fn fit_euclidean_supports_generic_ode_population() {
        let cl = 4.0;
        let v = 20.0;
        let omega = 0.09;
        let sigma_add = 5.0;
        let etas = [-0.1, 0.0, 0.1, 0.2];
        let noise_units = [0.3, -0.2, 0.1, -0.1];
        let population = generic_ode_synthetic_population(cl, v, &etas, sigma_add, &noise_units);
        let model = generic_ode_iv_model(cl, v, omega, sigma_add);

        let policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let config = FitConfig {
            max_iterations: 2,
            ..FitConfig::default()
        };

        let result = fit_euclidean(&model, &population, &policy, &config).unwrap();
        assert!(result.objective.is_finite());
        assert!(!result.iterations.is_empty());
        for iteration in &result.iterations {
            assert!(iteration.objective.is_finite());
            assert!(iteration.gradient_norm.is_finite());
        }
    }

    /// Regression coverage for issue #111 at the fit level: `NaturalGradient`'s Fisher-
    /// information metric for a `GenericOde` model used to mis-scale (and, near zero, freeze) the
    /// fixed-effect step for any `domain: "real"` structural parameter, so `fit_natural_gradient`
    /// reported `converged: true` without materially moving `CL` from its initial guess.
    ///
    /// Rather than asserting a specific converged value (this small fixture's own natural-gradient
    /// fixed point for `CL` is itself some distance from the generative truth within a short
    /// iteration budget — a property of this dataset/optimizer combination, not a defect), this
    /// compares `domain: "real"` against `domain: "positive"` starting from the identical initial
    /// guess and population: since both are just different coordinate charts over the exact same
    /// physical model, a correct implementation must produce materially the same trajectory
    /// regardless of chart. `CL`'s value is kept away from `1.0`, where the buggy chart factor
    /// happened to coincide with the correct one, so the defect is actually exercised.
    #[test]
    fn fit_natural_gradient_is_domain_invariant_for_generic_ode_fixed_effect() {
        let truth_cl = 4.0;
        let v = 20.0;
        let omega = 0.09;
        let sigma_add = 5.0;
        let etas = [-0.1, 0.0, 0.1, 0.2];
        let noise_units = [0.3, -0.2, 0.1, -0.1];
        let population =
            generic_ode_synthetic_population(truth_cl, v, &etas, sigma_add, &noise_units);

        let initial_cl = 2.0;
        let policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let config = FitConfig {
            max_iterations: 4,
            ..FitConfig::default()
        };

        let fitted_cl = |model: ExecutableModelPlan| -> f64 {
            let result = fit_natural_gradient(&model, &population, &policy, &config).unwrap();
            result
                .model
                .parameters
                .iter()
                .find(|p| p.id.0 == "CL")
                .unwrap()
                .value
        };

        let real_cl = fitted_cl(generic_ode_iv_model_real_cl(
            initial_cl, v, omega, sigma_add,
        ));
        let positive_cl = fitted_cl(generic_ode_iv_model(initial_cl, v, omega, sigma_add));

        assert!(
            (real_cl - initial_cl).abs() > 0.02,
            "domain=\"real\" CL {real_cl} barely moved from its initial value {initial_cl} \
             (issue #111 regression: effectively-zero fixed-effect step)"
        );
        assert!(
            (real_cl - positive_cl).abs() < 0.01,
            "domain=\"real\" CL {real_cl} diverged from domain=\"positive\" CL {positive_cl} \
             starting from the same initial guess and population — the natural-gradient step \
             should be (nearly) chart-invariant for the same physical model \
             (issue #111 regression: identity-chart fixed-effect gradient mis-scaled)"
        );
    }

    #[test]
    fn fit_natural_gradient_supports_bounded_parameter() {
        use mantra_model::ParameterDomain;

        let population = truth_population();
        let base = perturbed_initial_model();
        let mut scientific = base.model.clone();
        scientific
            .parameters
            .iter_mut()
            .find(|p| p.id.0 == "CL")
            .unwrap()
            .domain = ParameterDomain::Bounded {
            lower: 0.5,
            upper: 10.0,
        };
        let model = scientific.compile().unwrap();

        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 3,
            ..FitConfig::default()
        };

        let result = fit_natural_gradient(&model, &population, &policy, &config).unwrap();
        assert!(result.objective.is_finite());
        assert!(!result.iterations.is_empty());

        let final_cl = result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "CL")
            .unwrap()
            .value;
        assert!(
            final_cl > 0.5 && final_cl < 10.0,
            "bounded parameter CL = {final_cl} breached bounds (0.5, 10.0)"
        );

        assert!(result.uncertainty.is_none());
    }

    #[test]
    fn fit_bfgs_makes_consistent_progress_on_population_model() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 5,
            ..FitConfig::default()
        };

        let initial_objective = objective(&initial, &population, &policy).unwrap();
        let result = fit_bfgs(&initial, &population, &policy, &config).unwrap();

        assert!(result.objective.is_finite());
        assert!(
            result.objective < initial_objective,
            "BFGS objective {} did not improve over initial {}",
            result.objective,
            initial_objective
        );
        assert!(!result.iterations.is_empty());
        for iter in &result.iterations {
            assert!(iter.objective.is_finite());
            assert!(iter.gradient_norm.is_finite());
        }
        assert_eq!(result.optimizer, "damped_bfgs_product_manifold");
    }

    #[test]
    fn fit_lbfgs_makes_consistent_progress_on_population_model() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 5,
            ..FitConfig::default()
        };

        let initial_objective = objective(&initial, &population, &policy).unwrap();
        let result = fit_lbfgs(&initial, &population, &policy, &config).unwrap();

        assert!(result.objective.is_finite());
        assert!(
            result.objective < initial_objective,
            "L-BFGS objective {} did not improve over initial {}",
            result.objective,
            initial_objective
        );
        assert!(!result.iterations.is_empty());
        for iter in &result.iterations {
            assert!(iter.objective.is_finite());
            assert!(iter.gradient_norm.is_finite());
        }
        assert_eq!(result.optimizer, "damped_lbfgs_product_manifold");
    }

    #[test]
    fn fit_rbfgs_makes_consistent_progress_on_population_model() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 5,
            ..FitConfig::default()
        };

        let initial_objective = objective(&initial, &population, &policy).unwrap();
        let result = fit_rbfgs(&initial, &population, &policy, &config).unwrap();

        assert!(result.objective.is_finite());
        assert!(
            result.objective < initial_objective,
            "R-BFGS objective {} did not improve over initial {}",
            result.objective,
            initial_objective
        );
        assert!(!result.iterations.is_empty());
        for iter in &result.iterations {
            assert!(iter.objective.is_finite());
            assert!(iter.gradient_norm.is_finite());
        }
        assert_eq!(result.optimizer, "damped_rbfgs_product_manifold");
    }

    #[test]
    fn fit_with_optimizer_dispatches_all_variants() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 1,
            ..FitConfig::default()
        };

        for optimizer in [
            OptimizerKind::NaturalGradient,
            OptimizerKind::Fisher,
            OptimizerKind::Euclidean,
            OptimizerKind::Bfgs,
            OptimizerKind::Lbfgs,
            OptimizerKind::Rbfgs,
            OptimizerKind::Rtr,
            OptimizerKind::JointSimultaneous,
        ] {
            let res = fit_with_optimizer(optimizer, &initial, &population, &policy, &config);
            assert!(
                res.is_ok(),
                "optimizer {:?} failed to dispatch: {:?}",
                optimizer,
                res.err()
            );
        }
    }

    /// Issue #42: per-iteration evaluation counts are deterministic and independent of the rayon
    /// thread count, and internally consistent (every accepted step needed a trial evaluation,
    /// trials are a subset of objective evaluations, every direction needed a metric assembly).
    #[test]
    fn evaluation_counts_are_deterministic_and_thread_invariant() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let config = FitConfig {
            max_iterations: 3,
            ..FitConfig::default()
        };
        for optimizer in [
            OptimizerKind::Euclidean,
            OptimizerKind::NaturalGradient,
            OptimizerKind::Bfgs,
            OptimizerKind::Rtr,
        ] {
            let run = |threads: usize| {
                let policy = RuntimePolicy {
                    num_threads: Some(threads),
                    ..RuntimePolicy::default()
                };
                fit_with_optimizer(optimizer, &initial, &population, &policy, &config).unwrap()
            };
            let (one, one_again, four) = (run(1), run(1), run(4));
            let counts =
                |r: &FitResult| -> Vec<_> { r.iterations.iter().map(|i| i.evaluations).collect() };
            assert_eq!(counts(&one), counts(&one_again), "{optimizer:?} repeat");
            assert_eq!(counts(&one), counts(&four), "{optimizer:?} 1 vs 4 threads");
            let total = |f: fn(&mantra_engine::eval_counts::EvalCounts) -> u64| {
                one.iterations
                    .iter()
                    .map(|i| f(&i.evaluations))
                    .sum::<u64>()
            };
            let accepted = one.iterations.iter().filter(|i| i.step > 0.0).count() as u64;
            assert!(
                total(|c| c.trial) >= accepted,
                "{optimizer:?} trials < accepted steps"
            );
            assert!(
                total(|c| c.objective) >= total(|c| c.trial),
                "{optimizer:?} trial subset"
            );
            assert!(
                total(|c| c.gradient) >= 1,
                "{optimizer:?} no gradient counted"
            );
            if !matches!(optimizer, OptimizerKind::Bfgs) {
                assert!(total(|c| c.metric) >= 1, "{optimizer:?} no metric counted");
            }
        }
    }

    /// Issue #183 round 4: every optimizer must reach an `iov_lumped` model, not just `Rtr` and
    /// `JointSimultaneous` (the only two rounds 2/3 actually exercised end to end). By code trace
    /// every other variant already routes through the same masked-eta dispatch sites those two
    /// rounds fixed, or never touches the guarded first-order-only path at all — this test is the
    /// empirical confirmation, sibling of `fit_with_optimizer_dispatches_all_variants` above but
    /// built against an `iov_lumped` fixture instead of the plain eta-only one.
    #[test]
    fn fit_with_optimizer_dispatches_all_variants_for_an_iov_lumped_model() {
        let initial = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov_lumped.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov_lumped.events.json"
        ))
        .unwrap()
        .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 1,
            ..FitConfig::default()
        };

        for optimizer in [
            OptimizerKind::NaturalGradient,
            OptimizerKind::Fisher,
            OptimizerKind::Euclidean,
            OptimizerKind::Bfgs,
            OptimizerKind::Lbfgs,
            OptimizerKind::Rbfgs,
            OptimizerKind::Rtr,
            OptimizerKind::JointSimultaneous,
        ] {
            let res = fit_with_optimizer(optimizer, &initial, &population, &policy, &config);
            assert!(
                res.is_ok(),
                "optimizer {:?} failed to reach an iov_lumped model: {:?}",
                optimizer,
                res.err()
            );
        }
    }

    /// Issue #21 round 6: `fit_with_optimizer(OptimizerKind::JointSimultaneous, ..)` must match a
    /// direct `fit_joint_simultaneous_experimental` call built from the same production defaults
    /// (`joint_simultaneous_production_config`) bit-for-bit, except that the returned `FitResult`'s
    /// `optimizer`/`metric` fields must describe the joint method itself, not
    /// `JointSimultaneousResult.fit`'s own re-evaluation labels.
    #[test]
    fn fit_with_optimizer_joint_simultaneous_matches_direct_call() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy::default();
        let config = FitConfig {
            max_iterations: 5,
            ..FitConfig::default()
        };

        let via_dispatch = fit_with_optimizer(
            OptimizerKind::JointSimultaneous,
            &initial,
            &population,
            &policy,
            &config,
        )
        .unwrap();

        let joint_config = joint_simultaneous_production_config(config);
        let direct = joint_simultaneous::fit_joint_simultaneous_experimental(
            &initial,
            &population,
            &policy,
            &joint_config,
        )
        .unwrap();

        assert_eq!(via_dispatch.optimizer, direct.optimizer);
        assert_eq!(via_dispatch.metric, direct.metric);
        assert_ne!(
            via_dispatch.optimizer, direct.fit.optimizer,
            "fit_with_optimizer must not leak JointSimultaneousResult.fit's own re-evaluation label"
        );
        assert_eq!(via_dispatch.objective, direct.fit.objective);
        assert_eq!(via_dispatch.converged, direct.fit.converged);
        // Evaluation counts are per-thread bookkeeping: the direct call does not reset them, so
        // compare everything else.
        let strip = |mut trace: Vec<FitIteration>| {
            trace
                .iter_mut()
                .for_each(|i| i.evaluations = Default::default());
            trace
        };
        assert_eq!(strip(via_dispatch.iterations), strip(direct.fit.iterations));
    }

    /// Issue #21 round 6: `JointSimultaneous` carries `eta` as shared joint state rather than
    /// re-profiling it per outer iteration, so a non-default `eta_predictor` has nothing to
    /// accelerate and must be rejected rather than silently ignored.
    #[test]
    fn joint_simultaneous_rejects_non_default_eta_predictor() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy {
            eta_predictor: mantra_model::EtaPredictorMode::AcceptedStep,
            ..RuntimePolicy::default()
        };
        let config = FitConfig::default();

        let error = fit_with_optimizer(
            OptimizerKind::JointSimultaneous,
            &initial,
            &population,
            &policy,
            &config,
        )
        .unwrap_err();
        assert!(
            matches!(&error, MantraError::Validation(m) if m.contains("JointSimultaneous")),
            "{error}"
        );
    }

    #[test]
    fn lbfgs_two_loop_matches_unrolled_dense_bfgs_oracle() {
        use crate::bfgs::compute_lbfgs_direction;
        use mantra_reference::optimizers::reference_dense_bfgs_unroll;

        let s1 = vec![0.5, -0.2, 0.1];
        let y1 = vec![0.8, -0.1, 0.3];
        let rho1 = 1.0 / s1.iter().zip(&y1).map(|(a, b)| a * b).sum::<f64>();

        let s2 = vec![0.1, 0.4, -0.2];
        let y2 = vec![0.2, 0.9, -0.1];
        let rho2 = 1.0 / s2.iter().zip(&y2).map(|(a, b)| a * b).sum::<f64>();

        let history = vec![
            (s1.clone(), y1.clone(), rho1),
            (s2.clone(), y2.clone(), rho2),
        ];

        let g = vec![1.5, -2.0, 0.7];

        let dir = compute_lbfgs_direction(&g, &history);

        let gamma = s2.iter().zip(&y2).map(|(a, b)| a * b).sum::<f64>()
            / y2.iter().map(|v| v * v).sum::<f64>();
        let dense_h = reference_dense_bfgs_unroll(&[s1, s2], &[y1, y2], gamma);

        for i in 0..3 {
            let expected_step = -(0..3).map(|j| dense_h[i][j] * g[j]).sum::<f64>();
            assert!(
                (dir[i] - expected_step).abs() < 1e-14,
                "L-BFGS step at {i} was {}, expected {expected_step}",
                dir[i]
            );
        }
    }

    #[test]
    fn riemannian_bfgs_transport_matches_reference_isometry_oracle() {
        use crate::rbfgs::{riemannian_inner_product, transport_backward, transport_forward};
        use mantra_reference::optimizers::verify_riemannian_isometry;

        let lower_k = vec![
            vec![1.5, 0.0, 0.0],
            vec![0.3, 2.0, 0.0],
            vec![-0.2, 0.4, 1.2],
        ];
        let lower_next = vec![
            vec![1.1, 0.0, 0.0],
            vec![-0.5, 1.7, 0.0],
            vec![0.6, -0.1, 1.9],
        ];

        let mut g_k = vec![vec![0.0; 3]; 3];
        let mut g_next = vec![vec![0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                g_k[i][j] = (0..3).map(|k| lower_k[i][k] * lower_k[j][k]).sum();
                g_next[i][j] = (0..3).map(|k| lower_next[i][k] * lower_next[j][k]).sum();
            }
        }

        let u = vec![1.2, -0.7, 0.4];
        let v = vec![-0.3, 0.9, -1.1];

        let tu = transport_forward(&lower_k, &lower_next, &u).unwrap();
        let tv = transport_forward(&lower_k, &lower_next, &v).unwrap();

        let inner_k = riemannian_inner_product(&g_k, &u, &v);
        let inner_next = riemannian_inner_product(&g_next, &tu, &tv);

        let isometry_diff = (inner_next - inner_k).abs();
        assert!(
            isometry_diff < 1e-14,
            "production isometric transport error {isometry_diff} exceeded 1e-14"
        );

        let oracle_diff = verify_riemannian_isometry(&lower_k, &lower_next, &u, &v);
        assert!((isometry_diff - oracle_diff).abs() < 1e-15);

        let u_back = transport_backward(&lower_k, &lower_next, &tu).unwrap();
        for i in 0..3 {
            assert!(
                (u_back[i] - u[i]).abs() < 1e-14,
                "transport invertibility failed at {i}: got {}, expected {}",
                u_back[i],
                u[i]
            );
        }
    }

    #[test]
    fn rtr_optimizer_kind_parses_correctly() {
        assert_eq!("rtr".parse::<OptimizerKind>().unwrap(), OptimizerKind::Rtr);
        assert_eq!(
            "riemannian-trust-region".parse::<OptimizerKind>().unwrap(),
            OptimizerKind::Rtr
        );
        assert_eq!(
            "riemannian_trust_region".parse::<OptimizerKind>().unwrap(),
            OptimizerKind::Rtr
        );
    }

    #[test]
    fn riemannian_trust_region_optimizer_converges_on_synthetic_population() {
        let true_cl = 4.0;
        let true_v = 20.0;
        let _true_omega = [[0.04, 0.0], [0.0, 0.04]];
        let true_sigma = 0.5;

        let etas = [
            (-0.1, 0.05),
            (0.12, -0.08),
            (-0.05, -0.1),
            (0.08, 0.15),
            (-0.15, -0.02),
            (0.02, 0.09),
        ];
        let noise = [0.1, -0.2, 0.3, -0.1, 0.2];
        let population = synthetic_population(true_cl, true_v, &etas, true_sigma, &noise);

        // Perturbed initial model
        let initial_model = iv_model(3.0, 25.0, [[0.09, 0.0], [0.0, 0.09]], 0.8);
        let initial_obj =
            objective(&initial_model, &population, &RuntimePolicy::default()).unwrap();

        let config = FitConfig {
            max_iterations: 30,
            gradient_tolerance: 1e-3,
            objective_tolerance: 1e-4,
            initial_step: 1.0,
            ..FitConfig::default()
        };

        let result = fit_rtr(
            &initial_model,
            &population,
            &RuntimePolicy::default(),
            &config,
        )
        .unwrap();

        assert_eq!(result.optimizer, "riemannian_trust_region_product_manifold");
        assert!(
            result.objective < initial_obj,
            "RTR objective {} must decrease below initial {}",
            result.objective,
            initial_obj
        );
        assert!(!result.iterations.is_empty());
        assert!(
            result.converged,
            "RTR should converge on this well-conditioned synthetic population within the \
             iteration budget (issue #115): {:?}",
            result.iterations
        );
        assert!(
            result
                .iterations
                .iter()
                .all(|iter| iter.used_curvature_fallback != Some(true)),
            "the curvature-disagreement fallback (issue #144) must not fire on a well-conditioned \
             fixture: {:?}",
            result.iterations
        );
    }

    /// Issue #152: `Rtr`'s `ImplicitAdjoint` backend (matrix-free `RtrHessianAction`) must reach
    /// the same fit as its `FullImplicitClosure` default (dense `RtrHessianAction`) on the same
    /// fixture `riemannian_trust_region_optimizer_converges_on_synthetic_population` uses. Compares
    /// only the final `objective`/`converged` outcome, not the iteration trace: the two backends
    /// take different floating-point paths (dense matvec vs. per-subject jet contraction), so
    /// individual trust-region accept/reject decisions could in principle diverge at
    /// floating-point-noise boundaries even though the underlying math is exact either way.
    #[test]
    fn riemannian_trust_region_matrix_free_backend_matches_dense_backend() {
        let true_cl = 4.0;
        let true_v = 20.0;
        let true_sigma = 0.5;

        let etas = [
            (-0.1, 0.05),
            (0.12, -0.08),
            (-0.05, -0.1),
            (0.08, 0.15),
            (-0.15, -0.02),
            (0.02, 0.09),
        ];
        let noise = [0.1, -0.2, 0.3, -0.1, 0.2];
        let population = synthetic_population(true_cl, true_v, &etas, true_sigma, &noise);
        let initial_model = iv_model(3.0, 25.0, [[0.09, 0.0], [0.0, 0.09]], 0.8);

        let config = FitConfig {
            max_iterations: 30,
            gradient_tolerance: 1e-3,
            objective_tolerance: 1e-4,
            initial_step: 1.0,
            ..FitConfig::default()
        };

        let dense_result = fit_rtr(
            &initial_model,
            &population,
            &RuntimePolicy::default(),
            &config,
        )
        .unwrap();

        let adjoint_policy = RuntimePolicy {
            laplace_gradient_backend: mantra_model::LaplaceGradientBackend::ImplicitAdjoint,
            ..RuntimePolicy::default()
        };
        let matrix_free_result =
            fit_rtr(&initial_model, &population, &adjoint_policy, &config).unwrap();

        assert_eq!(dense_result.converged, matrix_free_result.converged);
        let relative_diff = (dense_result.objective - matrix_free_result.objective).abs()
            / dense_result.objective.abs().max(1.0);
        assert!(
            relative_diff < 1e-6,
            "dense objective {} vs. matrix-free objective {} (relative diff {relative_diff})",
            dense_result.objective,
            matrix_free_result.objective
        );
    }

    #[test]
    fn fit_is_bitwise_identical_across_thread_counts() {
        let true_cl = 4.0;
        let true_v = 20.0;
        let true_sigma = 0.5;
        let etas = [
            (0.1, -0.05),
            (-0.08, 0.12),
            (0.05, 0.03),
            (-0.15, -0.02),
            (0.02, 0.09),
        ];
        let noise = [0.1, -0.2, 0.3, -0.1, 0.2];
        let population = synthetic_population(true_cl, true_v, &etas, true_sigma, &noise);
        let initial_model = iv_model(3.5, 22.0, [[0.05, 0.0], [0.0, 0.05]], 0.6);

        let config = FitConfig {
            max_iterations: 2,
            gradient_tolerance: 1e-4,
            objective_tolerance: 1e-4,
            initial_step: 1.0,
            ..FitConfig::default()
        };

        let policy_1 = RuntimePolicy {
            num_threads: Some(1),
            ..RuntimePolicy::default()
        };
        let policy_4 = RuntimePolicy {
            num_threads: Some(4),
            ..RuntimePolicy::default()
        };

        let fit_1 = fit_with_optimizer(
            OptimizerKind::NaturalGradient,
            &initial_model,
            &population,
            &policy_1,
            &config,
        )
        .unwrap();

        let fit_4 = fit_with_optimizer(
            OptimizerKind::NaturalGradient,
            &initial_model,
            &population,
            &policy_4,
            &config,
        )
        .unwrap();

        assert_eq!(fit_1.objective, fit_4.objective);
        assert_eq!(fit_1.converged, fit_4.converged);
        assert_eq!(fit_1.iterations.len(), fit_4.iterations.len());
        for (it_1, it_4) in fit_1.iterations.iter().zip(&fit_4.iterations) {
            assert_eq!(it_1.objective, it_4.objective);
            assert_eq!(it_1.gradient_norm, it_4.gradient_norm);
            assert_eq!(it_1.step, it_4.step);
        }
    }

    #[test]
    fn test_dynamic_subject_retry_and_recovery() {
        use mantra_data::{compile_events, EventKind, EventRecord};
        use mantra_model::UnidentifiableEtaPolicy;

        let mut records = Vec::new();
        let mut source_row = 0;
        let times = [0.5, 1.0, 2.0, 4.0, 8.0];
        let noise_units = NOISE_UNITS;

        // Subjects 0..5 with standard dose 100.0
        for (subject_index, (eta_cl, eta_v)) in ETAS.iter().enumerate() {
            let subject = SubjectId(format!("subject-{subject_index:02}"));
            records.push(EventRecord {
                endpoint: None,
                subject: subject.clone(),
                time: 0.0,
                order: Some(0),
                source_row,
                event: EventKind::BolusDose { amount: 100.0 },
            });
            source_row += 1;
            let cl_i = TRUTH_CL * eta_cl.exp();
            let v_i = TRUTH_V * eta_v.exp();
            let k = cl_i / v_i;
            for (time_index, time) in times.iter().enumerate() {
                let prediction = 100.0 / v_i * (-k * time).exp();
                let noise =
                    noise_units[(subject_index * times.len() + time_index) % noise_units.len()];
                records.push(EventRecord {
                    endpoint: None,
                    subject: subject.clone(),
                    time: *time,
                    order: None,
                    source_row,
                    event: EventKind::Observation {
                        value: prediction + TRUTH_SIGMA_ADD * noise,
                    },
                });
                source_row += 1;
            }
        }

        // Subject 6 with smaller dose 60.0, which causes it to have low Fisher info at initial parameters
        let s6 = SubjectId("subject-06".into());
        records.push(EventRecord {
            endpoint: None,
            subject: s6.clone(),
            time: 0.0,
            order: Some(0),
            source_row,
            event: EventKind::BolusDose { amount: 60.0 },
        });
        source_row += 1;
        let cl_6 = TRUTH_CL;
        let v_6 = TRUTH_V;
        let k_6 = cl_6 / v_6;
        for (time_index, time) in times.iter().enumerate() {
            let prediction = 60.0 / v_6 * (-k_6 * time).exp();
            let noise = noise_units[time_index % noise_units.len()];
            records.push(EventRecord {
                endpoint: None,
                subject: s6.clone(),
                time: *time,
                order: None,
                source_row,
                event: EventKind::Observation {
                    value: prediction + TRUTH_SIGMA_ADD * noise,
                },
            });
            source_row += 1;
        }

        let population = compile_events(&records).unwrap();
        assert_eq!(population.subjects.len(), 7);

        let initial = perturbed_initial_model();
        let config = FitConfig {
            max_iterations: 30,
            ..FitConfig::default()
        };

        // 1. Without capture_subject_failures: fitting fails immediately
        let default_policy = RuntimePolicy {
            capture_subject_failures: false,
            unidentifiable_eta_policy: UnidentifiableEtaPolicy::StrictError,
            identifiability_threshold: 20.0,
            ..RuntimePolicy::default()
        };
        let res_default = fit_natural_gradient(&initial, &population, &default_policy, &config);
        assert!(
            res_default.is_err(),
            "fitting should fail when a subject fails and capture is disabled"
        );

        // 2. With capture_subject_failures=true and retry_captured_subjects=true (default):
        // Subject-06 fails initially, but is retried and recovered as the model moves towards truth.
        let retry_policy = RuntimePolicy {
            capture_subject_failures: true,
            retry_captured_subjects: true,
            unidentifiable_eta_policy: UnidentifiableEtaPolicy::StrictError,
            identifiability_threshold: 20.0,
            ..RuntimePolicy::default()
        };
        let res_retry =
            fit_natural_gradient(&initial, &population, &retry_policy, &config).unwrap();
        assert_eq!(
            res_retry.population_evaluation.evaluated_subjects, 7,
            "Subject-06 should have been retried and recovered"
        );
        assert!(
            res_retry.population_evaluation.failures.is_empty(),
            "All 7 subjects should evaluate without failure"
        );

        // 3. With capture_subject_failures=true and retry_captured_subjects=false:
        // Subject-06 fails initially and remains permanently excluded.
        let no_retry_policy = RuntimePolicy {
            capture_subject_failures: true,
            retry_captured_subjects: false,
            unidentifiable_eta_policy: UnidentifiableEtaPolicy::StrictError,
            identifiability_threshold: 20.0,
            ..RuntimePolicy::default()
        };
        let res_no_retry =
            fit_natural_gradient(&initial, &population, &no_retry_policy, &config).unwrap();
        assert_eq!(
            res_no_retry.population_evaluation.evaluated_subjects, 6,
            "Subject-06 should remain excluded when retry is disabled"
        );
        assert_eq!(res_no_retry.population_evaluation.failed_subjects, 1);
        assert_eq!(res_no_retry.population_evaluation.failures.len(), 1);
        assert_eq!(
            res_no_retry.population_evaluation.failures[0].subject.0,
            "subject-06"
        );

        // 4. Verify BFGS also respects retry vs permanent exclusion
        let res_bfgs_retry = fit_bfgs(&initial, &population, &retry_policy, &config).unwrap();
        assert_eq!(res_bfgs_retry.population_evaluation.evaluated_subjects, 7);

        let res_bfgs_no_retry = fit_bfgs(&initial, &population, &no_retry_policy, &config).unwrap();
        assert_eq!(
            res_bfgs_no_retry.population_evaluation.evaluated_subjects,
            6
        );
        assert_eq!(res_bfgs_no_retry.population_evaluation.failures.len(), 1);
    }

    /// Same low-Fisher-info-subject recipe as [`test_dynamic_subject_retry_and_recovery`]'s
    /// `no_retry_policy` case, but built to exercise a different code path: that test asserts on
    /// `PopulationEvaluation`/`finalize_result`'s `permanently_excluded` accounting, while this one
    /// asserts that the same hard per-subject failure, encountered inside an *intermediate*
    /// `full_gradient`/closure evaluation (`FullImplicitClosure` is the default backend), is also
    /// surfaced into `FitResult.boundary_diagnostics` via `InformationDecomposition.failed_subjects`
    /// (issue #157) — not just silently dropped once at least one subject still succeeds.
    fn low_fisher_info_population() -> mantra_data::SegmentedPopulation {
        use mantra_data::{compile_events, EventKind, EventRecord};

        let mut records = Vec::new();
        let mut source_row = 0;
        let times = [0.5, 1.0, 2.0, 4.0, 8.0];
        let noise_units = NOISE_UNITS;

        for (subject_index, (eta_cl, eta_v)) in ETAS.iter().enumerate() {
            let subject = SubjectId(format!("subject-{subject_index:02}"));
            records.push(EventRecord {
                endpoint: None,
                subject: subject.clone(),
                time: 0.0,
                order: Some(0),
                source_row,
                event: EventKind::BolusDose { amount: 100.0 },
            });
            source_row += 1;
            let cl_i = TRUTH_CL * eta_cl.exp();
            let v_i = TRUTH_V * eta_v.exp();
            let k = cl_i / v_i;
            for (time_index, time) in times.iter().enumerate() {
                let prediction = 100.0 / v_i * (-k * time).exp();
                let noise =
                    noise_units[(subject_index * times.len() + time_index) % noise_units.len()];
                records.push(EventRecord {
                    endpoint: None,
                    subject: subject.clone(),
                    time: *time,
                    order: None,
                    source_row,
                    event: EventKind::Observation {
                        value: prediction + TRUTH_SIGMA_ADD * noise,
                    },
                });
                source_row += 1;
            }
        }

        let s6 = SubjectId("subject-06".into());
        records.push(EventRecord {
            endpoint: None,
            subject: s6.clone(),
            time: 0.0,
            order: Some(0),
            source_row,
            event: EventKind::BolusDose { amount: 60.0 },
        });
        source_row += 1;
        let cl_6 = TRUTH_CL;
        let v_6 = TRUTH_V;
        let k_6 = cl_6 / v_6;
        for (time_index, time) in times.iter().enumerate() {
            let prediction = 60.0 / v_6 * (-k_6 * time).exp();
            let noise = noise_units[time_index % noise_units.len()];
            records.push(EventRecord {
                endpoint: None,
                subject: s6.clone(),
                time: *time,
                order: None,
                source_row,
                event: EventKind::Observation {
                    value: prediction + TRUTH_SIGMA_ADD * noise,
                },
            });
            source_row += 1;
        }

        compile_events(&records).unwrap()
    }

    #[test]
    fn fit_result_flags_failed_closure_subjects_seen_during_optimization() {
        use mantra_model::UnidentifiableEtaPolicy;

        let population = low_fisher_info_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy {
            capture_subject_failures: true,
            retry_captured_subjects: false,
            unidentifiable_eta_policy: UnidentifiableEtaPolicy::StrictError,
            identifiability_threshold: 20.0,
            ..RuntimePolicy::default()
        };
        let config = FitConfig {
            max_iterations: 5,
            ..FitConfig::default()
        };
        let result = fit_fisher(&initial, &population, &policy, &config).unwrap();
        assert!(
            result
                .boundary_diagnostics
                .iter()
                .any(|line| line.contains("failed evaluation entirely")),
            "expected a failed-closure-subject diagnostic, got {:?}",
            result.boundary_diagnostics
        );
    }

    #[test]
    fn fit_result_omits_failed_closure_diagnostic_on_a_normal_run() {
        let population = truth_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let config = FitConfig {
            max_iterations: 3,
            ..FitConfig::default()
        };
        let result = fit_fisher(&initial, &population, &policy, &config).unwrap();
        assert!(
            !result
                .boundary_diagnostics
                .iter()
                .any(|line| line.contains("failed evaluation entirely")),
            "did not expect a failed-closure diagnostic on a well-conditioned run, got {:?}",
            result.boundary_diagnostics
        );
    }

    /// Consumption-gap half of issue #157: `PopulationLaplaceAdjointGradient.failed_subjects` was
    /// already computed (issue #154's own scaffolding) but never read by the `ImplicitAdjoint`
    /// backend branch of `full_gradient` until now.
    #[test]
    fn fit_result_flags_failed_closure_subjects_via_implicit_adjoint_backend() {
        use mantra_model::{LaplaceGradientBackend, UnidentifiableEtaPolicy};

        let population = low_fisher_info_population();
        let initial = perturbed_initial_model();
        let policy = RuntimePolicy {
            capture_subject_failures: true,
            retry_captured_subjects: false,
            unidentifiable_eta_policy: UnidentifiableEtaPolicy::StrictError,
            identifiability_threshold: 20.0,
            laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
            ..RuntimePolicy::default()
        };
        let config = FitConfig {
            max_iterations: 5,
            ..FitConfig::default()
        };
        let result = fit_fisher(&initial, &population, &policy, &config).unwrap();
        assert!(
            result
                .boundary_diagnostics
                .iter()
                .any(|line| line.contains("failed evaluation entirely")),
            "expected a failed-closure-subject diagnostic via the ImplicitAdjoint backend, got {:?}",
            result.boundary_diagnostics
        );
    }

    /// Issue #190: `Auto`'s rank test must flag an exactly uninformed coordinate and an exactly
    /// collinear pair (the eta=0 block's two degeneracy shapes for transform shape parameters),
    /// but not a full-rank block that is merely ill-conditioned — otherwise `Auto` would leave the
    /// default metric on ordinary models.
    #[test]
    fn fixed_effect_metric_rank_test_flags_only_numerical_rank_deficiency() {
        let zero_row = vec![
            vec![4.0e5, 1.0e4, 0.0],
            vec![1.0e4, 2.0e5, 0.0],
            vec![0.0, 0.0, 0.0],
        ];
        assert!(fixed_effect_metric_is_degenerate(&zero_row));

        // Third coordinate exactly -2x the first: shash's eta=0 epsilon/log_CL collinearity shape.
        let a = [1.0, 0.3, -2.0];
        let b = [0.2, 1.0, -0.4];
        let collinear: Vec<Vec<f64>> = (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| 3.0e5 * a[i] * a[j] + 1.0e5 * b[i] * b[j])
                    .collect()
            })
            .collect();
        assert!(fixed_effect_metric_is_degenerate(&collinear));

        // Correlation 0.999999 between two coordinates on wildly different scales: condition
        // number ~1e13 in raw units, but full numerical rank (correlation pivot ~2e-6).
        let rho = 0.999_999;
        let (s1, s2) = (1.0e6_f64.sqrt(), 1.0e-3_f64.sqrt());
        let ill_conditioned = vec![vec![s1 * s1, rho * s1 * s2], vec![rho * s1 * s2, s2 * s2]];
        assert!(!fixed_effect_metric_is_degenerate(&ill_conditioned));
        let rank = fixed_effect_metric_rank_diagnostic(&ill_conditioned);
        assert!(rank.min_correlation_pivot > 1e-6 && rank.min_correlation_pivot < 1e-5);

        assert!(!fixed_effect_metric_is_degenerate(&[
            vec![2.0, 0.5],
            vec![0.5, 1.0]
        ]));
    }

    /// Issue #200: `rejection_detail` is additive on the wire (an older trace without it still
    /// loads, and an iteration without a failure does not serialize the key) and bounded.
    #[test]
    fn rejection_detail_is_optional_on_the_wire_and_truncated() {
        let old: FitIteration = serde_json::from_str(
            r#"{"iteration":0,"objective":1.0,"gradient_norm":2.0,"step":0.0,
                "rejection_reason":"candidate-evaluation-error"}"#,
        )
        .unwrap();
        assert_eq!(old.rejection_detail, None);
        assert!(!serde_json::to_string(&old)
            .unwrap()
            .contains("rejection_detail"));

        let long = MantraError::Numerical("x".repeat(1000));
        let detail = rejection_detail(&long);
        assert_eq!(detail.chars().count(), REJECTION_DETAIL_MAX_CHARS + 3);
        assert!(detail.ends_with("..."));
        let multibyte = MantraError::Numerical("é".repeat(1000));
        assert!(rejection_detail(&multibyte).ends_with("..."));
        assert_eq!(
            rejection_detail(&MantraError::Numerical("short".into())),
            "numerical failure: short"
        );
    }

    /// Issue #200: the residual-metric fallback must trigger on an exactly-zero (or non-finite)
    /// diagonal entry, which the ridge would otherwise turn into a `1/metric_ridge` inverse metric,
    /// and leave every ordinary positive block (however small next to another) on the expected
    /// information.
    #[test]
    fn residual_metric_degeneracy_flags_only_an_uninformed_coordinate() {
        assert!(expected_information_metric_is_degenerate(&[vec![0.0]]));
        assert!(expected_information_metric_is_degenerate(&[
            vec![300.0, 0.0],
            vec![0.0, 0.0]
        ]));
        assert!(expected_information_metric_is_degenerate(&[vec![f64::NAN]]));
        assert!(!expected_information_metric_is_degenerate(&[]));
        assert!(!expected_information_metric_is_degenerate(&[vec![2.0e-3]]));
        assert!(!expected_information_metric_is_degenerate(&[
            vec![4.0e5, 0.0],
            vec![0.0, 1.0e-2]
        ]));
    }

    /// Issue #81 axis 3 phase 11: `omega_expected_information_metric` must not leave a degenerate
    /// (near-zero) diagonal entry for an Omega coordinate touching a random effect referenced only
    /// by a residual-effect binding (zero mean sensitivity) — the exact bug found while scoping
    /// this phase (`Rtr`'s trust-region step froze every other coordinate once the metric ridge
    /// turned that exact zero into a near-zero divisor). `ETA_SIGMA` here drives nothing structural
    /// at all; only `ETA_CL` drives `CL_i`.
    #[test]
    fn omega_metric_is_not_degenerate_for_a_residual_only_random_effect() {
        use mantra_data::{DoseAdministration, EventKind, EventRecord};
        use mantra_model::{
            AdministrationRoute, Endpoint, Expression, IndividualParameter, ObservationLikelihood,
            ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
            RandomEffectLevel, ResidualEffectBinding, StructuralComponent, Unit,
        };
        use std::collections::BTreeMap;

        let model = ScientificModel {
            id: SemanticId("omega-metric-residual-only-test".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 4.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_PROP".into()),
                    value: 0.15,
                    unit: Unit::new("1").unwrap(),
                    domain: ParameterDomain::Nonnegative,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                id: SemanticId("IIV".into()),
                effects: vec![SemanticId("ETA_CL".into()), SemanticId("ETA_SIGMA".into())],
                covariance: vec![vec![0.25, 0.0], vec![0.0, 0.2]],
                level: RandomEffectLevel::Subject,
                same: Vec::new(),
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
                initial_state: BTreeMap::new(),
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::ProportionalNormal {
                    sigma_prop: SemanticId("SIGMA_PROP".into()),
                },
            }],
            covariates: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            bounded_variability: Vec::new(),
            residual_effects: vec![ResidualEffectBinding {
                id: SemanticId("ROG_SIGMA_PROP".into()),
                scale: SemanticId("SIGMA_PROP".into()),
                effect: SemanticId("ETA_SIGMA".into()),
            }],
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
        }
        .compile()
        .unwrap();

        let dose = |id: &str, row: usize| EventRecord {
            endpoint: None,
            subject: SubjectId(id.into()),
            time: 0.0,
            order: Some(0),
            source_row: row,
            event: EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        };
        let observe = |id: &str, row: usize, time: f64, value: f64| EventRecord {
            endpoint: None,
            subject: SubjectId(id.into()),
            time,
            order: None,
            source_row: row,
            event: EventKind::Observation { value },
        };
        let mut subjects = Vec::new();
        for i in 0..8 {
            let id = format!("s{i}");
            let dv = 2.5 + 0.1 * (i as f64);
            subjects.push(mantra_data::SubjectEvents {
                subject: SubjectId(id.clone()),
                events: vec![
                    dose(&id, 0),
                    observe(&id, 1, 1.0, dv),
                    observe(&id, 2, 4.0, dv * 0.6),
                ],
            });
        }
        let total_records = subjects.iter().map(|s| s.events.len()).sum();
        let population = mantra_data::SegmentedPopulation {
            subjects,
            total_records,
            declarations: Default::default(),
        };

        let policy = RuntimePolicy::default();
        let values =
            omega_expected_information_metric(&model, &population, &policy, 1e-4, None).unwrap();
        assert!(
            !expected_information_metric_is_degenerate(&values),
            "expected the empirical-score fallback to produce a non-degenerate Omega metric, got \
             {values:?}"
        );
        let (expected, switched) = OMEGA_METRIC_ASSEMBLIES.with(|c| *c.borrow());
        assert_eq!(
            (expected, switched),
            (0, 1),
            "expected exactly one empirical-score fallback assembly"
        );
    }

    /// The default `Auto` must reproduce the historical eta=0 fit bit for bit on a model whose
    /// eta=0 fixed block has full rank — same objective, model, trace, diagnostics, and metric
    /// description (no switch happened, so nothing to declare).
    #[test]
    fn auto_fixed_effect_metric_is_bitwise_identical_to_eta_zero_on_a_full_rank_model() {
        let etas = [
            (0.1, -0.05),
            (-0.08, 0.12),
            (0.05, 0.03),
            (-0.15, -0.02),
            (0.02, 0.09),
        ];
        let noise = [0.1, -0.2, 0.3, -0.1, 0.2];
        let population = synthetic_population(4.0, 20.0, &etas, 0.5, &noise);
        let initial = iv_model(3.5, 22.0, [[0.05, 0.0], [0.0, 0.05]], 0.6);
        let policy = RuntimePolicy::default();
        for optimizer in [OptimizerKind::Rtr, OptimizerKind::NaturalGradient] {
            let run = |metric| {
                let config = FitConfig {
                    max_iterations: 3,
                    fixed_effect_metric: metric,
                    ..FitConfig::default()
                };
                fit_with_optimizer(optimizer, &initial, &population, &policy, &config).unwrap()
            };
            assert_eq!(FixedEffectMetric::default(), FixedEffectMetric::Auto);
            let eta_zero = run(FixedEffectMetric::EtaZeroExpected);
            let auto = run(FixedEffectMetric::Auto);
            assert_eq!(eta_zero.objective.to_bits(), auto.objective.to_bits());
            assert_eq!(eta_zero.model, auto.model);
            assert_eq!(eta_zero.iterations, auto.iterations);
            assert_eq!(eta_zero.boundary_diagnostics, auto.boundary_diagnostics);
            assert_eq!(eta_zero.metric, auto.metric);
            assert!(!auto.metric.contains("overridden"));
        }
    }

    /// The first `n` subjects of issue #110's `box_cox`-declared truth-recovery fixture, started
    /// from that study's perturbed start (`lambda = 0.2`).
    fn box_cox_declared_fixture(
        n: usize,
    ) -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
        let plan = load_model_package(include_bytes!(
            "../../../validation/random_effect_transforms/reports/shash_skew_only.declared_box_cox.perturbed_start.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../validation/random_effect_transforms/fixtures/shash_skew_only.events.json"
        ))
        .unwrap()
        .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        let keep: BTreeSet<SubjectId> = population
            .subjects
            .iter()
            .take(n)
            .map(|subject| subject.subject.clone())
            .collect();
        let population = population.filter_subjects(|subject| keep.contains(&subject.subject));
        (plan, population)
    }

    /// Issue #190: on a declared-transform model the eta=0 fixed block is rank-deficient, so
    /// `Auto` must switch to conditional Gauss-Newton and say so in the fit's diagnostics and
    /// metric description — never silently.
    #[test]
    fn auto_fixed_effect_metric_switches_on_a_transform_model_and_reports_it() {
        let (plan, population) = box_cox_declared_fixture(24);
        let config = FitConfig {
            max_iterations: 2,
            fixed_effect_metric: FixedEffectMetric::Auto,
            ..FitConfig::default()
        };
        let fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan,
            &population,
            &RuntimePolicy::default(),
            &config,
        )
        .unwrap();
        assert!(
            fit.boundary_diagnostics
                .iter()
                .any(|d| d.contains("fixed_effect_metric = Auto replaced")),
            "{:?}",
            fit.boundary_diagnostics
        );
        assert!(fit
            .metric
            .contains("auto: individual_expected_fim_at_eta_zero"));
    }

    /// Issue #190's failure mode, in miniature: under the default eta=0 fixed block RTR's
    /// curvature-disagreement fallback fires on every attempted iteration of a `box_cox` model
    /// (the Riemannian gradient is almost entirely along the uninformed shape coordinate), while
    /// the conditional Gauss-Newton block lets tCG run and reaches a lower objective from the
    /// same start in the same budget.
    #[test]
    #[ignore = "heavy: run with just check-heavy"]
    fn conditional_gauss_newton_fixed_metric_unblocks_rtr_on_a_transform_model() {
        let (plan, population) = box_cox_declared_fixture(24);
        let run = |metric| {
            let config = FitConfig {
                max_iterations: 4,
                fixed_effect_metric: metric,
                ..FitConfig::default()
            };
            fit_with_optimizer(
                OptimizerKind::Rtr,
                &plan,
                &population,
                &RuntimePolicy::default(),
                &config,
            )
            .unwrap()
        };
        let fallback_flags = |fit: &FitResult| -> Vec<bool> {
            fit.iterations
                .iter()
                .filter_map(|iteration| iteration.used_curvature_fallback)
                .collect()
        };
        let default = run(FixedEffectMetric::EtaZeroExpected);
        let gauss_newton = run(FixedEffectMetric::ConditionalGaussNewton);
        let default_flags = fallback_flags(&default);
        assert!(!default_flags.is_empty() && default_flags.iter().all(|used| *used));
        assert!(fallback_flags(&gauss_newton).iter().all(|used| !*used));
        assert!(
            gauss_newton.objective < default.objective,
            "conditional Gauss-Newton {} vs eta=0 {}",
            gauss_newton.objective,
            default.objective
        );
    }

    /// A non-default fixed-effect metric is rejected, not silently ignored, by every optimizer
    /// without a Fisher-type fixed-effect metric block.
    #[test]
    fn fixed_effect_metric_is_rejected_for_optimizers_without_a_fisher_block() {
        let etas = [(0.1, -0.05), (-0.08, 0.12), (0.05, 0.03)];
        let noise = [0.1, -0.2, 0.3];
        let population = synthetic_population(4.0, 20.0, &etas, 0.5, &noise);
        let initial = iv_model(3.5, 22.0, [[0.05, 0.0], [0.0, 0.05]], 0.6);
        let config = FitConfig {
            max_iterations: 1,
            fixed_effect_metric: FixedEffectMetric::ConditionalGaussNewton,
            ..FitConfig::default()
        };
        for optimizer in [
            OptimizerKind::Euclidean,
            OptimizerKind::Bfgs,
            OptimizerKind::Lbfgs,
            OptimizerKind::JointSimultaneous,
        ] {
            match fit_with_optimizer(
                optimizer,
                &initial,
                &population,
                &RuntimePolicy::default(),
                &config,
            ) {
                Err(MantraError::Validation(message)) => {
                    assert!(message.contains("issue #190"), "{optimizer:?}: {message}")
                }
                other => panic!("{optimizer:?}: expected a rejection, got {other:?}"),
            }
        }
    }

    /// The conditional Gauss-Newton block is assembled with the same deterministic per-subject
    /// reduction as every other operator, so a fit using it stays bitwise identical across
    /// thread counts.
    #[test]
    fn conditional_gauss_newton_fixed_metric_is_bitwise_identical_across_thread_counts() {
        let etas = [
            (0.1, -0.05),
            (-0.08, 0.12),
            (0.05, 0.03),
            (-0.15, -0.02),
            (0.02, 0.09),
        ];
        let noise = [0.1, -0.2, 0.3, -0.1, 0.2];
        let population = synthetic_population(4.0, 20.0, &etas, 0.5, &noise);
        let initial = iv_model(3.5, 22.0, [[0.05, 0.0], [0.0, 0.05]], 0.6);
        let config = FitConfig {
            max_iterations: 2,
            fixed_effect_metric: FixedEffectMetric::ConditionalGaussNewton,
            ..FitConfig::default()
        };
        let run = |threads| {
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            };
            fit_with_optimizer(OptimizerKind::Rtr, &initial, &population, &policy, &config).unwrap()
        };
        let one = run(1);
        let four = run(4);
        assert_eq!(one.objective.to_bits(), four.objective.to_bits());
        assert_eq!(one.model, four.model);
        assert_eq!(one.iterations, four.iterations);
    }
}
