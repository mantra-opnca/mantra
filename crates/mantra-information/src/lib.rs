//! Explicitly typed information operators.

#![allow(clippy::type_complexity)]

mod agq_closure;
pub use agq_closure::{
    population_agq_nll_gradient_cached, population_agq_nll_observed_hessian_cached,
    subject_agq_closure_cached, PopulationAgqGradient, SubjectAgqClosure,
};
pub mod block_evaluations;
pub mod efficient_information;
pub mod score_calibration;
pub mod score_shapes;
pub mod score_test;
pub use block_evaluations::{
    BlockEvaluation, BlockEvaluationReport, BlockEvaluations, BlockKind, BlockReader,
    EvaluatedBlock, ObjectiveEvaluation,
};
mod latent_elimination;
mod log_sum_exp_mixture;
pub use latent_elimination::BlockRegularization;
mod factored_adjoint;
mod moving_basis;
pub use moving_basis::MovingBasis;
mod omega_cell_fold;
pub use omega_cell_fold::OmegaCellFold;
mod perturbed_plans;
mod subject_axis;
mod third_order_jet_memo;
mod whitened_eta;
pub use third_order_jet_memo::ThirdOrderJetMemo;

pub mod checkpointed_adjoint;
pub mod contracted_adjoint;
pub mod contracted_curvature;
pub mod event_time_information;
mod population_conditional_nll_closure;
pub mod subject_gradient;
pub use population_conditional_nll_closure::{
    population_conditional_nll_implicit_function_theorem_closure,
    population_laplace_nll_implicit_adjoint_gradient,
    population_laplace_nll_implicit_adjoint_gradient_batched_cached,
    population_laplace_nll_implicit_adjoint_gradient_cached,
    population_laplace_nll_implicit_adjoint_gradient_cached_shared,
    population_laplace_nll_implicit_adjoint_gradient_contracted,
    population_laplace_nll_implicit_adjoint_gradient_network_forward,
    population_laplace_nll_implicit_adjoint_gradient_network_reverse,
    population_laplace_nll_implicit_function_theorem_closure,
    population_laplace_nll_implicit_function_theorem_closure_cached,
    population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged,
    population_laplace_nll_implicit_function_theorem_closure_subject_level_cached,
    population_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached,
    subject_half_logdet_and_gradient_at, subject_half_logdet_jet_at,
    subject_implicit_eta_theta_sensitivity, subject_implicit_function_theorem_closure,
    subject_implicit_function_theorem_closure_with_precomputed,
    subject_implicit_function_theorem_closure_with_precomputed_cached,
    subject_laplace_implicit_adjoint_gradient,
    subject_laplace_implicit_adjoint_gradient_with_precomputed,
    subject_laplace_implicit_adjoint_gradient_with_precomputed_cached,
    subject_laplace_implicit_function_theorem_closure,
    subject_laplace_implicit_function_theorem_closure_with_precomputed,
    subject_laplace_implicit_function_theorem_closure_with_precomputed_cached,
    subject_moving_half_logdet_and_gradient_at, subject_moving_half_logdet_jet_at,
    subject_moving_joint_blocks_at, subject_moving_joint_gradient_at,
    subject_moving_joint_gradient_in_program, subject_whitened_joint_blocks_at,
    subjects_moving_joint_gradients_at, theta_parameter_names, ContractedAdjointGradient,
    LaplaceClosureSubjectLevel, OmegaPrecomputedDerivatives, PopulationGradientDecomposition,
    PopulationGradientKind, PopulationGradientVector, PopulationLaplaceAdjointGradient,
    SubjectGradientContribution, SubjectGradientProgram, SubjectImplicitFunctionTheoremClosure,
    SubjectJointBlocks, SubjectJointGradient, SubjectJointGradientBlocks,
    SubjectLaplaceAdjointGradient, SubjectLaplaceImplicitFunctionTheoremClosure, SubjectLogDetJet,
    SubjectSensitivityMap,
};

mod occasion_population_closure;
pub use occasion_population_closure::{
    occasion_model_at_theta, occasion_theta_coordinates, population_occasion_laplace_nll_closure,
    population_occasion_laplace_nll_closure_batched, subject_occasion_laplace_closure,
    LogdetGradientCandidate, OccasionClosureSettings, OccasionPopulationClosure,
    SubjectOccasionLaplaceClosure,
};

mod occasion_exact_closure;
pub use occasion_exact_closure::subject_occasion_exact_laplace_closure;

pub mod segmentation_report;
pub mod segmented_mixture_closure;

mod group_population_closure;
pub use group_population_closure::{
    group_model_at_theta, group_theta_coordinates, population_group_laplace_nll_closure,
    population_group_laplace_nll_closure_batched, GroupLaplaceClosure, GroupPopulationClosure,
};

mod group_chain_population_closure;
pub use group_chain_population_closure::{
    group_chain_model_at_theta, group_chain_theta_coordinate_targets,
    group_chain_theta_coordinates, group_chain_theta_parameter_names,
    population_group_chain_laplace_nll_closure, population_group_chain_laplace_nll_closure_batched,
    GroupChainLaplaceClosure, GroupChainPopulationClosure,
};

mod group_occasion_population_closure;
pub use group_occasion_population_closure::{
    group_occasion_model_at_theta, group_occasion_theta_coordinates,
    population_group_occasion_laplace_nll_closure,
    population_group_occasion_laplace_nll_closure_batched, GroupOccasionLaplaceClosure,
    GroupOccasionPopulationClosure,
};

mod laplace_block_curvature;
pub use laplace_block_curvature::{
    group_block_curvatures, group_chain_block_curvatures, group_occasion_block_curvatures,
};
mod occasion_information;
pub use occasion_information::{
    occasion_expected_information_blocks_cached, occasion_fixed_information_at_conditional_modes,
    OccasionExpectedInformationBlocks,
};

mod group_information;
pub use group_information::{
    group_expected_information_blocks_cached, group_fixed_information_at_conditional_modes,
    group_fixed_information_at_zero, GroupExpectedInformationBlocks,
};

mod group_chain_information;
pub use group_chain_information::{
    group_chain_expected_information_blocks_cached,
    group_chain_fixed_information_at_conditional_modes, group_chain_fixed_information_at_zero,
    GroupChainExpectedInformationBlocks,
};

mod group_occasion_information;
pub use group_occasion_information::{
    group_occasion_expected_information_blocks_cached,
    group_occasion_fixed_information_at_conditional_modes,
    group_occasion_fixed_information_at_zero, GroupOccasionExpectedInformationBlocks,
};

mod mixture_information;
pub use mixture_information::{
    mask_theta_columns, mask_theta_rows, mask_theta_square, mask_theta_vector,
    mixture_class_omega_override_segment, mixture_hessian_with_weight_coordinates,
    mixture_weight_coordinate_names, population_mixture_agq_nll_closure_cached,
    population_mixture_agq_nll_closure_with_sensitivities_cached,
    population_mixture_agq_nll_gradient_with_sensitivities_cached,
    population_mixture_laplace_nll_implicit_adjoint_gradient_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_batched_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached,
    PopulationMixtureAdjointGradient, PopulationMixtureAdjointWeightBlock,
    PopulationMixtureAgqGradient, PopulationMixtureClassContribution, PopulationMixtureClosure,
    PopulationMixtureWeightBlock, SubjectMixtureWeightGradientContribution,
    SubjectMixtureWeightHessianContribution,
};

mod mixture_hessian_vector;
pub use mixture_hessian_vector::PopulationMixtureLaplaceHessianVectorOperator;

pub mod matrix_free;
pub use matrix_free::{
    directional_laplace_hessian_vector_product, matrix_free_conditional_gauss_newton,
    matrix_free_expected_fim_eta_zero, matrix_free_population_observed_hessian,
    MatrixFreeObservedHessian, MatrixFreeOperator, MatrixFreeWeightedJacobian,
    WeightedRecordSensitivity,
};

mod laplace_hessian_vector;
#[cfg(test)]
pub(crate) mod test_support;
pub use laplace_hessian_vector::{
    matrix_free_conjugate_gradient_solve, FixedEffectSchurComplementOperator, HessianVectorScope,
    PopulationLaplaceHessianVectorOperator, PopulationLaplaceHessianVectorProductWithLogdetTrace,
    SubjectLaplaceHessianVectorOperator, SubjectLaplaceHessianVectorProductWithLogdetTrace,
};

pub mod declared_limits;
pub mod expected_curvature_closure;
mod first_order_extensions;
pub mod first_order_gaussian;
pub mod first_order_marginal;
mod frem_term;
pub mod kalman_information;
pub mod kind_support;
pub mod laplace_expected;
pub mod linearization;
pub mod louis;
pub mod monte_carlo;
pub mod prior_moment_gaussian;
pub use declared_limits::{
    expected_below_limit, laplace_expected_information_under_limits, largest_score_shift,
    monte_carlo_information_under_limits, resolve_limits, with_declared_limits,
    BatchedScoreInformation, ExpectedBelowLimit, LaplaceInformationUnderLimits, ObservationLimit,
    ResolvedLimits, ScoreShift, LAPLACE_EXPECTED_UNDER_LIMITS, LIMIT_INFORMATION_BATCHES,
    QUADRATURE_EXPECTED_UNDER_LIMITS, SCORE_SHIFT_LIMIT,
};
pub use first_order_gaussian::{
    first_order_gaussian_declaration, first_order_gaussian_evaluation, first_order_gaussian_layout,
    first_order_objective_name, FirstOrderBlock, FirstOrderBlockSpan, FirstOrderEndpointScale,
    FirstOrderEvaluation, FirstOrderEvaluationReport, FirstOrderObjectiveDeclaration,
    FirstOrderParameterLayout, FirstOrderSubjectContribution, FirstOrderSubjectFailure,
    FirstOrderSubjectFailureCode, FirstOrderWant, FIRST_ORDER_CONDITIONAL_GAUSSIAN_OBJECTIVE,
    FIRST_ORDER_EVALUATION_SCHEMA, FIRST_ORDER_GAUSSIAN_OBJECTIVE,
};
pub use first_order_marginal::{
    expected_fim_eta_zero_time_derivatives, first_order_fisher_rao_information,
    first_order_fisher_rao_time_derivatives, first_order_law_components, first_order_marginal_law,
    first_order_whitened_tangents, observation_rate_package, FirstOrderInformationVariant,
    FirstOrderLawComponents, FirstOrderLawError, FirstOrderMarginalLaw, FirstOrderRecordCounts,
    FirstOrderSkippedRecords, FirstOrderUnsupportedRecordState, FirstOrderWhitenedTangents,
    RecordTimeDerivative,
};
pub use laplace_expected::{
    laplace_expected_information, laplace_expected_information_with_rule,
    laplace_expected_score_information, laplace_expected_score_information_with_scores,
    FlaggedDraws, LaplaceDrawFailure, LaplaceDraws, LaplaceExpectedInformation,
    LaplaceInformationForm, LaplaceSubjectInformation,
};
pub mod pathway_overlap;
pub use kind_support::{
    kind_label, require_kind_support, served_kinds, EvaluationPoint, REQUESTED_KINDS,
};
pub use monte_carlo::{
    construct_replicate_population, monte_carlo_expected_fim, monte_carlo_expected_fim_with_scores,
    monte_carlo_group_chain_score_information, monte_carlo_group_occasion_score_information,
    monte_carlo_group_score_information, monte_carlo_metric_blocks,
    monte_carlo_occasion_score_information, monte_carlo_score_information,
    MonteCarloInformationConfig, MonteCarloInformationResult, MonteCarloMetricBlocks,
    MonteCarloScoreInformation,
};
pub use pathway_overlap::{
    pathway_overlap, pathway_overlap_refusal, PathwayOverlapCheck, PathwayOverlapOutcome,
    TrajectoryPathwayOverlap, PATHWAY_OVERLAP_NULL_BELOW,
};

use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_engine::{
    evaluate_subject, evaluate_subject_seeded, iov_lumped, solve_cholesky, PredictionRecordState,
    PredictionSensitivity, SubjectModeCache,
};
use mantra_manifolds::CovarianceChart;
#[cfg(test)]
use mantra_manifolds::SpdPoint;
use mantra_model::{
    cholesky, ExecutableModelPlan, GenericOdeSolverPolicy, LaplaceGradientBackend, RecordData,
    ResidualError, RuntimePolicy,
};
use mantra_types::{MantraError, Result, SemanticId, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Dispatches to the masked-eta sibling for a model with one or more `iov_lumped` declarations
/// (issue #183 round 3), otherwise the ordinary first-order-only
/// `simulate_subject_with_sensitivities`. `simulate_subject_with_sensitivities` itself stays
/// permanently guarded against `iov_lumped` models (matching the kappa/Pi occasion path's own
/// first-order-only limits); every expected-information operator in this crate reaches an
/// `iov_lumped` model by calling this instead of the guarded function directly.
fn subject_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionSensitivity>> {
    if model.iov_lumped.is_empty() {
        // Issue #425: through the subject's kernel program where it has one, bit for bit.
        mantra_engine::kernel_program::simulate_subject_with_sensitivities(
            model,
            subject,
            eta,
            generic_ode_solver,
        )
    } else {
        iov_lumped::simulate_subject_with_iov_lumped_sensitivities(model, subject, eta)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InformationKind {
    /// Exact realized-data observed negative Hessian of the adaptive Gauss-Hermite population
    /// objective (issue #252): the second derivative of the same finite-`n` tensor-grid
    /// approximation the value path evaluates, through the conditional mode, the Hessian scale
    /// and every node. Named by its node count so a curvature is never confused with the
    /// `PopulationLaplaceNllObservedHessian` (the `n = 1` case of the same operator), with an
    /// expected information, a score outer product or a Riemannian metric.
    PopulationAgqNllObservedHessian {
        nodes_per_dimension: std::num::NonZeroUsize,
        /// The grid factor the node count is paired with; the curvature of one factor is not the
        /// curvature of the other at a finite `n`.
        #[serde(default, skip_serializing_if = "mantra_model::GridFactor::is_default")]
        grid_factor: mantra_model::GridFactor,
        /// The matrix the grid factor is taken of; likewise part of the curvature it names.
        #[serde(default, skip_serializing_if = "mantra_model::GridAnchor::is_default")]
        anchor: mantra_model::GridAnchor,
    },
    IndividualExpectedFimAtEtaZero,
    /// The fixed effects' expected information over each subject's event times at a zero random
    /// effect (issue #57, `event_time_information`): a `time_to_event` endpoint's integral of
    /// `S h (d ln h)(d ln h)'` over its time at risk, by its process, beside every other
    /// endpoint's per-record Fisher weights. An expectation over the design's outcomes: whether
    /// a record showed its event does not enter.
    EventTimeExpectedInformationAtEtaZero,
    ConditionalGaussNewton,
    PopulationObservedHessian,
    SubjectScoreOuterProduct,
    OmegaExpectedInformationLogCholesky,
    ResidualExpectedInformationLogPositive,
    /// Exact `conditional_nll`-only curvature via the implicit function theorem (issue #25,
    /// Phase 1) — *not* a drop-in replacement for `PopulationObservedHessian`: it deliberately
    /// excludes the Laplace log-determinant's `theta`-sensitivity (see
    /// `population_conditional_nll_closure`'s module doc). Its `random_effect_treatment` states
    /// this exclusion explicitly on every value this crate produces.
    PopulationConditionalNllObservedHessian,
    /// Exact **full** `laplace_nll` curvature (`conditional_nll` plus the log-determinant term)
    /// via the implicit function theorem (issue #27) — the exact closed-form replacement for
    /// `PopulationObservedHessian`'s finite-difference implementation, produced by
    /// `population_laplace_nll_implicit_function_theorem_closure`.
    PopulationLaplaceNllObservedHessian,
    /// Monte Carlo expected Fisher Information Matrix (Spec §6.2, §7.2, AGENTS.md G0 items 4 and 8),
    /// evaluating E_{Y ~ p(Y|theta)} [ score(Y; theta) score(Y; theta)^T ] over stochastic population
    /// replicates drawn with deterministic keyed RNG streams.
    MonteCarloExpectedFim,
    /// The Laplace expected score information (issue #216): `sum_s (1/R) sum_r s s^T`, `s` the
    /// exact `laplace_nll` score of each of `R` virtual subjects simulated per template subject,
    /// over every coordinate (`[fixed; residual; omega_log_cholesky]`), so a null that mixes a
    /// variance component with a residual or a fixed effect is seen before a fit
    /// (`laplace_expected_score_information`). It needs a declared draws request, so the generic
    /// dispatcher refuses it; `mantra identifiability`'s `laplace_expected_score_information`
    /// operator evaluates it.
    LaplaceExpectedScoreInformation,
    /// Exact class-marginalized `laplace_nll` curvature for a `population_mixture`-bearing plan
    /// (issue #175): each class's own exact implicit-function-theorem closure combined via the
    /// posterior-weighted finite-mixture Hessian identity (`mixture_information` module). Only
    /// `MixtureWeights::Fixed` is supported; `Fit` weights are rejected (no simplex chart wired
    /// into the fitting coordinates yet).
    PopulationMixtureLaplaceNllObservedHessian,
    /// The exact observed negative Hessian of the class-marginalized adaptive Gauss-Hermite
    /// objective of a `population_mixture` plan (issue #252), `n` nodes per dimension inside each
    /// class marginal. Reduces to `PopulationMixtureLaplaceNllObservedHessian` at `n = 1`; never
    /// reported as Laplace.
    PopulationMixtureAgqNllObservedHessian {
        nodes_per_dimension: std::num::NonZeroUsize,
        #[serde(default, skip_serializing_if = "mantra_model::GridFactor::is_default")]
        grid_factor: mantra_model::GridFactor,
        #[serde(default, skip_serializing_if = "mantra_model::GridAnchor::is_default")]
        anchor: mantra_model::GridAnchor,
    },
    /// The exact observed negative Hessian of the `LaplaceExpectedCurvatureContinuous`
    /// population objective (issue #222): the one-node Laplace term with the expected-information
    /// curvature, differentiated through the conditional mode. Never reported as Laplace.
    PopulationExpectedCurvatureNllObservedHessian,
    /// Occasion/group generalization of [`InformationKind::IndividualExpectedFimAtEtaZero`]
    /// (issue #81 axis 1 item C, phase C-xiv): the fixed-effect-only Gauss-Newton block at
    /// `latent = 0` (every eta/kappa_occasion/kappa_period/kappa_group at `0`), self-dispatching
    /// on the compiled plan's own occasion/group shape — occasion/period-only, a single
    /// unparented group tier, a connected `group_chain` of any depth, or the group+occasion
    /// combination. Rejected for a plan with neither an occasion nor a group block; use
    /// `IndividualExpectedFimAtEtaZero` there instead. `accumulate_fixed_information`'s own
    /// per-record Gauss-Newton sum stays additive even when its evaluation point came from a
    /// cross-subject joint mode search, so subject/record attribution is populated for every
    /// family (unlike the variance-component sandwich, see
    /// `VarianceComponentExpectedInformationLogCholesky`'s own doc).
    FixedEffectExpectedFimAtLatentZero,
    /// [`InformationKind::FixedEffectExpectedFimAtLatentZero`] at each unit's own joint
    /// conditional mode instead of `latent = 0` — the occasion/group generalization of
    /// [`InformationKind::ConditionalGaussNewton`] (issues #190/#191's rank-deficiency fallback).
    /// "Unit" is one subject for occasion-only, one group for every group-bearing family (the
    /// joint mode is solved across the whole group, but the resulting Gauss-Newton sum stays
    /// record-additive).
    FixedEffectConditionalGaussNewtonLatentModes,
    /// Occasion/group generalization of
    /// [`InformationKind::OmegaExpectedInformationLogCholesky`] (issue #81 axis 1 item C, phase
    /// C-xiv): the dense Omega/Pi/Rho/Sigma_group/residual expected-information sandwich plus
    /// every pairwise cross term, at each unit's own conditional mode, self-dispatching on the
    /// compiled plan's own shape exactly like `FixedEffectExpectedFimAtLatentZero`. Unlike that
    /// kind, this is **not** additive per subject once a group block couples multiple subjects
    /// through a shared `Sigma_group` hub — `subjects`/`records` are left empty for every
    /// group-bearing family, with the reason ("no such split exists") stated in
    /// `random_effect_treatment`, mirroring `MonteCarloExpectedFim`'s own empty-attribution
    /// precedent. For occasion-only (no cross-subject coupling, so mathematically well-defined
    /// per subject) `subjects`/`records` are *also* currently left empty, but for a different,
    /// stated reason: `occasion_expected_information_blocks_cached` does not yet expose that
    /// per-subject split before summing it away — a real follow-up, not attempted this pass.
    VarianceComponentExpectedInformationLogCholesky,
    /// The Fisher-Rao information of each subject's first-order Gaussian marginal law of its
    /// observed records (issue #49, `first_order_marginal`): linearized in eta at zero, over the
    /// population closures' `[fixed; residual; omega_log_cholesky]` layout, exact in theta. The
    /// variant names which terms are kept; the two are distinct quantities.
    FirstOrderFisherRao {
        variant: first_order_marginal::FirstOrderInformationVariant,
        /// Where the law is linearized (issue #222): absent is `eta = 0`, so every document
        /// written before the conditional law existed reads unchanged.
        #[serde(
            default,
            skip_serializing_if = "linearization::LinearizationPoint::is_zero"
        )]
        linearization: linearization::LinearizationPoint,
    },
    /// The Fisher information of each subject's `PriorMomentGaussianContinuous` law (issue #222,
    /// research pilot, `prior_moment_gaussian`): the Gaussian with the observed records' prior
    /// moments under a fixed product Gauss-Hermite rule, over the same `[fixed; residual;
    /// omega_log_cholesky]` layout, exact in theta for that finite rule.
    PriorMomentGaussianFisherRao {
        variant: first_order_marginal::FirstOrderInformationVariant,
        points_per_dimension: u8,
    },
    /// The observed information of the exact marginal likelihood by Louis' identity (issue #54,
    /// `louis`): the conditional expectation of the complete-data Hessian less the conditional
    /// covariance of the complete-data score, both by Metropolis-Hastings draws of each subject's
    /// random effects given its records. No Laplace approximation enters; the estimate is
    /// stochastic and carries its seed, draw counts and Monte Carlo error. It needs a declared
    /// sampling request, so the generic dispatcher refuses it; `louis::
    /// complete_data_louis_information` evaluates it.
    CompleteDataLouis,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InformationMatrix {
    pub kind: InformationKind,
    pub parameters: Vec<String>,
    pub chart: String,
    pub expectation: String,
    pub random_effect_treatment: String,
    pub observation_model: String,
    pub censoring_treatment: String,
    pub missing_treatment: String,
    /// Largest per-subject `cholesky_with_damping_floor` damping applied while assembling this
    /// matrix (issue #155), or `0.0` for a kind that never needed it. Nonzero means at least one
    /// subject's mathematically-guaranteed-PD covariance lost that property to floating-point
    /// error at some extreme scaling and was regularized rather than exact — reported here per
    /// the scientific-development spec's requirement that a FIM-shaped report always state
    /// "regularization applied", not silently apply it.
    pub regularization: f64,
    pub factorization_status: String,
    pub values: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectInformationContribution {
    pub subject: SubjectId,
    pub values: Vec<Vec<f64>>,
    /// Nonzero when this subject's contribution required
    /// `mantra_model::cholesky_with_damping_floor` regularization to keep its marginal
    /// covariance `V = J*Omega*J^T + R` numerically positive definite (issue #155, the
    /// `variance_component_information_contribution` analog of #143's
    /// `eta_hessian_damping`). `V` is mathematically guaranteed PD; a nonzero value here
    /// means floating-point error at extreme scaling forced a regularized approximation,
    /// not genuine indefiniteness. Always `0.0` for contributions that never call
    /// `variance_component_information_contribution`.
    pub damping: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordInformationContribution {
    pub subject: SubjectId,
    pub source_row: usize,
    pub time: f64,
    /// The endpoint the record was observed on, when the source record names one (issue #46).
    /// Present for every observation-class record of a multi-endpoint model, including missing
    /// and excluded rows, so attribution never merges endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    pub record_state: String,
    pub included: bool,
    pub treatment: String,
    pub values: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InformationDecomposition {
    pub information: InformationMatrix,
    pub subjects: Vec<SubjectInformationContribution>,
    pub records: Vec<RecordInformationContribution>,
    /// Subjects whose per-subject evaluation returned a hard error while this decomposition was
    /// being assembled (only possible when `RuntimePolicy.capture_subject_failures` is set —
    /// otherwise a hard error aborts the whole call with `Err` instead of a partial
    /// `InformationDecomposition`). Distinct from any closure-internal convergence/damping
    /// diagnostic (e.g. `population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged`'s
    /// `unconverged_subjects`/`damped_subjects`, or this struct's own
    /// `SubjectInformationContribution.damping`): this is failure accounting only — the subject
    /// contributed nothing at all to `information`/`subjects`/`records`, rather than a soft
    /// non-convergence or numerical regularization in an otherwise-successful evaluation (issue
    /// #157, mirroring #154/#143's `PopulationLaplaceAdjointGradient.failed_subjects`). Always
    /// empty for decompositions built via `weighted_jacobian_decomposition`
    /// (`IndividualExpectedFimAtEtaZero`, `ConditionalGaussNewton`), which has no partial-failure
    /// capture support at all, and for `MonteCarloExpectedFim`.
    pub failed_subjects: Vec<SubjectId>,
}

/// An operator's matrix with the contribution of each subject it covered, before the per-record
/// entries of a report are enumerated (issue #17).
///
/// An operator that attributes nothing below the subject still reports every source record,
/// classified and carrying an explicit zero, so that no record is silently dropped. Those entries
/// are a constant enumeration of the population. A report needs them; an optimizer that calls
/// the operator once per iteration for its numbers would build them only to free them, on one
/// thread, however many threads computed the numbers. So an operator computes this, and a report
/// is made from it by [`Self::with_record_entries`]. Not a wire type.
#[derive(Debug, Clone, PartialEq)]
pub struct SubjectLevelInformation {
    pub information: InformationMatrix,
    pub subjects: Vec<SubjectInformationContribution>,
    /// As [`InformationDecomposition::failed_subjects`].
    pub failed_subjects: Vec<SubjectId>,
}

impl SubjectLevelInformation {
    /// The report of this operator on `population`: every source record of every subject that
    /// contributed, in population order, under `treatment`. The one place the per-record entries
    /// of a subject-level operator are enumerated. `population` is the one the operator ran on.
    pub fn with_record_entries(
        self,
        population: &SegmentedPopulation,
        treatment: &'static str,
    ) -> InformationDecomposition {
        let records = subject_level_record_entries(
            population,
            self.subjects
                .iter()
                .map(|contribution| &contribution.subject),
            self.information.values.len(),
            treatment,
        );
        InformationDecomposition {
            information: self.information,
            subjects: self.subjects,
            records,
            failed_subjects: self.failed_subjects,
        }
    }
}

impl From<InformationDecomposition> for SubjectLevelInformation {
    /// The numbers of a report, its per-record entries let go.
    fn from(report: InformationDecomposition) -> Self {
        SubjectLevelInformation {
            information: report.information,
            subjects: report.subjects,
            failed_subjects: report.failed_subjects,
        }
    }
}

pub fn fixed_log_coordinates(model: &ExecutableModelPlan) -> Vec<f64> {
    model.fixed_log_coordinates()
}

/// A record's Fisher weight, reading the record's own data: its observed lag (issue #82, stage 6)
/// its declared summary statistics (issue #206), and its time and clocks (issue #303), any of
/// which a weight may be conditional on.
///
/// A record at zero residual variance has no Fisher weight and is refused by name (issue #312),
/// never weighted against a floor.
fn fisher_weight(error: &ResidualError, prediction: f64, record: &RecordData) -> Result<f64> {
    let lag = record.lag;
    if matches!(
        error,
        ResidualError::Additive { .. }
            | ResidualError::Proportional { .. }
            | ResidualError::Combined { .. }
            | ResidualError::Power { .. }
            | ResidualError::CombinedSd { .. }
    ) && error.scorable_variance(prediction, lag).is_none()
    {
        return Err(MantraError::Numerical(format!(
            "{}: a record at prediction {prediction} has residual variance {}, which has no Fisher \
weight (issue #312)",
            mantra_engine::zero_variance::ZERO_RESIDUAL_VARIANCE,
            error.variance(prediction, lag)
        )));
    }
    error.try_fisher_weight_for_record(prediction, &record.record())
}

/// The observation-model label of a plan: the single endpoint's error model name, or one
/// `endpoint=name` entry per endpoint for a multi-endpoint plan (issue #46), so a report never
/// implies that one error model weighted every record.
pub(crate) fn observation_model_label(model: &ExecutableModelPlan) -> String {
    if model.endpoints.len() == 1 {
        return observation_model_name(model.primary_residual()).into();
    }
    let entries: Vec<String> = model
        .endpoints
        .iter()
        .map(|endpoint| {
            format!(
                "{}={}",
                endpoint.id.0,
                observation_model_name(&endpoint.residual)
            )
        })
        .collect();
    format!("per_endpoint: {}", entries.join(", "))
}

pub(crate) fn observation_model_name(error: &ResidualError) -> &'static str {
    match error {
        ResidualError::Additive { .. } => "continuous_additive_normal",
        ResidualError::Proportional { .. } => "continuous_proportional_normal",
        ResidualError::Combined { .. } => "continuous_combined_normal",
        ResidualError::Power { .. } => "continuous_power_normal",
        ResidualError::CombinedSd { .. } => "continuous_combined_sd_normal",
        ResidualError::LogNormal { .. } => "continuous_lognormal",
        // A lagged likelihood's weight is conditional on each record's realised previous value (the
        // lag is treated as ancillary data), so the report says so rather than implying a marginal FIM.
        ResidualError::Custom(c) if c.family == mantra_model::LikelihoodFamily::ObservedLagLikelihood => {
            "observed_lag_likelihood (expected information conditional on the realised previous observation)"
        }
        ResidualError::Custom(c) => c.family.name(),
    }
}

/// `text` as it reads for `model`: the operators' descriptions name a continuous outcome, which a
/// plan with a discrete endpoint does not have (issue #57).
pub fn worded(model: &ExecutableModelPlan, text: &str) -> String {
    let discrete = model
        .endpoints
        .iter()
        .any(|endpoint| match &endpoint.residual {
            ResidualError::Custom(custom) => {
                mantra_engine::observation_law::is_discrete_family(&custom.family) == Some(true)
            }
            ResidualError::Additive { .. }
            | ResidualError::Proportional { .. }
            | ResidualError::Combined { .. }
            | ResidualError::Power { .. }
            | ResidualError::CombinedSd { .. }
            | ResidualError::LogNormal { .. } => false,
        });
    if !discrete {
        return text.into();
    }
    text.replace("continuous observation model", "declared observation model")
        .replace("continuous-outcome ", "")
        .replace("no marginalization", UNMARGINALIZED)
}

/// What leaving the random effects out costs where a record is a category, a count or an event
/// time, as `validation/discrete_geometry` measured it (issue #57).
pub(crate) const UNMARGINALIZED: &str = "no marginalization, which over discrete and event-time \
     records can overstate the marginal information several times (docs/likelihood-library.md)";

/// Attempts a Cholesky factorization of a symmetric matrix and reports the outcome as an
/// auditable status string rather than silently treating every operator as if it were SPD.
pub(crate) fn factorization_status(values: &[Vec<f64>]) -> String {
    if values.is_empty() {
        return "empty_dimension".into();
    }
    match cholesky(values) {
        Ok(_) => "spd_cholesky".into(),
        Err(error) => format!("not_positive_definite: {error}"),
    }
}

pub(crate) fn zero_matrix(dimension: usize) -> Vec<Vec<f64>> {
    vec![vec![0.0; dimension]; dimension]
}

pub(crate) fn add_matrix(target: &mut [Vec<f64>], contribution: &[Vec<f64>]) {
    for (target_row, contribution_row) in target.iter_mut().zip(contribution) {
        for (target_value, contribution_value) in target_row.iter_mut().zip(contribution_row) {
            *target_value += contribution_value;
        }
    }
}

/// One subject's own fixed-effect Gauss-Newton contribution (`p x p`) and one
/// [`RecordInformationContribution`] per event in `subject.events`, built from that subject's
/// already-resolved `(prediction, fixed_log_gradient)` pairs (issue #81 axis 1 item C, phase
/// C-xiv) — shared by the occasion/group/group-chain/group-occasion `Fixed*` decomposition-
/// capturing siblings so each doesn't re-derive the same per-record loop
/// `weighted_jacobian_decomposition` already established for the eta-only kinds. A `predictions`
/// entry not matching a given `subject.events` row (a record kind the family's own kernel never
/// scores, e.g. a dose or covariate event) leaves that record's own contribution at zero rather
/// than omitting the record — no source record disappears from the report.
pub(crate) fn fixed_effect_subject_record_decomposition(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    p: usize,
    predictions: &[(mantra_engine::Prediction, Vec<f64>)],
    treatment: &str,
    records: RecordMatrices,
) -> Result<(Vec<Vec<f64>>, Vec<RecordInformationContribution>)> {
    let report = records == RecordMatrices::Report;
    let mut subject_values = zero_matrix(p);
    let mut sub_records = Vec::with_capacity(if report { subject.events.len() } else { 0 });
    // A scored record's matrix: every cell is written before it is read.
    let mut record_values = zero_matrix(p);
    for record in &subject.events {
        let mut scored = false;
        let (record_state, included) = classify_record_state(&record.event);
        if let Some((prediction, gradient)) = predictions.iter().find(|(prediction, _)| {
            mantra_engine::is_record_at(model, record, prediction.source_row, prediction.endpoint)
        }) {
            if matches!(
                prediction.record_state,
                PredictionRecordState::Observed
                    | PredictionRecordState::Censored
                    | PredictionRecordState::Aggregate
            ) {
                let weight = fisher_weight(
                    model.endpoint_residual(prediction.endpoint),
                    prediction.prediction,
                    &prediction.record_data(),
                )?;
                for a in 0..p {
                    for b in 0..p {
                        record_values[a][b] = weight * gradient[a] * gradient[b];
                    }
                }
                add_matrix(&mut subject_values, &record_values);
                scored = true;
            }
        }
        if !report {
            continue;
        }
        sub_records.push(RecordInformationContribution {
            subject: subject.subject.clone(),
            source_row: record.source_row,
            time: record.time,
            endpoint: record.endpoint.as_ref().map(|id| id.0.clone()),
            record_state: record_state.into(),
            included,
            treatment: treatment.into(),
            values: if scored {
                record_values.clone()
            } else {
                zero_matrix(p)
            },
        });
    }
    mantra_engine::telemetry::record_report_entries(sub_records.len());
    Ok((subject_values, sub_records))
}

/// Names every fixed-effect coordinate from the compiled plan's own semantic ids, rather than
/// assuming the vertical slice's `CL`/`V`/`Ka` names — a model that renames those parameters,
/// or that ever gains a fourth structural fixed effect, must not get silently mislabeled charts.
/// Each label names its own domain's chart (`log_` only on the log chart; issue #190).
fn parameter_names(model: &ExecutableModelPlan) -> Vec<String> {
    model.fixed_coordinate_labels()
}

/// The record-state label and whether the record carries information, shared with the
/// identifiability assessment's design record counts (issue #61).
pub fn classify_record_state(event: &EventKind) -> (&'static str, bool) {
    match event {
        EventKind::Dose { .. } => ("dose", false),
        EventKind::Observation { .. } => ("observed", true),
        EventKind::CensoredObservation { .. } => ("censored", true),
        EventKind::AggregateObservation { .. } => ("aggregate", true),
        EventKind::MissingObservation => ("missing", false),
        EventKind::ExcludedObservation { .. } => ("excluded", false),
        EventKind::BolusDose { .. } => ("bolus_dose", false),
        EventKind::ExtravascularDose { .. } => ("extravascular_dose", false),
        EventKind::InfusionStart { .. } => ("infusion_start", false),
        EventKind::InfusionStop { .. } => ("infusion_stop", false),
        EventKind::SeriesEvent { .. } => ("series_event", false),
        EventKind::CovariateValue { .. } => ("covariate_value", false),
        // Lowered to an observation of its covariate before any information is formed.
        EventKind::CovariateMeasurement { value, .. } => ("covariate_measurement", value.is_some()),
        EventKind::Reset { .. } => ("reset", false),
        EventKind::StateStart { .. } => ("state_start", false),
        EventKind::CalendarOrigin { .. } => ("calendar_origin", false),
        EventKind::OccasionSwitch { .. } => ("occasion_switch", false),
        EventKind::AnalysisProbe { .. } => ("analysis_probe", false),
    }
}

fn validate_step(step: f64) -> Result<()> {
    if !step.is_finite() || step <= 0.0 {
        return Err(MantraError::Validation(
            "finite-difference step must be positive".into(),
        ));
    }
    Ok(())
}

/// Every string describing a distinct weighted-Jacobian information operator (see
/// AGENTS.md invariant 1: a "FIM"-shaped quantity must always declare its expectation,
/// chart, and random-effect treatment rather than being reported as one undifferentiated
/// "the FIM").
struct WeightedJacobianLabels {
    kind: InformationKind,
    expectation: &'static str,
    random_effect_treatment: &'static str,
    included_observed_treatment: &'static str,
    included_censored_treatment: &'static str,
    missing_treatment: &'static str,
}

/// The report of a [`weighted_jacobian`] run that kept its per-record matrices.
fn weighted_jacobian_report(
    (numbers, records): (SubjectLevelInformation, Vec<RecordInformationContribution>),
) -> InformationDecomposition {
    mantra_engine::telemetry::record_report_entries(records.len());
    InformationDecomposition {
        information: numbers.information,
        subjects: numbers.subjects,
        records,
        failed_subjects: numbers.failed_subjects,
    }
}

/// The most a weighted-Jacobian report may keep in per-record and per-subject `p x p` matrices
/// (issue #103): 256 MiB, estimated as `(records + subjects) p^2` doubles. A fixed number, never read
/// from the machine, so whether a report runs is the same everywhere. Measured on a 264-coordinate
/// network plan, `mantra geometry`'s peak was about six times this estimate (its attributions
/// copy the matrices); `mantra information` itself sums the operator without keeping them.
pub const RECORD_INFORMATION_BYTES_LIMIT: u64 = 256 * 1024 * 1024;

/// How many bytes of subject matrices a weighted-Jacobian operator summed without a report keeps
/// alive at once: subjects are mapped in chunks of this size (one chunk below it, so a plan of
/// ordinary width maps its subjects exactly as before).
const SUBJECT_MATRIX_CHUNK_BYTES: u64 = 256 * 1024 * 1024;

#[cfg(test)]
thread_local! {
    /// A test's smaller chunk budget, read on the thread that maps the subjects.
    static SUBJECT_MATRIX_CHUNK_BYTES_OVERRIDE: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
}

fn subject_matrix_chunk_bytes() -> u64 {
    #[cfg(test)]
    if let Some(bytes) = SUBJECT_MATRIX_CHUNK_BYTES_OVERRIDE.with(std::cell::Cell::get) {
        return bytes;
    }
    SUBJECT_MATRIX_CHUNK_BYTES
}

/// Refuses by name a report whose kept matrices would pass [`RECORD_INFORMATION_BYTES_LIMIT`].
fn reject_oversized_record_matrices(kind: InformationKind, bytes: u64, p: usize) -> Result<()> {
    if bytes > RECORD_INFORMATION_BYTES_LIMIT {
        let name = serde_json::to_value(kind)
            .ok()
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_else(|| format!("{kind:?}"));
        return Err(MantraError::Validation(format!(
            "a per-record report of {name} over {p} fixed-effect coordinates would keep about \
             {:.1} GiB of p x p matrices, one per record and per subject, above its limit of {} MiB \
             (RECORD_INFORMATION_BYTES_LIMIT); the operator's matrix alone (`mantra information`, a \
             fit's metric) is summed without them",
            bytes as f64 / (1u64 << 30) as f64,
            RECORD_INFORMATION_BYTES_LIMIT >> 20,
        )));
    }
    Ok(())
}

/// Whether [`weighted_jacobian`] keeps each record's own matrix. This operator does attribute
/// below the subject, so its report carries a real matrix per record; a caller that wants the
/// operator's matrix (a fit's metric, every iteration) keeps none (issue #17).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecordMatrices {
    Report,
    Skip,
}

/// Shared Fisher-weighted-Jacobian construction for `IndividualExpectedFimAtEtaZero` and
/// `ConditionalGaussNewton`: both sum, over included records, `weight * jacobian ⊗ jacobian`
/// where the Jacobian is the derivative of the prediction with respect to the fixed effects
/// at a fixed (not re-optimized) eta. The two kinds differ only in which eta is held fixed
/// per subject, which `eta_at` selects.
///
/// Returns the operator's numbers, and its per-record entries when `records` asks for them (empty
/// otherwise). One arithmetic for both: a record's matrix is formed in a scratch matrix and added
/// to its subject's, and a report copies the scratch out.
fn weighted_jacobian<F>(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    step: f64,
    eta_at: F,
    labels: WeightedJacobianLabels,
    generic_ode_solver: GenericOdeSolverPolicy,
    records: RecordMatrices,
) -> Result<(SubjectLevelInformation, Vec<RecordInformationContribution>)>
where
    F: Fn(&SubjectEvents) -> Result<Vec<f64>> + Sync + Send,
{
    mantra_engine::reject_population_mixture_for_laplace_derivatives(
        model,
        "weighted_jacobian_decomposition",
    )?;
    model.require_expected_information("weighted-Jacobian expected information")?;
    validate_step(step)?;
    // Issue #199: a held-nonzero structural parameter has no fitting coordinate, so this Fisher-
    // type metric block must be sized and indexed by the *free* fixed-effect positions only, not
    // `fixed_parameter_ids.len()` — `subject_sensitivities`' `fixed_log_derivatives` still spans
    // every fixed parameter (mantra-engine has no concept of "held"; AD always differentiates the
    // whole declared coordinate vector), so this selects which of its entries survive into the
    // reduced output rather than changing what gets differentiated.
    let free_indices = model.free_fixed_indices();
    let p = free_indices.len();
    let mut values = zero_matrix(p);
    let mut subject_contributions = Vec::with_capacity(population.subjects.len());
    let report = records == RecordMatrices::Report;
    let matrix_bytes = (p * p * std::mem::size_of::<f64>()) as u64;
    if report {
        reject_oversized_record_matrices(
            labels.kind,
            (population.total_records + population.subjects.len()) as u64 * matrix_bytes,
            p,
        )?;
    }
    let mut record_contributions =
        Vec::with_capacity(if report { population.total_records } else { 0 });

    let per_subject = |subject: &SubjectEvents| -> Result<_> {
        // Bind this subject's declared covariate and categorical covariate values, if the
        // model reads either (issue #60, Stage 1; issue #187 Stage 3; issue #219) — a
        // provable no-op (no clone, same `model` reference) for every model that reads
        // neither.
        let bound;
        let model = if let Some(plan) =
            mantra_engine::covariates::bind_subject_covariates(model, subject)?
        {
            bound = plan;
            &bound
        } else {
            model
        };
        let eta = eta_at(subject)?;
        let sensitivities = subject_sensitivities(model, subject, &eta, generic_ode_solver)?;
        let base: Vec<_> = sensitivities
            .iter()
            .map(|sensitivity| &sensitivity.prediction)
            .collect();
        let mut subject_values = zero_matrix(p);
        let mut sub_records = Vec::with_capacity(if report { subject.events.len() } else { 0 });
        // An included record's matrix: every cell is written before it is read.
        let mut record_values = zero_matrix(p);
        for record in &subject.events {
            if mantra_engine::geometric::is_knot(record.source_row) {
                continue;
            }
            let (record_state, included) = classify_record_state(&record.event);
            let treatment = match &record.event {
                    EventKind::Observation { .. } => labels.included_observed_treatment,
                    EventKind::CensoredObservation { .. } => labels.included_censored_treatment,
                    EventKind::AggregateObservation { .. } => {
                        "aggregate (summary-statistic) record; scored by its endpoint's aggregate likelihood over the declared summary statistics"
                    }
                    EventKind::MissingObservation => labels.missing_treatment,
                    EventKind::ExcludedObservation { .. } => {
                        "excluded by declared source reason; explicit zero direct contribution"
                    }
                    EventKind::SeriesEvent { .. } => {
                        "series event; zero direct contribution; affects predictions only through declared occasion rules"
                    }
                    _ => "zero direct contribution; affects downstream predictions",
                };
            if included {
                let row = base
                    .iter()
                    .position(|prediction| {
                        mantra_engine::is_record_at(
                            model,
                            record,
                            prediction.source_row,
                            prediction.endpoint,
                        )
                    })
                    .ok_or_else(|| {
                        MantraError::Numerical(format!(
                            "missing prediction for included source row {}",
                            record.source_row
                        ))
                    })?;
                // Issue #81 axis 3 phase 6: resolves a Subject-level residual-effect binding
                // at this closure's own `eta` (identically correct at `eta = 0`, where every
                // binding's `exp(0) = 1` factor is a no-op — the same call serves
                // `expected_fim_eta_zero_decomposition` and the conditional-mode variants
                // below without special-casing). `group` is always empty here: this function
                // and its callers are eta-only (occasion/group plans use
                // `fixed_effect_subject_record_decomposition` instead), so a `Group`-level
                // binding can never actually be declared on a plan reaching this path.
                let weight = fisher_weight(
                    model
                        .resolved_endpoint_residual(base[row].endpoint, &eta, &[])?
                        .as_ref(),
                    base[row].prediction,
                    &base[row].record_data(),
                )?;
                let derivatives = &sensitivities[row].fixed_log_derivatives;
                for (values_row, &fi) in record_values.iter_mut().zip(&free_indices) {
                    for (cell, &fj) in values_row.iter_mut().zip(&free_indices) {
                        *cell = weight * derivatives[fi] * derivatives[fj];
                    }
                }
                add_matrix(&mut subject_values, &record_values);
            }
            if !report {
                continue;
            }
            sub_records.push(RecordInformationContribution {
                subject: subject.subject.clone(),
                source_row: record.source_row,
                time: record.time,
                endpoint: record.endpoint.as_ref().map(|id| id.0.clone()),
                record_state: record_state.into(),
                included,
                treatment: match &record.event {
                    EventKind::MissingObservation => {
                        "missing observation; explicit zero direct contribution".into()
                    }
                    EventKind::ExcludedObservation { .. } => {
                        "excluded by declared source reason; explicit zero direct contribution"
                            .into()
                    }
                    _ => worded(model, treatment),
                },
                values: if included {
                    record_values.clone()
                } else {
                    zero_matrix(p)
                },
            });
        }
        Ok((subject_values, sub_records))
    };

    // A report keeps every subject's matrix; the operator's matrix alone is summed in chunks of
    // subjects, so at most `SUBJECT_MATRIX_CHUNK_BYTES` of them are alive at once (issue #103: a
    // 977-weight network's metric held 200 subjects' 7.6 MB matrices before it summed them). The
    // sum is the same left fold in subject order either way, and a chunk's lowest failing subject
    // is the population's when every earlier chunk succeeded, so the result and the error are
    // those of one map over every subject.
    let chunk = if report {
        population.subjects.len().max(1)
    } else {
        ((subject_matrix_chunk_bytes() / matrix_bytes.max(1)) as usize)
            .clamp(1, population.subjects.len().max(1))
    };
    for subjects in population.subjects.chunks(chunk) {
        let subject_results =
            mantra_exec::try_map(mantra_exec::Axis::Subject, subjects, per_subject)?;
        for (subject, (subject_values, sub_records)) in subjects.iter().zip(subject_results) {
            add_matrix(&mut values, &subject_values);
            if report {
                subject_contributions.push(SubjectInformationContribution {
                    subject: subject.subject.clone(),
                    values: subject_values,
                    damping: 0.0,
                });
            }
            record_contributions.extend(sub_records);
        }
    }
    let numbers = SubjectLevelInformation {
        information: InformationMatrix {
            kind: labels.kind,
            // Issue #199: this operator's own `p`/Jacobian selection above is already free-only
            // (`free_fixed_indices`); its own local free-label list, not the shared
            // `parameter_names` helper `PopulationObservedHessian`/`SubjectScoreOuterProduct`
            // below still use at their own (still full) `p` — those two are deliberately left
            // untouched here, matching this module's own "not yet extended" scope note.
            parameters: model.free_fixed_coordinate_labels(),
            chart: model.free_fixed_chart_description(),
            expectation: worded(model, labels.expectation),
            random_effect_treatment: worded(model, labels.random_effect_treatment),
            observation_model: observation_model_label(model),
            censoring_treatment: worded(
                model,
                "sampling time retained; LLOQ ignored under uncensored continuous-outcome design approximation",
            ),
            missing_treatment: "excluded with explicit zero contribution".into(),
            regularization: 0.0,
            factorization_status: factorization_status(&values),
            values,
        },
        subjects: subject_contributions,
        failed_subjects: Vec::new(),
    };
    Ok((numbers, record_contributions))
}

pub fn expected_fim_eta_zero_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    step: f64,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<InformationDecomposition> {
    expected_fim_eta_zero_with(
        model,
        population,
        step,
        generic_ode_solver,
        RecordMatrices::Report,
    )
    .map(weighted_jacobian_report)
}

fn expected_fim_eta_zero_with(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    step: f64,
    generic_ode_solver: GenericOdeSolverPolicy,
    records: RecordMatrices,
) -> Result<(SubjectLevelInformation, Vec<RecordInformationContribution>)> {
    let labels = WeightedJacobianLabels {
        kind: InformationKind::IndividualExpectedFimAtEtaZero,
        expectation: "continuous observation model at eta=0",
        random_effect_treatment: "conditional point eta=0; no marginalization",
        included_observed_treatment: "continuous-outcome expected-information contribution",
        included_censored_treatment:
            "uncensored continuous-outcome design approximation; LLOQ ignored",
        missing_treatment: "excluded from expected information",
    };
    weighted_jacobian(
        model,
        population,
        step,
        |_subject: &SubjectEvents| Ok(vec![0.0; model.eta_dimension()]),
        labels,
        generic_ode_solver,
        records,
    )
}

pub fn expected_fim_eta_zero(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    step: f64,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<InformationMatrix> {
    Ok(expected_fim_eta_zero_with(
        model,
        population,
        step,
        generic_ode_solver,
        RecordMatrices::Skip,
    )?
    .0
    .information)
}

/// FOCE-style, data-informed Gauss-Newton approximation: identical construction to the
/// eta=0 kind, but each subject's Jacobian and Fisher weight are evaluated at that
/// subject's own conditional mode instead of a shared prior-mean eta. This ignores both
/// the implicit dependence of the conditional mode on the fixed effects and the Laplace
/// log-determinant correction term, which is exactly what distinguishes it from
/// `PopulationObservedHessian`.
pub fn conditional_gauss_newton_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationDecomposition> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        conditional_gauss_newton_in_region(model, population, policy, step, RecordMatrices::Report)
    })?
    .map(weighted_jacobian_report)
}

/// [`conditional_gauss_newton_decomposition`], inside the region it opened.
fn conditional_gauss_newton_in_region(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
    records: RecordMatrices,
) -> Result<(SubjectLevelInformation, Vec<RecordInformationContribution>)> {
    let labels = WeightedJacobianLabels {
        kind: InformationKind::ConditionalGaussNewton,
        expectation: "continuous observation model at each subject's conditional mode",
        random_effect_treatment:
            "conditional point at subject-specific MAP eta estimate (Gauss-Newton curvature; ignores the implicit theta-dependence of the mode and the Laplace log-determinant correction)",
        included_observed_treatment: "continuous-outcome Gauss-Newton information contribution",
        included_censored_treatment:
            "uncensored continuous-outcome design approximation; LLOQ ignored",
        missing_treatment: "excluded from Gauss-Newton information",
    };
    weighted_jacobian(
        model,
        population,
        step,
        |subject: &SubjectEvents| Ok(evaluate_subject(model, subject, policy)?.eta),
        labels,
        policy.generic_ode_solver,
        records,
    )
}

pub fn conditional_gauss_newton(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationMatrix> {
    // One region, as the decomposition opens.
    Ok(
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
            conditional_gauss_newton_in_region(
                model,
                population,
                policy,
                step,
                RecordMatrices::Skip,
            )
        })??
        .0
        .information,
    )
}

/// [`conditional_gauss_newton_decomposition`] linearized at caller-supplied conditional modes
/// instead of re-solving each subject's mode (issue #190). An optimizer already holds every
/// subject's mode at its accepted iterate; re-solving it cold is redundant work and can fail
/// where the warm-started solve succeeded. Every subject in `population` must have an entry in
/// `modes`, of length `model.eta_dimension()`: a missing mode is an explicit error, never a silent
/// fallback to eta=0 (which is exactly the linearization point this operator exists to avoid —
/// the eta=0 FIM is structurally blind to any fixed parameter acting only through the
/// random-effect distribution, e.g. `random_effect_transforms` shape parameters).
pub fn conditional_gauss_newton_at_modes_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    modes: &std::collections::BTreeMap<SubjectId, Vec<f64>>,
    step: f64,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<InformationDecomposition> {
    conditional_gauss_newton_at_modes_with(
        model,
        population,
        modes,
        step,
        generic_ode_solver,
        RecordMatrices::Report,
    )
    .map(weighted_jacobian_report)
}

/// The matrix of [`conditional_gauss_newton_at_modes_decomposition`], without its report's
/// per-record matrices: what a fit's metric and an uncertainty field ask for at every point.
pub fn conditional_gauss_newton_at_modes(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    modes: &std::collections::BTreeMap<SubjectId, Vec<f64>>,
    step: f64,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<InformationMatrix> {
    Ok(conditional_gauss_newton_at_modes_with(
        model,
        population,
        modes,
        step,
        generic_ode_solver,
        RecordMatrices::Skip,
    )?
    .0
    .information)
}

fn conditional_gauss_newton_at_modes_with(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    modes: &std::collections::BTreeMap<SubjectId, Vec<f64>>,
    step: f64,
    generic_ode_solver: GenericOdeSolverPolicy,
    records: RecordMatrices,
) -> Result<(SubjectLevelInformation, Vec<RecordInformationContribution>)> {
    let labels = WeightedJacobianLabels {
        kind: InformationKind::ConditionalGaussNewton,
        expectation: "continuous observation model at each subject's supplied conditional mode",
        random_effect_treatment:
            "conditional point at caller-supplied subject MAP eta estimates (not re-solved; Gauss-Newton curvature; ignores the implicit theta-dependence of the mode and the Laplace log-determinant correction)",
        included_observed_treatment: "continuous-outcome Gauss-Newton information contribution",
        included_censored_treatment:
            "uncensored continuous-outcome design approximation; LLOQ ignored",
        missing_treatment: "excluded from Gauss-Newton information",
    };
    let eta_dimension = model.eta_dimension();
    weighted_jacobian(
        model,
        population,
        step,
        |subject: &SubjectEvents| {
            let eta = modes.get(&subject.subject).ok_or_else(|| {
                MantraError::Validation(format!(
                    "no conditional mode supplied for subject {}; the conditional Gauss-Newton \
                     operator never substitutes eta=0 for a missing mode",
                    subject.subject.0
                ))
            })?;
            if eta.len() != eta_dimension {
                return Err(MantraError::Validation(format!(
                    "conditional mode for subject {} has length {}, expected eta dimension {}",
                    subject.subject.0,
                    eta.len(),
                    eta_dimension
                )));
            }
            Ok(eta.clone())
        },
        labels,
        generic_ode_solver,
        records,
    )
}

/// Placeholder record contribution used by operators whose record-level attribution is not
/// well-defined (a second derivative, or a gradient, of a per-subject conditional-mode-
/// profiled objective is not separable into independent per-record terms in closed form).
/// Every record is still enumerated and classified so no source record is silently dropped
/// (AGENTS.md invariant 3); only its numeric contribution is left unattributed.
pub(crate) fn subject_only_record_contributions(
    subject: &SubjectEvents,
    dimension: usize,
    treatment: &'static str,
) -> Vec<RecordInformationContribution> {
    subject
        .events
        .iter()
        .filter(|record| !mantra_engine::geometric::is_knot(record.source_row))
        .map(|record| {
            let (record_state, included) = classify_record_state(&record.event);
            RecordInformationContribution {
                subject: subject.subject.clone(),
                source_row: record.source_row,
                time: record.time,
                endpoint: record.endpoint.as_ref().map(|id| id.0.clone()),
                record_state: record_state.into(),
                included,
                treatment: match &record.event {
                    EventKind::MissingObservation => {
                        "missing observation; explicit zero direct contribution".into()
                    }
                    EventKind::ExcludedObservation { .. } => {
                        "excluded by declared source reason; explicit zero direct contribution"
                            .into()
                    }
                    _ => treatment.into(),
                },
                values: zero_matrix(dimension),
            }
        })
        .collect()
}

/// [`subject_only_record_contributions`] for the subjects named by `contributed`, which must be
/// in population order (a failed subject contributes nothing and is not among them).
pub(crate) fn subject_level_record_entries<'a>(
    population: &SegmentedPopulation,
    contributed: impl Iterator<Item = &'a SubjectId>,
    dimension: usize,
    treatment: &'static str,
) -> Vec<RecordInformationContribution> {
    let mut contributed = contributed.peekable();
    let mut records = Vec::with_capacity(population.total_records);
    for subject in &population.subjects {
        if contributed.peek() == Some(&&subject.subject) {
            contributed.next();
            records.extend(subject_only_record_contributions(
                subject, dimension, treatment,
            ));
        }
    }
    assert!(
        contributed.next().is_none(),
        "a contributing subject is not in the population, or not in population order"
    );
    mantra_engine::telemetry::record_report_entries(records.len());
    records
}

/// The fixed-effect `p x p` sub-block of `subject_laplace_implicit_function_theorem_closure`'s
/// exact `theta = [fixed_log; residual_log; omega_log_cholesky]`-dimensional Hessian — issue #27's
/// exact replacement for this function's former finite-difference body. `step` is accepted only to
/// keep this crate's established signature (kept so `mantra-fit`/`mantra-cli`/other callers don't
/// need to change); it no longer does anything, since this is now exact.
fn subject_laplace_hessian(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    _step: f64,
) -> Result<Vec<Vec<f64>>> {
    let p = fixed_log_coordinates(model).len();
    let closure = subject_laplace_implicit_function_theorem_closure(model, subject, policy)?;
    Ok(closure.hessian[..p]
        .iter()
        .map(|row| row[..p].to_vec())
        .collect())
}

/// Observed information: the exact Hessian (issue #27) of the population `LaplaceContinuous`
/// objective with respect to the fixed effects, via `subject_laplace_implicit_function_theorem_closure`
/// (implicit-function-theorem differentiation through each subject's conditional mode — no finite
/// differencing). Because the population objective is additively separable across subjects,
/// summing each subject's own exact fixed-effect Hessian sub-block gives the population Hessian
/// exactly while yielding an honest subject decomposition for free.
pub fn population_observed_hessian_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationDecomposition> {
    // Issue #199: unlike `weighted_jacobian_decomposition` above (already free-coordinate-aware),
    // this finite-difference observed-Hessian operator has not been extended to the free
    // coordinate space — see this module's own doc comment ("deliberately not wired into
    // PopulationObservedHessian/SubjectScoreOuterProduct"). Reject explicitly rather than silently
    // sizing/indexing by the full fixed-effect count.
    model.reject_any_held("population_observed_hessian_decomposition")?;
    mantra_engine::reject_population_mixture_for_information(
        model,
        "population_observed_hessian_decomposition",
    )?;
    let _ = step;
    let p = fixed_log_coordinates(model).len();
    let mut values = mantra_exec::reduce::Accumulator::matrix(policy.execution.reduction(), p, p);
    let mut subject_contributions = Vec::with_capacity(population.subjects.len());

    let (subject_results, failed_subjects) =
        subject_axis::map_subjects(population, policy, "observed Hessian", |subject| {
            subject_laplace_hessian(model, subject, policy, step)
        })?;

    for (subject, subject_values) in &subject_results {
        values.add(subject_values);
        subject_contributions.push(SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: subject_values.clone(),
            damping: 0.0,
        });
    }
    let values = values.finish();
    Ok(SubjectLevelInformation {
        information: InformationMatrix {
            kind: InformationKind::PopulationObservedHessian,
            parameters: parameter_names(model),
            chart: model.fixed_chart_description(),
            expectation: "none - observed information at the realized data and current fixed-effect point".into(),
            random_effect_treatment:
                "marginalized via Laplace approximation; conditional mode differentiated exactly via the implicit function theorem (issue #27), including the log-determinant term's exact theta-sensitivity - no finite differencing anywhere in this quantity".into(),
            observation_model: observation_model_label(model),
            censoring_treatment:
                "BLQ/M3 likelihood contribution included via the declared conditional likelihood; not separately decomposed by record for this operator".into(),
            missing_treatment:
                "excluded from the likelihood; not separately decomposed by record for this operator".into(),
            regularization: 0.0,
            factorization_status: factorization_status(&values),
            values,
        },
        subjects: subject_contributions,
        failed_subjects,
    }
    .with_record_entries(
        population,
        "observed-Hessian decomposition stops at subject granularity; record-level attribution is not defined for a profiled second derivative",
    ))
}

pub fn population_observed_hessian(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationMatrix> {
    Ok(population_observed_hessian_decomposition(model, population, policy, step)?.information)
}

/// The fixed-effect prefix of `subject_laplace_implicit_function_theorem_closure`'s exact
/// `theta`-dimensional gradient — issue #27's exact replacement for this function's former
/// finite-difference body. `step` is accepted only to keep this crate's established signature; it
/// no longer does anything, since this is now exact.
fn subject_laplace_score(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    _step: f64,
) -> Result<Vec<f64>> {
    let p = fixed_log_coordinates(model).len();
    match policy.laplace_gradient_backend {
        LaplaceGradientBackend::Auto | LaplaceGradientBackend::FullImplicitClosure => {
            let closure =
                subject_laplace_implicit_function_theorem_closure(model, subject, policy)?;
            Ok(closure.gradient[..p].to_vec())
        }
        LaplaceGradientBackend::ImplicitAdjoint => {
            let gradient = subject_laplace_implicit_adjoint_gradient(model, subject, policy)?;
            Ok(gradient.gradient[..p].to_vec())
        }
    }
}

/// The outer-product-of-gradients (sandwich/OPG) estimator: the sum, over subjects, of the
/// outer product of each subject's own score (the finite-difference gradient of that
/// subject's Laplace NLL with respect to the fixed effects, re-optimizing eta at each
/// perturbation exactly as `PopulationObservedHessian` does). Symmetric positive
/// semi-definite by construction.
pub fn subject_score_outer_product_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationDecomposition> {
    // Issue #199: see `population_observed_hessian_decomposition`'s identical note — this operator
    // is also deliberately not yet extended to the free coordinate space.
    model.reject_any_held("subject_score_outer_product_decomposition")?;
    let _ = step;
    let p = fixed_log_coordinates(model).len();
    let mut values = zero_matrix(p);
    let mut subject_contributions = Vec::with_capacity(population.subjects.len());

    let (subject_scores, failed_subjects) =
        subject_axis::map_subjects(population, policy, "score outer product", |subject| {
            subject_laplace_score(model, subject, policy, step)
        })?;

    for (subject, score) in &subject_scores {
        let mut subject_values = zero_matrix(p);
        for i in 0..p {
            for j in 0..p {
                subject_values[i][j] = score[i] * score[j];
            }
        }
        add_matrix(&mut values, &subject_values);
        subject_contributions.push(SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: subject_values,
            damping: 0.0,
        });
    }
    Ok(SubjectLevelInformation {
        information: InformationMatrix {
            kind: InformationKind::SubjectScoreOuterProduct,
            parameters: parameter_names(model),
            chart: model.fixed_chart_description(),
            expectation: "none - empirical outer-product-of-gradients (sandwich/OPG) estimator at the realized data".into(),
            random_effect_treatment:
                "marginalized via Laplace approximation; conditional mode differentiated exactly via the implicit function theorem (issue #27), including the log-determinant term's exact theta-sensitivity (same total-derivative treatment as the observed Hessian) - no finite differencing anywhere in this quantity".into(),
            observation_model: observation_model_label(model),
            censoring_treatment:
                "BLQ/M3 likelihood contribution included via the declared conditional likelihood; not separately decomposed by record for this operator".into(),
            missing_treatment:
                "excluded from the likelihood; not separately decomposed by record for this operator".into(),
            regularization: 0.0,
            factorization_status: factorization_status(&values),
            values,
        },
        subjects: subject_contributions,
        failed_subjects,
    }
    .with_record_entries(
        population,
        "score outer-product decomposition is subject-additive only; record-level attribution is not defined for this operator",
    ))
}

pub fn subject_score_outer_product(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationMatrix> {
    Ok(subject_score_outer_product_decomposition(model, population, policy, step)?.information)
}

/// Names every Omega log-Cholesky coordinate in the exact row-major lower-triangular order
/// `SpdPoint::coordinates` produces, from the model's own `eta_ids` rather than a positional
/// index (mirrors `mantra-fit`'s `omega_coordinate_labels`, kept independent per-crate since
/// this one only needs the name, not the diagonal/off-diagonal distinction). `entries` are the
/// chart's coordinate cells (`ExecutableModelPlan::omega_free_coordinate_entries`), which leave
/// out a declared structure's zeros (issue #34).
fn omega_coordinate_names(eta_ids: &[SemanticId], entries: &[(usize, usize)]) -> Vec<String> {
    let mut names = Vec::new();
    for &(i, j) in entries {
        if i == j {
            names.push(format!("omega_cholesky_log_diag[{}]", eta_ids[i].0));
        } else {
            names.push(format!(
                "omega_cholesky_offdiag[{},{}]",
                eta_ids[i].0, eta_ids[j].0
            ));
        }
    }
    names
}

/// `dOmega/dc_a` for every free log-Cholesky coordinate `c_a` of Omega, each a full `q x q`
/// matrix (a replica's rows and columns filled from its source, issues #98/#186): the exact
/// log-Cholesky-to-natural-scale Jacobian, one slice per coordinate in
/// `omega_free_coordinate_entries` order. Shared by every operator that differentiates a
/// marginal covariance `J Omega J^T` with respect to Omega's chart.
#[allow(clippy::needless_range_loop)]
pub(crate) fn omega_log_cholesky_natural_derivatives(
    model: &ExecutableModelPlan,
) -> Result<Vec<Vec<Vec<f64>>>> {
    let free_q = model.omega_free_dimension();
    let point = model.free_omega_chart_point()?;
    let dimension = model.omega_coordinate_dimension();
    let (_, natural_jacobian) = point.natural_lower_triangle_and_coordinate_jacobian()?;
    let mut omega_derivatives = Vec::with_capacity(dimension);
    for a in 0..dimension {
        let mut derivative = vec![vec![0.0; free_q]; free_q];
        let mut row = 0;
        for i in 0..free_q {
            for j in 0..=i {
                derivative[i][j] = natural_jacobian[row][a];
                derivative[j][i] = natural_jacobian[row][a];
                row += 1;
            }
        }
        omega_derivatives.push(model.expand_omega_derivative_like(&derivative));
    }
    Ok(omega_derivatives)
}

/// `d Pi / d c` per free log-Cholesky coordinate of the occasion block's Pi (issue #315), on the
/// fitters' chart (`free_pi_chart_point`) and expanded to the whole `Pi` (a held cell's
/// derivative zero), as [`omega_log_cholesky_natural_derivatives`] does for Omega.
pub(crate) fn pi_log_cholesky_natural_derivatives(
    model: &ExecutableModelPlan,
) -> Result<Vec<Vec<Vec<f64>>>> {
    use mantra_manifolds::CovarianceChart;
    let point = model.free_pi_chart_point()?;
    let free = model.pi_free_dimension();
    Ok(
        lower_triangle_derivatives(&point, free, model.pi_coordinate_dimension())?
            .into_iter()
            .map(|derivative| model.expand_pi_derivative_like(&derivative))
            .collect(),
    )
}

/// The period block's Rho analogue of [`pi_log_cholesky_natural_derivatives`].
pub(crate) fn rho_log_cholesky_natural_derivatives(
    model: &ExecutableModelPlan,
) -> Result<Vec<Vec<Vec<f64>>>> {
    use mantra_manifolds::CovarianceChart;
    let point = model.free_rho_chart_point()?;
    let free = model.rho_free_dimension();
    Ok(
        lower_triangle_derivatives(&point, free, model.rho_coordinate_dimension())?
            .into_iter()
            .map(|derivative| model.expand_rho_derivative_like(&derivative))
            .collect(),
    )
}

/// Group tier `tier`'s `d Sigma_group / d c` per free log-Cholesky coordinate (issue #325), on the
/// fitters' chart (`free_group_chart_point`) and expanded to the whole tier (a held cell's derivative
/// zero), as [`pi_log_cholesky_natural_derivatives`]; none where every effect of the tier is held.
pub(crate) fn group_log_cholesky_natural_derivatives(
    model: &ExecutableModelPlan,
    tier: usize,
) -> Result<Vec<Vec<Vec<f64>>>> {
    use mantra_manifolds::CovarianceChart;
    let free = model.group_free_dimension(tier);
    if free == 0 {
        return Ok(Vec::new());
    }
    let point = model.free_group_chart_point(tier)?;
    Ok(
        lower_triangle_derivatives(&point, free, model.group_coordinate_dimension(tier))?
            .into_iter()
            .map(|derivative| model.expand_group_derivative_like(tier, &derivative))
            .collect(),
    )
}

/// The symmetric `d M / d c` of an SPD chart point's natural matrix per log-Cholesky coordinate.
#[allow(clippy::needless_range_loop)]
fn lower_triangle_derivatives(
    point: &mantra_manifolds::SpdPoint,
    size: usize,
    dimension: usize,
) -> Result<Vec<Vec<Vec<f64>>>> {
    let (_, natural_jacobian) = point.natural_lower_triangle_and_coordinate_jacobian()?;
    Ok((0..dimension)
        .map(|a| {
            let mut derivative = vec![vec![0.0; size]; size];
            let mut row = 0;
            for i in 0..size {
                for j in 0..=i {
                    derivative[i][j] = natural_jacobian[row][a];
                    derivative[j][i] = natural_jacobian[row][a];
                    row += 1;
                }
            }
            derivative
        })
        .collect())
}

/// Per-subject linearization shared by the Omega and residual-error expected-information
/// operators below: at the given `eta`, the marginal covariance of a subject's *included*
/// (observed/censored) predictions is approximated as `V = J * Omega * J^T + R`, where `J` is
/// the exact forward sensitivity of predictions w.r.t. eta and `R` is diagonal, built from
/// `ResidualError::fisher_weight`.
struct SubjectLinearization {
    /// The `eta` this linearization was built at (issue #81 axis 3 phase 6): a Subject-level
    /// residual-effect binding must be re-resolved at this same point wherever `R`'s diagonal is
    /// recomputed downstream (the residual expected-information FD stencil), not left at the
    /// declared base scale.
    eta: Vec<f64>,
    included_predictions: Vec<f64>,
    /// Index into `ExecutableModelPlan::endpoints` of each included record (issue #46): selects
    /// the record's own error model in `R` and in its derivative w.r.t. residual coordinates.
    included_endpoints: Vec<usize>,
    /// Each included record's observed lag (issue #82, stage 6), which a lagged likelihood's
    /// weight is conditional on.
    included_records: Vec<RecordData>,
    jacobian: Vec<Vec<f64>>,
    /// Each included record's prediction derivative with respect to the free fixed-effect
    /// coordinates (`free_fixed_indices`) at this linearization's `eta` (issue #330): the mean
    /// Jacobian of the linearized law, read by [`expected_information_fixed_linearized_marginal`].
    fixed_jacobian: Vec<Vec<f64>>,
    covariance: Vec<Vec<f64>>,
}

fn subject_linearization(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<SubjectLinearization> {
    model.require_expected_information("the conditional-mode linearization")?;
    let sensitivities = subject_sensitivities(model, subject, eta, generic_ode_solver)?;
    let base: Vec<_> = sensitivities
        .iter()
        .map(|sensitivity| &sensitivity.prediction)
        .collect();
    let included: Vec<usize> = base
        .iter()
        .enumerate()
        .filter(|(_, prediction)| {
            matches!(
                prediction.record_state,
                PredictionRecordState::Observed
                    | PredictionRecordState::Censored
                    | PredictionRecordState::Aggregate
            )
        })
        .map(|(index, _)| index)
        .collect();
    let included_predictions: Vec<f64> = included.iter().map(|&row| base[row].prediction).collect();
    let included_endpoints: Vec<usize> = included.iter().map(|&row| base[row].endpoint).collect();
    let included_records: Vec<RecordData> = included
        .iter()
        .map(|&row| base[row].record_data())
        .collect();
    let jacobian: Vec<Vec<f64>> = included
        .iter()
        .map(|&row| sensitivities[row].eta_derivatives.clone())
        .collect();
    let free_fixed = model.free_fixed_indices();
    let fixed_jacobian: Vec<Vec<f64>> = included
        .iter()
        .map(|&row| {
            free_fixed
                .iter()
                .map(|&index| sensitivities[row].fixed_log_derivatives[index])
                .collect()
        })
        .collect();
    // The residual term is the working variance `1 / fisher_weight` (`ResidualTerm::WorkingVariance`,
    // see `linearization`): this linearization feeds information blocks, not a density.
    //
    // Issue #81 axis 3 phase 6: each record's residual is resolved with a Subject-level
    // residual-effect binding at this linearization's own `eta` (a no-op factor of `exp(0) = 1`
    // when no binding is declared or `eta` is zero). `group` is always empty: this function's
    // callers are eta-only (occasion/group plans have their own linearization), so a `Group`-level
    // binding can never actually be declared on a plan reaching here.
    let mut working_variance = Vec::with_capacity(included.len());
    for r in 0..included.len() {
        working_variance.push(
            1.0 / fisher_weight(
                model
                    .resolved_endpoint_residual(included_endpoints[r], eta, &[])?
                    .as_ref(),
                included_predictions[r],
                &included_records[r],
            )?,
        );
    }
    let covariance =
        crate::linearization::linearized_covariance(&jacobian, &model.omega, &working_variance);
    Ok(SubjectLinearization {
        eta: eta.to_vec(),
        included_predictions,
        included_endpoints,
        included_records,
        jacobian,
        fixed_jacobian,
        covariance,
    })
}

/// `subject_linearization` at the subject's own conditional mode (`eta_hat`, via
/// `evaluate_subject`) rather than an arbitrary fixed point — the linearization the Omega and
/// residual-error expected-information operators below actually use in production.
fn subject_linearization_at_conditional_mode(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
) -> Result<std::sync::Arc<SubjectLinearization>> {
    // Bind this subject's declared covariate and categorical covariate values, if the model reads
    // either (issue #60, Stage 1; issue #187 Stage 3; issue #219) — a provable no-op (no clone,
    // same `model` reference) for every model that reads neither.
    let bound;
    let model =
        if let Some(plan) = mantra_engine::covariates::bind_subject_covariates(model, subject)? {
            bound = plan;
            &bound
        } else {
            model
        };
    // Issue #256: inside `rtr`'s verified-mode scope the mode is already converged for this model, and the Omega and residual
    // blocks linearize at the same point, so the first-order solve is made once and shared. (A `population_mixture` plan's
    // per-class models share one subject id with different modes, so it never takes this path.)
    let verified = cache
        .filter(|_| model.population_mixture.is_none())
        .and_then(|c| c.verified_mode(&subject.subject).map(|eta| (c, eta)));
    if let Some((cache, eta_hat)) = verified {
        return cache.scoped_shared(&subject.subject, || {
            subject_linearization(model, subject, eta_hat, policy.generic_ode_solver)
        });
    }
    let seed = cache.and_then(|c| c.seed_for(&subject.subject));
    let eta_hat = evaluate_subject_seeded(model, subject, policy, seed)?.eta;
    Ok(std::sync::Arc::new(subject_linearization(
        model,
        subject,
        &eta_hat,
        policy.generic_ode_solver,
    )?))
}

/// Given a subject's linearized marginal covariance `covariance` and a list of its derivatives
/// with respect to a block's coordinates, returns that subject's contribution to the block's
/// expected (Fisher) information: the standard linearized/REML-style formula
/// `0.5 * tr(V^-1 dV/da * V^-1 dV/db)`, the same construction used for variance-component
/// information in linear/linearized mixed models. `covariance` (`V = J*Omega*J^T + R`) is a PSD
/// term plus a strictly-PD diagonal, so it is mathematically guaranteed positive definite; the
/// Cholesky factorization uses `mantra_model::cholesky_with_damping_floor_in_units` (one-shot, no
/// persistent state across calls) rather than a bare `cholesky` to survive floating-point loss
/// of that property at extreme scaling, mirroring #143's `eta_hessian_damping` fix for the joint
/// `eta`-`eta` Hessian block (issue #155). The returned `f64` is the damping actually applied
/// (`0.0` when the undamped factorization already succeeded). The covariance is in the units of
/// the data, so the damping schedule's unit is its largest variance (issue #278): an absolute
/// margin of `1e-8` replaced a covariance of order `1e-18` outright.
#[allow(clippy::needless_range_loop)]
fn variance_component_information_contribution(
    covariance: &[Vec<f64>],
    derivatives: &[Vec<Vec<f64>>],
) -> Result<(Vec<Vec<f64>>, f64)> {
    let (information, _, damping) =
        variance_component_and_mean_information_contribution(covariance, derivatives, &[], 0)?;
    Ok((information, damping))
}

/// [`variance_component_information_contribution`], together with the fixed-effect information of
/// the same linearized law (issue #330): `dmu^T V^-1 dmu`, where `mean_jacobian` holds one row per
/// included record (in `covariance`'s order) of the prediction's derivative with respect to the
/// `mean_dimension` fixed-effect coordinates at the linearization point. It is read through the
/// same factor of `V`, with the same damping, so the two blocks never disagree about `V`. An empty
/// `mean_jacobian` gives a `mean_dimension`-square zero block and leaves the variance block bit
/// for bit what [`variance_component_information_contribution`] returns.
///
/// This is the reduced (block-diagonal) Fisher information of the linearized Gaussian law: the
/// fixed effects' `1/2 tr(V^-1 dV V^-1 dV)` term (their reach into `V` through the Jacobian and
/// the residual variance) and the fixed x variance cross block are not formed.
#[allow(clippy::needless_range_loop)]
pub(crate) fn variance_component_and_mean_information_contribution(
    covariance: &[Vec<f64>],
    derivatives: &[Vec<Vec<f64>>],
    mean_jacobian: &[Vec<f64>],
    mean_dimension: usize,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, f64)> {
    let m = covariance.len();
    let dimension = derivatives.len();
    let mut mean_information = vec![vec![0.0; mean_dimension]; mean_dimension];
    // A subject with no observed record has an empty marginal covariance: its records carry no
    // information on the block, and its contribution is zero (it was refused as a factor that
    // does not exist, and failed the default fit of any population holding such a subject).
    if m == 0 {
        return Ok((vec![vec![0.0; dimension]; dimension], mean_information, 0.0));
    }
    if !mean_jacobian.is_empty()
        && (mean_jacobian.len() != m || mean_jacobian.iter().any(|row| row.len() != mean_dimension))
    {
        return Err(MantraError::Validation(format!(
            "linearized mean Jacobian is {} x {:?}, expected {m} x {mean_dimension}",
            mean_jacobian.len(),
            mean_jacobian.first().map(Vec::len)
        )));
    }
    let mut damping = 0.0_f64;
    let lower = mantra_model::cholesky_with_damping_floor_in_units(
        covariance,
        &mut damping,
        mantra_model::diagonal_unit(covariance),
    )?;
    let mut scored_derivatives = Vec::with_capacity(dimension);
    for derivative in derivatives {
        let mut scored = vec![vec![0.0; m]; m];
        for column in 0..m {
            let rhs: Vec<f64> = (0..m).map(|row| derivative[row][column]).collect();
            let solved = solve_cholesky(&lower, &rhs)?;
            for row in 0..m {
                scored[row][column] = solved[row];
            }
        }
        scored_derivatives.push(scored);
    }
    let mut information = vec![vec![0.0; dimension]; dimension];
    for a in 0..dimension {
        for b in 0..dimension {
            let mut trace = 0.0;
            for r in 0..m {
                for c in 0..m {
                    trace += scored_derivatives[a][r][c] * scored_derivatives[b][c][r];
                }
            }
            information[a][b] = 0.5 * trace;
        }
    }
    if !mean_jacobian.is_empty() {
        // `L^-1 dmu_a` for every fixed coordinate, then `F_ab = (L^-1 dmu_a)^T (L^-1 dmu_b)`.
        let mut whitened = Vec::with_capacity(mean_dimension);
        for a in 0..mean_dimension {
            let column: Vec<f64> = (0..m).map(|row| mean_jacobian[row][a]).collect();
            whitened.push(mantra_engine::solve_cholesky_forward_substitution(
                &lower, &column,
            )?);
        }
        for a in 0..mean_dimension {
            for b in 0..=a {
                let value: f64 = whitened[a]
                    .iter()
                    .zip(&whitened[b])
                    .map(|(x, y)| x * y)
                    .sum();
                mean_information[a][b] = value;
                mean_information[b][a] = value;
            }
        }
    }
    Ok((information, mean_information, damping))
}

/// The standard linearized (REML-style) expected Fisher information for Omega's log-Cholesky
/// coordinates: at each subject's own conditional-mode linearization
/// (`subject_linearization_at_conditional_mode`), the marginal covariance
/// `V = J*Omega*J^T + R` varies with Omega through `J*(dOmega/dtheta)*J^T`, where
/// `dOmega/dtheta` is the exact log-Cholesky-to-natural-scale Jacobian. Subject-additive;
/// record-level attribution is not defined for a
/// trace-of-matrix-product quantity (mirrors `PopulationObservedHessian`).
///
/// Like `ConditionalGaussNewton`, this ignores the implicit dependence of each subject's
/// conditional mode on Omega itself (the linearization point is fixed at `eta_hat`, not
/// re-optimized per perturbation) and the Laplace log-determinant correction term — so away from
/// the true optimum it can still disagree with the population's actual observed curvature. It is
/// an expected-information approximation, not a numerically equivalent alternative to
/// `PopulationObservedHessian`.
pub fn expected_information_omega_log_cholesky_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationDecomposition> {
    expected_information_omega_log_cholesky_decomposition_cached(
        model, population, policy, step, None,
    )
}

/// Same as [`expected_information_omega_log_cholesky_decomposition`], but warm-starts each
/// subject's conditional-mode search from `cache`. `cache` is read-only here; callers own
/// updating it.
#[allow(clippy::needless_range_loop)]
pub fn expected_information_omega_log_cholesky_decomposition_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
    cache: Option<&SubjectModeCache>,
) -> Result<InformationDecomposition> {
    Ok(expected_information_omega_log_cholesky_decomposition_impl(
        model, population, policy, step, cache, true,
    )?
    .with_record_entries(
        population,
        "Omega expected-information decomposition stops at subject granularity; record-level \
         attribution is not defined for a linearized-covariance trace quantity",
    ))
}

/// `strict` rejects a plan whose expressions read the covariance through an `omega` leaf or a
/// residual parameter through a `sigma` leaf (issue #97): this block linearizes at `V = J*Omega*J^T
/// + R` and takes the mean prediction to be independent of both, so as a reported information
/// quantity it would silently omit `d(prediction)/d(omega, sigma)`. The fit's trust-region metric
/// ([`expected_information_omega_log_cholesky_metric_cached`]) is the one caller passing `false`.
#[allow(clippy::needless_range_loop)]
fn expected_information_omega_log_cholesky_decomposition_impl(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
    cache: Option<&SubjectModeCache>,
    strict: bool,
) -> Result<SubjectLevelInformation> {
    if strict {
        mantra_engine::reject_population_mixture_for_information(
            model,
            "expected_information_omega_log_cholesky_decomposition_cached",
        )?;
    } else {
        mantra_engine::reject_population_mixture_for_laplace_derivatives(
            model,
            "expected_information_omega_log_cholesky_metric_cached",
        )?;
    }
    validate_step(step)?;
    let q = model.eta_dimension();
    // Issues #98/#186: the log-Cholesky chart is built on the *free* (non-replica) sub-matrix, at
    // `omega_free_dimension()` rather than the full `q`, so a "same"-tied coordinate never gets its
    // own free Fisher-information coordinate. Each free-dimension derivative slice is then
    // expanded back to the full q×q shape (via `expand_omega_like`) before it enters the
    // `J * dOmega * J^T` sandwich below, whose Jacobian `linearization.jacobian` is indexed over
    // all q etas regardless of how many of Omega's coordinates are free.
    let dimension = model.omega_coordinate_dimension();
    let omega_derivatives = omega_log_cholesky_natural_derivatives(model)?;
    let mut values = zero_matrix(dimension);
    let (subject_results, failed_subjects) = subject_axis::map_subjects(
        population,
        policy,
        "Omega expected information",
        |subject| {
            let linearization =
                subject_linearization_at_conditional_mode(model, subject, policy, cache)?;
            let m = linearization.jacobian.len();
            let mut derivatives = Vec::with_capacity(dimension);
            for domega in &omega_derivatives {
                let mut derivative = vec![vec![0.0; m]; m];
                for r in 0..m {
                    for c in 0..m {
                        let mut value = 0.0;
                        for k in 0..q {
                            for l in 0..q {
                                value += linearization.jacobian[r][k]
                                    * domega[k][l]
                                    * linearization.jacobian[c][l];
                            }
                        }
                        derivative[r][c] = value;
                    }
                }
                derivatives.push(derivative);
            }
            let (subject_values, damping) = variance_component_information_contribution(
                &linearization.covariance,
                &derivatives,
            )?;
            let contrib = SubjectInformationContribution {
                subject: subject.subject.clone(),
                values: subject_values,
                damping,
            };
            Ok(contrib)
        },
    )?;

    let mut subject_contributions = Vec::with_capacity(population.subjects.len());
    for (_, subject_contrib) in subject_results {
        add_matrix(&mut values, &subject_contrib.values);
        subject_contributions.push(subject_contrib);
    }
    let regularization = subject_contributions
        .iter()
        .map(|s| s.damping)
        .fold(0.0_f64, f64::max);
    let free_eta_ids: Vec<SemanticId> = model
        .omega_free_indices()
        .iter()
        .map(|&i| model.eta_ids[i].clone())
        .collect();
    Ok(SubjectLevelInformation {
        information: InformationMatrix {
            kind: InformationKind::OmegaExpectedInformationLogCholesky,
            parameters: omega_coordinate_names(
                &free_eta_ids,
                &model.omega_free_coordinate_entries(),
            ),
            chart: "log-cholesky".into(),
            expectation: "linearized (REML-style) expected information at each subject's conditional mode".into(),
            random_effect_treatment: worded(
                model,
                "conditional point at subject-specific MAP eta estimate; no marginalization",
            ),
            observation_model: observation_model_label(model),
            censoring_treatment:
                "sampling time retained; LLOQ ignored under uncensored continuous-outcome design approximation"
                    .into(),
            missing_treatment: "excluded with explicit zero contribution".into(),
            regularization,
            factorization_status: factorization_status(&values),
            values,
        },
        subjects: subject_contributions,
        failed_subjects,
    })
}

pub fn expected_information_omega_log_cholesky(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationMatrix> {
    Ok(
        expected_information_omega_log_cholesky_decomposition(model, population, policy, step)?
            .information,
    )
}

/// The Omega block of the fit's block-diagonal trust-region metric: identical to
/// [`expected_information_omega_log_cholesky_cached`] except that a plan reading the covariance or a
/// residual parameter through `omega`/`sigma` leaves is accepted. The block then omits the mean
/// term `d(prediction)/d(omega, sigma)` and `J`'s dependence on them, exactly as the metric already
/// omits every cross-block term; it only shapes the trust region's norm, while the objective's
/// gradient and Hessian carry the dependence exactly (issue #97). Not an information report.
pub fn expected_information_omega_log_cholesky_metric_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
    cache: Option<&SubjectModeCache>,
) -> Result<InformationMatrix> {
    Ok(expected_information_omega_log_cholesky_decomposition_impl(
        model, population, policy, step, cache, false,
    )?
    .information)
}

/// The positions, among `fixed_indices` (indices into `fixed_parameter_ids`), of every auxiliary of
/// a relation between effects (issue #98). Such an auxiliary scales a covariance
/// (`Omega_BB = s Omega_AA`) but sits among the fixed coordinates: the linearized law's mean
/// `f(theta, eta_hat) - J eta_hat` does not depend on it to first order (the dependents read
/// `sqrt(s) eta'`, so `df/ds` at the mode is the linearization's own `dJ/ds eta_hat`), and its
/// information is a covariance coordinate's, which the fit's metric adds on its own.
pub(crate) fn effect_relation_auxiliary_positions(
    model: &ExecutableModelPlan,
    fixed_indices: &[usize],
) -> Vec<usize> {
    let auxiliaries: Vec<&SemanticId> = model
        .parameter_relations
        .iter()
        .filter(|relation| {
            matches!(
                relation.target,
                mantra_model::parameter_relations::RelationTarget::Effects { .. }
            )
        })
        .filter_map(|relation| relation.auxiliary.as_ref())
        .collect();
    fixed_indices
        .iter()
        .enumerate()
        .filter(|(_, &index)| auxiliaries.contains(&&model.fixed_parameter_ids[index]))
        .map(|(position, _)| position)
        .collect()
}

/// Zeroes the given columns of a mean Jacobian in place (see
/// [`effect_relation_auxiliary_positions`]).
pub(crate) fn zero_mean_jacobian_columns(jacobian: &mut [Vec<f64>], columns: &[usize]) {
    for row in jacobian {
        for &column in columns {
            row[column] = 0.0;
        }
    }
}

/// The fixed-effect information of the linearized marginal Gaussian law (issue #330), over the
/// free fixed-effect coordinates (`free_fixed_indices`) in their declared charts: at each subject's
/// own conditional mode (`subject_linearization_at_conditional_mode`, the linearization the Omega and
/// residual blocks read), `dmu^T V^-1 dmu` with `dmu = df/dtheta` at the mode and
/// `V = J Omega J^T + R` (`R` the working variance `1 / fisher_weight`), summed over subjects.
///
/// Unlike [`expected_fim_eta_zero`] (`J^T R^-1 J` at `eta = 0`, conditional on the random
/// effects), this carries the random effects' variance: a fixed effect that shares its direction
/// with a random effect (`CL exp(eta)`) is informed no more than `N / omega`. It is the reduced
/// (block-diagonal) Fisher information: no `1/2 tr(V^-1 dV V^-1 dV)` term for the fixed effects and
/// no fixed x variance cross block. An effect relation's auxiliary (issue #98) has a zero row here
/// ([`effect_relation_auxiliary_positions`]). A subject whose mode search fails is left out, as in
/// the Omega block. A metric block, not an information report: it has no `InformationKind`.
pub fn expected_information_fixed_linearized_marginal(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
) -> Result<Vec<Vec<f64>>> {
    mantra_engine::reject_population_mixture_for_information(
        model,
        "expected_information_fixed_linearized_marginal",
    )?;
    let free_fixed = model.free_fixed_indices();
    let p = free_fixed.len();
    let auxiliaries = effect_relation_auxiliary_positions(model, &free_fixed);
    let (subject_results, _failed_subjects) = subject_axis::map_subjects(
        population,
        policy,
        "fixed-effect linearized marginal information",
        |subject| {
            let linearization =
                subject_linearization_at_conditional_mode(model, subject, policy, cache)?;
            let mut mean_jacobian = linearization.fixed_jacobian.clone();
            zero_mean_jacobian_columns(&mut mean_jacobian, &auxiliaries);
            let (_, mean_information, _) = variance_component_and_mean_information_contribution(
                &linearization.covariance,
                &[],
                &mean_jacobian,
                p,
            )?;
            Ok(mean_information)
        },
    )?;
    let mut values = zero_matrix(p);
    for (_, subject_values) in subject_results {
        add_matrix(&mut values, &subject_values);
    }
    Ok(values)
}

/// Same as [`expected_information_omega_log_cholesky`], but warm-starts each subject's
/// conditional-mode search from `cache`.
pub fn expected_information_omega_log_cholesky_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
    cache: Option<&SubjectModeCache>,
) -> Result<InformationMatrix> {
    Ok(
        expected_information_omega_log_cholesky_decomposition_cached(
            model, population, policy, step, cache,
        )?
        .information,
    )
}

/// The analogous expected Fisher information for the residual-error coordinates (the name keeps
/// its historical "log-positive": the stencil perturbs each residual coordinate on that
/// parameter's own declared chart — log, shifted-log, logit or identity — through
/// `with_residual_log_coordinates`): at the same conditional-mode linearization, `V = J*Omega*J^T + R` varies with the residual
/// parameters only through `R`'s diagonal (each entry is `1/fisher_weight`, evaluated at the
/// row's prediction at `eta_hat` — the residual parameters do not affect the mean prediction
/// itself, only its weighting).
///
/// Carries the same caveat as `expected_information_omega_log_cholesky_decomposition`: this is
/// an expected-information approximation at a fixed (per-subject `eta_hat`) linearization, not a
/// numerically equivalent alternative to the population's actual observed curvature, and can
/// still disagree with it away from the optimum.
pub fn expected_information_residual_log_positive_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationDecomposition> {
    expected_information_residual_log_positive_decomposition_cached(
        model, population, policy, step, None,
    )
}

/// Same as [`expected_information_residual_log_positive_decomposition`], but warm-starts each
/// subject's conditional-mode search from `cache`. `cache` is read-only here; callers own
/// updating it.
pub fn expected_information_residual_log_positive_decomposition_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
    cache: Option<&SubjectModeCache>,
) -> Result<InformationDecomposition> {
    Ok(
        expected_information_residual_log_positive_decomposition_impl(
            model, population, policy, step, cache, true,
        )?
        .with_record_entries(
            population,
            "residual-error expected-information decomposition stops at subject granularity; \
         record-level attribution is not defined for a linearized-covariance trace quantity",
        ),
    )
}

/// `strict` rejects a plan whose individual-parameter or component expressions read a residual
/// parameter through a `sigma` leaf (issue #97): this block assumes the residual parameters "do
/// not affect the mean prediction itself, only its weighting", which such a read breaks, so as a
/// reported information quantity it would silently omit `d(prediction)/d(sigma)`. The fit's
/// trust-region metric ([`expected_information_residual_log_positive_metric_cached`]) is the one
/// caller that passes `false`.
#[allow(clippy::needless_range_loop)]
fn expected_information_residual_log_positive_decomposition_impl(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
    cache: Option<&SubjectModeCache>,
    strict: bool,
) -> Result<SubjectLevelInformation> {
    if strict {
        mantra_engine::reject_population_mixture_for_information(
            model,
            "expected_information_residual_log_positive_decomposition_cached",
        )?;
    } else {
        mantra_engine::reject_population_mixture_for_laplace_derivatives(
            model,
            "expected_information_residual_log_positive_metric_cached",
        )?;
    }
    model.require_expected_information("residual expected information")?;
    validate_step(step)?;
    // Issue #199: a held-nonzero residual parameter has no fitting coordinate — perturb and size
    // by the free residual coordinates only, using `with_free_residual_log_coordinates` (which
    // leaves every held parameter's declared value completely untouched) rather than
    // `residual_log_coordinates`/`with_residual_log_coordinates`.
    let coordinates = model.free_residual_log_coordinates();
    // Built once for the evaluation, on first use, not once per subject.
    let perturbed = crate::perturbed_plans::PerturbedPlans::new(
        step,
        || Ok(coordinates.clone()),
        |at| model.with_free_residual_log_coordinates(at),
    );
    let dimension = coordinates.len();
    let mut values = zero_matrix(dimension);
    // One subject's contribution, the same whichever way a failure is then treated.
    let subject_contribution = |subject: &SubjectEvents| -> Result<SubjectInformationContribution> {
        let linearization =
            subject_linearization_at_conditional_mode(model, subject, policy, cache)?;
        // Only the endpoint that owns a coordinate changes with it; every other record's plus
        // and minus weights are identical, so its entry is 0.
        let derivatives = perturbed_plans::reciprocal_weight_derivatives(
            &perturbed,
            step,
            dimension,
            linearization.included_predictions.len(),
            |plan, row| {
                // Issue #81 axis 3 phase 6: resolved at this subject's own linearization `eta`
                // (a no-op when no binding is declared), so a Subject-level binding's own
                // `SIGMA_PROP * exp(eta)`-style scale is what gets perturbed, not the unbound
                // base scale.
                fisher_weight(
                    plan.resolved_endpoint_residual(
                        linearization.included_endpoints[row],
                        &linearization.eta,
                        &[],
                    )?
                    .as_ref(),
                    linearization.included_predictions[row],
                    &linearization.included_records[row],
                )
            },
        )?;
        let (subject_values, damping) =
            variance_component_information_contribution(&linearization.covariance, &derivatives)?;
        let contrib = SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: subject_values,
            damping,
        };
        Ok(contrib)
    };
    let (subject_results, failed_subjects) = subject_axis::map_subjects(
        population,
        policy,
        "residual expected information",
        subject_contribution,
    )?;

    let mut subject_contributions = Vec::with_capacity(population.subjects.len());
    for (_, subject_contrib) in subject_results {
        add_matrix(&mut values, &subject_contrib.values);
        subject_contributions.push(subject_contrib);
    }
    let regularization = subject_contributions
        .iter()
        .map(|s| s.damping)
        .fold(0.0_f64, f64::max);
    Ok(SubjectLevelInformation {
        information: InformationMatrix {
            kind: InformationKind::ResidualExpectedInformationLogPositive,
            parameters: model
                .free_residual_parameter_ids()
                .into_iter()
                .map(|id| id.0)
                .collect(),
            chart: model.residual_chart_description(),
            expectation: "linearized (REML-style) expected information at each subject's conditional mode".into(),
            random_effect_treatment: worded(
                model,
                "conditional point at subject-specific MAP eta estimate; no marginalization",
            ),
            observation_model: observation_model_label(model),
            censoring_treatment:
                "sampling time retained; LLOQ ignored under uncensored continuous-outcome design approximation"
                    .into(),
            missing_treatment: "excluded with explicit zero contribution".into(),
            regularization,
            factorization_status: factorization_status(&values),
            values,
        },
        subjects: subject_contributions,
        failed_subjects,
    })
}

pub fn expected_information_residual_log_positive(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationMatrix> {
    Ok(
        expected_information_residual_log_positive_decomposition(model, population, policy, step)?
            .information,
    )
}

/// Same as [`expected_information_residual_log_positive`], but warm-starts each subject's
/// conditional-mode search from `cache`.
pub fn expected_information_residual_log_positive_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
    cache: Option<&SubjectModeCache>,
) -> Result<InformationMatrix> {
    Ok(
        expected_information_residual_log_positive_decomposition_cached(
            model, population, policy, step, cache,
        )?
        .information,
    )
}

/// The residual block of the fit's block-diagonal trust-region metric. Identical to
/// [`expected_information_residual_log_positive_cached`] except that a plan reading a residual
/// parameter through a `sigma` leaf is accepted: the block then omits the mean-prediction term
/// `d(prediction)/d(sigma)` (and the `J`-dependence of `V` on sigma), exactly as the metric
/// already omits every cross-block term. The metric only shapes the trust region's norm; the
/// objective's gradient and Hessian, which decide where a fit stops, carry the sigma dependence
/// exactly (issue #97). Not an information report, so nothing labelled "information" uses it.
pub fn expected_information_residual_log_positive_metric_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
    cache: Option<&SubjectModeCache>,
) -> Result<InformationMatrix> {
    Ok(
        expected_information_residual_log_positive_decomposition_impl(
            model, population, policy, step, cache, false,
        )?
        .information,
    )
}

/// The principal submatrix of `matrix` on `free`.
fn principal_submatrix(matrix: &[Vec<f64>], free: &[usize]) -> Vec<Vec<f64>> {
    free.iter()
        .map(|&i| free.iter().map(|&j| matrix[i][j]).collect())
        .collect()
}

/// Restricts a full-width fixed-effect decomposition to the plan's free fixed coordinates (a no-op
/// when nothing is held).
fn restrict_to_free_fixed(
    model: &ExecutableModelPlan,
    values: Vec<Vec<f64>>,
    mut subjects: Vec<SubjectInformationContribution>,
    mut records: Vec<RecordInformationContribution>,
) -> (
    Vec<Vec<f64>>,
    Vec<SubjectInformationContribution>,
    Vec<RecordInformationContribution>,
) {
    if model.held_fixed_parameter_ids.is_empty() {
        return (values, subjects, records);
    }
    let free = model.free_fixed_indices();
    for subject in &mut subjects {
        subject.values = principal_submatrix(&subject.values, &free);
    }
    for record in &mut records {
        record.values = principal_submatrix(&record.values, &free);
    }
    (principal_submatrix(&values, &free), subjects, records)
}

/// The plan with `subject`'s declared covariates bound, borrowing `model` when it reads none
/// (the same no-clone fast path `bind_subject_covariates` takes).
pub(crate) fn subject_bound_plan<'a>(
    model: &'a ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<std::borrow::Cow<'a, ExecutableModelPlan>> {
    Ok(
        match mantra_engine::covariates::bind_subject_covariates(model, subject)? {
            Some(bound) => std::borrow::Cow::Owned(bound),
            None => std::borrow::Cow::Borrowed(model),
        },
    )
}

/// Dispatches [`InformationKind::FixedEffectExpectedFimAtLatentZero`]/
/// [`InformationKind::FixedEffectConditionalGaussNewtonLatentModes`] on the compiled plan's own
/// occasion/group shape (issue #81 axis 1 item C, phase C-xiv): occasion/period-only, a single
/// unparented group tier, a connected `group_chain` of any depth/branching, or the group+occasion
/// combination. A plan with neither an occasion nor a group block is rejected, pointing at
/// `IndividualExpectedFimAtEtaZero`/`ConditionalGaussNewton` instead. Single-tier group-only plans
/// are routed through `group_information` rather than `group_chain_information` (even though the
/// latter's own scope guard accepts a single tier too) — bit-for-bit parity between the two
/// modules at tier depth 1 has not been independently verified, so this dispatcher does not lean
/// on an unverified equivalence.
fn fixed_effect_expected_fim_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    at_conditional_modes: bool,
) -> Result<InformationDecomposition> {
    let has_occasion = model.occasion_block.is_some();
    let has_group = !model.group_chain.is_empty();
    let (values, subjects, records) = match (has_occasion, has_group) {
        (false, false) => {
            return Err(MantraError::Validation(
                "FixedEffectExpectedFimAtLatentZero/FixedEffectConditionalGaussNewtonLatentModes \
                 need an occasion-level or group-level random-effect block; use \
                 IndividualExpectedFimAtEtaZero/ConditionalGaussNewton for a plain eta-only model"
                    .into(),
            ));
        }
        (true, false) => {
            if at_conditional_modes {
                occasion_information::occasion_fixed_information_at_conditional_modes_decomposition(
                    model,
                    population,
                    policy,
                    None,
                    crate::RecordMatrices::Report,
                )?
            } else {
                occasion_information::occasion_fixed_information_at_zero_decomposition(
                    model,
                    population,
                    policy,
                    crate::RecordMatrices::Report,
                )?
            }
        }
        (false, true) => {
            mantra_engine::group_membership::require_connected_group_tree(
                model,
                "fixed_effect_expected_fim_decomposition",
            )?;
            let single_tier = model.group_chain.len() == 1 && model.group_chain[0].parent.is_none();
            if single_tier {
                if at_conditional_modes {
                    group_information::group_fixed_information_at_conditional_modes_decomposition(
                        model,
                        population,
                        policy,
                        None,
                        crate::RecordMatrices::Report,
                    )?
                } else {
                    group_information::group_fixed_information_at_zero_decomposition(
                        model,
                        population,
                        policy,
                        crate::RecordMatrices::Report,
                    )?
                }
            } else if at_conditional_modes {
                group_chain_information::group_chain_fixed_information_at_conditional_modes_decomposition(
                    model, population, policy, None, crate::RecordMatrices::Report,
)?
            } else {
                group_chain_information::group_chain_fixed_information_at_zero_decomposition(
                    model,
                    population,
                    policy,
                    crate::RecordMatrices::Report,
                )?
            }
        }
        (true, true) => {
            if at_conditional_modes {
                group_occasion_information::group_occasion_fixed_information_at_conditional_modes_decomposition(
                    model, population, policy, None, crate::RecordMatrices::Report,
)?
            } else {
                group_occasion_information::group_occasion_fixed_information_at_zero_decomposition(
                    model,
                    population,
                    policy,
                    crate::RecordMatrices::Report,
                )?
            }
        }
    };
    // The per-family blocks are sized by every declared fixed parameter, held or not (their
    // fitter callers index them that way). The screen is over the *free* coordinates: each
    // block is a pure per-record Gauss-Newton outer product, so restricting values, subject and
    // record attributions to the free indices is exact (issue #61).
    let (values, subjects, records) = restrict_to_free_fixed(model, values, subjects, records);
    let kind = if at_conditional_modes {
        InformationKind::FixedEffectConditionalGaussNewtonLatentModes
    } else {
        InformationKind::FixedEffectExpectedFimAtLatentZero
    };
    let random_effect_treatment = if at_conditional_modes {
        "fixed-effect Gauss-Newton block at each unit's own joint conditional mode (one subject \
         for occasion-only, one group for every group-bearing family); ignores the implicit \
         theta-dependence of the mode and the Laplace log-determinant correction"
    } else {
        "fixed-effect Gauss-Newton block at latent = 0 (every eta/kappa_occasion/kappa_period/\
         kappa_group at 0); occasion/period effects are private to each subject, group-hub kappa \
         is shared but zero at this evaluation point, so no cross-subject coupling enters the \
         fixed block itself"
    };
    Ok(InformationDecomposition {
        information: InformationMatrix {
            kind,
            parameters: model.free_fixed_coordinate_labels(),
            chart: model.free_fixed_chart_description(),
            expectation: worded(model, "continuous observation model, occasion/group-aware"),
            random_effect_treatment: random_effect_treatment.into(),
            observation_model: observation_model_label(model),
            censoring_treatment: worded(
                model,
                "sampling time retained; LLOQ ignored under uncensored continuous-outcome design approximation",
            ),
            missing_treatment: "excluded with explicit zero contribution".into(),
            regularization: 0.0,
            factorization_status: factorization_status(&values),
            values,
        },
        subjects,
        records,
        failed_subjects: Vec::new(),
    })
}

/// Dispatches [`InformationKind::VarianceComponentExpectedInformationLogCholesky`] on the compiled
/// plan's own occasion/group shape (issue #81 axis 1 item C, phase C-xiv), reusing each family's
/// already-computed named/dense blocks verbatim (pure assembly, no new math) in `[omega; pi?;
/// rho?; sigma_group?; residual]` order — deliberately excluding the fixed-effect block, which
/// uses a different (Gauss-Newton, not sandwich) construction and has its own dedicated kinds.
/// **Not additive per subject** once a group block couples multiple subjects through a shared
/// `Sigma_group`/tier hub: `subjects`/`records` are left empty for every group-bearing family
/// ("no such split exists", mirroring `MonteCarloExpectedFim`'s own empty-attribution precedent)
/// and, for a different, stated reason (mathematically well-defined but not yet exposed by
/// `occasion_expected_information_blocks_cached`), also for occasion-only.
#[allow(clippy::needless_range_loop)]
fn variance_component_expected_information_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationDecomposition> {
    let has_occasion = model.occasion_block.is_some();
    let has_group = !model.group_chain.is_empty();

    let (values, subjects, records, regularization, cross_subject) = match (has_occasion, has_group)
    {
        (false, false) => {
            return Err(MantraError::Validation(
                "VarianceComponentExpectedInformationLogCholesky needs an occasion-level or \
                 group-level random-effect block; use OmegaExpectedInformationLogCholesky for a \
                 plain eta-only model"
                    .into(),
            ));
        }
        (true, false) => {
            let blocks = occasion_information::occasion_expected_information_blocks_cached(
                model, population, policy, step, None,
            )?;
            let o = blocks.omega.len();
            let k = blocks.pi.len();
            let u = blocks.rho.len();
            let r = blocks.residual.len();
            let d = o + k + u + r;
            let mut values = vec![vec![0.0; d]; d];
            let (pi_start, rho_start, residual_start) = (o, o + k, o + k + u);
            for i in 0..o {
                for j in 0..o {
                    values[i][j] = blocks.omega[i][j];
                }
            }
            for i in 0..k {
                for j in 0..k {
                    values[pi_start + i][pi_start + j] = blocks.pi[i][j];
                }
            }
            for i in 0..u {
                for j in 0..u {
                    values[rho_start + i][rho_start + j] = blocks.rho[i][j];
                }
            }
            for i in 0..r {
                for j in 0..r {
                    values[residual_start + i][residual_start + j] = blocks.residual[i][j];
                }
            }
            let mut set_cross = |rs: usize, rn: usize, cs: usize, cn: usize, block: &[Vec<f64>]| {
                for i in 0..rn {
                    for j in 0..cn {
                        let value = block[i][j];
                        values[rs + i][cs + j] = value;
                        values[cs + j][rs + i] = value;
                    }
                }
            };
            set_cross(0, o, pi_start, k, &blocks.omega_pi_cross);
            set_cross(0, o, rho_start, u, &blocks.omega_rho_cross);
            set_cross(0, o, residual_start, r, &blocks.omega_residual_cross);
            set_cross(pi_start, k, rho_start, u, &blocks.pi_rho_cross);
            set_cross(pi_start, k, residual_start, r, &blocks.pi_residual_cross);
            set_cross(residual_start, r, rho_start, u, &blocks.residual_rho_cross);
            // Occasion/period nesting is within-subject only, so this sandwich is mathematically
            // well-defined per subject (unlike every group-bearing family below, where a shared
            // group/tier hub genuinely couples members). `occasion_expected_information_blocks_
            // cached` does not yet expose that per-subject split before summing it away, so
            // populating `subjects`/`records` here needs that function's own decomposition-
            // capturing sibling first — a real follow-up, not attempted this pass. Left empty with
            // an honest reason distinct from the group-bearing "no such split exists" case.
            (values, Vec::new(), Vec::new(), blocks.regularization, false)
        }
        (false, true) => {
            mantra_engine::group_membership::require_connected_group_tree(
                model,
                "variance_component_expected_information_decomposition",
            )?;
            let single_tier = model.group_chain.len() == 1 && model.group_chain[0].parent.is_none();
            if single_tier {
                let blocks = group_information::group_expected_information_blocks_cached(
                    model, population, policy, step,
                )?;
                let o = blocks.omega.len();
                let t = blocks.sigma_group.len();
                let r = blocks.residual.len();
                let d = o + t + r;
                let mut values = vec![vec![0.0; d]; d];
                let (sigma_start, residual_start) = (o, o + t);
                for i in 0..o {
                    for j in 0..o {
                        values[i][j] = blocks.omega[i][j];
                    }
                }
                for i in 0..t {
                    for j in 0..t {
                        values[sigma_start + i][sigma_start + j] = blocks.sigma_group[i][j];
                    }
                }
                for i in 0..r {
                    for j in 0..r {
                        values[residual_start + i][residual_start + j] = blocks.residual[i][j];
                    }
                }
                let mut set_cross =
                    |rs: usize, rn: usize, cs: usize, cn: usize, block: &[Vec<f64>]| {
                        for i in 0..rn {
                            for j in 0..cn {
                                let value = block[i][j];
                                values[rs + i][cs + j] = value;
                                values[cs + j][rs + i] = value;
                            }
                        }
                    };
                set_cross(0, o, sigma_start, t, &blocks.omega_sigma_group_cross);
                set_cross(0, o, residual_start, r, &blocks.omega_residual_cross);
                set_cross(
                    sigma_start,
                    t,
                    residual_start,
                    r,
                    &blocks.sigma_group_residual_cross,
                );
                (values, Vec::new(), Vec::new(), blocks.regularization, true)
            } else {
                let blocks =
                    group_chain_information::group_chain_expected_information_blocks_cached(
                        model, population, policy, step,
                    )?;
                (
                    blocks.variance_component_information,
                    Vec::new(),
                    Vec::new(),
                    blocks.regularization,
                    true,
                )
            }
        }
        (true, true) => {
            let blocks =
                group_occasion_information::group_occasion_expected_information_blocks_cached(
                    model, population, policy, step,
                )?;
            let o = blocks.omega.len();
            let k = blocks.pi.len();
            let u = blocks.rho.len();
            let t = blocks.sigma_group.len();
            let r = blocks.residual.len();
            let d = o + k + u + t + r;
            let mut values = vec![vec![0.0; d]; d];
            let pi_start = o;
            let rho_start = pi_start + k;
            let sigma_start = rho_start + u;
            let residual_start = sigma_start + t;
            for i in 0..o {
                for j in 0..o {
                    values[i][j] = blocks.omega[i][j];
                }
            }
            for i in 0..k {
                for j in 0..k {
                    values[pi_start + i][pi_start + j] = blocks.pi[i][j];
                }
            }
            for i in 0..u {
                for j in 0..u {
                    values[rho_start + i][rho_start + j] = blocks.rho[i][j];
                }
            }
            for i in 0..t {
                for j in 0..t {
                    values[sigma_start + i][sigma_start + j] = blocks.sigma_group[i][j];
                }
            }
            for i in 0..r {
                for j in 0..r {
                    values[residual_start + i][residual_start + j] = blocks.residual[i][j];
                }
            }
            let mut set_cross = |rs: usize, rn: usize, cs: usize, cn: usize, block: &[Vec<f64>]| {
                for i in 0..rn {
                    for j in 0..cn {
                        let value = block[i][j];
                        values[rs + i][cs + j] = value;
                        values[cs + j][rs + i] = value;
                    }
                }
            };
            set_cross(0, o, pi_start, k, &blocks.omega_pi_cross);
            set_cross(0, o, rho_start, u, &blocks.omega_rho_cross);
            set_cross(0, o, sigma_start, t, &blocks.omega_sigma_group_cross);
            set_cross(0, o, residual_start, r, &blocks.omega_residual_cross);
            set_cross(pi_start, k, rho_start, u, &blocks.pi_rho_cross);
            set_cross(pi_start, k, sigma_start, t, &blocks.pi_sigma_group_cross);
            set_cross(pi_start, k, residual_start, r, &blocks.pi_residual_cross);
            set_cross(rho_start, u, sigma_start, t, &blocks.rho_sigma_group_cross);
            set_cross(rho_start, u, residual_start, r, &blocks.rho_residual_cross);
            set_cross(
                sigma_start,
                t,
                residual_start,
                r,
                &blocks.sigma_group_residual_cross,
            );
            (values, Vec::new(), Vec::new(), blocks.regularization, true)
        }
    };

    // Parameter names: reuse each family's own theta-naming function (already exactly right for
    // group-chain's tier-aware naming), reordered from `[fixed; residual; omega; pi?; rho?;
    // sigma_group?]` into this kind's own `[omega; pi?; rho?; sigma_group?; residual]` order —
    // the same reorder `mantra-fit`'s Monte Carlo metric assembly already applies.
    let p = model.free_fixed_coordinate_labels().len();
    let r = model.free_residual_coordinate_labels().len();
    let single_tier_group = model.group_chain.len() <= 1;
    let theta_names = if has_group && !single_tier_group {
        group_chain_population_closure::group_chain_theta_parameter_names(model)
    } else {
        population_conditional_nll_closure::theta_parameter_names(model)
    };
    let mut parameters = theta_names[p + r..].to_vec();
    parameters.extend(theta_names[p..p + r].iter().cloned());

    let random_effect_treatment = if cross_subject {
        "group-hub variance-component information does not decompose additively per subject or \
         per record; its sandwich couples every member of a group (or unit) jointly through one \
         dense Cholesky solve. This decomposition is only available at population/group \
         granularity, which InformationDecomposition's subject-keyed schema does not represent; \
         leaving subjects/records empty rather than fabricating a split"
    } else {
        "linearized (REML-style) expected information at each subject's own conditional mode; \
         occasion/period nesting has no cross-subject coupling, so this sandwich is \
         mathematically well-defined per subject (unlike the group-bearing families), but \
         occasion_expected_information_blocks_cached does not yet expose that per-subject split \
         before summing it away — subjects/records left empty pending that follow-up, not \
         because no such split exists"
    };

    Ok(InformationDecomposition {
        information: InformationMatrix {
            kind: InformationKind::VarianceComponentExpectedInformationLogCholesky,
            parameters,
            chart: "log-cholesky".into(),
            expectation: "linearized (REML-style) expected information, occasion/group-aware"
                .into(),
            random_effect_treatment: random_effect_treatment.into(),
            observation_model: observation_model_label(model),
            censoring_treatment:
                "sampling time retained; LLOQ ignored under uncensored continuous-outcome design approximation"
                    .into(),
            missing_treatment: "excluded with explicit zero contribution".into(),
            regularization,
            factorization_status: factorization_status(&values),
            values,
        },
        subjects,
        records,
        failed_subjects: Vec::new(),
    })
}

/// Single dispatch point used by `mantra-geometry` and `mantra-cli` so callers never need to
/// know which operator's distinct signature to call.
pub fn information_decomposition(
    kind: InformationKind,
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationDecomposition> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        information_decomposition_in_region(
            kind,
            model,
            population,
            policy,
            step,
            RecordMatrices::Report,
        )
    })?
}

/// What [`information_totals`] returns: an operator's matrix and the subjects that failed in it,
/// without the per-subject and per-record matrices a decomposition carries.
#[derive(Debug, Clone, PartialEq)]
pub struct InformationTotals {
    pub information: InformationMatrix,
    pub failed_subjects: Vec<SubjectId>,
}

/// [`information_decomposition`]'s matrix and failed subjects, bit for bit, through the same
/// dispatch, for a caller that reads nothing else (issue #103): the weighted-Jacobian kinds then
/// sum their subjects without keeping a `p x p` matrix per record and per subject, which on a
/// network plan of a few hundred weights is gigabytes (`RECORD_INFORMATION_BYTES_LIMIT`).
pub fn information_totals(
    kind: InformationKind,
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationTotals> {
    let decomposition =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
            information_decomposition_in_region(
                kind,
                model,
                population,
                policy,
                step,
                RecordMatrices::Skip,
            )
        })??;
    Ok(InformationTotals {
        information: decomposition.information,
        failed_subjects: decomposition.failed_subjects,
    })
}

/// [`information_decomposition`], inside the region it opened.
fn information_decomposition_in_region(
    kind: InformationKind,
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
    records: RecordMatrices,
) -> Result<InformationDecomposition> {
    let occasion_group_aware = matches!(
        kind,
        InformationKind::FixedEffectExpectedFimAtLatentZero
            | InformationKind::FixedEffectConditionalGaussNewtonLatentModes
            | InformationKind::VarianceComponentExpectedInformationLogCholesky
    );
    if occasion_group_aware {
        // Issue #81 axis 3 phase 7: these three kinds dispatch to occasion/group-specific
        // closures (`fixed_effect_expected_fim_decomposition`/
        // `variance_component_expected_information_decomposition`) built on
        // `fixed_effect_subject_record_decomposition`, which still reads the declared base
        // residual scale rather than resolving a binding at each subject's own eta — the same
        // class of gap phase 6 found and fixed for the eta-only path, not yet fixed here. Stays
        // blanket-guarded until phases 8-10 give Occasion/Period/Group-level bindings (and this
        // eta-only-binding-on-an-occasion/group-bearing-plan combination) real support.
        mantra_engine::reject_residual_effect_bindings(model, "information_decomposition")?;
    } else {
        mantra_engine::reject_occasion_level_random_effects(model, "information_decomposition")?;
        mantra_engine::reject_group_level_random_effects(model, "information_decomposition")?;
        // Issue #81 axis 3 phase 7: every dispatch target below this point is eta-only (occasion/
        // group already rejected above) and routes through a closure phase 4a or phase 6 already
        // verified resolves a Subject-level binding correctly: `expected_fim_eta_zero_decomposition`/
        // `conditional_gauss_newton_decomposition` (`weighted_jacobian_decomposition`, phase 6),
        // `expected_information_omega_log_cholesky_decomposition`/
        // `expected_information_residual_log_positive_decomposition` (`subject_linearization`,
        // phase 6), `population_observed_hessian_decomposition`/
        // `subject_score_outer_product_decomposition` (`subject_laplace_implicit_function_theorem_
        // closure`/`_adjoint`, phase 4a), the two exact population closures (same phase-4a
        // closures), `monte_carlo_expected_fim` (scores the exact objective directly; no separate
        // `ResidualError` construction to go stale), and the mixture Hessian (phase 6's
        // `JointSimultaneous` work already verified this same closure).
        mantra_engine::reject_non_subject_residual_effect_bindings(
            model,
            "information_decomposition",
        )?;
    }
    if !matches!(
        kind,
        InformationKind::PopulationMixtureLaplaceNllObservedHessian
            | InformationKind::PopulationMixtureAgqNllObservedHessian { .. }
    ) {
        mantra_engine::reject_population_mixture_for_information(
            model,
            "information_decomposition",
        )?;
    }
    match kind {
        InformationKind::IndividualExpectedFimAtEtaZero => {
            expected_fim_eta_zero_with(model, population, step, policy.generic_ode_solver, records)
                .map(weighted_jacobian_report)
        }
        InformationKind::ConditionalGaussNewton => {
            conditional_gauss_newton_in_region(model, population, policy, step, records)
                .map(weighted_jacobian_report)
        }
        InformationKind::PopulationObservedHessian => {
            population_observed_hessian_decomposition(model, population, policy, step)
        }
        InformationKind::SubjectScoreOuterProduct => {
            subject_score_outer_product_decomposition(model, population, policy, step)
        }
        InformationKind::OmegaExpectedInformationLogCholesky => {
            expected_information_omega_log_cholesky_decomposition(model, population, policy, step)
        }
        InformationKind::ResidualExpectedInformationLogPositive => {
            expected_information_residual_log_positive_decomposition(
                model, population, policy, step,
            )
        }
        InformationKind::PopulationConditionalNllObservedHessian => {
            // Exact (no finite-difference step involved); `step` is accepted only to keep this
            // dispatcher's uniform signature for `mantra-geometry`/`mantra-cli` callers.
            Ok(
                population_conditional_nll_implicit_function_theorem_closure(
                    model, population, policy,
                )?
                .1,
            )
        }
        InformationKind::PopulationLaplaceNllObservedHessian => {
            // Exact (no finite-difference step involved); `step` is accepted only to keep this
            // dispatcher's uniform signature for `mantra-geometry`/`mantra-cli` callers.
            Ok(
                population_laplace_nll_implicit_function_theorem_closure(
                    model, population, policy,
                )?
                .1,
            )
        }
        InformationKind::PopulationAgqNllObservedHessian {
            nodes_per_dimension,
            grid_factor,
            anchor,
        } => {
            // Exact (no finite-difference step involved); `step` only keeps the dispatcher's
            // uniform signature. The node count is part of the kind, so the curvature it returns
            // is always the one of the approximation it names (issue #252).
            population_agq_nll_observed_hessian_cached(
                model,
                population,
                policy,
                mantra_model::AgqSpec::new(nodes_per_dimension.get(), grid_factor).anchored(anchor),
                None,
            )?
            .hessian
            .map(|hessian| hessian.with_record_entries(population, agq_closure::RECORD_TREATMENT))
            .ok_or_else(|| {
                mantra_types::MantraError::Numerical(
                    "the adaptive Gauss-Hermite closure returned no Hessian".into(),
                )
            })
        }
        InformationKind::PopulationExpectedCurvatureNllObservedHessian => {
            // Exact; `step` only keeps the dispatcher's uniform signature (issue #222).
            expected_curvature_closure::population_expected_curvature_nll_closure_cached(
                model, population, policy, None, true,
            )?
            .hessian
            .map(|hessian| hessian.with_record_entries(population, agq_closure::RECORD_TREATMENT))
            .ok_or_else(|| {
                mantra_types::MantraError::Numerical(
                    "the expected-curvature Laplace closure returned no Hessian".into(),
                )
            })
        }
        InformationKind::MonteCarloExpectedFim => {
            let res = monte_carlo_expected_fim(
                model,
                population,
                policy,
                &MonteCarloInformationConfig::default(),
            )?;
            Ok(InformationDecomposition {
                information: res.information,
                subjects: Vec::new(),
                records: Vec::new(),
                failed_subjects: Vec::new(),
            })
        }
        InformationKind::PopulationMixtureLaplaceNllObservedHessian => {
            // Exact (no finite-difference step involved); `step` is accepted only to keep this
            // dispatcher's uniform signature for `mantra-geometry`/`mantra-cli` callers.
            // Issue #260: a fitted (`MixtureWeights::Fit`) mixture's class weights are
            // coordinates of this operator (trailing additive-log-ratio block); `Fixed` weights
            // are held and add nothing.
            let closure = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
                model, population, policy, None,
            )?;
            mixture_hessian_with_weight_coordinates(model, population, &closure)
        }
        InformationKind::PopulationMixtureAgqNllObservedHessian {
            nodes_per_dimension,
            grid_factor,
            anchor,
        } => {
            // The class-marginalized adaptive objective (issue #252): the node count is part of
            // the kind, fitted class weights are trailing coordinates exactly as for the Laplace
            // mixture.
            let closure = population_mixture_agq_nll_closure_cached(
                model,
                population,
                policy,
                mantra_model::AgqSpec::new(nodes_per_dimension.get(), grid_factor).anchored(anchor),
                None,
            )?;
            mixture_hessian_with_weight_coordinates(model, population, &closure)
        }
        InformationKind::FixedEffectExpectedFimAtLatentZero => {
            // `step` is unused (no finite-difference step involved), accepted only to keep this
            // dispatcher's uniform signature for `mantra-geometry`/`mantra-cli` callers.
            fixed_effect_expected_fim_decomposition(model, population, policy, false)
        }
        InformationKind::FirstOrderFisherRao {
            variant,
            linearization: linearization::LinearizationPoint::Zero,
        } => {
            // Exact; `step` only keeps the dispatcher's uniform signature.
            first_order_marginal::first_order_fisher_rao_decomposition(
                model, population, variant, policy,
            )
        }
        InformationKind::FirstOrderFisherRao {
            linearization: linearization::LinearizationPoint::ConditionalMode,
            ..
        } => Err(MantraError::Unsupported(
            "the first-order Fisher-Rao information at the conditional mode is the metric of the \
             FirstOrderConditionalGaussianContinuous objective and is reported by its evaluation \
             (`first_order_gaussian_evaluation`), not by this dispatcher (issue #222)"
                .into(),
        )),
        InformationKind::EventTimeExpectedInformationAtEtaZero => {
            event_time_information::event_time_expected_information_decomposition(
                model, population, policy,
            )
        }
        InformationKind::LaplaceExpectedScoreInformation => Err(MantraError::Unsupported(
            "the Laplace expected score information is a Monte Carlo average over declared \
             virtual subjects (`laplace_expected_score_information`); `mantra identifiability`'s \
             `laplace_expected_score_information` operator declares them and evaluates it, not \
             this dispatcher (issue #216)"
                .into(),
        )),
        InformationKind::CompleteDataLouis => Err(MantraError::Unsupported(
            "the Louis information is a Monte Carlo estimate over declared chains \
             (`louis::complete_data_louis_information`); `mantra information --louis-request` \
             declares them and evaluates it, not this dispatcher (issue #54)"
                .into(),
        )),
        InformationKind::PriorMomentGaussianFisherRao { .. } => Err(MantraError::Unsupported(
            "the PriorMomentGaussianContinuous information is the metric of that objective and is \
             reported by its evaluation (`gaussian_law_evaluation`), not by this dispatcher \
             (issue #222)"
                .into(),
        )),
        InformationKind::FixedEffectConditionalGaussNewtonLatentModes => {
            fixed_effect_expected_fim_decomposition(model, population, policy, true)
        }
        InformationKind::VarianceComponentExpectedInformationLogCholesky => {
            variance_component_expected_information_decomposition(model, population, policy, step)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, EventKind, EventRecord};
    use mantra_model::{
        load_model_package, AdministrationRoute, EtaOptimizerMode, ObservationLikelihood,
        StructuralComponent,
    };
    use mantra_types::math;
    use mantra_types::{SemanticId, SubjectId};

    /// [`fixtures/one_compartment_oral.model.json`] with `SIGMA_PROP` bound to `ETA_CL`
    /// (issue #81 axis 3 phase 6): the smallest declared model this module's tests can reuse that
    /// exercises the residual-effect-binding resolution these expected-information functions were
    /// silently skipping before the phase-6 fix.
    fn one_compartment_oral_residual_bound() -> ExecutableModelPlan {
        let mut package = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package;
        package
            .scientific_model
            .residual_effects
            .push(mantra_model::ResidualEffectBinding {
                id: SemanticId("ROG_SIGMA_PROP".into()),
                scale: SemanticId("SIGMA_PROP".into()),
                effect: SemanticId("ETA_CL".into()),
            });
        package.compile().expect("residual-bound fixture compiles")
    }

    fn one_compartment_oral_population() -> SegmentedPopulation {
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap()
        .document;
        mantra_data::compile_event_document(&document).unwrap()
    }

    /// The per-record entries of a subject-level operator are the per-subject enumeration each
    /// operator used to carry, for exactly the subjects that contributed, in population order:
    /// every source record once, classified, with a zero matrix of the operator's dimension. A
    /// subject that did not contribute (a captured failure) has no entry.
    #[test]
    fn record_entries_enumerate_every_record_of_the_contributing_subjects_once() {
        let population = one_compartment_oral_population();
        assert!(population.subjects.len() >= 2);
        let ids: Vec<&SubjectId> = population.subjects.iter().map(|s| &s.subject).collect();

        let all = subject_level_record_entries(&population, ids.iter().copied(), 3, "stops here");
        let per_subject: Vec<RecordInformationContribution> = population
            .subjects
            .iter()
            .flat_map(|subject| subject_only_record_contributions(subject, 3, "stops here"))
            .collect();
        assert_eq!(all, per_subject);
        assert_eq!(all.len(), population.total_records);
        assert!(all.iter().all(|record| record.values == zero_matrix(3)));

        let last = *ids.last().unwrap();
        let only_last = subject_level_record_entries(&population, std::iter::once(last), 2, "t");
        assert!(!only_last.is_empty());
        assert!(only_last.iter().all(|record| &record.subject == last));
        assert_eq!(
            only_last.len(),
            population.subjects.last().unwrap().events.len()
        );
    }

    /// The control of the walk above: subjects named out of population order are not silently
    /// left without entries.
    #[test]
    #[should_panic(expected = "not in population order")]
    fn record_entries_refuse_subjects_out_of_population_order() {
        let population = one_compartment_oral_population();
        let reversed: Vec<&SubjectId> = population
            .subjects
            .iter()
            .rev()
            .map(|s| &s.subject)
            .collect();
        subject_level_record_entries(&population, reversed.into_iter(), 2, "t");
    }

    /// A closure's report is its numbers with the entries enumerated: the same matrix, the same
    /// per-subject contributions, and one entry per source record at the matrix's dimension.
    #[test]
    fn a_closure_report_is_its_subject_level_numbers_with_the_record_entries() {
        let model = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let population = one_compartment_oral_population();
        let policy = RuntimePolicy::default();
        let (gradient, numbers, _, _, _) =
            population_laplace_nll_implicit_function_theorem_closure_subject_level_cached(
                &model,
                &population,
                &policy,
                None,
            )
            .unwrap();
        let (report_gradient, report) =
            population_laplace_nll_implicit_function_theorem_closure(&model, &population, &policy)
                .unwrap();
        assert_eq!(report_gradient, gradient);
        assert_eq!(report.information, numbers.information);
        assert_eq!(report.subjects, numbers.subjects);
        assert_eq!(report.failed_subjects, numbers.failed_subjects);
        assert_eq!(report.records.len(), population.total_records);
        let dimension = numbers.information.values.len();
        assert!(report
            .records
            .iter()
            .all(|record| record.values == zero_matrix(dimension)));
        assert_eq!(SubjectLevelInformation::from(report), numbers);
    }

    /// Targets the exact fix in `subject_linearization`: before issue #81 axis 3 phase 6, this
    /// function read `model.endpoint_residual(endpoint)` (the declared base scale) regardless of
    /// any residual-effect binding. At a deliberately nonzero, directly-supplied `eta` (bypassing
    /// conditional-mode search entirely, so this is an exact unit check, not an integration check
    /// that could pass by coincidence at `eta ~= 0`), the linearization's own diagonal covariance
    /// entry must match `resolved_endpoint_residual` applied at that same `eta` -- and, since
    /// `SIGMA_PROP * exp(0.3) != SIGMA_PROP`, must differ from what the unresolved base scale would
    /// have produced.
    #[test]
    fn subject_linearization_resolves_a_subject_level_residual_effect_binding_at_its_own_eta() {
        let model = one_compartment_oral_residual_bound();
        let population = one_compartment_oral_population();
        let subject = &population.subjects[0];
        let eta = vec![0.3, 0.0, 0.0];

        let linearization =
            subject_linearization(&model, subject, &eta, GenericOdeSolverPolicy::default())
                .unwrap();
        assert!(
            !linearization.included_predictions.is_empty(),
            "fixture must have at least one included record"
        );

        let endpoint = linearization.included_endpoints[0];
        let prediction = linearization.included_predictions[0];
        let record = &linearization.included_records[0];

        let resolved = model
            .resolved_endpoint_residual(endpoint, &eta, &[])
            .unwrap();
        let expected_r = 1.0 / fisher_weight(&resolved, prediction, record).unwrap();
        let naive_r =
            1.0 / fisher_weight(model.endpoint_residual(endpoint), prediction, record).unwrap();
        assert_ne!(
            expected_r, naive_r,
            "the binding must actually change the residual scale at eta=0.3, or this test cannot \
             distinguish the fix from the bug it targets"
        );

        // Every off-diagonal Omega*Jacobian term is identical either way, so isolate the diagonal
        // residual contribution by re-deriving the covariance at the same jacobian/omega and
        // comparing only the delta the residual term introduces.
        let q = model.eta_dimension();
        let mut structural_only = 0.0;
        for k in 0..q {
            for l in 0..q {
                structural_only +=
                    linearization.jacobian[0][k] * model.omega[k][l] * linearization.jacobian[0][l];
            }
        }
        assert!(
            (linearization.covariance[0][0] - (structural_only + expected_r)).abs() < 1e-10,
            "linearization diagonal {} should equal the structural term {structural_only} plus \
             the *resolved* residual variance {expected_r} (naive would have given {naive_r})",
            linearization.covariance[0][0]
        );
    }

    /// Targets the one remaining plumbing risk the FD stencil fix in
    /// `expected_information_residual_log_positive_decomposition` introduces on top of what the
    /// test above already proves: that `SubjectLinearization::eta` (the point the residual-scale
    /// FD perturbation now resolves the binding at) is actually populated with the subject's real
    /// conditional mode, not left at some other point (e.g. zero). Composed with the test above —
    /// which proves `resolved_endpoint_residual` at a given `eta` is itself correct — this
    /// establishes the FD loop is correct without needing a second, confounded end-to-end
    /// comparison: a naive "bound vs. unbound model" diff does not isolate this fix, because the
    /// two models' own conditional-mode searches differ for an unrelated reason (the binding
    /// changes the objective's `eta`-dependence, which shifts `eta_hat` regardless of whether the
    /// residual-information code resolves the binding correctly).
    #[test]
    fn subject_linearization_at_conditional_mode_carries_the_subjects_real_conditional_mode() {
        let model = one_compartment_oral_residual_bound();
        let population = one_compartment_oral_population();
        let policy = RuntimePolicy::default();
        let subject = &population.subjects[0];

        let linearization =
            subject_linearization_at_conditional_mode(&model, subject, &policy, None).unwrap();
        let independent_eta_hat = evaluate_subject_seeded(&model, subject, &policy, None)
            .unwrap()
            .eta;

        assert_eq!(
            linearization.eta, independent_eta_hat,
            "the linearization's own `eta` must be the subject's real conditional mode"
        );
    }

    /// Issue #190: every fixed coordinate used to be labeled `log_<id>` under a blanket
    /// `"log-positive"` chart, even real-domain (identity-chart) and bounded (scaled-logit-chart)
    /// parameters. The mixed-domain fixture has one of each; the labels and chart statement must
    /// name the chart each coordinate is actually in, for both the eta=0 FIM and the joint
    /// Laplace-closure theta naming.
    #[test]
    fn information_labels_each_fixed_coordinate_by_its_own_domain_chart() {
        let model = load_model_package(include_bytes!(
            "../../../validation/geometric_uncertainty/fixtures/mixed_domain_initial.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../validation/geometric_uncertainty/fixtures/population.events.json"
        ))
        .unwrap()
        .document;
        let population = mantra_data::compile_event_document(&document).unwrap();

        let fim =
            expected_fim_eta_zero(&model, &population, 1e-4, GenericOdeSolverPolicy::default())
                .unwrap();
        assert_eq!(fim.parameters, vec!["LOG_CL", "log_V", "logit_Ka"]);
        assert_eq!(
            fim.chart,
            "per-parameter domain charts: LOG_CL=identity_euclidean, V=log_positive, \
             Ka=scaled_logit_bounded"
        );

        let theta_names = population_conditional_nll_closure::theta_parameter_names(&model);
        assert_eq!(
            &theta_names[..5],
            &[
                "LOG_CL",
                "log_V",
                "logit_Ka",
                "log_SIGMA_ADD",
                "log_SIGMA_PROP"
            ]
        );
    }

    /// The first `n` subjects of issue #110's `box_cox`-declared truth-recovery fixture: one
    /// structural component plus a declared transform whose shape parameter (`ETA_CL_LAMBDA`)
    /// acts only through the random effect.
    fn box_cox_declared_fixture(n: usize) -> (ExecutableModelPlan, SegmentedPopulation) {
        let model = load_model_package(include_bytes!(
            "../../../validation/random_effect_transforms/fixtures/shash_skew_only.declared_box_cox.model.json"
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
        let keep: std::collections::BTreeSet<SubjectId> = population
            .subjects
            .iter()
            .take(n)
            .map(|subject| subject.subject.clone())
            .collect();
        let population = population.filter_subjects(|subject| keep.contains(&subject.subject));
        (model, population)
    }

    fn modes_of(
        model: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
    ) -> std::collections::BTreeMap<SubjectId, Vec<f64>> {
        population
            .subjects
            .iter()
            .map(|subject| {
                (
                    subject.subject.clone(),
                    evaluate_subject(model, subject, policy).unwrap().eta,
                )
            })
            .collect()
    }

    /// Issue #190: fed the same modes `conditional_gauss_newton` solves for itself, the
    /// supplied-modes operator must reproduce it exactly (same linearization point, same
    /// weighted-Jacobian assembly) — it differs only in not re-solving the modes.
    #[test]
    fn conditional_gauss_newton_at_supplied_modes_matches_the_re_solving_operator() {
        let (model, population) = box_cox_declared_fixture(12);
        let policy = RuntimePolicy::default();
        let modes = modes_of(&model, &population, &policy);
        let re_solved = conditional_gauss_newton(&model, &population, &policy, 1e-4).unwrap();
        let supplied = conditional_gauss_newton_at_modes_decomposition(
            &model,
            &population,
            &modes,
            1e-4,
            policy.generic_ode_solver,
        )
        .unwrap()
        .information;
        assert_eq!(supplied.values, re_solved.values);
        assert_eq!(supplied.parameters, re_solved.parameters);
        assert!(supplied
            .random_effect_treatment
            .contains("caller-supplied subject MAP eta estimates"));
    }

    /// A subject with no supplied mode is an explicit error — never a silent eta=0 linearization,
    /// which would reintroduce exactly the blind spot this operator exists to avoid.
    #[test]
    fn conditional_gauss_newton_at_supplied_modes_rejects_a_missing_mode() {
        let (model, population) = box_cox_declared_fixture(4);
        let policy = RuntimePolicy::default();
        let mut modes = modes_of(&model, &population, &policy);
        let dropped = population.subjects[2].subject.clone();
        modes.remove(&dropped);
        match conditional_gauss_newton_at_modes_decomposition(
            &model,
            &population,
            &modes,
            1e-4,
            policy.generic_ode_solver,
        ) {
            Err(MantraError::Validation(message)) => {
                assert!(message.contains(&dropped.0), "{message}")
            }
            other => panic!("expected an explicit missing-mode rejection, got {other:?}"),
        }
    }

    /// Issue #190's root cause: a `box_cox` transform is the identity at `z = 0` for every
    /// `lambda`, so the eta=0 FIM carries exactly zero information on `lambda`, while the
    /// conditional-mode Gauss-Newton operator sees it through every subject's nonzero mode.
    #[test]
    fn eta_zero_fim_is_blind_to_a_transform_shape_parameter_that_conditional_gauss_newton_sees() {
        let (model, population) = box_cox_declared_fixture(12);
        let policy = RuntimePolicy::default();
        let lambda = model
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "ETA_CL_LAMBDA")
            .expect("box_cox shape parameter is a fixed effect");
        let eta_zero =
            expected_fim_eta_zero(&model, &population, 1e-4, policy.generic_ode_solver).unwrap();
        assert_eq!(eta_zero.values[lambda][lambda], 0.0);
        let modes = modes_of(&model, &population, &policy);
        let gauss_newton = conditional_gauss_newton_at_modes_decomposition(
            &model,
            &population,
            &modes,
            1e-4,
            policy.generic_ode_solver,
        )
        .unwrap()
        .information;
        let cl = model
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "CL")
            .unwrap();
        assert!(
            gauss_newton.values[lambda][lambda] > 1e-3 * gauss_newton.values[cl][cl],
            "lambda information {} vs CL information {}",
            gauss_newton.values[lambda][lambda],
            gauss_newton.values[cl][cl]
        );
        assert_eq!(gauss_newton.factorization_status, "spd_cholesky");
    }

    /// The historical `"log-positive"` chart label stays exact (and unchanged) for an all-positive
    /// fixed-effect block.
    #[test]
    fn information_keeps_log_positive_chart_label_for_an_all_positive_block() {
        let model = load_model_package(include_bytes!(
            "../../../validation/geometric_uncertainty/fixtures/positive_initial.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        assert_eq!(model.fixed_chart_description(), "log-positive");
        assert!(model
            .fixed_coordinate_labels()
            .iter()
            .all(|label| label.starts_with("log_")));
    }

    /// Issue #52: information has no Π block. Every information kind, and every decomposition
    /// called directly, rejects an occasion-level block explicitly as `Unsupported`.
    #[test]
    fn information_rejects_occasion_level_random_effects() {
        let model = load_model_package(include_bytes!(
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
        let step = 1e-4;
        let assert_rejected = |label: &str, result: Result<InformationDecomposition>| match result {
            Err(MantraError::Unsupported(message)) => {
                assert!(message.contains("issue #52"), "{label}: {message}")
            }
            Err(other) => panic!("{label}: expected an explicit rejection, got {other}"),
            Ok(_) => panic!("{label}: an occasion-level block must not produce information"),
        };
        for kind in [
            InformationKind::IndividualExpectedFimAtEtaZero,
            InformationKind::ConditionalGaussNewton,
            InformationKind::PopulationObservedHessian,
            InformationKind::SubjectScoreOuterProduct,
            InformationKind::OmegaExpectedInformationLogCholesky,
            InformationKind::ResidualExpectedInformationLogPositive,
            InformationKind::PopulationConditionalNllObservedHessian,
            InformationKind::PopulationLaplaceNllObservedHessian,
            InformationKind::MonteCarloExpectedFim,
        ] {
            assert_rejected(
                &format!("{kind:?}"),
                information_decomposition(kind, &model, &population, &policy, step),
            );
        }
        let solver = policy.generic_ode_solver;
        assert_rejected(
            "expected_fim_eta_zero_decomposition",
            expected_fim_eta_zero_decomposition(&model, &population, step, solver),
        );
        assert_rejected(
            "conditional_gauss_newton_decomposition",
            conditional_gauss_newton_decomposition(&model, &population, &policy, step),
        );
        assert_rejected(
            "population_observed_hessian_decomposition",
            population_observed_hessian_decomposition(&model, &population, &policy, step),
        );
        assert_rejected(
            "subject_score_outer_product_decomposition",
            subject_score_outer_product_decomposition(&model, &population, &policy, step),
        );
        assert_rejected(
            "expected_information_omega_log_cholesky_decomposition",
            expected_information_omega_log_cholesky_decomposition(
                &model,
                &population,
                &policy,
                step,
            ),
        );
        assert_rejected(
            "expected_information_residual_log_positive_decomposition",
            expected_information_residual_log_positive_decomposition(
                &model,
                &population,
                &policy,
                step,
            ),
        );
    }

    /// A group-level-block model (issue #81 axis 1 phase 2), splicing a synthetic `SITE` group
    /// block into `one_compartment_oral.model.json` and a matching `SITE` covariate
    /// declaration/value into `one_compartment_oral.events.json`'s existing two-subject
    /// population — the information-crate sibling of `mantra_engine`'s own `group_fixture()` test
    /// helper (duplicated rather than shared, matching this file's own `iov_fixture`-style inline
    /// convention above).
    fn group_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let mut model_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        model_value["scientific_model"]["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOG_SITE",
                "effects": ["KAPPA_SITE"],
                "covariance": [[0.01]],
                "level": {
                    "group": {
                        "covariate": "SITE"
                    }
                }
            }));
        let model = load_model_package(&serde_json::to_vec(&model_value).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();

        let mut events_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        events_value["covariates"] = serde_json::json!([{
            "id": "SITE",
            "value": {"type": "categorical", "levels": ["S1", "S2"]},
            "missingness": {"policy": "forbidden"}
        }]);
        let records = events_value["records"].as_array_mut().unwrap();
        records.push(serde_json::json!({
            "subject": "subject-1",
            "time": 0.0,
            "order": null,
            "source_row": 1000,
            "kind": "covariate_value",
            "covariate": "SITE",
            "value": "S1"
        }));
        records.push(serde_json::json!({
            "subject": "subject-2",
            "time": 0.0,
            "order": null,
            "source_row": 1001,
            "kind": "covariate_value",
            "covariate": "SITE",
            "value": "S1"
        }));
        let document =
            mantra_data::load_event_document(&serde_json::to_vec(&events_value).unwrap())
                .unwrap()
                .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        (model, population)
    }

    #[test]
    fn information_rejects_group_level_random_effects() {
        let (model, population) = group_fixture();
        assert!(!model.group_chain.is_empty());
        let policy = RuntimePolicy::default();
        let step = 1e-4;
        let assert_rejected = |label: &str, result: Result<InformationDecomposition>| match result {
            Err(MantraError::Unsupported(message)) => {
                assert!(message.contains("issue #81"), "{label}: {message}")
            }
            Err(other) => panic!("{label}: expected an explicit rejection, got {other}"),
            Ok(_) => panic!("{label}: a group-level block must not produce information"),
        };
        for kind in [
            InformationKind::IndividualExpectedFimAtEtaZero,
            InformationKind::ConditionalGaussNewton,
            InformationKind::PopulationObservedHessian,
            InformationKind::SubjectScoreOuterProduct,
            InformationKind::OmegaExpectedInformationLogCholesky,
            InformationKind::ResidualExpectedInformationLogPositive,
            InformationKind::PopulationConditionalNllObservedHessian,
            InformationKind::PopulationLaplaceNllObservedHessian,
            InformationKind::MonteCarloExpectedFim,
        ] {
            assert_rejected(
                &format!("{kind:?}"),
                information_decomposition(kind, &model, &population, &policy, step),
            );
        }
        let solver = policy.generic_ode_solver;
        assert_rejected(
            "expected_fim_eta_zero_decomposition",
            expected_fim_eta_zero_decomposition(&model, &population, step, solver),
        );
        assert_rejected(
            "conditional_gauss_newton_decomposition",
            conditional_gauss_newton_decomposition(&model, &population, &policy, step),
        );
        assert_rejected(
            "population_observed_hessian_decomposition",
            population_observed_hessian_decomposition(&model, &population, &policy, step),
        );
        assert_rejected(
            "subject_score_outer_product_decomposition",
            subject_score_outer_product_decomposition(&model, &population, &policy, step),
        );
        assert_rejected(
            "expected_information_omega_log_cholesky_decomposition",
            expected_information_omega_log_cholesky_decomposition(
                &model,
                &population,
                &policy,
                step,
            ),
        );
        assert_rejected(
            "expected_information_residual_log_positive_decomposition",
            expected_information_residual_log_positive_decomposition(
                &model,
                &population,
                &policy,
                step,
            ),
        );
    }

    /// A one-compartment-oral fixture (issue #81 axis 3 phase 2) with one residual-effect binding
    /// (`SIGMA_PROP` bound to the subject-level `ETA_CL`) spliced into `residual_effects`,
    /// mirroring `group_fixture`'s own convention.
    fn residual_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let mut model_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        model_value["scientific_model"]["residual_effects"] = serde_json::json!([{
            "id": "ROG_SIGMA_PROP",
            "scale": "SIGMA_PROP",
            "effect": "ETA_CL"
        }]);
        let model = load_model_package(&serde_json::to_vec(&model_value).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();

        let events_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        let document =
            mantra_data::load_event_document(&serde_json::to_vec(&events_value).unwrap())
                .unwrap()
                .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        (model, population)
    }

    /// Issue #81 axis 3 phase 7: every eta-only `InformationKind` now supports a Subject-level
    /// residual-effect binding, since each one's dispatch target was independently verified
    /// (phase 4a/phase 6) to resolve the binding correctly. This is a dispatch/wiring check, not a
    /// re-verification of the underlying math (each target already has its own dedicated FD-oracle
    /// coverage elsewhere) — confirms `information_decomposition` actually routes a binding-bearing
    /// model through to a real result for every applicable kind, and that at least one kind's
    /// result demonstrably differs from an otherwise-identical unbound model's (proving the
    /// binding reaches the computation, not just that the call stops erroring).
    #[test]
    fn information_supports_a_subject_level_residual_effect_binding() {
        let (model, population) = residual_fixture();
        assert!(!model.residual_effect_bindings.is_empty());
        let mut unbound_model = model.model.clone();
        unbound_model.residual_effects.clear();
        let unbound_model = unbound_model.compile().unwrap();
        let policy = RuntimePolicy::default();
        let step = 1e-4;
        for kind in [
            InformationKind::IndividualExpectedFimAtEtaZero,
            InformationKind::ConditionalGaussNewton,
            InformationKind::PopulationObservedHessian,
            InformationKind::SubjectScoreOuterProduct,
            InformationKind::OmegaExpectedInformationLogCholesky,
            InformationKind::ResidualExpectedInformationLogPositive,
            InformationKind::PopulationConditionalNllObservedHessian,
            InformationKind::PopulationLaplaceNllObservedHessian,
            InformationKind::MonteCarloExpectedFim,
        ] {
            let decomposition = information_decomposition(kind, &model, &population, &policy, step)
                .unwrap_or_else(|error| {
                    panic!(
                        "{kind:?} should support a Subject-level residual-effect binding: {error}"
                    )
                });
            for row in &decomposition.information.values {
                for &value in row {
                    assert!(value.is_finite(), "{kind:?}: non-finite information value");
                }
            }
        }
        let bound =
            expected_information_residual_log_positive(&model, &population, &policy, step).unwrap();
        let unbound =
            expected_information_residual_log_positive(&unbound_model, &population, &policy, step)
                .unwrap();
        assert_ne!(
            bound.values, unbound.values,
            "ResidualExpectedInformationLogPositive must reflect the declared binding, not match \
             an unbound model with the same base SIGMA_PROP"
        );
    }

    /// Issue #81 axis 3 phase 7: a Subject-level residual-effect binding combined with an
    /// occasion/group-bearing plan (the binding itself still names a plain Subject-level effect,
    /// unrelated to the group block) is a distinct, still-unsupported combination from the
    /// eta-only case above — `fixed_effect_subject_record_decomposition`, which the
    /// occasion/group-aware kinds are built on, has not been extended to resolve a binding at a
    /// nonzero conditional mode the way `weighted_jacobian_decomposition` was in phase 6. Stays
    /// blanket-rejected, not silently computed against the unresolved base residual scale.
    #[test]
    fn information_still_rejects_a_residual_effect_binding_combined_with_a_group_block() {
        let mut model_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        model_value["scientific_model"]["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOG_SITE",
                "effects": ["KAPPA_SITE"],
                "covariance": [[0.01]],
                "level": {"group": {"covariate": "SITE"}}
            }));
        model_value["scientific_model"]["residual_effects"] = serde_json::json!([{
            "id": "ROG_SIGMA_PROP",
            "scale": "SIGMA_PROP",
            "effect": "ETA_CL"
        }]);
        let model = load_model_package(&serde_json::to_vec(&model_value).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        assert!(!model.group_chain.is_empty());
        assert!(!model.residual_effect_bindings.is_empty());

        let mut events_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        events_value["covariates"] = serde_json::json!([{
            "id": "SITE",
            "value": {"type": "categorical", "levels": ["S1", "S2"]},
            "missingness": {"policy": "forbidden"}
        }]);
        let records = events_value["records"].as_array_mut().unwrap();
        records.push(serde_json::json!({
            "subject": "subject-1", "time": 0.0, "order": null, "source_row": 1000,
            "kind": "covariate_value", "covariate": "SITE", "value": "S1"
        }));
        records.push(serde_json::json!({
            "subject": "subject-2", "time": 0.0, "order": null, "source_row": 1001,
            "kind": "covariate_value", "covariate": "SITE", "value": "S1"
        }));
        let document =
            mantra_data::load_event_document(&serde_json::to_vec(&events_value).unwrap())
                .unwrap()
                .document;
        let population = mantra_data::compile_event_document(&document).unwrap();

        let policy = RuntimePolicy::default();
        let step = 1e-4;
        let error = information_decomposition(
            InformationKind::FixedEffectConditionalGaussNewtonLatentModes,
            &model,
            &population,
            &policy,
            step,
        )
        .expect_err("a residual-effect binding combined with a group block must still be rejected");
        match error {
            MantraError::Unsupported(message) => {
                assert!(message.contains("issue #81"), "{message}")
            }
            other => panic!("expected an explicit rejection, got {other}"),
        }
    }

    /// The standard oral one-compartment fixture, with `CL_i` rewritten to a `mixture_condition`
    /// picking a very different clearance per class, and a 2-class `population_mixture` declared
    /// — mirrors `mantra_engine`'s own `mixture_fixture()` test helper (issue #175).
    fn mixture_fixture() -> ExecutableModelPlan {
        use mantra_model::{
            Expression, MixtureClass, MixtureConditionTarget, MixtureWeights, PopulationMixture,
        };
        let mut package = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package;
        package.scientific_model.population_mixture = Some(PopulationMixture {
            id: SemanticId("COHORT".into()),
            classes: vec![
                MixtureClass {
                    id: SemanticId("SLOW".into()),
                    random_effect_covariance_overrides: std::collections::BTreeMap::new(),
                    random_effect_covariance_cholesky_overrides: Default::default(),
                },
                MixtureClass {
                    id: SemanticId("FAST".into()),
                    random_effect_covariance_overrides: std::collections::BTreeMap::new(),
                    random_effect_covariance_cholesky_overrides: Default::default(),
                },
            ],
            weights: MixtureWeights::Fixed {
                values: vec![0.5, 0.5],
            },
        });
        package.scientific_model.individual_parameters[0].expression = Expression::Multiply {
            args: vec![
                Expression::MixtureCondition {
                    target: Box::new(MixtureConditionTarget {
                        mixture: SemanticId("COHORT".into()),
                        equal_to: Some(SemanticId("SLOW".into())),
                        not_equal_to: None,
                    }),
                    then: Box::new(Expression::Constant { value: 2.0 }),
                    otherwise: Box::new(Expression::Constant { value: 8.0 }),
                },
                Expression::Exp {
                    arg: Box::new(Expression::RandomEffect {
                        id: SemanticId("ETA_CL".into()),
                    }),
                },
            ],
        };
        package.compile().expect("mixture fixture compiles")
    }

    fn mixture_fixture_population() -> SegmentedPopulation {
        let records = vec![
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 0.0,
                order: Some(0),
                source_row: 0,
                event: EventKind::ExtravascularDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 4.0,
                order: None,
                source_row: 1,
                event: EventKind::Observation { value: 1.2 },
            },
        ];
        compile_events(&records).unwrap()
    }

    /// Issue #175: a `population_mixture`-bearing plan has no per-endpoint `MonteCarloScore`/
    /// `Unsupported` tag (the mixture is a whole-plan structural property, not a likelihood
    /// family), so `require_expected_information`/`uses_monte_carlo_information` alone would not
    /// catch it — every information entry point reachable outside `information_decomposition`
    /// must reject it explicitly too.
    #[test]
    fn information_rejects_a_population_mixture_bearing_plan() {
        let model = mixture_fixture();
        let population = mixture_fixture_population();
        let policy = RuntimePolicy::default();
        let step = 1e-4;
        let assert_rejected = |label: &str, result: Result<InformationDecomposition>| match result {
            Err(MantraError::Unsupported(message)) => {
                assert!(message.contains("issue #175"), "{label}: {message}")
            }
            Err(other) => panic!("{label}: expected an explicit rejection, got {other}"),
            Ok(_) => {
                panic!("{label}: a population_mixture plan must not silently produce information")
            }
        };
        for kind in [
            InformationKind::IndividualExpectedFimAtEtaZero,
            InformationKind::ConditionalGaussNewton,
            InformationKind::PopulationObservedHessian,
            InformationKind::SubjectScoreOuterProduct,
            InformationKind::OmegaExpectedInformationLogCholesky,
            InformationKind::ResidualExpectedInformationLogPositive,
            InformationKind::PopulationConditionalNllObservedHessian,
            InformationKind::PopulationLaplaceNllObservedHessian,
            InformationKind::MonteCarloExpectedFim,
        ] {
            assert_rejected(
                &format!("{kind:?}"),
                information_decomposition(kind, &model, &population, &policy, step),
            );
        }
        assert_rejected(
            "population_observed_hessian_decomposition",
            population_observed_hessian_decomposition(&model, &population, &policy, step),
        );
        match population_laplace_nll_implicit_adjoint_gradient(&model, &population, &policy) {
            Err(MantraError::Unsupported(message)) => {
                assert!(message.contains("issue #175"), "{message}")
            }
            other => panic!("expected an explicit rejection, got {other:?}"),
        }
        match population_laplace_nll_implicit_function_theorem_closure(&model, &population, &policy)
        {
            Err(MantraError::Unsupported(message)) => {
                assert!(message.contains("issue #175"), "{message}")
            }
            other => panic!("expected an explicit rejection, got {other:?}"),
        }
    }

    #[test]
    fn the_mean_information_is_the_jacobians_contraction_with_the_inverse_covariance() {
        // `V = [[2, 1], [1, 3]]`, `V^-1 = [[3, -1], [-1, 2]] / 5`, written out by hand.
        let covariance = vec![vec![2.0, 1.0], vec![1.0, 3.0]];
        let inverse = [[0.6, -0.2], [-0.2, 0.4]];
        let jacobian = vec![vec![1.0, 0.5], vec![-2.0, 4.0]];
        let derivatives = vec![vec![vec![1.0, 0.0], vec![0.0, 2.0]]];
        let (variance, mean, damping) = variance_component_and_mean_information_contribution(
            &covariance,
            &derivatives,
            &jacobian,
            2,
        )
        .unwrap();
        assert_eq!(damping, 0.0);
        for a in 0..2 {
            for b in 0..2 {
                let mut expected = 0.0;
                for r in 0..2 {
                    for c in 0..2 {
                        expected += jacobian[r][a] * inverse[r][c] * jacobian[c][b];
                    }
                }
                assert!(
                    (mean[a][b] - expected).abs() < 1e-12,
                    "({a},{b}): {} vs {expected}",
                    mean[a][b]
                );
            }
        }
        // The variance block is what the variance-only function returns, bit for bit.
        let (alone, _) =
            variance_component_information_contribution(&covariance, &derivatives).unwrap();
        assert_eq!(variance, alone);
        // A mean Jacobian whose rows do not match `V` is refused.
        assert!(variance_component_and_mean_information_contribution(
            &covariance,
            &derivatives,
            &jacobian[..1],
            2
        )
        .is_err());
    }

    #[test]
    fn variance_component_information_contribution_damping_is_zero_when_well_conditioned() {
        let covariance = vec![vec![2.0, 0.0], vec![0.0, 2.0]];
        let derivatives = vec![vec![vec![1.0, 0.0], vec![0.0, 1.0]]];
        assert!(
            cholesky(&covariance).is_ok(),
            "control: matrix is already PD"
        );
        let (_, damping) =
            variance_component_information_contribution(&covariance, &derivatives).unwrap();
        assert_eq!(damping, 0.0);
    }

    #[test]
    fn variance_component_information_contribution_falls_back_to_damping_when_undamped_cholesky_fails(
    ) {
        // Stands in for issue #155's extreme-scaling loss of positive-definiteness (this
        // function's `covariance` is always mathematically PD in production, since it is
        // `V = J*Omega*J^T + R`; a non-PD matrix here just exercises the same failure mode
        // without needing to reconstruct the fixture's extreme Jacobian scaling). The bare
        // `cholesky(covariance)?` this function used to call would fail outright here; the
        // damped fallback instead succeeds and reports the damping it needed.
        let covariance = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
        assert!(cholesky(&covariance).is_err(), "control: matrix is not PD");
        let derivatives = vec![vec![vec![1.0, 0.0], vec![0.0, 1.0]]];
        let (information, damping) =
            variance_component_information_contribution(&covariance, &derivatives).unwrap();
        assert!(damping > 0.0, "fallback should have engaged damping");
        assert!(information[0][0].is_finite());
    }

    /// Issue #278: `V = J Omega J^T + R` is in the units of the data. The information of a
    /// variance component, `tr(V^-1 dV V^-1 dV) / 2`, has no units, so the same data in units of
    /// `2^-40` (a variance of order `1e-24`) must give it bit for bit and need no damping; and
    /// where damping is needed it is the same fraction of `V`. The absolute pivot test refused
    /// the small-unit `V` and the absolute margin then added `1e-8` to it.
    #[test]
    fn variance_component_information_does_not_depend_on_the_units_of_the_data() {
        let unit = 2f64.powi(-80);
        let in_units = |matrix: &[Vec<f64>]| -> Vec<Vec<f64>> {
            matrix
                .iter()
                .map(|row| row.iter().map(|value| value * unit).collect())
                .collect()
        };
        let covariance = vec![vec![2.0, 0.6], vec![0.6, 1.5]];
        let derivatives = vec![
            vec![vec![1.0, 0.2], vec![0.2, 0.0]],
            vec![vec![0.0, 0.3], vec![0.3, 1.0]],
        ];
        let (information, damping) =
            variance_component_information_contribution(&covariance, &derivatives).unwrap();
        assert_eq!(damping, 0.0);
        let small_derivatives: Vec<Vec<Vec<f64>>> =
            derivatives.iter().map(|d| in_units(d)).collect();
        let (small_information, small_damping) =
            variance_component_information_contribution(&in_units(&covariance), &small_derivatives)
                .unwrap();
        assert_eq!(small_damping, 0.0);
        for (row, small_row) in information.iter().zip(&small_information) {
            for (value, small) in row.iter().zip(small_row) {
                assert_eq!(value.to_bits(), small.to_bits());
            }
        }

        let indefinite = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
        let (damped, damping) =
            variance_component_information_contribution(&indefinite, &derivatives).unwrap();
        let (small_damped, small_damping) =
            variance_component_information_contribution(&in_units(&indefinite), &small_derivatives)
                .unwrap();
        assert!(damping > 0.0);
        assert_eq!(small_damping, unit * damping);
        for (row, small_row) in damped.iter().zip(&small_damped) {
            for (value, small) in row.iter().zip(small_row) {
                assert_eq!(value.to_bits(), small.to_bits());
            }
        }
    }

    fn iv_model(sigma_add: f64) -> ExecutableModelPlan {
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
        package.scientific_model.random_effects[0].covariance.pop();
        for row in &mut package.scientific_model.random_effects[0].covariance {
            row.pop();
        }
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
            .find(|parameter| parameter.id.0 == "SIGMA_ADD")
            .unwrap()
            .value = sigma_add;
        package.scientific_model.endpoints[0].likelihood = ObservationLikelihood::AdditiveNormal {
            sigma_add: SemanticId("SIGMA_ADD".into()),
        };
        package.compile().unwrap()
    }

    /// Same route/eta-dimension trim as `iv_model`, but keeps the fixture's default
    /// `CombinedNormal` (SIGMA_ADD + SIGMA_PROP) likelihood — a two-parameter residual block,
    /// exercising the (residual, residual) and (residual, eta) cross blocks
    /// `conditional_nll_joint_gradient_hessian`'s assembly builds, which `iv_model`'s
    /// single-parameter `AdditiveNormal` override never touches.
    fn iv_model_combined_residual() -> ExecutableModelPlan {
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
        package.scientific_model.random_effects[0].covariance.pop();
        for row in &mut package.scientific_model.random_effects[0].covariance {
            row.pop();
        }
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
        package.compile().unwrap()
    }

    fn richly_observed_population() -> mantra_data::SegmentedPopulation {
        let mut records = vec![EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s".into()),
            time: 0.0,
            order: None,
            source_row: 0,
            event: EventKind::BolusDose { amount: 100.0 },
        }];
        for (i, time) in [0.5, 1.0, 2.0, 4.0, 8.0].into_iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s".into()),
                time,
                order: None,
                source_row: i + 1,
                event: EventKind::Observation {
                    // Deliberately offset from the true CL=4.0, V=20.0 (k=0.2) trajectory so
                    // the conditional mode is pulled away from eta=0, distinguishing
                    // eta-zero and conditional-mode-based operators in tests below.
                    value: 6.0 * math::exp(-0.35 * time),
                },
            });
        }
        compile_events(&records).unwrap()
    }

    #[test]
    fn expected_information_is_symmetric_nonnegative() {
        let model = iv_model(0.1);
        let mut records = vec![EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s".into()),
            time: 0.0,
            order: None,
            source_row: 0,
            event: EventKind::BolusDose { amount: 100.0 },
        }];
        for (i, time) in [0.5, 1.0, 2.0, 4.0, 8.0].into_iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s".into()),
                time,
                order: None,
                source_row: i + 1,
                event: EventKind::Observation { value: 1.0 },
            });
        }
        let pop = compile_events(&records).unwrap();
        let fim =
            expected_fim_eta_zero(&model, &pop, 1e-5, GenericOdeSolverPolicy::default()).unwrap();
        assert!((fim.values[0][1] - fim.values[1][0]).abs() < 1e-12);
        assert!(fim.values[0][0] > 0.0 && fim.values[1][1] > 0.0);
        assert!(fim.values[0][0] * fim.values[1][1] - fim.values[0][1].powi(2) > 0.0);
        assert_eq!(fim.factorization_status, "spd_cholesky");
    }

    #[test]
    fn sensitivity_based_information_is_independent_of_legacy_step_argument() {
        let model = iv_model(0.1);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let coarse =
            expected_fim_eta_zero(&model, &population, 1e-2, GenericOdeSolverPolicy::default())
                .unwrap();
        let fine =
            expected_fim_eta_zero(&model, &population, 1e-8, GenericOdeSolverPolicy::default())
                .unwrap();
        assert_eq!(coarse.values, fine.values);

        let coarse_omega =
            expected_information_omega_log_cholesky(&model, &population, &policy, 1e-2).unwrap();
        let fine_omega =
            expected_information_omega_log_cholesky(&model, &population, &policy, 1e-8).unwrap();
        assert_eq!(coarse_omega.values, fine_omega.values);
    }

    /// Issue #103: the operator's matrix summed in chunks of subjects is the one map's left fold,
    /// bit for bit, and equal to the report's matrix; a summed-in-partials or reordered reduction
    /// fails it on the 24 subjects of the network example.
    #[test]
    fn a_chunked_weighted_jacobian_is_the_one_maps_sum_bit_for_bit() {
        let plan = mantra_model::load_model_package(include_bytes!(
            "../../../fixtures/neural_covariate.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let events = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/neural_covariate.events.json"
        ))
        .unwrap();
        let population = mantra_data::compile_event_document(&events.document).unwrap();
        assert!(population.subjects.len() > 3);
        let policy = RuntimePolicy::default();
        let whole = |kind| information_totals(kind, &plan, &population, &policy, 1e-5).unwrap();
        for kind in [
            InformationKind::IndividualExpectedFimAtEtaZero,
            InformationKind::ConditionalGaussNewton,
        ] {
            let report = information_decomposition(kind, &plan, &population, &policy, 1e-5)
                .unwrap()
                .information;
            let one_map = whole(kind).information;
            for budget in [1, 3 * 20 * 20 * 8] {
                SUBJECT_MATRIX_CHUNK_BYTES_OVERRIDE.with(|cell| cell.set(Some(budget)));
                let chunked = whole(kind).information;
                SUBJECT_MATRIX_CHUNK_BYTES_OVERRIDE.with(|cell| cell.set(None));
                assert_eq!(chunked, one_map, "{kind:?} at a budget of {budget} bytes");
            }
            assert_eq!(one_map, report, "{kind:?}");
        }
    }

    #[test]
    fn an_oversized_per_record_report_is_refused_by_name() {
        let kind = InformationKind::IndividualExpectedFimAtEtaZero;
        assert!(reject_oversized_record_matrices(kind, RECORD_INFORMATION_BYTES_LIMIT, 3).is_ok());
        let error = reject_oversized_record_matrices(kind, RECORD_INFORMATION_BYTES_LIMIT + 1, 977)
            .unwrap_err()
            .to_string();
        assert!(error.contains("RECORD_INFORMATION_BYTES_LIMIT"), "{error}");
        assert!(
            error.contains("individual_expected_fim_at_eta_zero over 977"),
            "{error}"
        );
    }

    #[test]
    fn decomposition_accounts_for_distinct_record_states_and_recomposes() {
        let model = iv_model(0.2);
        let records = vec![
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s".into()),
                time: 0.0,
                order: None,
                source_row: 0,
                event: EventKind::BolusDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s".into()),
                time: 1.0,
                order: None,
                source_row: 1,
                event: EventKind::Observation { value: 4.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s".into()),
                time: 2.0,
                order: None,
                source_row: 2,
                event: EventKind::left_censored(0.1),
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s".into()),
                time: 3.0,
                order: None,
                source_row: 3,
                event: EventKind::MissingObservation,
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s".into()),
                time: 4.0,
                order: None,
                source_row: 4,
                event: EventKind::ExcludedObservation {
                    value: Some(9.0),
                    reason: "protocol deviation".into(),
                },
            },
        ];
        let population = compile_events(&records).unwrap();
        let result = expected_fim_eta_zero_decomposition(
            &model,
            &population,
            1e-5,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(result.records.len(), records.len());
        assert_eq!(result.records[0].record_state, "bolus_dose");
        assert!(!result.records[0].included);
        assert_eq!(result.records[1].record_state, "observed");
        assert!(result.records[1].included);
        assert_eq!(result.records[2].record_state, "censored");
        assert!(result.records[2].included);
        assert!(result.records[2].treatment.contains("LLOQ ignored"));
        assert_eq!(result.records[3].record_state, "missing");
        assert!(!result.records[3].included);
        assert_eq!(result.records[4].record_state, "excluded");
        assert!(!result.records[4].included);
        assert!(result.records[4]
            .treatment
            .contains("declared source reason"));
        for i in 0..2 {
            for j in 0..2 {
                let record_sum: f64 = result.records.iter().map(|row| row.values[i][j]).sum();
                assert!((record_sum - result.information.values[i][j]).abs() < 1e-12);
                assert!(
                    (result.subjects[0].values[i][j] - result.information.values[i][j]).abs()
                        < 1e-12
                );
            }
        }
    }

    #[test]
    fn conditional_gauss_newton_differs_from_eta_zero_for_informative_data() {
        let model = iv_model(0.05);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let eta_zero =
            expected_fim_eta_zero(&model, &population, 1e-5, GenericOdeSolverPolicy::default())
                .unwrap();
        let gauss_newton = conditional_gauss_newton(&model, &population, &policy, 1e-5).unwrap();
        assert_eq!(gauss_newton.kind, InformationKind::ConditionalGaussNewton);
        assert!((gauss_newton.values[0][1] - gauss_newton.values[1][0]).abs() < 1e-8);
        let mut differs = false;
        for i in 0..2 {
            for j in 0..2 {
                if (gauss_newton.values[i][j] - eta_zero.values[i][j]).abs() > 1e-6 {
                    differs = true;
                }
            }
        }
        assert!(
            differs,
            "conditional Gauss-Newton should diverge from the eta=0 expected FIM once data pulls the conditional mode away from zero"
        );
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn population_observed_hessian_subject_decomposition_matches_direct_population_computation() {
        let model = iv_model(0.1);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        // `step=1e-4` (this test's value before issue #150's `DampedNewton` fix) makes this
        // cross-check fragile independent of that fix: `direct` re-solves the nested per-subject
        // conditional-mode search independently at 5 perturbed points, so its noise floor is set
        // by that search's own convergence precision, not machine epsilon — dividing by `step^2`
        // amplifies it sharply at `1e-4`. Confirmed by ablation: even the pre-#150 `DampedNewton`
        // implementation fails this assertion at `<1e-6` when forced to a much tighter
        // `eta_tolerance`/`eta_max_iterations`, so this was already an inherent property of the
        // FD oracle, not a #150-fix regression. `step=1e-3` reduces the amplification ~100x
        // (observed max discrepancy across all four entries drops from ~0.19 to ~0.0017).
        let step = 1e-3;
        let decomposition =
            population_observed_hessian_decomposition(&model, &population, &policy, step).unwrap();
        let direct =
            subject_laplace_hessian_via_population_objective(&model, &population, &policy, step);
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (decomposition.information.values[i][j] - direct[i][j]).abs() < 5e-3,
                    "i={i} j={j} decomposition={} direct={}",
                    decomposition.information.values[i][j],
                    direct[i][j]
                );
            }
        }
        let subject_sum: Vec<Vec<f64>> =
            decomposition
                .subjects
                .iter()
                .fold(zero_matrix(2), |mut acc, contribution| {
                    add_matrix(&mut acc, &contribution.values);
                    acc
                });
        for i in 0..2 {
            for j in 0..2 {
                assert!((subject_sum[i][j] - decomposition.information.values[i][j]).abs() < 1e-12);
            }
        }
        assert!(decomposition
            .records
            .iter()
            .all(|record| record.treatment.contains("subject granularity")));
    }

    /// Independent, deliberately different-order computation of the same population Hessian
    /// (perturb the whole population objective directly rather than summing per-subject
    /// stencils) used purely as a cross-check oracle in the test above.
    fn subject_laplace_hessian_via_population_objective(
        model: &ExecutableModelPlan,
        population: &mantra_data::SegmentedPopulation,
        policy: &RuntimePolicy,
        step: f64,
    ) -> Vec<Vec<f64>> {
        let coordinates = fixed_log_coordinates(model);
        let n = coordinates.len();
        let objective = |candidate: &ExecutableModelPlan| -> f64 {
            mantra_engine::evaluate_population(candidate, population, policy)
                .unwrap()
                .objective_value()
                .unwrap()
        };
        let center = objective(model);
        let mut hessian = vec![vec![0.0; n]; n];
        for i in 0..n {
            let mut plus = coordinates.clone();
            let mut minus = coordinates.clone();
            plus[i] += step;
            minus[i] -= step;
            hessian[i][i] = (objective(&model.with_fixed_log_coordinates(&plus).unwrap())
                - 2.0 * center
                + objective(&model.with_fixed_log_coordinates(&minus).unwrap()))
                / step.powi(2);
            for j in 0..i {
                let mut pp = coordinates.clone();
                let mut pm = coordinates.clone();
                let mut mp = coordinates.clone();
                let mut mm = coordinates.clone();
                pp[i] += step;
                pp[j] += step;
                pm[i] += step;
                pm[j] -= step;
                mp[i] -= step;
                mp[j] += step;
                mm[i] -= step;
                mm[j] -= step;
                let value = (objective(&model.with_fixed_log_coordinates(&pp).unwrap())
                    - objective(&model.with_fixed_log_coordinates(&pm).unwrap())
                    - objective(&model.with_fixed_log_coordinates(&mp).unwrap())
                    + objective(&model.with_fixed_log_coordinates(&mm).unwrap()))
                    / (4.0 * step.powi(2));
                hessian[i][j] = value;
                hessian[j][i] = value;
            }
        }
        hessian
    }

    #[test]
    fn subject_score_outer_product_is_symmetric_positive_semidefinite() {
        let model = iv_model(0.1);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let opg = subject_score_outer_product(&model, &population, &policy, 1e-4).unwrap();
        assert_eq!(opg.kind, InformationKind::SubjectScoreOuterProduct);
        assert!((opg.values[0][1] - opg.values[1][0]).abs() < 1e-8);
        // A rank-1 (single subject) outer product is PSD but singular, so Cholesky must
        // report the honest non-PD status rather than a false "spd_cholesky".
        assert!(opg
            .factorization_status
            .starts_with("not_positive_definite"));
        let determinant = opg.values[0][0] * opg.values[1][1] - opg.values[0][1].powi(2);
        assert!(determinant.abs() < 1e-6);
    }

    #[test]
    fn information_decomposition_dispatches_by_kind() {
        let model = iv_model(0.1);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        for kind in [
            InformationKind::IndividualExpectedFimAtEtaZero,
            InformationKind::ConditionalGaussNewton,
            InformationKind::PopulationObservedHessian,
            InformationKind::SubjectScoreOuterProduct,
            InformationKind::OmegaExpectedInformationLogCholesky,
            InformationKind::ResidualExpectedInformationLogPositive,
        ] {
            let result =
                information_decomposition(kind, &model, &population, &policy, 1e-4).unwrap();
            assert_eq!(result.information.kind, kind);
            assert_eq!(result.records.len(), population.total_records);
        }
    }

    /// Issue #81 axis 1 item C, phase C-xiv: an eta-only model (no occasion or group block) is
    /// rejected for the two new fixed-effect kinds, pointing the caller at the eta-only siblings
    /// instead of the family-dispatching kinds.
    #[test]
    fn fixed_effect_kinds_reject_an_eta_only_model() {
        let model = iv_model(0.1);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        for kind in [
            InformationKind::FixedEffectExpectedFimAtLatentZero,
            InformationKind::FixedEffectConditionalGaussNewtonLatentModes,
        ] {
            let error =
                information_decomposition(kind, &model, &population, &policy, 1e-4).unwrap_err();
            assert!(
                matches!(error, MantraError::Validation(ref message) if message.contains("IndividualExpectedFimAtEtaZero")),
                "{kind:?}: {error}"
            );
        }
    }

    /// Issue #81 axis 1 item C, phase C-xiv: `FixedEffectExpectedFimAtLatentZero`/
    /// `FixedEffectConditionalGaussNewtonLatentModes` correctly self-dispatch on the compiled
    /// plan's own shape for every occasion/group family, matching the family module's own direct
    /// function call bit for bit.
    #[test]
    fn fixed_effect_kinds_dispatch_correctly_by_model_shape() {
        let policy = RuntimePolicy::default();

        // Occasion-only.
        {
            let model = load_model_package(include_bytes!(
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
            let direct = occasion_information::occasion_fixed_information_at_zero_decomposition(
                &model,
                &population,
                &RuntimePolicy::default(),
                crate::RecordMatrices::Report,
            )
            .unwrap()
            .0;
            let via_dispatch = information_decomposition(
                InformationKind::FixedEffectExpectedFimAtLatentZero,
                &model,
                &population,
                &policy,
                1e-4,
            )
            .unwrap();
            assert_eq!(via_dispatch.information.values, direct);
            assert_eq!(via_dispatch.subjects.len(), population.subjects.len());
        }

        // Single-tier group-only.
        {
            let (model, population) = group_fixture();
            let direct =
                group_information::group_fixed_information_at_conditional_modes_decomposition(
                    &model,
                    &population,
                    &policy,
                    None,
                    crate::RecordMatrices::Report,
                )
                .unwrap()
                .0;
            let via_dispatch = information_decomposition(
                InformationKind::FixedEffectConditionalGaussNewtonLatentModes,
                &model,
                &population,
                &policy,
                1e-4,
            )
            .unwrap();
            assert_eq!(via_dispatch.information.values, direct);
            assert_eq!(via_dispatch.subjects.len(), population.subjects.len());
        }

        // Multi-tier group_chain (two group blocks, one parented under the other) must route
        // through group_chain_information, not group_information.
        {
            let (model, population) = group_chain_fixture();
            assert_eq!(model.group_chain.len(), 2);
            let direct =
                group_chain_information::group_chain_fixed_information_at_zero_decomposition(
                    &model,
                    &population,
                    &RuntimePolicy::default(),
                    crate::RecordMatrices::Report,
                )
                .unwrap()
                .0;
            let via_dispatch = information_decomposition(
                InformationKind::FixedEffectExpectedFimAtLatentZero,
                &model,
                &population,
                &policy,
                1e-4,
            )
            .unwrap();
            assert_eq!(via_dispatch.information.values, direct);
        }

        // Group + occasion combination.
        {
            let (model, population) = group_occasion_fixture();
            let direct =
                group_occasion_information::group_occasion_fixed_information_at_zero_decomposition(
                    &model,
                    &population,
                    &RuntimePolicy::default(),
                    crate::RecordMatrices::Report,
                )
                .unwrap()
                .0;
            let via_dispatch = information_decomposition(
                InformationKind::FixedEffectExpectedFimAtLatentZero,
                &model,
                &population,
                &policy,
                1e-4,
            )
            .unwrap();
            assert_eq!(via_dispatch.information.values, direct);
            assert_eq!(via_dispatch.subjects.len(), population.subjects.len());
        }
    }

    /// Issue #81 axis 1 item C, phase C-xiv: `VarianceComponentExpectedInformationLogCholesky`
    /// produces a symmetric, correctly-dimensioned matrix for every family, and its `subjects`/
    /// `records` attribution is empty everywhere in this pass (occasion-only for a stated, honest
    /// "not yet built" reason; every group-bearing family for the stated "no such split exists"
    /// mathematical reason) — never silently mismatched or fabricated.
    #[test]
    fn variance_component_kind_is_symmetric_and_correctly_scoped_for_every_family() {
        let policy = RuntimePolicy::default();
        let assert_symmetric_and_empty_attribution = |result: &InformationDecomposition| {
            let d = result.information.values.len();
            assert_eq!(result.information.parameters.len(), d);
            for i in 0..d {
                assert_eq!(result.information.values[i].len(), d);
                for j in 0..d {
                    assert!(
                        (result.information.values[i][j] - result.information.values[j][i]).abs()
                            < 1e-6
                                * result.information.values[i][j]
                                    .abs()
                                    .max(result.information.values[j][i].abs())
                                    .max(1.0),
                        "not symmetric at ({i},{j})"
                    );
                }
            }
            assert!(result.subjects.is_empty());
            assert!(result.records.is_empty());
        };

        let (group_model, group_population) = group_fixture();
        let group_result = information_decomposition(
            InformationKind::VarianceComponentExpectedInformationLogCholesky,
            &group_model,
            &group_population,
            &policy,
            1e-4,
        )
        .unwrap();
        assert_symmetric_and_empty_attribution(&group_result);

        let (chain_model, chain_population) = group_chain_fixture();
        let chain_result = information_decomposition(
            InformationKind::VarianceComponentExpectedInformationLogCholesky,
            &chain_model,
            &chain_population,
            &policy,
            1e-4,
        )
        .unwrap();
        assert_symmetric_and_empty_attribution(&chain_result);

        let (go_model, go_population) = group_occasion_fixture();
        let go_result = information_decomposition(
            InformationKind::VarianceComponentExpectedInformationLogCholesky,
            &go_model,
            &go_population,
            &policy,
            1e-4,
        )
        .unwrap();
        assert_symmetric_and_empty_attribution(&go_result);
    }

    /// A two-tier `group_chain` (`SITE` parented under `STUDY`), splicing onto `group_fixture`'s
    /// own single-tier construction.
    fn group_chain_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let mut model_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        model_value["scientific_model"]["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOG_SITE",
                "effects": ["KAPPA_SITE"],
                "covariance": [[0.01]],
                "level": {"group": {"covariate": "SITE", "parent": "STUDY"}}
            }));
        model_value["scientific_model"]["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOG_STUDY",
                "effects": ["KAPPA_STUDY"],
                "covariance": [[0.01]],
                "level": {"group": {"covariate": "STUDY"}}
            }));
        let model = load_model_package(&serde_json::to_vec(&model_value).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();

        let mut events_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        events_value["covariates"] = serde_json::json!([
            {"id": "SITE", "value": {"type": "categorical", "levels": ["S1", "S2"]},
             "missingness": {"policy": "forbidden"}},
            {"id": "STUDY", "value": {"type": "categorical", "levels": ["T1"]},
             "missingness": {"policy": "forbidden"}}
        ]);
        let records = events_value["records"].as_array_mut().unwrap();
        for (subject, site) in [("subject-1", "S1"), ("subject-2", "S2")] {
            records.push(serde_json::json!({
                "subject": subject, "time": 0.0, "order": null, "source_row": 1000,
                "kind": "covariate_value", "covariate": "SITE", "value": site
            }));
            records.push(serde_json::json!({
                "subject": subject, "time": 0.0, "order": null, "source_row": 1001,
                "kind": "covariate_value", "covariate": "STUDY", "value": "T1"
            }));
        }
        let document =
            mantra_data::load_event_document(&serde_json::to_vec(&events_value).unwrap())
                .unwrap()
                .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        (model, population)
    }

    /// A group+occasion combination, splicing both an occasion and a group block onto
    /// `group_fixture`'s own single-tier construction.
    fn group_occasion_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let mut model_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        model_value["scientific_model"]["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOG_SITE",
                "effects": ["KAPPA_SITE"],
                "covariance": [[0.01]],
                "level": {"group": {"covariate": "SITE"}}
            }));
        model_value["scientific_model"]["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOV_KA",
                "effects": ["KAPPA_KA"],
                "covariance": [[0.01]],
                "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                          "before_first_boundary": "join_first"}}
            }));
        // Widen CL_i's expression to reference the new group effect, and Ka_i's to reference the
        // new occasion effect, mirroring how `group_occasion_plan`-style fixtures elsewhere widen
        // an existing individual-parameter expression rather than declaring an unused effect.
        let individual_parameters = model_value["scientific_model"]["individual_parameters"]
            .as_array_mut()
            .unwrap();
        for parameter in individual_parameters.iter_mut() {
            let extra_effect = if parameter["id"] == "CL_i" {
                Some("KAPPA_SITE")
            } else if parameter["id"] == "Ka_i" {
                Some("KAPPA_KA")
            } else {
                None
            };
            if let Some(effect_id) = extra_effect {
                // `expression` is `{"op": "multiply", "args": [fixed, {"op": "exp", "arg":
                // {"op": "random_effect", "id": "ETA_..."}}]}`; `exp`'s own `arg` is a single
                // expression, not a list, so widen it to an `add` of the existing eta and the
                // new effect rather than pushing into a nonexistent `args` array.
                let exp_node = &mut parameter["expression"]["args"][1]["arg"];
                let existing_eta = exp_node.clone();
                *exp_node = serde_json::json!({
                    "op": "add",
                    "args": [existing_eta, {"op": "random_effect", "id": effect_id}]
                });
            }
        }
        let model = load_model_package(&serde_json::to_vec(&model_value).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        assert!(model.occasion_block.is_some());
        assert!(!model.group_chain.is_empty());

        let mut events_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        events_value["covariates"] = serde_json::json!([{
            "id": "SITE", "value": {"type": "categorical", "levels": ["S1", "S2"]},
            "missingness": {"policy": "forbidden"}
        }]);
        let records = events_value["records"].as_array_mut().unwrap();
        records.push(serde_json::json!({
            "subject": "subject-1", "time": 0.0, "order": null, "source_row": 1000,
            "kind": "covariate_value", "covariate": "SITE", "value": "S1"
        }));
        records.push(serde_json::json!({
            "subject": "subject-2", "time": 0.0, "order": null, "source_row": 1001,
            "kind": "covariate_value", "covariate": "SITE", "value": "S1"
        }));
        let document =
            mantra_data::load_event_document(&serde_json::to_vec(&events_value).unwrap())
                .unwrap()
                .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        (model, population)
    }

    /// Several subjects, each a slight variant of `richly_observed_population`'s single subject
    /// (a small per-subject offset in the observed values), so the Omega/residual
    /// expected-information operators below see a well-determined (not rank-deficient) sample.
    fn multi_subject_population(count: usize) -> mantra_data::SegmentedPopulation {
        let mut records = Vec::new();
        let mut source_row = 0;
        for subject_index in 0..count {
            let subject = SubjectId(format!("s{subject_index}"));
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: 0.0,
                order: None,
                source_row,
                event: EventKind::BolusDose { amount: 100.0 },
            });
            source_row += 1;
            let offset = 0.1 * subject_index as f64;
            for time in [0.5, 1.0, 2.0, 4.0, 8.0] {
                records.push(EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: subject.clone(),
                    time,
                    order: None,
                    source_row,
                    event: EventKind::Observation {
                        value: (6.0 + offset) * math::exp(-0.35 * time),
                    },
                });
                source_row += 1;
            }
        }
        compile_events(&records).unwrap()
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn omega_expected_information_is_symmetric_spd_and_subject_additive() {
        let model = iv_model(0.1);
        let population = multi_subject_population(6);
        let policy = RuntimePolicy::default();
        let decomposition = expected_information_omega_log_cholesky_decomposition(
            &model,
            &population,
            &policy,
            1e-4,
        )
        .unwrap();
        let info = &decomposition.information;
        assert_eq!(
            info.kind,
            InformationKind::OmegaExpectedInformationLogCholesky
        );
        let n = info.values.len();
        assert_eq!(n, 3); // 2-eta Omega has 3 free log-Cholesky coordinates
        for i in 0..n {
            for j in 0..n {
                assert!((info.values[i][j] - info.values[j][i]).abs() < 1e-6);
            }
        }
        assert_eq!(info.factorization_status, "spd_cholesky");
        let subject_sum =
            decomposition
                .subjects
                .iter()
                .fold(zero_matrix(n), |mut acc, contribution| {
                    add_matrix(&mut acc, &contribution.values);
                    acc
                });
        for i in 0..n {
            for j in 0..n {
                assert!((subject_sum[i][j] - info.values[i][j]).abs() < 1e-9);
            }
        }
        let has_nonzero_off_diagonal = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .filter(|(i, j)| i != j)
            .any(|(i, j)| info.values[i][j].abs() > 1e-8);
        assert!(
            has_nonzero_off_diagonal,
            "expected a dense (non-diagonal) Omega expected-information matrix, distinguishing \
             it from a diagonal observed-curvature approximation"
        );
    }

    #[test]
    fn expected_information_rejects_a_likelihood_without_a_closed_form() {
        // A likelihood declared `Unsupported` must stop every expected-information consumer with an
        // explicit error naming the reason — under the old behaviour it silently inherited weight
        // 1.0 and returned a plausible-looking but meaningless matrix.
        let supported = iv_model(0.1);
        let population = multi_subject_population(6);
        let policy = RuntimePolicy::default();
        let mut unsupported = supported.clone();
        let template = match &unsupported.endpoints[0].residual {
            ResidualError::Additive { .. } => Box::new(mantra_model::CompiledCustomLikelihood {
                declared_support: Default::default(),
                family: mantra_model::LikelihoodFamily::UserDefined,
                expected_information: mantra_model::ExpectedInformationSupport::Unsupported(
                    "a finite mixture has no closed-form Fisher weight",
                ),
                parameter_ids: vec![],
                parameter_values: vec![],
                observed_nll: mantra_model::Expression::Prediction,
                censored_nll: None,
                right_censored_nll: None,
                interval_censored_nll: None,
                fisher_weight: None,
                expected_observation: None,
                bindings: None,
                mixed: None,
                observed_lag: None,
                hidden_markov: None,
                aggregate: None,
                geometric: None,
            }),
            other => panic!("unexpected residual {other:?}"),
        };
        unsupported.endpoints[0].residual = ResidualError::Custom(template);

        let solver = GenericOdeSolverPolicy::default();
        let errors = [
            expected_fim_eta_zero(&unsupported, &population, 1e-4, solver).map(|_| ()),
            expected_information_residual_log_positive(&unsupported, &population, &policy, 1e-4)
                .map(|_| ()),
            expected_information_omega_log_cholesky(&unsupported, &population, &policy, 1e-4)
                .map(|_| ()),
        ];
        for error in errors {
            match error {
                Err(MantraError::Unsupported(message)) => assert!(
                    message.contains("no closed-form Fisher weight")
                        && message.contains("closed-form expected information"),
                    "{message}"
                ),
                other => panic!("expected an Unsupported error, got {other:?}"),
            }
        }
        // The same call on the supported model still succeeds, so the guard is not a blanket refusal.
        expected_fim_eta_zero(&supported, &population, 1e-4, solver).unwrap();
    }

    #[test]
    fn residual_expected_information_is_symmetric_and_spd() {
        let model = iv_model(0.1);
        let population = multi_subject_population(6);
        let policy = RuntimePolicy::default();
        let info =
            expected_information_residual_log_positive(&model, &population, &policy, 1e-4).unwrap();
        assert_eq!(
            info.kind,
            InformationKind::ResidualExpectedInformationLogPositive
        );
        assert_eq!(info.values.len(), 1); // single additive-normal residual scale
        assert!(info.values[0][0] > 0.0);
        assert_eq!(info.factorization_status, "spd_cholesky");
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn omega_and_residual_expected_information_at_eta_hat_tracks_observed_curvature_more_closely_than_eta_zero(
    ) {
        let model = iv_model(0.1);
        let population = multi_subject_population(6);
        let policy = RuntimePolicy::default();
        let step = 1e-4;
        let q = model.eta_dimension();
        let zero_eta = |_subject: &SubjectEvents| vec![0.0; q];
        let eta_hat =
            |subject: &SubjectEvents| evaluate_subject(&model, subject, &policy).unwrap().eta;

        let omega_oracle =
            omega_observed_curvature_via_population_objective(&model, &population, &policy, step);
        let omega_at_zero = omega_expected_information_values_at(&model, &population, zero_eta);
        let omega_at_hat = omega_expected_information_values_at(&model, &population, eta_hat);
        let omega_zero_distance = frobenius_distance(&omega_at_zero, &omega_oracle);
        let omega_hat_distance = frobenius_distance(&omega_at_hat, &omega_oracle);
        assert!(
            omega_hat_distance < omega_zero_distance,
            "Omega expected information at eta_hat ({omega_hat_distance}) should track the \
             population's observed curvature more closely than the eta=0 linearization \
             ({omega_zero_distance})"
        );

        let residual_oracle = residual_observed_curvature_via_population_objective(
            &model,
            &population,
            &policy,
            step,
        );
        let residual_at_zero =
            residual_expected_information_values_at(&model, &population, step, zero_eta);
        let residual_at_hat =
            residual_expected_information_values_at(&model, &population, step, eta_hat);
        let residual_zero_distance = frobenius_distance(&residual_at_zero, &residual_oracle);
        let residual_hat_distance = frobenius_distance(&residual_at_hat, &residual_oracle);
        assert!(
            residual_hat_distance < residual_zero_distance,
            "residual expected information at eta_hat ({residual_hat_distance}) should track the \
             population's observed curvature more closely than the eta=0 linearization \
             ({residual_zero_distance})"
        );

        // Production actually linearizes at eta_hat, matching the reconstruction above.
        let production_omega = expected_information_omega_log_cholesky_decomposition(
            &model,
            &population,
            &policy,
            step,
        )
        .unwrap();
        for i in 0..omega_at_hat.len() {
            for j in 0..omega_at_hat.len() {
                assert!(
                    (production_omega.information.values[i][j] - omega_at_hat[i][j]).abs() < 1e-8
                );
            }
        }
        let production_residual = expected_information_residual_log_positive_decomposition(
            &model,
            &population,
            &policy,
            step,
        )
        .unwrap();
        for i in 0..residual_at_hat.len() {
            for j in 0..residual_at_hat.len() {
                assert!(
                    (production_residual.information.values[i][j] - residual_at_hat[i][j]).abs()
                        < 1e-8
                );
            }
        }
    }

    fn frobenius_distance(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
        a.iter()
            .zip(b)
            .flat_map(|(row_a, row_b)| row_a.iter().zip(row_b))
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    /// Reconstructs the Omega expected-information matrix at an arbitrary per-subject eta (via
    /// the now-generalized `subject_linearization`), mirroring
    /// `expected_information_omega_log_cholesky_decomposition`'s own aggregation — used only to
    /// rebuild the pre-#26 eta=0 baseline for the comparator test above, since production no
    /// longer exposes that fixed-point behavior directly.
    #[allow(clippy::needless_range_loop)]
    fn omega_expected_information_values_at(
        model: &ExecutableModelPlan,
        population: &mantra_data::SegmentedPopulation,
        eta_of: impl Fn(&SubjectEvents) -> Vec<f64> + Sync,
    ) -> Vec<Vec<f64>> {
        let q = model.eta_dimension();
        let point = model.omega_chart_point().unwrap();
        let dimension = q * (q + 1) / 2;
        let (_, natural_jacobian) = point
            .natural_lower_triangle_and_coordinate_jacobian()
            .unwrap();
        let mut omega_derivatives = Vec::with_capacity(dimension);
        for a in 0..dimension {
            let mut derivative = vec![vec![0.0; q]; q];
            let mut row = 0;
            for i in 0..q {
                for j in 0..=i {
                    derivative[i][j] = natural_jacobian[row][a];
                    derivative[j][i] = natural_jacobian[row][a];
                    row += 1;
                }
            }
            omega_derivatives.push(derivative);
        }
        let subject_matrices: Vec<Vec<Vec<f64>>> = mantra_exec::map(
            mantra_exec::Axis::Subject,
            &population.subjects,
            |subject| {
                let eta = eta_of(subject);
                let linearization =
                    subject_linearization(model, subject, &eta, GenericOdeSolverPolicy::default())
                        .unwrap();
                let m = linearization.jacobian.len();
                let mut derivatives = Vec::with_capacity(dimension);
                for domega in &omega_derivatives {
                    let mut derivative = vec![vec![0.0; m]; m];
                    for r in 0..m {
                        for c in 0..m {
                            let mut value = 0.0;
                            for k in 0..q {
                                for l in 0..q {
                                    value += linearization.jacobian[r][k]
                                        * domega[k][l]
                                        * linearization.jacobian[c][l];
                                }
                            }
                            derivative[r][c] = value;
                        }
                    }
                    derivatives.push(derivative);
                }
                variance_component_information_contribution(&linearization.covariance, &derivatives)
                    .unwrap()
                    .0
            },
        );
        let mut values = zero_matrix(dimension);
        for sub_mat in subject_matrices {
            add_matrix(&mut values, &sub_mat);
        }
        values
    }

    /// Residual analogue of `omega_expected_information_values_at`, above.
    fn residual_expected_information_values_at(
        model: &ExecutableModelPlan,
        population: &mantra_data::SegmentedPopulation,
        step: f64,
        eta_of: impl Fn(&SubjectEvents) -> Vec<f64> + Sync + Send,
    ) -> Vec<Vec<f64>> {
        let coordinates = model.residual_log_coordinates();
        let dimension = coordinates.len();
        let subject_matrices: Vec<Vec<Vec<f64>>> = mantra_exec::map(
            mantra_exec::Axis::Subject,
            &population.subjects,
            |subject| {
                let eta = eta_of(subject);
                let linearization =
                    subject_linearization(model, subject, &eta, GenericOdeSolverPolicy::default())
                        .unwrap();
                let m = linearization.included_predictions.len();
                let mut derivatives = Vec::with_capacity(dimension);
                for b in 0..dimension {
                    let mut plus = coordinates.clone();
                    let mut minus = coordinates.clone();
                    plus[b] += step;
                    minus[b] -= step;
                    let model_plus = model.with_residual_log_coordinates(&plus).unwrap();
                    let model_minus = model.with_residual_log_coordinates(&minus).unwrap();
                    let mut derivative = vec![vec![0.0; m]; m];
                    for (row, &prediction) in linearization.included_predictions.iter().enumerate()
                    {
                        let endpoint = linearization.included_endpoints[row];
                        let record = &linearization.included_records[row];
                        let r_plus = 1.0
                            / fisher_weight(
                                model_plus.endpoint_residual(endpoint),
                                prediction,
                                record,
                            )
                            .unwrap();
                        let r_minus = 1.0
                            / fisher_weight(
                                model_minus.endpoint_residual(endpoint),
                                prediction,
                                record,
                            )
                            .unwrap();
                        derivative[row][row] = (r_plus - r_minus) / (2.0 * step);
                    }
                    derivatives.push(derivative);
                }
                variance_component_information_contribution(&linearization.covariance, &derivatives)
                    .unwrap()
                    .0
            },
        );
        let mut values = zero_matrix(dimension);
        for sub_mat in subject_matrices {
            add_matrix(&mut values, &sub_mat);
        }
        values
    }

    /// Independent finite-difference oracle for the population objective's curvature with
    /// respect to Omega's log-Cholesky coordinates — the direct analogue, for the Omega block, of
    /// what `subject_laplace_hessian_via_population_objective` already provides for the
    /// fixed-effect block. Used only to check that linearizing at each subject's conditional mode
    /// tracks the population's actual observed curvature more closely than a fixed eta=0
    /// linearization does.
    #[allow(clippy::needless_range_loop)]
    fn omega_observed_curvature_via_population_objective(
        model: &ExecutableModelPlan,
        population: &mantra_data::SegmentedPopulation,
        policy: &RuntimePolicy,
        step: f64,
    ) -> Vec<Vec<f64>> {
        let d = model.eta_dimension();
        let coordinates = model.omega_chart_point().unwrap().coordinates().unwrap();
        let n = coordinates.len();
        let objective = |candidate: &ExecutableModelPlan| -> f64 {
            mantra_engine::evaluate_population(candidate, population, policy)
                .unwrap()
                .objective_value()
                .unwrap()
        };
        let with_omega_coordinates = |coordinates: &[f64]| -> ExecutableModelPlan {
            let matrix = SpdPoint::from_coordinates(d, coordinates)
                .unwrap()
                .into_matrix();
            model.with_omega(&matrix).unwrap()
        };
        let center = objective(model);
        let mut hessian = vec![vec![0.0; n]; n];
        for i in 0..n {
            let mut plus = coordinates.clone();
            let mut minus = coordinates.clone();
            plus[i] += step;
            minus[i] -= step;
            hessian[i][i] = (objective(&with_omega_coordinates(&plus)) - 2.0 * center
                + objective(&with_omega_coordinates(&minus)))
                / step.powi(2);
            for j in 0..i {
                let mut pp = coordinates.clone();
                let mut pm = coordinates.clone();
                let mut mp = coordinates.clone();
                let mut mm = coordinates.clone();
                pp[i] += step;
                pp[j] += step;
                pm[i] += step;
                pm[j] -= step;
                mp[i] -= step;
                mp[j] += step;
                mm[i] -= step;
                mm[j] -= step;
                let value = (objective(&with_omega_coordinates(&pp))
                    - objective(&with_omega_coordinates(&pm))
                    - objective(&with_omega_coordinates(&mp))
                    + objective(&with_omega_coordinates(&mm)))
                    / (4.0 * step.powi(2));
                hessian[i][j] = value;
                hessian[j][i] = value;
            }
        }
        hessian
    }

    /// Residual analogue of `omega_observed_curvature_via_population_objective`, above.
    #[allow(clippy::needless_range_loop)]
    fn residual_observed_curvature_via_population_objective(
        model: &ExecutableModelPlan,
        population: &mantra_data::SegmentedPopulation,
        policy: &RuntimePolicy,
        step: f64,
    ) -> Vec<Vec<f64>> {
        let coordinates = model.residual_log_coordinates();
        let n = coordinates.len();
        let objective = |candidate: &ExecutableModelPlan| -> f64 {
            mantra_engine::evaluate_population(candidate, population, policy)
                .unwrap()
                .objective_value()
                .unwrap()
        };
        let center = objective(model);
        let mut hessian = vec![vec![0.0; n]; n];
        for i in 0..n {
            let mut plus = coordinates.clone();
            let mut minus = coordinates.clone();
            plus[i] += step;
            minus[i] -= step;
            hessian[i][i] = (objective(&model.with_residual_log_coordinates(&plus).unwrap())
                - 2.0 * center
                + objective(&model.with_residual_log_coordinates(&minus).unwrap()))
                / step.powi(2);
            for j in 0..i {
                let mut pp = coordinates.clone();
                let mut pm = coordinates.clone();
                let mut mp = coordinates.clone();
                let mut mm = coordinates.clone();
                pp[i] += step;
                pp[j] += step;
                pm[i] += step;
                pm[j] -= step;
                mp[i] -= step;
                mp[j] += step;
                mm[i] -= step;
                mm[j] -= step;
                let value = (objective(&model.with_residual_log_coordinates(&pp).unwrap())
                    - objective(&model.with_residual_log_coordinates(&pm).unwrap())
                    - objective(&model.with_residual_log_coordinates(&mp).unwrap())
                    + objective(&model.with_residual_log_coordinates(&mm).unwrap()))
                    / (4.0 * step.powi(2));
                hessian[i][j] = value;
                hessian[j][i] = value;
            }
        }
        hessian
    }

    /// Rebuilds a model at `theta = [fixed_log; residual_log; omega_log_cholesky]`, the same
    /// coordinate `population_conditional_nll_implicit_function_theorem_closure` uses — shared by
    /// the implicit-function-theorem tests below so each one's FD oracle perturbs exactly the
    /// coordinate the production code differentiates with respect to. The `omega_log_cholesky`
    /// block is built on `omega_free_dimension()` (the free, non-replica submatrix) and expanded
    /// via `expand_omega_like`, provably a no-op when `omega_replicas` is empty (issues #98/#186).
    fn apply_theta(model: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_count();
        let free_dim = model.omega_free_dimension();
        let (fixed_log, rest) = theta.split_at(p);
        let (residual_log, omega_coordinates) = rest.split_at(r);
        let updated = model
            .with_fixed_log_coordinates(fixed_log)
            .unwrap()
            .with_residual_log_coordinates(residual_log)
            .unwrap();
        let free_omega = SpdPoint::from_coordinates(free_dim, omega_coordinates)
            .unwrap()
            .into_matrix();
        let omega = model.expand_omega_like(&free_omega);
        updated.with_omega(&omega).unwrap()
    }

    fn theta_coordinates(model: &ExecutableModelPlan) -> Vec<f64> {
        let mut theta = model.fixed_log_coordinates();
        theta.extend(model.residual_log_coordinates());
        theta.extend(
            model
                .free_omega_chart_point()
                .unwrap()
                .coordinates()
                .unwrap(),
        );
        theta
    }

    #[test]
    fn subject_implicit_eta_theta_sensitivity_matches_finite_differences() {
        let model = iv_model(0.4);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let subject = &population.subjects[0];

        let (eta_hat, sensitivity) =
            subject_implicit_eta_theta_sensitivity(&model, subject, &policy).unwrap();
        let theta0 = theta_coordinates(&model);
        assert_eq!(sensitivity.len(), eta_hat.len());
        for row in &sensitivity {
            assert_eq!(row.len(), theta0.len());
        }

        let h = 1e-4;
        for c in 0..theta0.len() {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let eta_plus = evaluate_subject(&apply_theta(&model, &plus), subject, &policy)
                .unwrap()
                .eta;
            let eta_minus = evaluate_subject(&apply_theta(&model, &minus), subject, &policy)
                .unwrap()
                .eta;
            for k in 0..eta_hat.len() {
                let fd = (eta_plus[k] - eta_minus[k]) / (2.0 * h);
                assert!(
                    (sensitivity[k][c] - fd).abs() < 1e-3 * fd.abs().max(1.0),
                    "k={k} c={c}: analytic={}, fd={fd}",
                    sensitivity[k][c]
                );
            }
        }
    }

    #[test]
    fn population_conditional_nll_gradient_and_curvature_match_finite_difference_oracle() {
        // Independent oracle: re-optimizes each subject's conditional mode at every perturbed
        // theta and sums *only* `conditional_nll` (not `laplace_nll`, which is what
        // `PopulationObservedHessian`'s own FD oracle sums) — the same re-optimization idiom as
        // `subject_laplace_hessian`, restricted to the term this module actually closes exactly.
        let model = iv_model(0.4);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();

        let (gradient_decomposition, hessian_decomposition) =
            population_conditional_nll_implicit_function_theorem_closure(
                &model,
                &population,
                &policy,
            )
            .unwrap();
        assert_eq!(
            hessian_decomposition.information.kind,
            InformationKind::PopulationConditionalNllObservedHessian
        );
        assert!(hessian_decomposition
            .information
            .random_effect_treatment
            .contains("excludes the Laplace log-determinant"));

        let theta0 = theta_coordinates(&model);
        let population_conditional_nll = |plan: &ExecutableModelPlan| -> f64 {
            population
                .subjects
                .iter()
                .map(|subject| {
                    evaluate_subject(plan, subject, &policy)
                        .unwrap()
                        .conditional_nll
                })
                .sum()
        };

        let h = 1e-4;
        let center = population_conditional_nll(&model);
        for c in 0..theta0.len() {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let value_plus = population_conditional_nll(&apply_theta(&model, &plus));
            let value_minus = population_conditional_nll(&apply_theta(&model, &minus));
            let fd_gradient = (value_plus - value_minus) / (2.0 * h);
            let analytic_gradient = gradient_decomposition.gradient.values[c];
            assert!(
                (analytic_gradient - fd_gradient).abs() < 5e-3 * fd_gradient.abs().max(1.0),
                "gradient c={c}: analytic={analytic_gradient}, fd={fd_gradient}"
            );
            let fd_curvature = (value_plus - 2.0 * center + value_minus) / (h * h);
            let analytic_curvature = hessian_decomposition.information.values[c][c];
            assert!(
                (analytic_curvature - fd_curvature).abs() < 1e-1 * fd_curvature.abs().max(1.0),
                "curvature diag c={c}: analytic={analytic_curvature}, fd={fd_curvature}"
            );
        }

        let n = theta0.len();
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (hessian_decomposition.information.values[i][j]
                        - hessian_decomposition.information.values[j][i])
                        .abs()
                        < 1e-8,
                    "hessian not symmetric at [{i}][{j}]"
                );
            }
        }
    }

    #[test]
    fn population_conditional_nll_gradient_matches_finite_differences_with_two_residual_parameters()
    {
        // Same FD-oracle check as
        // `population_conditional_nll_gradient_and_curvature_match_finite_difference_oracle`, but
        // against `iv_model_combined_residual` (r=2) so the (residual, residual) and
        // (residual, eta) cross blocks are genuinely exercised, not just a single-parameter
        // residual block.
        let model = iv_model_combined_residual();
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        assert_eq!(model.residual_parameter_count(), 2);

        let (gradient_decomposition, _) =
            population_conditional_nll_implicit_function_theorem_closure(
                &model,
                &population,
                &policy,
            )
            .unwrap();
        let theta0 = theta_coordinates(&model);
        let population_conditional_nll = |plan: &ExecutableModelPlan| -> f64 {
            population
                .subjects
                .iter()
                .map(|subject| {
                    evaluate_subject(plan, subject, &policy)
                        .unwrap()
                        .conditional_nll
                })
                .sum()
        };
        let h = 1e-4;
        for c in 0..theta0.len() {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let fd = (population_conditional_nll(&apply_theta(&model, &plus))
                - population_conditional_nll(&apply_theta(&model, &minus)))
                / (2.0 * h);
            let analytic = gradient_decomposition.gradient.values[c];
            assert!(
                (analytic - fd).abs() < 5e-3 * fd.abs().max(1.0),
                "c={c}: analytic={analytic}, fd={fd}"
            );
        }
    }

    /// Issues #98/#186: a one-compartment IV-bolus model with `ETA_CL_2` declared `same` as
    /// `ETA_CL_1`, alongside an independent `ETA_V`. Three etas (`q=3`), two free
    /// (`omega_free_dimension()=2`), three chart coordinates (`omega_coordinate_dimension()=3`) —
    /// enough to exercise a genuine off-diagonal free chart coordinate (the `ETA_V`/`ETA_CL_1`
    /// covariance) alongside the replica's forced-zero cross terms and mirrored diagonal.
    fn iv_model_with_replicated_omega() -> ExecutableModelPlan {
        use mantra_model::{
            CovarianceReplicationGroup, Endpoint, Expression, IndividualParameter, ModelPackage,
            ParameterDomain, ParameterRole, PopulationParameter, PredictionSource,
            RandomEffectBlock, ScientificModel, Unit, MODEL_PACKAGE_SCHEMA,
        };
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
            id: SemanticId("M".into()),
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
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 0.4,
                    unit: Unit::new("mg/L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                id: SemanticId("OMEGA".into()),
                effects: vec![
                    SemanticId("ETA_V".into()),
                    SemanticId("ETA_CL_1".into()),
                    SemanticId("ETA_CL_2".into()),
                ],
                covariance: vec![
                    vec![0.05, 0.01, 0.0],
                    vec![0.01, 0.03, 0.0],
                    vec![0.0, 0.0, 0.03],
                ],
                level: Default::default(),
                same: vec![CovarianceReplicationGroup {
                    source: vec![SemanticId("ETA_CL_1".into())],
                    replicas: vec![vec![SemanticId("ETA_CL_2".into())]],
                }],
                covariance_cholesky: None,
                structure: None,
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
                                arg: Box::new(Expression::Add {
                                    args: vec![
                                        Expression::RandomEffect {
                                            id: SemanticId("ETA_CL_1".into()),
                                        },
                                        Expression::RandomEffect {
                                            id: SemanticId("ETA_CL_2".into()),
                                        },
                                    ],
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("V".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_V".into()),
                                }),
                            },
                        ],
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        };
        let package = ModelPackage {
            schema_version: MODEL_PACKAGE_SCHEMA.into(),
            scientific_model: model,
            data_bindings: Vec::new(),
            capability_requirements: Vec::new(),
            extensions: Default::default(),
        };
        package.compile().unwrap()
    }

    #[test]
    fn population_conditional_nll_gradient_and_curvature_match_finite_difference_oracle_with_covariance_replication(
    ) {
        let model = iv_model_with_replicated_omega();
        assert_eq!(model.eta_dimension(), 3);
        assert_eq!(model.omega_free_dimension(), 2);
        assert_eq!(model.omega_coordinate_dimension(), 3);

        let population = richly_observed_population();
        let policy = RuntimePolicy::default();

        let (gradient_decomposition, hessian_decomposition) =
            population_conditional_nll_implicit_function_theorem_closure(
                &model,
                &population,
                &policy,
            )
            .unwrap();

        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_count();
        assert_eq!(
            gradient_decomposition.gradient.parameters.len(),
            p + r + model.omega_coordinate_dimension(),
            "theta dimension must shrink to omega_coordinate_dimension() (3), not eta_dimension()*(eta_dimension()+1)/2 (6)"
        );
        assert_eq!(
            gradient_decomposition.gradient.values.len(),
            p + r + model.omega_coordinate_dimension()
        );

        let theta0 = theta_coordinates(&model);
        assert_eq!(theta0.len(), p + r + model.omega_coordinate_dimension());
        let population_conditional_nll = |plan: &ExecutableModelPlan| -> f64 {
            population
                .subjects
                .iter()
                .map(|subject| {
                    evaluate_subject(plan, subject, &policy)
                        .unwrap()
                        .conditional_nll
                })
                .sum()
        };

        let h = 1e-4;
        let center = population_conditional_nll(&model);
        for c in 0..theta0.len() {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let value_plus = population_conditional_nll(&apply_theta(&model, &plus));
            let value_minus = population_conditional_nll(&apply_theta(&model, &minus));
            let fd_gradient = (value_plus - value_minus) / (2.0 * h);
            let analytic_gradient = gradient_decomposition.gradient.values[c];
            assert!(
                (analytic_gradient - fd_gradient).abs() < 5e-3 * fd_gradient.abs().max(1.0),
                "gradient c={c}: analytic={analytic_gradient}, fd={fd_gradient}"
            );
            let fd_curvature = (value_plus - 2.0 * center + value_minus) / (h * h);
            let analytic_curvature = hessian_decomposition.information.values[c][c];
            assert!(
                (analytic_curvature - fd_curvature).abs() < 1e-1 * fd_curvature.abs().max(1.0),
                "curvature diag c={c}: analytic={analytic_curvature}, fd={fd_curvature}"
            );
        }

        let n = theta0.len();
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (hessian_decomposition.information.values[i][j]
                        - hessian_decomposition.information.values[j][i])
                        .abs()
                        < 1e-8,
                    "hessian not symmetric at [{i}][{j}]"
                );
            }
        }
    }

    #[test]
    fn omega_expected_information_labels_match_the_free_coordinate_dimension_under_replication() {
        // Issue #226 prerequisite: `parameters` must be built from the *free* eta ids
        // (`omega_free_indices`), not `model.eta_ids` in full, or its length silently disagrees
        // with `values`' true dimension (`omega_coordinate_dimension()`) the moment any Omega
        // entry is replicated/held.
        let model = iv_model_with_replicated_omega();
        assert_eq!(model.omega_free_dimension(), 2);
        assert_eq!(model.omega_coordinate_dimension(), 3);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let decomposition = information_decomposition(
            InformationKind::OmegaExpectedInformationLogCholesky,
            &model,
            &population,
            &policy,
            1e-4,
        )
        .unwrap();
        assert_eq!(decomposition.information.parameters.len(), 3);
        assert_eq!(decomposition.information.values.len(), 3);
        assert_eq!(
            decomposition.information.parameters,
            vec![
                "omega_cholesky_log_diag[ETA_V]".to_string(),
                "omega_cholesky_offdiag[ETA_CL_1,ETA_V]".to_string(),
                "omega_cholesky_log_diag[ETA_CL_1]".to_string(),
            ]
        );
    }

    #[test]
    fn subject_laplace_gradient_matches_finite_difference_oracle_on_laplace_nll() {
        // Independent oracle: re-optimizes the subject's conditional mode at every perturbed
        // theta and reads `laplace_nll` (the FULL objective, logdet included) directly from
        // `evaluate_subject` — never touches this module's own H_i/third/fourth-order machinery,
        // so any bug in the new closed-form assembly shows up as a mismatch here.
        let model = iv_model(0.4);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let subject = &population.subjects[0];

        let closure =
            subject_laplace_implicit_function_theorem_closure(&model, subject, &policy).unwrap();
        let theta0 = theta_coordinates(&model);
        let laplace_nll = |plan: &ExecutableModelPlan| -> f64 {
            evaluate_subject(plan, subject, &policy)
                .unwrap()
                .laplace_nll
        };

        let h = 1e-4;
        for c in 0..theta0.len() {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let fd = (laplace_nll(&apply_theta(&model, &plus))
                - laplace_nll(&apply_theta(&model, &minus)))
                / (2.0 * h);
            let analytic = closure.gradient[c];
            assert!(
                (analytic - fd).abs() < 1e-2 * fd.abs().max(1.0),
                "c={c}: analytic={analytic}, fd={fd}"
            );
        }
    }

    #[test]
    fn subject_laplace_hessian_matches_finite_difference_oracle_on_laplace_nll() {
        let model = iv_model(0.4);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let subject = &population.subjects[0];

        let closure =
            subject_laplace_implicit_function_theorem_closure(&model, subject, &policy).unwrap();
        let theta0 = theta_coordinates(&model);
        let laplace_nll = |plan: &ExecutableModelPlan| -> f64 {
            evaluate_subject(plan, subject, &policy)
                .unwrap()
                .laplace_nll
        };

        let h = 1e-3;
        let center = laplace_nll(&model);
        for c in 0..theta0.len() {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let fd = (laplace_nll(&apply_theta(&model, &plus)) - 2.0 * center
                + laplace_nll(&apply_theta(&model, &minus)))
                / (h * h);
            let analytic = closure.hessian[c][c];
            assert!(
                (analytic - fd).abs() < 3e-1 * fd.abs().max(1.0),
                "diag c={c}: analytic={analytic}, fd={fd}"
            );
        }

        // A representative off-diagonal mixed partial (fixed-effect vs. Omega) via a mixed
        // central-difference stencil.
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_count();
        let (a, b) = (0usize, p + r);
        let h2 = 2e-3;
        let mixed = {
            let mut pp = theta0.clone();
            let mut pm = theta0.clone();
            let mut mp = theta0.clone();
            let mut mm = theta0.clone();
            pp[a] += h2;
            pp[b] += h2;
            pm[a] += h2;
            pm[b] -= h2;
            mp[a] -= h2;
            mp[b] += h2;
            mm[a] -= h2;
            mm[b] -= h2;
            (laplace_nll(&apply_theta(&model, &pp))
                - laplace_nll(&apply_theta(&model, &pm))
                - laplace_nll(&apply_theta(&model, &mp))
                + laplace_nll(&apply_theta(&model, &mm)))
                / (4.0 * h2 * h2)
        };
        assert!(
            (closure.hessian[a][b] - mixed).abs() < 3e-1 * mixed.abs().max(1.0),
            "mixed ({a},{b}): analytic={}, fd={mixed}",
            closure.hessian[a][b]
        );

        let n = theta0.len();
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (closure.hessian[i][j] - closure.hessian[j][i]).abs() < 1e-8,
                    "hessian not symmetric at [{i}][{j}]"
                );
            }
        }
    }

    #[test]
    fn subject_laplace_gradient_matches_finite_differences_with_two_residual_parameters() {
        // Same FD-oracle check as `subject_laplace_gradient_matches_finite_difference_oracle_on_laplace_nll`,
        // but against `iv_model_combined_residual` (r=2) so the (residual, residual) fourth-order
        // sub-block (routed entirely through the closed-form likelihood composition, not
        // structural AD) is genuinely exercised.
        let model = iv_model_combined_residual();
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let subject = &population.subjects[0];
        assert_eq!(model.residual_parameter_count(), 2);

        let closure =
            subject_laplace_implicit_function_theorem_closure(&model, subject, &policy).unwrap();
        let theta0 = theta_coordinates(&model);
        let laplace_nll = |plan: &ExecutableModelPlan| -> f64 {
            evaluate_subject(plan, subject, &policy)
                .unwrap()
                .laplace_nll
        };

        let h = 1e-4;
        for c in 0..theta0.len() {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let fd = (laplace_nll(&apply_theta(&model, &plus))
                - laplace_nll(&apply_theta(&model, &minus)))
                / (2.0 * h);
            let analytic = closure.gradient[c];
            assert!(
                (analytic - fd).abs() < 1e-2 * fd.abs().max(1.0),
                "c={c}: analytic={analytic}, fd={fd}"
            );
        }
    }

    #[test]
    fn implicit_adjoint_matches_full_ift_and_exposes_exact_stop_decomposition() {
        let model = iv_model_combined_residual();
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let subject = &population.subjects[0];
        let full =
            subject_laplace_implicit_function_theorem_closure(&model, subject, &policy).unwrap();
        let adjoint = subject_laplace_implicit_adjoint_gradient(&model, subject, &policy).unwrap();
        assert!(adjoint.adjoint_solve_relative_residual < 1e-10);
        for i in 0..full.gradient.len() {
            assert!(
                (full.gradient[i] - adjoint.gradient[i]).abs()
                    < 1e-9 * full.gradient[i].abs().max(1.0),
                "coordinate {i}: full={}, adjoint={}",
                full.gradient[i],
                adjoint.gradient[i]
            );
            assert!(
                (adjoint.gradient[i]
                    - adjoint.stop_gradient[i]
                    - adjoint.ebe_sensitivity_correction[i])
                    .abs()
                    < 1e-12
            );
        }

        let population_adjoint =
            population_laplace_nll_implicit_adjoint_gradient(&model, &population, &policy).unwrap();
        assert_eq!(population_adjoint.subjects.len(), 1);
        assert_eq!(
            population_adjoint.gradient.gradient.kind,
            PopulationGradientKind::PopulationLaplaceNllGradientViaImplicitAdjoint
        );
    }

    /// `subject_implicit_function_theorem_closure` (second-order joint closure, issue #30
    /// milestone 2) and `subject_laplace_implicit_function_theorem_closure` (third-/fourth-order
    /// closure, milestone 3) both now succeed end to end for a `GenericOde`-backed model — the
    /// former depends on `evaluate_subject` (milestone 1) and `conditional_nll_joint_gradient_hessian`
    /// (milestone 2); the latter additionally needs `conditional_nll_joint_higher_order_derivatives`
    /// (milestone 3) for the Laplace log-determinant's exact `theta`-sensitivity — all dispatching
    /// to `mantra_engine::ode`'s augmented-diffsol machinery, closing every remaining gap this
    /// issue's plan named for `subject`-level closures.
    #[test]
    fn subject_implicit_function_theorem_closure_supports_generic_ode() {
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
        let population = compile_events(&document.records).unwrap();
        let subject = &population.subjects[0];
        // `FisherScoring`, not `RuntimePolicy::default()`'s `DampedNewton`: this fixture's
        // eta=0 starting gradient sends the shared damped-Newton/backtracking loop (unrelated to
        // this issue — see the analogous note in `mantra-engine::ode`'s tests) on a large first
        // step; `evaluate_subject` still computes the exact post-convergence eta-Hessian either
        // way (issue #30 milestone 1), so this exercises the same `conditional_nll_joint_gradient_hessian`
        // path under test with a more robust convergence path to `eta_hat`.
        let policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };

        let closure = subject_implicit_function_theorem_closure(&model, subject, &policy).unwrap();
        assert!(closure.gradient.iter().all(|v| v.is_finite()));
        assert!(closure.hessian.iter().flatten().all(|v| v.is_finite()));

        let laplace_closure =
            subject_laplace_implicit_function_theorem_closure(&model, subject, &policy).unwrap();
        assert!(laplace_closure.gradient.iter().all(|v| v.is_finite()));
        assert!(laplace_closure
            .hessian
            .iter()
            .flatten()
            .all(|v| v.is_finite()));

        let adjoint = subject_laplace_implicit_adjoint_gradient(&model, subject, &policy).unwrap();
        assert!(adjoint.adjoint_solve_relative_residual < 1e-8);
        for (full, via_adjoint) in laplace_closure.gradient.iter().zip(&adjoint.gradient) {
            assert!(
                (full - via_adjoint).abs() < 1e-5 * full.abs().max(1.0),
                "full={full}, adjoint={via_adjoint}"
            );
        }
    }

    #[test]
    fn closure_is_bitwise_identical_across_thread_counts() {
        let mut records = Vec::new();
        for id in 1..=8 {
            let s = SubjectId(format!("ID{id:03}"));
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: s.clone(),
                time: 0.0,
                order: None,
                source_row: (id - 1) * 3,
                event: EventKind::BolusDose { amount: 100.0 },
            });
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: s.clone(),
                time: 1.0,
                order: None,
                source_row: (id - 1) * 3 + 1,
                event: EventKind::Observation {
                    value: 4.5 + id as f64 * 0.1,
                },
            });
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: s,
                time: 4.0,
                order: None,
                source_row: (id - 1) * 3 + 2,
                event: EventKind::Observation {
                    value: 1.5 + id as f64 * 0.05,
                },
            });
        }
        let population = compile_events(&records).unwrap();
        let plan = iv_model(0.05);

        let policy_1 = RuntimePolicy {
            num_threads: Some(1),
            ..RuntimePolicy::default()
        };
        let policy_4 = RuntimePolicy {
            num_threads: Some(4),
            ..RuntimePolicy::default()
        };

        let (grad_1, hess_1) =
            population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy_1)
                .unwrap();
        let (grad_4, hess_4) =
            population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy_4)
                .unwrap();

        assert_eq!(grad_1.gradient.values, grad_4.gradient.values);
        assert_eq!(hess_1.information.values, hess_4.information.values);
        assert_eq!(grad_1.subjects, grad_4.subjects);
        assert_eq!(hess_1.subjects, hess_4.subjects);
    }

    #[test]
    fn population_closure_captures_subject_failures_when_enabled() {
        use mantra_data::compile_events;
        use mantra_model::load_model_package;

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

        // 1. By default (capture_subject_failures: false), closure fails immediately
        let default_policy = RuntimePolicy::default();
        let default_res = population_laplace_nll_implicit_function_theorem_closure(
            &plan,
            &population,
            &default_policy,
        );
        assert!(default_res.is_err());

        // 2. With capture_subject_failures: true, closure succeeds on valid subjects
        let capture_policy = RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        };
        let (grad, hess) = population_laplace_nll_implicit_function_theorem_closure(
            &plan,
            &population,
            &capture_policy,
        )
        .unwrap();
        assert_eq!(grad.subjects.len(), 2);
        assert_eq!(hess.subjects.len(), 2);
        assert_eq!(grad.subjects[0].subject.0, "subject-1");
        assert_eq!(grad.subjects[1].subject.0, "subject-3");
        for val in &grad.gradient.values {
            assert!(val.is_finite());
        }

        // 3. The hard-failed subject is not silently dropped (issue #157): it's named in the
        // returned `InformationDecomposition.failed_subjects`, distinct from the accepted subset
        // above.
        assert_eq!(hess.failed_subjects, vec![SubjectId("subject-2".into())]);

        // 4. Negative control: a population with no adversarial subject reports no failures.
        let valid_only_records: Vec<_> = event_doc
            .records
            .iter()
            .filter(|record| record.subject.0 != "subject-2")
            .cloned()
            .collect();
        let valid_only_population = compile_events(&valid_only_records).unwrap();
        let (_, hess_valid_only) = population_laplace_nll_implicit_function_theorem_closure(
            &plan,
            &valid_only_population,
            &capture_policy,
        )
        .unwrap();
        assert!(hess_valid_only.failed_subjects.is_empty());
    }

    #[test]
    fn sibling_decompositions_report_forced_failed_subject() {
        use mantra_data::compile_events;
        use mantra_model::load_model_package;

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

        let capture_policy = RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        };
        let expected_failed = vec![SubjectId("subject-2".to_string())];

        let observed_hessian =
            population_observed_hessian_decomposition(&plan, &population, &capture_policy, 1e-4)
                .unwrap();
        assert_eq!(observed_hessian.failed_subjects, expected_failed);

        let score_outer_product =
            subject_score_outer_product_decomposition(&plan, &population, &capture_policy, 1e-4)
                .unwrap();
        assert_eq!(score_outer_product.failed_subjects, expected_failed);

        let omega_expected_information = expected_information_omega_log_cholesky_decomposition(
            &plan,
            &population,
            &capture_policy,
            1e-4,
        )
        .unwrap();
        assert_eq!(omega_expected_information.failed_subjects, expected_failed);

        let residual_expected_information =
            expected_information_residual_log_positive_decomposition(
                &plan,
                &population,
                &capture_policy,
                1e-4,
            )
            .unwrap();
        assert_eq!(
            residual_expected_information.failed_subjects,
            expected_failed
        );
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn omega_precomputed_derivatives_matches_coordinate_contractions() {
        use mantra_engine::{
            omega_inverse_natural_derivatives, omega_inverse_natural_second_derivatives,
        };

        // 3x3 SPD matrix
        let omega = vec![
            vec![0.16, 0.04, 0.02],
            vec![0.04, 0.25, 0.05],
            vec![0.02, 0.05, 0.09],
        ];
        let precomputed = OmegaPrecomputedDerivatives::new(&omega).unwrap();

        let inv_first = omega_inverse_natural_derivatives(&omega).unwrap();
        let inv_second = omega_inverse_natural_second_derivatives(&omega).unwrap();

        let q = omega.len();
        let m = precomputed.m;
        let omega_rows = precomputed.omega_rows;

        // Check D1 equivalence
        for c in 0..m {
            for k in 0..q {
                for l in 0..q {
                    let coord_contraction: f64 = (0..omega_rows)
                        .map(|row| inv_first[row][k][l] * precomputed.omega_jacobian[row][c])
                        .sum();
                    let diff = (precomputed.d1_omega_inv[c][k][l] - coord_contraction).abs();
                    assert!(
                        diff < 1e-14,
                        "D1 mismatch at c={c}, k={k}, l={l}: diff={diff}"
                    );
                }
            }
        }

        // Check D2 equivalence
        for a in 0..m {
            for b in 0..m {
                for k in 0..q {
                    for l in 0..q {
                        let mut coord_contraction = 0.0;
                        for row in 0..omega_rows {
                            for row2 in 0..omega_rows {
                                coord_contraction += inv_second[row][row2][k][l]
                                    * precomputed.omega_jacobian[row][a]
                                    * precomputed.omega_jacobian[row2][b];
                            }
                            coord_contraction +=
                                inv_first[row][k][l] * precomputed.omega_second[row][a][b];
                        }
                        let diff =
                            (precomputed.d2_omega_inv()[a][b][k][l] - coord_contraction).abs();
                        assert!(
                            diff < 1e-12,
                            "D2 mismatch at a={a}, b={b}, k={k}, l={l}: diff={diff}, precomputed={}, coord_contraction={coord_contraction}",
                            precomputed.d2_omega_inv()[a][b][k][l]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn subject_laplace_closure_with_precomputed_matches_default() {
        let model = iv_model(0.4);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let subject = &population.subjects[0];

        let precomputed = OmegaPrecomputedDerivatives::new(&model.omega).unwrap();
        let closure_default =
            subject_laplace_implicit_function_theorem_closure(&model, subject, &policy).unwrap();
        let closure_with_pre = subject_laplace_implicit_function_theorem_closure_with_precomputed(
            &model,
            subject,
            &policy,
            &precomputed,
        )
        .unwrap();

        assert_eq!(closure_default.eta_hat, closure_with_pre.eta_hat);
        assert_eq!(closure_default.gradient, closure_with_pre.gradient);
        assert_eq!(closure_default.hessian, closure_with_pre.hessian);
    }

    /// One-compartment IV-bolus model with a `CL_IOV` `iov_lumped` declaration (issue #183 round
    /// 3, the `rtr` gap): three occasion groups tied to `CL_i`, an independent `ETA_V`, mirroring
    /// `mantra-engine`'s own `iov_lumped::tests::test_model` shape.
    fn iov_lumped_model() -> ExecutableModelPlan {
        use mantra_model::{
            AdministrationRoute, Endpoint, Expression, IndividualParameter, IovLumpedDeclaration,
            ObservationLikelihood, OccasionRule, OccasionSharing, OccasionTrigger, ParameterDomain,
            ParameterRole, PopulationParameter, PreBoundaryPolicy, PredictionSource,
            RandomEffectBlock, ScientificModel, StructuralComponent, Unit,
        };
        let fixed = |id: &str| Expression::Fixed {
            id: SemanticId(id.into()),
        };
        let random = |id: &str| Expression::RandomEffect {
            id: SemanticId(id.into()),
        };
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            iov_lumped: vec![IovLumpedDeclaration {
                id: SemanticId("CL_IOV".into()),
                parameter: SemanticId("CL_i".into()),
                rule: OccasionRule {
                    trigger: OccasionTrigger::Dose {
                        every_nth: None,
                        administration_change: false,
                        tag_change: None,
                    },
                    sharing: OccasionSharing::Independent,
                    before_first_boundary: PreBoundaryPolicy::OwnOccasion,
                    missing_value: None,
                },
                max_groups: 3,
                group_etas: vec![
                    SemanticId("ETA_CL_OCC1".into()),
                    SemanticId("ETA_CL_OCC2".into()),
                    SemanticId("ETA_CL_OCC3".into()),
                ],
            }],
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("iov_lumped_info_test".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 5.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 50.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 0.5,
                    unit: Unit::new("mg/L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                id: SemanticId("OMEGA".into()),
                effects: vec![
                    SemanticId("ETA_V".into()),
                    SemanticId("ETA_CL_OCC1".into()),
                    SemanticId("ETA_CL_OCC2".into()),
                    SemanticId("ETA_CL_OCC3".into()),
                ],
                covariance: vec![
                    vec![0.04, 0.00, 0.00, 0.00],
                    vec![0.00, 0.02, 0.00, 0.00],
                    vec![0.00, 0.00, 0.02, 0.00],
                    vec![0.00, 0.00, 0.00, 0.02],
                ],
                level: Default::default(),
                same: Vec::new(),
                covariance_cholesky: None,
                structure: Some(mantra_model::CovarianceStructure::BlockDiagonal {
                    blocks: ["ETA_V", "ETA_CL_OCC1", "ETA_CL_OCC2", "ETA_CL_OCC3"]
                        .map(|id| vec![SemanticId(id.into())])
                        .to_vec(),
                }),
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            fixed("CL"),
                            Expression::Exp {
                                arg: Box::new(Expression::Add {
                                    args: vec![
                                        random("ETA_CL_OCC1"),
                                        random("ETA_CL_OCC2"),
                                        random("ETA_CL_OCC3"),
                                    ],
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            fixed("V"),
                            Expression::Exp {
                                arg: Box::new(random("ETA_V")),
                            },
                        ],
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        };
        model.compile().unwrap()
    }

    /// One subject, three dose-triggered occasions (unified pre-lowering `EventKind::Dose`, so
    /// `mantra-engine`'s occasion-boundary detection sees them), one observation per occasion.
    fn iov_lumped_population() -> mantra_data::SegmentedPopulation {
        use mantra_data::DoseAdministration;
        let subject = SubjectId("s1".into());
        let dose = |time: f64, source_row: usize| EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: subject.clone(),
            time,
            order: None,
            source_row,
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
        let observation = |time: f64, source_row: usize, value: f64| EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: subject.clone(),
            time,
            order: None,
            source_row,
            event: EventKind::Observation { value },
        };
        let records = vec![
            dose(0.0, 0),
            observation(5.0, 1, 2.1),
            dose(10.0, 2),
            observation(15.0, 3, 1.9),
            dose(20.0, 4),
            observation(25.0, 5, 2.3),
        ];
        compile_events(&records).unwrap()
    }

    /// Issue #183 round 3 (the `rtr` gap): `expected_fim_eta_zero` — which feeds `mantra fit`'s
    /// default `rtr` optimizer's trust-region metric and the `ExpectedBlockProductInformation`
    /// uncertainty metric — now reaches an `iov_lumped` model via `subject_sensitivities`'s
    /// dispatch to the masked-eta sibling, instead of unconditionally erroring through the
    /// permanently-guarded `simulate_subject_with_sensitivities`. Cross-checked two ways: the
    /// usual symmetric/SPD sanity check `expected_information_is_symmetric_nonnegative` uses for
    /// the non-`iov_lumped` path, and an independent central-finite-difference derivative of each
    /// record's own *prediction* (not the NLL — avoids depending on the residual-likelihood
    /// formula at all) with respect to each fixed-effect log-coordinate, which
    /// `simulate_subject_with_iov_lumped_sensitivities`'s `fixed_log_derivatives` must match
    /// exactly, mirroring this spike's existing "independent finite-difference cross-check"
    /// convention.
    #[test]
    fn expected_fim_eta_zero_reaches_an_iov_lumped_model_and_matches_finite_differences() {
        let model = iov_lumped_model();
        let population = iov_lumped_population();

        let fim =
            expected_fim_eta_zero(&model, &population, 1e-5, GenericOdeSolverPolicy::default())
                .unwrap();
        let p = model.fixed_parameter_ids.len();
        assert_eq!(fim.values.len(), p);
        for i in 0..p {
            for j in 0..p {
                assert!(
                    (fim.values[i][j] - fim.values[j][i]).abs() < 1e-9,
                    "FIM not symmetric at [{i}][{j}]"
                );
            }
            assert!(
                fim.values[i][i] > 0.0,
                "FIM diagonal [{i}][{i}] not positive"
            );
        }

        let zero_eta = vec![0.0; model.eta_dimension()];
        let subject = &population.subjects[0];
        let solver = GenericOdeSolverPolicy::default();
        let sensitivities =
            mantra_engine::iov_lumped::simulate_subject_with_iov_lumped_sensitivities(
                &model, subject, &zero_eta,
            )
            .unwrap();

        let theta0 = model.fixed_log_coordinates();
        let h = 1e-5;
        for c in 0..p {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let plan_plus = model.with_fixed_log_coordinates(&plus).unwrap();
            let plan_minus = model.with_fixed_log_coordinates(&minus).unwrap();
            let predictions_plus =
                mantra_engine::simulate_subject(&plan_plus, subject, &zero_eta, solver).unwrap();
            let predictions_minus =
                mantra_engine::simulate_subject(&plan_minus, subject, &zero_eta, solver).unwrap();
            for (row, sensitivity) in sensitivities.iter().enumerate() {
                let fd = (predictions_plus[row].prediction - predictions_minus[row].prediction)
                    / (2.0 * h);
                let analytic = sensitivity.fixed_log_derivatives[c];
                assert!(
                    (analytic - fd).abs() < 1e-4 * fd.abs().max(1.0),
                    "row={row}, c={c}: analytic={analytic}, fd={fd}"
                );
            }
        }
    }

    /// Issue #183 round 3: the `ExpectedBlockProductInformation` uncertainty metric operator
    /// (`crates/mantra-fit/src/geometric_uncertainty.rs`) assembles its Omega and residual-error
    /// blocks from `subject_linearization_at_conditional_mode`, which also called the
    /// permanently-guarded `simulate_subject_with_sensitivities` directly before this round's
    /// `subject_sensitivities` dispatch — the identical root cause as the fixed-effect block
    /// fixed above, at a different call site. Smoke-tests that both now reach an `iov_lumped`
    /// model instead of erroring (the fixed-effect block's own correctness is covered by the
    /// finite-difference test above; this only needed to confirm the guard is gone here too).
    #[test]
    fn expected_information_omega_and_residual_blocks_reach_an_iov_lumped_model() {
        let model = iov_lumped_model();
        let population = iov_lumped_population();
        let policy = RuntimePolicy::default();

        let omega =
            expected_information_omega_log_cholesky(&model, &population, &policy, 1e-4).unwrap();
        assert!(omega.values.iter().flatten().all(|v| v.is_finite()));

        let residual =
            expected_information_residual_log_positive(&model, &population, &policy, 1e-4).unwrap();
        assert!(residual.values.iter().flatten().all(|v| v.is_finite()));
    }

    /// `iv_model_combined_residual` whose `CL_i` and `V_i` also read the endpoint's residual
    /// parameters through `sigma` leaves (issue #97, stage 2): the structural prediction is then a
    /// function of the residual coordinates, and only a derivative chain that carries the sigma
    /// coordinate through the structural sensitivities gets the residual rows right.
    fn iv_model_sigma_reads() -> ExecutableModelPlan {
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
        package.scientific_model.random_effects[0].covariance.pop();
        for row in &mut package.scientific_model.random_effects[0].covariance {
            row.pop();
        }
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
        for parameter in &mut package.scientific_model.parameters {
            if parameter.id.0 == "SIGMA_PROP" {
                parameter.value = 0.2;
            }
            if parameter.id.0 == "SIGMA_ADD" {
                parameter.value = 0.15;
            }
        }
        for individual in &mut package.scientific_model.individual_parameters {
            let extra = match individual.id.0.as_str() {
                "CL_i" => serde_json::json!({"op": "exp", "arg": {"op": "multiply", "args": [
                    {"op": "constant", "value": 1.5},
                    {"op": "sigma", "id": "SIGMA_PROP", "form": "scale"}]}}),
                "V_i" => serde_json::json!({"op": "add", "args": [
                    {"op": "constant", "value": 1.0},
                    {"op": "multiply", "args": [
                        {"op": "constant", "value": 2.0},
                        {"op": "sigma", "id": "SIGMA_PROP", "form": "variance"}]}]}),
                _ => continue,
            };
            let mut current = serde_json::to_value(&individual.expression).unwrap();
            current = serde_json::json!({"op": "multiply", "args": [current, extra]});
            individual.expression = serde_json::from_value(current).unwrap();
        }
        package.compile().unwrap()
    }

    #[test]
    fn laplace_closure_matches_finite_differences_when_expressions_read_sigma() {
        // Independent oracle (as the sibling tests): re-optimizes the conditional mode at every
        // perturbed theta and reads `laplace_nll` from `evaluate_subject`, so it never touches the
        // closure's own H_i / third / fourth-order machinery. A closure that seeded the sigma reads
        // as constants would be wrong exactly on the residual rows/columns.
        let model = iv_model_sigma_reads();
        assert_eq!(model.structural_sigma_reads(), vec![1]);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let subject = &population.subjects[0];
        let closure =
            subject_laplace_implicit_function_theorem_closure(&model, subject, &policy).unwrap();
        let theta0 = theta_coordinates(&model);
        let laplace_nll = |theta: &[f64]| -> f64 {
            evaluate_subject(&apply_theta(&model, theta), subject, &policy)
                .unwrap()
                .laplace_nll
        };
        let n = theta0.len();
        let h = 1e-4;
        for c in 0..n {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let fd = (laplace_nll(&plus) - laplace_nll(&minus)) / (2.0 * h);
            let analytic = closure.gradient[c];
            assert!(
                (analytic - fd).abs() < 1e-3 * fd.abs().max(1.0),
                "gradient c={c}: analytic={analytic}, fd={fd}"
            );
        }
        // Full Hessian by mixed central differences: every fixed x residual, residual x residual
        // and residual x omega entry is a place a dropped sigma term would show.
        let h2 = 1e-3;
        for a in 0..n {
            for b in a..n {
                let at = |da: f64, db: f64| {
                    let mut x = theta0.clone();
                    x[a] += da;
                    x[b] += db;
                    laplace_nll(&x)
                };
                let fd = if a == b {
                    (at(h2, 0.0) - 2.0 * at(0.0, 0.0) + at(-h2, 0.0)) / (h2 * h2)
                } else {
                    (at(h2, h2) - at(h2, -h2) - at(-h2, h2) + at(-h2, -h2)) / (4.0 * h2 * h2)
                };
                let analytic = closure.hessian[a][b];
                assert!(
                    (analytic - fd).abs() < 2e-2 * fd.abs().max(1.0),
                    "hessian [{a}][{b}]: analytic={analytic}, fd={fd}"
                );
            }
        }
    }

    #[test]
    fn implicit_adjoint_gradient_reads_sigma_like_the_full_closure() {
        let model = iv_model_sigma_reads();
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let subject = &population.subjects[0];
        let full =
            subject_laplace_implicit_function_theorem_closure(&model, subject, &policy).unwrap();
        let adjoint = subject_laplace_implicit_adjoint_gradient(&model, subject, &policy).unwrap();
        for (a, b) in full.gradient.iter().zip(&adjoint.gradient) {
            assert!((a - b).abs() < 1e-6 * a.abs().max(1.0), "{a} vs {b}");
        }
    }

    #[test]
    fn information_reports_reject_a_sigma_read_but_the_fit_metric_accepts_it() {
        let model = iv_model_sigma_reads();
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let reported =
            expected_information_residual_log_positive(&model, &population, &policy, 1e-4);
        assert!(
            format!("{:?}", reported.unwrap_err()).contains("sigma"),
            "the residual information report must name the sigma read it cannot differentiate"
        );
        let metric = expected_information_residual_log_positive_metric_cached(
            &model,
            &population,
            &policy,
            1e-4,
            None,
        )
        .unwrap();
        assert!(metric.values.iter().flatten().all(|v| v.is_finite()));
    }

    /// `iv_model_combined_residual` with a correlated 2x2 covariance whose cells `CL_i` and `V_i`
    /// read through `omega` leaves in every form: a variance, an SD, and a correlation (issue #97,
    /// stage 3). A derivative chain that seeded the cells as constants, or folded them through the
    /// wrong form's derivative, is wrong on the Omega rows.
    fn iv_model_omega_reads() -> ExecutableModelPlan {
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
            vec![vec![0.09, 0.03], vec![0.03, 0.05]];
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
        let block = package.scientific_model.random_effects[0].id.0.clone();
        let effects: Vec<String> = package.scientific_model.random_effects[0]
            .effects
            .iter()
            .map(|e| e.0.clone())
            .collect();
        let cell = |row: usize, col: usize, form: &str| serde_json::json!({"op": "omega", "block": block, "row": effects[row], "col": effects[col], "form": form});
        for individual in &mut package.scientific_model.individual_parameters {
            let extra = match individual.id.0.as_str() {
                "CL_i" => serde_json::json!({"op": "exp", "arg": {"op": "multiply", "args": [
                    {"op": "constant", "value": -0.5}, cell(0, 0, "variance")]}}),
                "V_i" => serde_json::json!({"op": "multiply", "args": [
                    {"op": "exp", "arg": {"op": "multiply", "args": [
                        {"op": "constant", "value": 0.7}, cell(0, 1, "sd")]}},
                    {"op": "add", "args": [
                        {"op": "constant", "value": 1.0},
                        {"op": "multiply", "args": [{"op": "constant", "value": 0.5}, cell(1, 1, "sd")]}]}]}),
                _ => continue,
            };
            let mut current = serde_json::to_value(&individual.expression).unwrap();
            current = serde_json::json!({"op": "multiply", "args": [current, extra]});
            individual.expression = serde_json::from_value(current).unwrap();
        }
        package.compile().unwrap()
    }

    #[test]
    fn laplace_closure_matches_finite_differences_when_expressions_read_omega() {
        let model = iv_model_omega_reads();
        assert_eq!(model.free_omega_cell_reads().len(), 3);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let subject = &population.subjects[0];
        let closure =
            subject_laplace_implicit_function_theorem_closure(&model, subject, &policy).unwrap();
        let theta0 = theta_coordinates(&model);
        let n = theta0.len();
        assert_eq!(closure.gradient.len(), n);
        let laplace_nll = |theta: &[f64]| -> f64 {
            evaluate_subject(&apply_theta(&model, theta), subject, &policy)
                .unwrap()
                .laplace_nll
        };
        let h = 1e-4;
        for c in 0..n {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let fd = (laplace_nll(&plus) - laplace_nll(&minus)) / (2.0 * h);
            let analytic = closure.gradient[c];
            assert!(
                (analytic - fd).abs() < 1e-3 * fd.abs().max(1.0),
                "gradient c={c}: analytic={analytic}, fd={fd}"
            );
        }
        let h2 = 1e-3;
        for a in 0..n {
            for b in a..n {
                let at = |da: f64, db: f64| {
                    let mut x = theta0.clone();
                    x[a] += da;
                    x[b] += db;
                    laplace_nll(&x)
                };
                let fd = if a == b {
                    (at(h2, 0.0) - 2.0 * at(0.0, 0.0) + at(-h2, 0.0)) / (h2 * h2)
                } else {
                    (at(h2, h2) - at(h2, -h2) - at(-h2, h2) + at(-h2, -h2)) / (4.0 * h2 * h2)
                };
                let analytic = closure.hessian[a][b];
                assert!(
                    (analytic - fd).abs() < 2e-2 * fd.abs().max(1.0),
                    "hessian [{a}][{b}]: analytic={analytic}, fd={fd}"
                );
            }
        }
    }

    #[test]
    fn adjoint_gradient_reads_omega_like_the_full_closure() {
        let model = iv_model_omega_reads();
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let subject = &population.subjects[0];
        let full =
            subject_laplace_implicit_function_theorem_closure(&model, subject, &policy).unwrap();
        let adjoint = subject_laplace_implicit_adjoint_gradient(&model, subject, &policy).unwrap();
        assert_eq!(full.gradient.len(), adjoint.gradient.len());
        for (a, b) in full.gradient.iter().zip(&adjoint.gradient) {
            assert!((a - b).abs() < 1e-6 * a.abs().max(1.0), "{a} vs {b}");
        }
    }

    /// A replicated-Omega plan (`ETA_CL_2` is a "same" replica of `ETA_CL_1`) whose `CL_i` and `V_i`
    /// read the *replica's* variance and its covariance with `ETA_V` (issue #97, stage 3): the
    /// replica owns no chart coordinate, so its cell's derivative must arrive through its source's.
    fn iv_model_replicated_omega_reads() -> ExecutableModelPlan {
        let plan = iv_model_with_replicated_omega();
        let mut value = serde_json::to_value(&plan.model).unwrap();
        let cell = |row: &str, col: &str, form: &str| serde_json::json!({"op": "omega", "block": "OMEGA", "row": row, "col": col, "form": form});
        let parameters = value["individual_parameters"].as_array_mut().unwrap();
        for parameter in parameters {
            let extra = match parameter["id"].as_str().unwrap() {
                "CL_i" => serde_json::json!({"op": "exp", "arg": {"op": "multiply", "args": [
                    {"op": "constant", "value": -0.5}, cell("ETA_CL_2", "ETA_CL_2", "variance")]}}),
                "V_i" => serde_json::json!({"op": "exp", "arg": {"op": "multiply", "args": [
                    {"op": "constant", "value": 3.0}, cell("ETA_CL_2", "ETA_V", "variance")]}}),
                _ => continue,
            };
            let current = parameter["expression"].take();
            parameter["expression"] =
                serde_json::json!({"op": "multiply", "args": [current, extra]});
        }
        let model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        model.compile().unwrap()
    }

    #[test]
    fn omega_reads_of_a_same_replica_reach_the_source_coordinate() {
        let model = iv_model_replicated_omega_reads();
        assert_eq!(model.omega_free_dimension(), 2);
        assert_eq!(model.free_omega_cell_reads().len(), 2);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let subject = &population.subjects[0];
        let closure =
            subject_laplace_implicit_function_theorem_closure(&model, subject, &policy).unwrap();
        let theta0 = theta_coordinates(&model);
        let n = theta0.len();
        assert_eq!(closure.gradient.len(), n);
        let laplace_nll = |theta: &[f64]| -> f64 {
            evaluate_subject(&apply_theta(&model, theta), subject, &policy)
                .unwrap()
                .laplace_nll
        };
        let h = 1e-4;
        for c in 0..n {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let fd = (laplace_nll(&plus) - laplace_nll(&minus)) / (2.0 * h);
            let analytic = closure.gradient[c];
            assert!(
                (analytic - fd).abs() < 1e-3 * fd.abs().max(1.0),
                "gradient c={c}: analytic={analytic}, fd={fd}"
            );
        }
        let h2 = 1e-3;
        for a in 0..n {
            for b in a..n {
                let at = |da: f64, db: f64| {
                    let mut x = theta0.clone();
                    x[a] += da;
                    x[b] += db;
                    laplace_nll(&x)
                };
                let fd = if a == b {
                    (at(h2, 0.0) - 2.0 * at(0.0, 0.0) + at(-h2, 0.0)) / (h2 * h2)
                } else {
                    (at(h2, h2) - at(h2, -h2) - at(-h2, h2) + at(-h2, -h2)) / (4.0 * h2 * h2)
                };
                let analytic = closure.hessian[a][b];
                assert!(
                    (analytic - fd).abs() < 2e-2 * fd.abs().max(1.0),
                    "hessian [{a}][{b}]: analytic={analytic}, fd={fd}"
                );
            }
        }
    }

    /// The matrix-free operator's products against the dense exact closure's Hessian, column by
    /// column (issue #97): both routes differentiate the same leaf reads, one by folding a tangent
    /// and the other by folding the assembled matrix.
    fn assert_matrix_free_matches_dense(model: &ExecutableModelPlan) {
        let population = richly_observed_population();
        let policy = RuntimePolicy {
            laplace_gradient_backend: mantra_model::LaplaceGradientBackend::ImplicitAdjoint,
            ..RuntimePolicy::default()
        };
        let (_, dense) =
            population_laplace_nll_implicit_function_theorem_closure(model, &population, &policy)
                .unwrap();
        let operator = PopulationLaplaceHessianVectorOperator::new_with_scope(
            model,
            &population,
            &policy,
            None,
            HessianVectorScope::JointClosureOrder,
        )
        .unwrap();
        let n = dense.information.values.len();
        assert_eq!(operator.dimension(), n);
        for j in 0..n {
            let mut basis = vec![0.0; n];
            basis[j] = 1.0;
            let column = operator.apply(&basis).unwrap();
            #[allow(clippy::needless_range_loop)]
            for i in 0..n {
                let expected = dense.information.values[i][j];
                assert!(
                    (column[i] - expected).abs() < 1e-5 * expected.abs().max(1.0),
                    "H[{i}][{j}]: matrix-free {} vs dense {expected}",
                    column[i]
                );
            }
        }
    }

    #[test]
    fn matrix_free_hessian_vector_products_fold_omega_reads() {
        assert_matrix_free_matches_dense(&iv_model_omega_reads());
    }

    #[test]
    fn matrix_free_hessian_vector_products_fold_sigma_reads() {
        assert_matrix_free_matches_dense(&iv_model_sigma_reads());
    }

    /// Issue #280: the joint blocks at a carried `eta`, in the basis where `Omega` is the identity.
    /// Where `Omega` is well conditioned, with and without a free `omega` cell read: the value is
    /// the conditional objective; without a cell read, the fixed and residual rows and the eta
    /// block are the engine's joint derivative of it (taken in the eta coordinates, through
    /// `Omega^-1`) under the change of basis; and every block is the central difference of the
    /// gradient over `[theta; z]` with the factor held. As `Omega` goes singular off the axes the
    /// Omega rows of the gradient still agree with a central difference of the conditional
    /// objective at that `eta`, taken from the objective written through the factor (the
    /// observation term plus `0.5 |L^-1 eta|^2 + ln|L|`). Rows assembled in the eta coordinates do
    /// not: at a last pivot of `1e-6` they were off by `0.11` and `0.53` on a largest entry of
    /// `2.8e5`, twenty times this bound, which is why no eta-basis form of these blocks is kept.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn whitened_joint_blocks_at_a_carried_eta_are_the_eta_basis_blocks_and_hold_near_a_singular_omega(
    ) {
        let population = richly_observed_population();
        let subject = &population.subjects[0];
        let solver = RuntimePolicy::default().generic_ode_solver;
        let close = |got: f64, want: f64, tolerance: f64, what: &str| {
            assert!(
                (got - want).abs() <= tolerance * want.abs().max(1.0),
                "{what}: {got} against {want}"
            );
        };

        for (model, reads_omega) in [(iv_model(0.4), false), (iv_model_omega_reads(), true)] {
            let eta = vec![0.13, -0.07];
            let q = eta.len();
            let theta0 = theta_coordinates(&model);
            let n = theta0.len();
            let blocks_at = |theta: &[f64], eta: &[f64]| {
                let moved = apply_theta(&model, theta);
                let precomputed = OmegaPrecomputedDerivatives::for_omega(&moved).unwrap();
                let lower = precomputed.whitening().unwrap().lower.clone();
                (
                    subject_whitened_joint_blocks_at(&moved, subject, eta, &precomputed, solver)
                        .unwrap(),
                    lower,
                )
            };
            let (whitened, lower) = blocks_at(&theta0, &eta);
            let times_lower = |row: &[f64]| -> Vec<f64> {
                (0..q)
                    .map(|k| (k..q).map(|i| row[i] * lower[i][k]).sum())
                    .collect()
            };
            close(
                whitened.conditional_nll,
                mantra_engine::conditional_nll(&model, subject, &eta, solver).unwrap(),
                1e-12,
                "value",
            );

            if !reads_omega {
                let (_, gradient, hessian) = mantra_engine::conditional_nll_joint_gradient_hessian(
                    &model, subject, &eta, solver,
                )
                .unwrap();
                let p = gradient.len() - q;
                for (got, want) in whitened
                    .eta_gradient
                    .iter()
                    .zip(times_lower(&gradient[p..]))
                {
                    close(*got, want, 1e-10, "eta gradient");
                }
                for c in 0..p {
                    close(
                        whitened.theta_gradient[c],
                        gradient[c],
                        1e-10,
                        "theta gradient",
                    );
                    for (got, want) in whitened.cross[c].iter().zip(times_lower(&hessian[c][p..])) {
                        close(*got, want, 1e-10, "cross block");
                    }
                    for e in 0..p {
                        close(
                            whitened.theta_hessian[c][e],
                            hessian[c][e],
                            1e-9,
                            "theta Hessian",
                        );
                    }
                }
                let right: Vec<Vec<f64>> =
                    (0..q).map(|i| times_lower(&hessian[p + i][p..])).collect();
                for k in 0..q {
                    let column: Vec<f64> = (0..q).map(|i| right[i][k]).collect();
                    for (l, want) in times_lower(&column).into_iter().enumerate() {
                        close(whitened.eta_hessian[l][k], want, 1e-10, "eta Hessian");
                    }
                }
            }

            // Every block against a central difference of the gradient over `[theta; z]`, the
            // base point's factor held: a perturbed point's eta gradient is taken back to eta
            // with its own factor and contracted with the base one, and `z_k` is moved along
            // the base factor's column `k`.
            let gradient_in_base = |theta: &[f64], eta: &[f64]| -> Vec<f64> {
                let (moved, moved_lower) = blocks_at(theta, eta);
                // `L'^-T g_z'`, by back substitution.
                let mut in_eta = vec![0.0; q];
                for i in (0..q).rev() {
                    let tail: f64 = ((i + 1)..q).map(|k| moved_lower[k][i] * in_eta[k]).sum();
                    in_eta[i] = (moved.eta_gradient[i] - tail) / moved_lower[i][i];
                }
                moved
                    .theta_gradient
                    .iter()
                    .copied()
                    .chain(times_lower(&in_eta))
                    .collect()
            };
            let step = 1e-5;
            for column in 0..n + q {
                let moved = |sign: f64| {
                    let (mut theta, mut at) = (theta0.clone(), eta.clone());
                    if column < n {
                        theta[column] += sign * step;
                    } else {
                        for i in 0..q {
                            at[i] += sign * step * lower[i][column - n];
                        }
                    }
                    gradient_in_base(&theta, &at)
                };
                let (plus, minus) = (moved(1.0), moved(-1.0));
                for row in 0..n + q {
                    let difference = (plus[row] - minus[row]) / (2.0 * step);
                    let analytic = match (row < n, column < n) {
                        (true, true) => whitened.theta_hessian[row][column],
                        (true, false) => whitened.cross[row][column - n],
                        (false, true) => whitened.cross[column][row - n],
                        (false, false) => whitened.eta_hessian[row - n][column - n],
                    };
                    assert!(
                        (analytic - difference).abs() <= 1e-5 * difference.abs().max(1.0),
                        "block [{row}][{column}] of {n} + {q}: {analytic} against a difference of \
                         {difference}"
                    );
                }
            }
        }

        // A carried eta of ordinary size in the whitened coordinates, at an `Omega` whose factor
        // has a tilted last row and a small last pivot.
        let base = iv_model(0.4);
        let p = base.fixed_parameter_ids.len() + base.residual_parameter_count();
        let z = [0.4, -0.7];
        for pivot in [1e-2, 1e-4, 1e-6] {
            let lower = [[0.3, 0.0], [0.2, pivot]];
            let omega: Vec<Vec<f64>> = (0..2)
                .map(|i| {
                    (0..2)
                        .map(|j| (0..2).map(|k| lower[i][k] * lower[j][k]).sum())
                        .collect()
                })
                .collect();
            let model = base.with_omega(&omega).unwrap();
            let eta: Vec<f64> = (0..2)
                .map(|i| (0..2).map(|k| lower[i][k] * z[k]).sum())
                .collect();
            let precomputed = OmegaPrecomputedDerivatives::for_omega(&model).unwrap();
            let whitened =
                subject_whitened_joint_blocks_at(&model, subject, &eta, &precomputed, solver)
                    .unwrap();
            // The conditional objective at this eta through the factor the Omega coordinates
            // are (row-major log-Cholesky: `ln L00, L10, ln L11`), not one recovered from the
            // perturbed matrix, whose last pivot is good to `eps |Omega| / pivot^2` only and
            // would put that noise into the difference.
            let theta0 = theta_coordinates(&model);
            let objective = |theta: &[f64]| -> f64 {
                let moved = apply_theta(&model, theta);
                let (l00, l10, l11) = (math::exp(theta[p]), theta[p + 1], math::exp(theta[p + 2]));
                let w0 = eta[0] / l00;
                let w1 = (eta[1] - l10 * w0) / l11;
                mantra_engine::observation_nll_joint_gradient(&moved, subject, &eta, solver)
                    .unwrap()
                    .0
                    + 0.5 * (w0 * w0 + w1 * w1)
                    + theta[p]
                    + theta[p + 2]
            };
            // The objective's third derivative along these coordinates grows as the inverse
            // square of the pivot, so the step shrinks with it.
            let step = 1e-3 * pivot;
            let scale = whitened.theta_gradient[p..]
                .iter()
                .fold(0.0_f64, |largest, value| largest.max(value.abs()));
            for c in p..theta0.len() {
                let (mut plus, mut minus) = (theta0.clone(), theta0.clone());
                plus[c] += step;
                minus[c] -= step;
                let difference = (objective(&plus) - objective(&minus)) / (2.0 * step);
                assert!(
                    (whitened.theta_gradient[c] - difference).abs() <= 1e-7 * scale,
                    "pivot {pivot:e}, Omega coordinate {}: {} against a difference of {difference} \
                     (largest {scale:e})",
                    c - p,
                    whitened.theta_gradient[c]
                );
            }
        }
    }

    /// The simultaneous optimizer's building blocks read an `omega` cell like the closures do
    /// (issue #97, stage 3): the partial gradient and Hessian of the joint conditional objective at
    /// a carried `eta` — not the conditional mode — and the log-determinant jet's, against central
    /// differences at that fixed `eta`.
    #[test]
    fn joint_blocks_and_logdet_jet_fold_omega_reads_at_a_carried_eta() {
        let model = iv_model_omega_reads();
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let subject = &population.subjects[0];
        let solver = policy.generic_ode_solver;
        let eta = vec![0.13, -0.07];
        let precomputed = OmegaPrecomputedDerivatives::for_omega(&model).unwrap();
        // The theta blocks do not depend on the basis the eta index is held in.
        let blocks =
            subject_whitened_joint_blocks_at(&model, subject, &eta, &precomputed, solver).unwrap();
        let theta0 = theta_coordinates(&model);
        let n = theta0.len();
        assert_eq!(blocks.theta_gradient.len(), n);
        let objective = |theta: &[f64]| -> f64 {
            mantra_engine::conditional_nll(&apply_theta(&model, theta), subject, &eta, solver)
                .unwrap()
        };
        let eta_hessian_of = |theta: &[f64]| -> Vec<Vec<f64>> {
            mantra_engine::conditional_nll_gradient_hessian(
                &apply_theta(&model, theta),
                subject,
                &eta,
                solver,
            )
            .unwrap()
            .2
        };
        let half_logdet = |theta: &[f64]| -> f64 {
            let h = eta_hessian_of(theta);
            let lower = mantra_model::cholesky(&h).unwrap();
            (0..h.len()).map(|i| math::ln(lower[i][i])).sum()
        };
        let h = 1e-4;
        let (_, logdet_gradient, _, _) =
            subject_half_logdet_and_gradient_at(&model, subject, &eta, &precomputed, solver)
                .unwrap();
        let jet = subject_half_logdet_jet_at(&model, subject, &eta, &precomputed, solver).unwrap();
        for c in 0..n {
            let shifted = |sign: f64| {
                let mut x = theta0.clone();
                x[c] += sign * h;
                x
            };
            let fd = (objective(&shifted(1.0)) - objective(&shifted(-1.0))) / (2.0 * h);
            assert!(
                (blocks.theta_gradient[c] - fd).abs() < 1e-3 * fd.abs().max(1.0),
                "blocks gradient c={c}: {} vs {fd}",
                blocks.theta_gradient[c]
            );
            let fd_logdet = (half_logdet(&shifted(1.0)) - half_logdet(&shifted(-1.0))) / (2.0 * h);
            assert!(
                (logdet_gradient[c] - fd_logdet).abs() < 1e-3 * fd_logdet.abs().max(1.0),
                "logdet gradient c={c}: {} vs {fd_logdet}",
                logdet_gradient[c]
            );
            assert!(
                (jet.theta_gradient[c] - fd_logdet).abs() < 1e-3 * fd_logdet.abs().max(1.0),
                "jet gradient c={c}: {} vs {fd_logdet}",
                jet.theta_gradient[c]
            );
        }
        let h2 = 2e-4;
        for a in 0..n {
            for b in a..n {
                let at = |f: &dyn Fn(&[f64]) -> f64, da: f64, db: f64| {
                    let mut x = theta0.clone();
                    x[a] += da;
                    x[b] += db;
                    f(&x)
                };
                let second = |f: &dyn Fn(&[f64]) -> f64| {
                    if a == b {
                        (at(f, h2, 0.0) - 2.0 * at(f, 0.0, 0.0) + at(f, -h2, 0.0)) / (h2 * h2)
                    } else {
                        (at(f, h2, h2) - at(f, h2, -h2) - at(f, -h2, h2) + at(f, -h2, -h2))
                            / (4.0 * h2 * h2)
                    }
                };
                let (fd_obj, fd_logdet) = (second(&objective), second(&half_logdet));
                assert!(
                    (blocks.theta_hessian[a][b] - fd_obj).abs() < 2e-2 * fd_obj.abs().max(1.0),
                    "blocks hessian [{a}][{b}]: {} vs {fd_obj}",
                    blocks.theta_hessian[a][b]
                );
                assert!(
                    (jet.theta_hessian[a][b] - fd_logdet).abs() < 2e-2 * fd_logdet.abs().max(1.0),
                    "jet hessian [{a}][{b}]: {} vs {fd_logdet}",
                    jet.theta_hessian[a][b]
                );
            }
        }
    }

    /// Issue #282: the joint blocks and the Laplace term at a carried latent vector `w`, in the
    /// basis `eta = B(c) w` that moves with Omega's chart, against central differences of their own
    /// values over `[theta; w]`.
    ///
    /// The values are checked first, so that the differences are of the right functions: the joint
    /// objective is the observation term at `eta = B w` plus `0.5 w'w`, and the Laplace term is
    /// `0.5 ln|A + Omega^-1| + 0.5 ln|Omega|` (where Omega is well conditioned enough to form it).
    /// Then the gradient of each against a difference of the value, and every second-order block
    /// against a difference of the gradient, with one step at every pivot: a block that held the
    /// factor where it is would need a step that shrinks with the pivot, and its Omega rows would
    /// be of order the inverse pivot. Here the largest entry of each block is the same to a factor
    /// of a few from a last pivot of `1e-2` to one of `1e-10`, which is asserted.
    ///
    /// Wrong in ways this catches: the prior left out of the latent gradient or block; an Omega
    /// row read as zero (Omega entering through the prior alone, as in the other basis) or the
    /// Laplace term's Omega row taken from a chart derivative of `Omega^-1`; the latent slots
    /// with respect to `eta`; the `- tr(X_x X_y)` term or a mixed fourth-order slot dropped; a
    /// free `omega` cell read not folded onto the chart.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn moving_joint_blocks_and_laplace_term_at_a_carried_latent_hold_to_a_collapsed_pivot() {
        let population = richly_observed_population();
        let subject = &population.subjects[0];
        let solver = RuntimePolicy::default().generic_ode_solver;
        let k = 2;

        // (plan, whether Omega is well conditioned enough for the eta-basis value identities)
        let mut cases = vec![
            ("well conditioned".to_string(), iv_model(0.4), true),
            ("omega cell read".to_string(), iv_model_omega_reads(), true),
        ];
        for pivot in [1e-2, 1e-5, 1e-8, 1e-10] {
            let lower = vec![vec![0.3, 0.0], vec![0.2, pivot]];
            cases.push((
                format!("last pivot {pivot:e}"),
                iv_model(0.4).with_omega_factor(&lower).unwrap(),
                pivot >= 1e-2,
            ));
        }
        let mut largest_blocks = Vec::new();
        for (name, model, well_conditioned) in &cases {
            // A latent vector of ordinary size, off the mode. The plan that reads `omega` cells is
            // taken where the test of its eta-basis blocks takes it, `eta = [0.13, -0.07]`: its
            // latent block is not positive definite far from the mode.
            let w = if name.contains("cell read") {
                OmegaPrecomputedDerivatives::for_omega(model)
                    .unwrap()
                    .latent_coordinates(&[0.13, -0.07], None)
                    .unwrap()
            } else {
                vec![0.4, -0.7]
            };
            let theta0 = crate::test_support::joint_coordinates(model);
            let n = theta0.len();
            let at = |theta: &[f64], w: &[f64]| {
                let moved = crate::test_support::model_at_joint_coordinates(model, theta);
                let precomputed = OmegaPrecomputedDerivatives::for_omega(&moved).unwrap();
                let blocks =
                    subject_moving_joint_blocks_at(&moved, subject, w, &precomputed, solver)
                        .unwrap();
                let (value, theta_gradient, latent_gradient, damping) =
                    subject_moving_half_logdet_and_gradient_at(
                        &moved,
                        subject,
                        w,
                        &precomputed,
                        solver,
                    )
                    .unwrap();
                assert_eq!(
                    damping, 0.0,
                    "{name}: the latent block is positive definite"
                );
                (blocks, value, theta_gradient, latent_gradient)
            };
            let (blocks, logdet, logdet_theta, logdet_latent) = at(&theta0, &w);
            assert_eq!(blocks.theta_gradient.len(), n, "{name}");
            assert_eq!(blocks.eta_gradient.len(), k, "{name}");

            // The values.
            let precomputed = OmegaPrecomputedDerivatives::for_omega(model).unwrap();
            let factor = precomputed.moving_basis().unwrap().factor().to_vec();
            let eta: Vec<f64> = factor
                .iter()
                .map(|row| row.iter().zip(&w).map(|(b, v)| b * v).sum())
                .collect();
            if !name.contains("cell read") {
                let observation =
                    mantra_engine::observation_nll_joint_gradient(model, subject, &eta, solver)
                        .unwrap()
                        .0;
                let want = observation + 0.5 * w.iter().map(|v| v * v).sum::<f64>();
                assert!(
                    (blocks.conditional_nll - want).abs() <= 1e-12 * want.abs().max(1.0),
                    "{name}: joint objective {} against {want}",
                    blocks.conditional_nll
                );
            }
            if *well_conditioned {
                let hessian =
                    mantra_engine::conditional_nll_gradient_hessian(model, subject, &eta, solver)
                        .unwrap()
                        .2;
                let eta_lower = mantra_model::cholesky(&hessian).unwrap();
                let omega_lower = &precomputed.whitening().unwrap().lower;
                let want: f64 = (0..eta.len())
                    .map(|i| math::ln(eta_lower[i][i]) + math::ln(omega_lower[i][i]))
                    .sum();
                assert!(
                    (logdet - want).abs() <= 1e-9 * want.abs().max(1.0),
                    "{name}: Laplace term {logdet} against {want}"
                );
                let (eta_value, _, _, _) =
                    subject_half_logdet_and_gradient_at(model, subject, &eta, &precomputed, solver)
                        .unwrap();
                let prior = precomputed.half_prior_log_determinant().unwrap().0;
                assert!(
                    (logdet - eta_value - prior).abs() <= 1e-9 * want.abs().max(1.0),
                    "{name}: the eta-basis term {eta_value} plus 0.5 ln|Omega| {prior} against {logdet}"
                );
            }

            // First order: a difference of each value over [theta; w]. The step is the one at
            // which the plan that reads `omega` cells, whose Laplace term has the largest third
            // derivative here, is past its truncation error (at `1e-5` it is `5e-6` relative).
            let step = 1e-6;
            let moved = |column: usize, sign: f64| {
                let (mut theta, mut latent) = (theta0.clone(), w.clone());
                if column < n {
                    theta[column] += sign * step;
                } else {
                    latent[column - n] += sign * step;
                }
                at(&theta, &latent)
            };
            let joint_gradient: Vec<f64> = blocks
                .theta_gradient
                .iter()
                .chain(&blocks.eta_gradient)
                .copied()
                .collect();
            let logdet_gradient: Vec<f64> =
                logdet_theta.iter().chain(&logdet_latent).copied().collect();
            let jet = {
                let moved = crate::test_support::model_at_joint_coordinates(model, &theta0);
                let precomputed = OmegaPrecomputedDerivatives::for_omega(&moved).unwrap();
                subject_moving_half_logdet_jet_at(&moved, subject, &w, &precomputed, solver)
                    .unwrap()
            };
            assert!(
                (jet.value - logdet).abs() <= 1e-12 * logdet.abs().max(1.0),
                "{name}: the jet's value"
            );
            let largest = |values: &[f64]| values.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            let (joint_scale, logdet_scale) = (largest(&joint_gradient), largest(&logdet_gradient));
            let mut joint_columns = Vec::new();
            let mut logdet_columns = Vec::new();
            for column in 0..n + k {
                let (plus, minus) = (moved(column, 1.0), moved(column, -1.0));
                let joint_difference =
                    (plus.0.conditional_nll - minus.0.conditional_nll) / (2.0 * step);
                assert!(
                    (joint_gradient[column] - joint_difference).abs() <= 1e-6 * joint_scale,
                    "{name}: joint gradient [{column}] {} against a difference of {joint_difference}",
                    joint_gradient[column]
                );
                let logdet_difference = (plus.1 - minus.1) / (2.0 * step);
                assert!(
                    (logdet_gradient[column] - logdet_difference).abs() <= 1e-6 * logdet_scale,
                    "{name}: Laplace gradient [{column}] {} against a difference of {logdet_difference}",
                    logdet_gradient[column]
                );
                let jet_gradient = if column < n {
                    jet.theta_gradient[column]
                } else {
                    jet.eta_gradient[column - n]
                };
                assert!(
                    (jet_gradient - logdet_gradient[column]).abs() <= 1e-9 * logdet_scale,
                    "{name}: the jet's gradient [{column}]"
                );
                let gradient_of = |point: &(SubjectJointBlocks, f64, Vec<f64>, Vec<f64>)| {
                    (
                        point
                            .0
                            .theta_gradient
                            .iter()
                            .chain(&point.0.eta_gradient)
                            .copied()
                            .collect::<Vec<f64>>(),
                        point
                            .2
                            .iter()
                            .chain(&point.3)
                            .copied()
                            .collect::<Vec<f64>>(),
                    )
                };
                let (plus, minus) = (gradient_of(&plus), gradient_of(&minus));
                joint_columns.push(
                    (0..n + k)
                        .map(|row| (plus.0[row] - minus.0[row]) / (2.0 * step))
                        .collect::<Vec<f64>>(),
                );
                logdet_columns.push(
                    (0..n + k)
                        .map(|row| (plus.1[row] - minus.1[row]) / (2.0 * step))
                        .collect::<Vec<f64>>(),
                );
            }

            // Second order: a difference of each gradient.
            let block = |theta_hessian: &[Vec<f64>],
                         cross: &[Vec<f64>],
                         latent: &[Vec<f64>],
                         row: usize,
                         column: usize| match (row < n, column < n) {
                (true, true) => theta_hessian[row][column],
                (true, false) => cross[row][column - n],
                (false, true) => cross[column][row - n],
                (false, false) => latent[row - n][column - n],
            };
            let mut joint_largest = 1.0_f64;
            let mut logdet_largest = 1.0_f64;
            for row in 0..n + k {
                for column in 0..n + k {
                    joint_largest = joint_largest.max(
                        block(
                            &blocks.theta_hessian,
                            &blocks.cross,
                            &blocks.eta_hessian,
                            row,
                            column,
                        )
                        .abs(),
                    );
                    logdet_largest = logdet_largest.max(
                        block(
                            &jet.theta_hessian,
                            &jet.cross,
                            &jet.eta_hessian,
                            row,
                            column,
                        )
                        .abs(),
                    );
                }
            }
            for row in 0..n + k {
                for column in 0..n + k {
                    let analytic = block(
                        &blocks.theta_hessian,
                        &blocks.cross,
                        &blocks.eta_hessian,
                        row,
                        column,
                    );
                    let difference = joint_columns[column][row];
                    assert!(
                        (analytic - difference).abs() <= 1e-5 * joint_largest,
                        "{name}: joint block [{row}][{column}] {analytic} against a difference of \
                         {difference} (largest {joint_largest:e})"
                    );
                    let analytic = block(
                        &jet.theta_hessian,
                        &jet.cross,
                        &jet.eta_hessian,
                        row,
                        column,
                    );
                    let difference = logdet_columns[column][row];
                    assert!(
                        (analytic - difference).abs() <= 2e-4 * logdet_largest,
                        "{name}: Laplace block [{row}][{column}] {analytic} against a difference of \
                         {difference} (largest {logdet_largest:e})"
                    );
                }
            }
            if name.starts_with("last pivot") {
                largest_blocks.push((joint_largest, logdet_largest));
            }
        }
        // Nothing in either term grows as a pivot collapses.
        let (first, last) = (largest_blocks[0], largest_blocks[largest_blocks.len() - 1]);
        assert!(
            last.0 <= 3.0 * first.0 && last.1 <= 3.0 * first.1,
            "the largest entry of a block grew as the pivot collapsed: {largest_blocks:?}"
        );
    }
}
