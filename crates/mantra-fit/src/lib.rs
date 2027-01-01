//! Natural-gradient fitting on the product manifold: log-positive fixed effects, dense
//! log-Cholesky-chart Omega, and log-positive residual-error scales, jointly optimized every
//! iteration with a block-diagonal metric.

mod acceptance;
pub mod adam;
mod adaptive_closure;
pub mod any_fit;
mod bfgs;
mod block_evaluations;
pub mod block_schedule;
mod capabilities;
mod catalog;
mod chart;
mod chart_box;
pub mod chart_units;
pub mod checkpointing;
mod collapsed_variance;
pub mod composition_stage;
mod conditional_hessian_audit;
mod config;
pub mod conventional_trust_region;
pub mod coordinate_listing;
mod coordinates;
mod derivatives;
mod descent;
pub mod deterministic_calibration;
mod dispatch;
pub mod entry_selection;
mod episode;
pub mod expectation_maximization;
mod finalize;
pub mod first_order;
pub mod fitted_modes;
#[doc(hidden)]
pub mod fixed_point;
mod frem_cells;
mod frem_metric;
#[doc(hidden)]
pub mod geometric_uncertainty;
#[doc(hidden)]
pub mod geometric_uncertainty_group;
pub mod geometric_uncertainty_group_chain;
#[doc(hidden)]
pub mod geometric_uncertainty_group_occasion;
#[doc(hidden)]
pub mod geometric_uncertainty_occasion;
pub mod global_search;
#[doc(hidden)]
pub mod group_chain_fit;
pub mod group_chain_uncertainty;
pub mod group_fit;
pub mod group_lasso;
pub mod group_occasion_fit;
pub mod group_occasion_uncertainty;
pub mod group_uncertainty;
mod held_zero_form;
pub mod importance;
pub mod importance_em;
#[doc(hidden)]
pub mod intrinsic_hessian;
pub mod iterative_two_stage;
mod joint_pass;
#[doc(hidden)]
pub mod joint_simultaneous;
mod joint_structured;
mod line_search;
mod marginal_approximation;
mod metric_assembly;
mod metric_blocks;
pub mod no_estimated_coordinate;
pub mod observation_limits;
pub mod ode_solver;
mod structured_two_start;
mod two_start;
pub mod variational;
pub use no_estimated_coordinate::{estimated_coordinate_names, estimates_no_coordinate};
pub mod metric_spectrum;
pub mod model_events_support;
pub mod nonparametric;
pub mod objective_line_search;
pub mod objective_trace;
pub mod occasion_fit;
pub mod occasion_uncertainty;
pub mod pareto;
pub mod pipeline;
pub mod population_prior;
pub mod posterior_sampling;
mod rbfgs;
mod relation_rows;
mod result;
mod rtr;
pub mod rtr_core;
mod run_context;
pub mod saem;
pub use run_context::{asks_population_size, validate_population_size};
pub mod saddle_audit;
mod segmented_count_face;
pub mod segmented_fit;
mod simulate_occasion_uncertainty;
mod simulate_uncertainty;
pub mod sir;
pub mod uncertainty_ensemble;
pub use uncertainty_ensemble::{
    joint_chart_coordinates, parameter_draws_from_any_uncertainty_report, DrawWeights,
    EnsembleMember, EnsembleProvenance, StatisticalTarget, UncertaintyEnsemble, UncertaintySource,
};
pub mod stage;
mod stopping_policy;
mod structured_line_search;
mod trust_region;
pub mod uncertainty;
mod uncertainty_pipeline;

pub use any_fit::{
    estimate_uncertainty_for, fit_any, fit_resolved, record_uncertainty_for, AnyFitConfig,
    AnyFitResult, AnyUncertaintyRequest, LatentStructure, LatentStructureSettings, OccasionLogdet,
};
pub use bfgs::{fit_bfgs, fit_lbfgs};
pub use catalog::{
    AutoGradientBackend, ObjectiveSupport, OptimizerAlias, OptimizerFamily, OptimizerKind,
    OptimizerSpec, OptimizerStatus,
};
pub(crate) use coordinates::{CoordinateLayout, JointCoordinates, ParameterBlockKind};
pub use first_order::{
    fit_first_order_gaussian, FirstOrderFitResult, FirstOrderStop, FisherRaoStepControl,
    FisherRaoTrustRegionPolicy, PopulationObjective, PopulationObjectiveChoice,
};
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
pub use importance::{
    evaluate_importance_sampling, ImportanceClassEstimate, ImportanceDiagnosticsRequest,
    ImportanceDiagnosticsSummary, ImportanceEvaluationResult, ImportanceSamplingPolicy,
    ImportanceSubject, ImportanceSubjectDiagnostics, ProbeOutcome, ProbeSummary, TailProbe,
    IMPORTANCE_SAMPLING_OBJECTIVE,
};
pub use importance_em::{
    fit_importance_em, AscentRule, ConditionalMaximizationMethod, ImportanceEmAscent,
    ImportanceEmFitResult, ImportanceEmIteration, ImportanceEmPolicy, ImportanceEmStop,
    ProposalPolicy, IMPORTANCE_EM_OBJECTIVE,
};
pub use intrinsic_hessian::fit_rtr_intrinsic_experimental;
pub use iterative_two_stage::{
    fit_iterative_two_stage, FailedSubjectPolicy, IterativeTwoStageFitResult,
    IterativeTwoStagePolicy, IterativeTwoStageStop, ITERATIVE_TWO_STAGE_OBJECTIVE,
};
pub use mantra_information::block_evaluations::{BlockEvaluationReport, EvaluatedBlock};
pub use metric_spectrum::{
    spectrum_without_ridge, EigenvalueSign, MetricOutcome, MetricSpectrum, SpectralDirection,
    SpectrumUnit,
};
pub use nonparametric::{
    fit_support_distribution, SupportDistributionPolicy, SupportDistributionResult,
    DISCRETE_MIXING_OBJECTIVE, SUPPORT_DISTRIBUTION_SCHEMA,
};
pub use occasion_uncertainty::{
    estimate_occasion_parameter_uncertainty, OccasionFitQualification, OccasionParameterSummary,
    OccasionParameterUncertaintyReport, OccasionParameterUncertaintyRequest,
    OccasionUncertaintyProvenance, OccasionUncertaintyQualification,
    OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA, OCCASION_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA,
};
pub use posterior_sampling::{
    fit_posterior_sampling, PosteriorSampleResult, PosteriorSamplingPolicy,
    POSTERIOR_SAMPLING_OBJECTIVE,
};
pub use rbfgs::fit_rbfgs;
pub use rtr::fit_rtr;
#[doc(hidden)]
pub use rtr::fit_rtr_block_diagonal_masked_experimental;
pub use saem::{
    fit_saem, SaemAnnealing, SaemChainSummary, SaemFitResult, SaemIteration, SaemPhase, SaemPolicy,
    SaemStationarity, SaemStop, SAEM_OBJECTIVE,
};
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
    estimate_occasion_sir_uncertainty, estimate_sir_uncertainty, estimate_sir_uncertainty_for,
    AnySirReport, AnySirUncertainty, OccasionSirReport, SirAdaptation, SirCandidate,
    SirCandidateCounts, SirCandidateDisposition, SirColdBlock, SirFailedEvaluations,
    SirFirstProposalPolicy, SirIteration, SirMeasure, SirModeSearchStart, SirModeStarts,
    SirProposalSource, SirProposalWidthPolicy, SirReport, SirRequest, SirResampling,
    SirScreeningAttempt, SirStage, SirStopping, SirTypeInflation,
    DEFAULT_SIR_MAXIMUM_FAILURE_FRACTION, SIR_REPORT_SCHEMA, SIR_REQUEST_SCHEMA,
};
pub use uncertainty::{
    check_uncertainty_request_before_fit, compile_fitted_plan, compile_with_held,
    estimate_parameter_uncertainty, fitted_output_trace, record_parameter_uncertainty,
    DofvQualification, DofvQualificationPolicy, DrawConstruction, DrawCounts, DrawQualification,
    FitQualification, MatrixSummary, MetricOperator, MetricRegularizationPolicy, ParameterChart,
    ParameterSummary, ParameterUncertaintyReport, ParameterUncertaintyRequest, QuantileValue,
    ScaleSummary, UncertaintyDraw, UncertaintyDrawRequest, UncertaintyProvenance,
    UncertaintyProvider, UncertaintyQualification, PARAMETER_UNCERTAINTY_REPORT_SCHEMA,
    PARAMETER_UNCERTAINTY_REQUEST_SCHEMA,
};
pub use variational::{
    fit_variational, Amortization, AmortizedEncoder, PosteriorFamily, SubjectPosterior,
    VariationalFitResult, VariationalIteration, VariationalPolicy, VariationalSchedule,
    VariationalStop,
};

pub(crate) use acceptance::*;
pub(crate) use capabilities::*;
pub(crate) use chart::*;
pub use conditional_hessian_audit::{
    BlockFinding, BlockKind, ConditionalHessianAudit, DirectionComponent, FlaggedBlock,
    NotAuditedReason, UnauditedBlock, PRIOR_WHITENED_EIGENVALUE_FLAG_BELOW,
};
pub use config::COVARIANCE_PIVOT_FLOOR;
pub use config::{
    fixed_effect_metric_is_degenerate, fixed_effect_metric_rank_diagnostic, validate_fit_request,
    FitConfig, FixedEffectMetric, FixedEffectMetricRankDiagnostic, LatentCoordinates,
    AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR,
};
pub use conventional_trust_region::{
    declared_bound_diagnostics, resolve_geometry, BoundSide, ConventionalTrustRegion,
    CoordinateScale, StepGeometry, TrustRegionStep, AT_DECLARED_BOUND_WITHIN,
    CONVENTIONAL_TRUST_REGION_SCHEMA,
};
pub(crate) use derivatives::*;
pub(crate) use descent::*;
pub use descent::{fit_euclidean, fit_fisher, fit_natural_gradient};
pub use dispatch::{fit_with_optimizer, resolve_gradient_backend, PATHWAY_OVERLAP_DRAWS};
pub use episode::EpisodeStop;
pub(crate) use finalize::*;
pub use joint_pass::resolve_joint_pass;
pub(crate) use metric_blocks::*;
pub use metric_blocks::{
    expected_information_metric_is_degenerate, MONTE_CARLO_METRIC_SAMPLES, MONTE_CARLO_METRIC_SEED,
};
pub(crate) use result::*;
pub use result::{FitIteration, FitResult, GradientRealization, IterationRejectionReason, LaneUse};
pub use saddle_audit::{
    CurvatureClassification, SaddleAudit, SaddleAuditReport, SaddleAuditRequest, SaddleMetric,
    SaddleOutcome, SaddlePolicy,
};
pub use stopping_policy::{
    PlateauObjective, PlateauStepGate, StoppingPolicy, DEFAULT_ACCEPTANCE_RATIO,
    DEFAULT_PLATEAU_STEP_GATE, DEFAULT_RADIUS_MAX, DEFAULT_RADIUS_MIN,
};

#[cfg(test)]
mod tests;
