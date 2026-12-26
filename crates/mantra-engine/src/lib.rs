use mantra_types::math;
pub mod agq;
pub mod expected_curvature;
pub mod factored_joint;
pub use agq::{
    evaluate_population_with_approximation,
    evaluate_population_with_approximation_and_mixture_cache, reject_adaptive_quadrature_scope,
    SubjectQuadrature,
};
pub mod block_elimination;
mod carrier;
pub mod chain_diagnostics;
pub mod clocks;
pub mod composed_latent_treatment;
pub mod composite_score;
pub mod conditional_sampler;
pub mod contracted_adjoint;
pub mod covariates;
pub mod derived_metrics;
pub mod diagnostics;
pub mod distribution_sampler;
mod dose_events;
pub mod dose_route;
pub mod eval_counts;
#[cfg(test)]
#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;
pub mod frem;
mod log_space;
pub mod prepared;
mod processed;
#[cfg(test)]
mod step_test_support;
mod switch_jumps;
pub use dose_events::EventScopedValues;
pub use explicit_flat::lane_drive_statistics;
mod bolus_only_lanes;
pub mod dense;
mod explicit_flat;
mod first_order_lanes;
mod generic_ode_exponential;
pub mod group_chain_execution;
pub mod group_diagnostics;
pub mod group_execution;
pub mod group_membership;
pub mod group_occasion_execution;
pub mod group_occasion_population;
mod held_zero_eta;
pub mod imm;
pub mod importance_sampling;
mod initial_state;
pub mod iov_lumped;
#[cfg(test)]
mod iov_test_support;
pub mod kernel_program;
mod kernel_steps;
pub mod lane_passes;
pub(crate) mod lane_seats;
pub(crate) mod latent_prior;
pub mod linearized_kappa;
mod mammillary;
mod mammillary_exponential;
mod mammillary_lanes;
pub mod matrix_exponential;
mod matrix_exponential_lanes;
mod michaelis_menten;
pub mod mixture_classification;
pub mod model_events;
pub(crate) mod model_events_detect;
pub mod moved_pass;
pub mod objective_decomposition;
pub mod observation_law;
pub mod observed_lag;
pub mod occasion_diagnostics;
pub mod occasion_execution;
pub mod occasion_higher_order;
mod occasion_kernel_loops;
pub mod occasion_population;
pub mod occasions;
pub mod ode;
pub mod ode_batch;
mod one_compartment_lanes;
pub mod ordered_time;
pub mod output_trace;
#[cfg(test)]
mod posterior_variance;
pub mod prior_whitened_curvature;
pub mod prior_whitening;
mod record_data;
pub mod record_values;
pub mod residual_term;
pub mod rng;
mod rodas4;
mod rodas4_jet;
mod rodas4_jet_primal;
mod rodas4_jet_sparse;
pub mod sde_kalman;
pub mod sde_simulation;
mod second_order_pass;
pub mod segmentation;
mod shared_block_solver;
pub mod shrink_to_prior_mean;
pub mod simulate;
pub mod simulation_draws;
pub mod sobol;
pub mod spatial_refinement;
mod staged_absorption;
pub mod step_trace;
pub mod structural_marginalization;
pub mod summary_statistics;
pub mod support_likelihood;
pub mod telemetry;
pub mod time_grid;
mod time_to_event;
mod transit_absorption;
mod tsit45_jet;
pub mod unit_boundary;
pub mod value_batch;
pub mod variability;
pub mod virtual_population;
mod zero_order_elimination;
pub mod zero_variance;

pub use matrix_exponential::{
    matrix_exp, matrix_exp_sens, LinearCompartmentalSystem, TransferMatrix,
};

pub use diagnostics::{
    compute_population_diagnostics, compute_population_diagnostics_for_group_block,
    compute_population_diagnostics_for_group_occasion_block,
    compute_population_diagnostics_for_occasion_block, DiagnosticsConfig, DiagnosticsProvenance,
    EpsilonShrinkage, EtaShrinkage, PopulationDiagnostics, ResidualRecord, SubjectDiagnostic,
    SubjectIndividualParameter, DIAGNOSTICS_REPORT_SCHEMA,
};
pub use group_diagnostics::{
    GeometryFirstGroupKappaShrinkage, GroupDiagnosticsRequest, GroupInformativeness,
    GroupKappaShrinkage, GroupKappaShrinkageCandidate, GroupModeInput,
    GroupOccasionDiagnosticsRequest, GroupPopulationDiagnostics, GroupShrinkageEntry,
    GroupSubjectKappaDiagnostic, PerGroupKappaShrinkage, PooledGroupKappaShrinkage,
    PosteriorVarianceGroupKappaShrinkage, StratifiedGroupKappaShrinkage,
    StratumCell as GroupStratumCell, GROUP_DIAGNOSTICS_REQUEST_SCHEMA,
    GROUP_OCCASION_DIAGNOSTICS_REQUEST_SCHEMA,
};
pub use occasion_diagnostics::{
    compute_occasion_population_diagnostics, compute_occasion_population_diagnostics_with_shape,
    GeometryFirstKappaShrinkage, KappaIndexBucket, KappaShapeDiagnostic, KappaShrinkage,
    KappaShrinkageCandidate, OccasionDiagnosticsRequest, OccasionPopulationDiagnostics,
    OccasionSubjectKappaDiagnostic, PerIndexKappaShrinkage, PooledKappaShrinkage,
    PosteriorVarianceKappaShrinkage, ProvenanceSummary, StratifiedKappaShrinkage, StratumCell,
    SubjectTransformedKappa, OCCASION_DIAGNOSTICS_REQUEST_SCHEMA,
};
pub use rng::{derive_stream_seed, KeyedRng};
pub use simulate::{
    sample_eta, sample_observation_noise, simulate_population_occasion_aware_stochastic,
    simulate_population_occasion_aware_stochastic_with_replicate_models,
    simulate_population_stochastic, simulate_population_stochastic_drawn,
    simulate_population_stochastic_with_replicate_draws,
    simulate_population_stochastic_with_replicate_models,
    simulate_subject_occasion_aware_stochastic, simulate_subject_stochastic,
    simulate_subject_stochastic_drawn, OccasionAwareSimulatedSubject, SimulatedRecord,
    SimulationConfig, SimulationErrorKind, SimulationFailure, SimulationProvenance,
    SimulationReport, SIMULATION_REPORT_SCHEMA,
};
pub use variability::{
    compute_iov_variance_decomposition, compute_parameter_variability, evaluate_shash_diagnostics,
    GaussHermiteRule, IovVarianceDecomposition, ParameterVariabilityDiagnostic, ShashDecisionTest,
    ShashEbeDiagnostic, ShashOptimizationStatus, VariabilityProvenance,
};

pub mod custom_likelihood;
mod hidden_markov;
pub mod hidden_markov_decoding;
mod hidden_markov_generator;
mod higher_order_likelihood;
mod likelihood_derivatives;
pub use likelihood_derivatives::variance_joint_derivatives;
mod state_likelihood;

use carrier::{CarrierChoice, SecondOrderCarrier, SecondOrderPrediction};
pub(crate) use kernel_steps::{one_compartment::OneCompartmentRates, one_minus_exp_neg_over};
use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_model::residual_law::{gaussian_term_of_value, GaussianLaw};
use mantra_model::{
    cholesky, CompiledComponent, CompiledResidualEffectBinding, DualNumber, EtaOptimizerMode,
    ExecutableModelPlan, ForwardValue, GenericOdeSolverPolicy, Grading, GradingPolicy,
    HigherOrderDual, PopulationMixture, ResidualEffectLevel, ResidualError, RuntimePolicy,
    UnidentifiableEtaPolicy,
};
use mantra_types::{MantraError, Result, SemanticId, SubjectId};
use schemars::JsonSchema;
use second_order_pass::SecondOrderSeeding;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

/// The distinct states a record can be in. `aggregate` (issue #206) is a record that summarizes
/// an underlying sample rather than being one observation of it; it is its own state, not a
/// flavour of `observed`, because what scores it, what a residual means for it and what simulating
/// it requires all differ — every exhaustive match here has to decide, rather than inheriting the
/// individual-observation answer by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PredictionRecordState {
    Observed,
    Censored,
    Aggregate,
    Missing,
    Excluded,
}

fn is_first_endpoint(endpoint: &usize) -> bool {
    *endpoint == 0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Prediction {
    pub subject: SubjectId,
    pub time: f64,
    pub source_row: usize,
    /// Index into `ExecutableModelPlan::endpoints` of the endpoint this record was observed on
    /// (issue #46); selects the record's readout and error model. Omitted from serialized output
    /// when 0, so every single-endpoint report is byte-for-byte what it was before endpoints existed;
    /// the CLI labels multi-endpoint rows with the endpoint id instead.
    #[serde(default, skip_serializing_if = "is_first_endpoint")]
    pub endpoint: usize,
    pub prediction: f64,
    pub record_state: PredictionRecordState,
    pub observation: Option<f64>,
    /// Lower censoring limit (`y > lloq` for interval, `y < lloq` for left censoring).
    pub lloq: Option<f64>,
    /// Upper censoring limit (`y > uloq` for right censoring, `y < uloq` for interval). Together
    /// with `lloq` it fixes the censoring direction; see [`Prediction::censoring`]. Omitted when
    /// absent so every report without right/interval censoring is byte-for-byte what it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uloq: Option<f64>,
    pub exclusion_reason: Option<String>,
    /// The previous observed value of this record's subject and endpoint and the time since it
    /// (issue #82, stage 6); see [`observed_lag`]. Populated only for a plan whose likelihood reads
    /// a lag leaf, so every other report is byte-for-byte what it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lag: Option<mantra_types::ObservedLag>,
    /// The declared summary statistics an aggregate record reports (issue #206); see
    /// [`summary_statistics`]. A statistic the record declared missing is absent from the map, so
    /// a `summary`/`has_summary` leaf pair behaves exactly like `lag`/`has_lag`. Populated only
    /// for a plan whose likelihood reads a summary leaf, so every other report is byte-for-byte
    /// what it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<BTreeMap<SemanticId, f64>>,
    /// The record's anchored-clock slots (issue #303): each clock's selected anchor time and
    /// definedness at this record, by synthetic id; see [`clocks::SubjectClocks::at_record`].
    /// Populated only for a plan whose endpoints read a clock, so every other report is
    /// byte-for-byte what it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clocks: Option<BTreeMap<SemanticId, f64>>,
    /// The declared record values this record carries as numbers (issue #329); see
    /// [`record_values`]. A value the record declared missing is absent, so a
    /// `record_value`/`has_record_value` pair behaves like `summary`/`has_summary`. Populated
    /// only for a plan whose likelihood reads one, so every other report is byte-for-byte what
    /// it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_values: Option<BTreeMap<SemanticId, f64>>,
    /// The amounts at this record of the compartments the endpoint's likelihood reads through a
    /// `state` leaf (issue #197), by compartment id. Populated only for such an endpoint, so every
    /// other report is byte-for-byte what it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<RecordState>,
}

/// The state a record's likelihood reads (issue #197): the amounts of the compartments its
/// `state` leaves name, by id, and, on a derivative pass, the same amounts as that pass carried
/// them, so a likelihood's derivative chains through the state as it does through the
/// prediction. Only the amounts are written out; the carrier is never serialized.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RecordState {
    pub values: BTreeMap<SemanticId, f64>,
    pub carried: CarriedState,
}

/// The read amounts in a derivative pass's own carrier, in the order of the endpoint's
/// `state_reads` (issue #197).
#[derive(Debug, Clone, PartialEq, Default)]
pub enum CarriedState {
    /// A value pass, or a record whose pass carries no derivative of the state.
    #[default]
    None,
    First(Vec<mantra_model::ForwardValue>),
    Second(Vec<mantra_model::SecondOrderDual>),
    Higher(Vec<mantra_model::HigherOrderDual>),
}

impl CarriedState {
    /// The read amounts in a pass's carrier `T`: one of the three this enum names, or `None` for
    /// any other (a fixed-width or lowered carrier), whose derivative sites then refuse by name.
    pub(crate) fn of<T: 'static>(values: Vec<T>) -> Self {
        let any: Box<dyn std::any::Any> = Box::new(values);
        let any = match any.downcast::<Vec<mantra_model::ForwardValue>>() {
            Ok(values) => return Self::First(*values),
            Err(any) => any,
        };
        let any = match any.downcast::<Vec<mantra_model::SecondOrderDual>>() {
            Ok(values) => return Self::Second(*values),
            Err(any) => any,
        };
        let any = match any.downcast::<Vec<mantra_model::HigherOrderDual>>() {
            Ok(values) => return Self::Higher(*values),
            Err(any) => any,
        };
        // A second-order pass on a fixed-width carrier (one of the instantiated widths) is
        // raised to the dynamic one here, as its predictions are when the pass returns.
        macro_rules! raised {
            ($any:expr; $($n:literal),*) => {{
                let any = $any;
                $(
                    let any = match any.downcast::<Vec<mantra_model::SecondOrderFixed<$n>>>() {
                        Ok(values) => {
                            return Self::Second(
                                values
                                    .into_iter()
                                    .map(carrier::SecondOrderCarrier::raise)
                                    .collect(),
                            )
                        }
                        Err(any) => any,
                    };
                )*
                drop(any);
                Self::None
            }};
        }
        raised!(any; 1, 2, 3, 4, 5, 6, 7, 8, 9)
    }
}

impl Serialize for RecordState {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.values.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for RecordState {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        Ok(Self {
            values: BTreeMap::deserialize(deserializer)?,
            carried: CarriedState::None,
        })
    }
}

impl JsonSchema for RecordState {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "RecordState".into()
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        <BTreeMap<SemanticId, f64>>::json_schema(generator)
    }
}

impl Prediction {
    /// The censoring limits this record carries; their presence fixes the direction.
    pub fn censoring(&self) -> mantra_types::CensoringLimits {
        mantra_types::CensoringLimits::new(self.lloq, self.uloq)
    }

    /// This record's data as a likelihood evaluation context: its observation, censoring limits,
    /// observed lag (issue #82, stage 6) and declared summary statistics (issue #206).
    pub fn likelihood_record(&self) -> mantra_model::LikelihoodRecord<'_> {
        mantra_model::LikelihoodRecord::new(self.observation, self.censoring())
            .with_lag(self.lag)
            .with_summary(self.summary.as_ref())
            .with_time(Some(self.time))
            .with_clocks(self.clocks.as_ref())
            .with_state(self.state.as_ref().map(|state| &state.values))
            .with_record_values(self.record_values.as_ref())
    }

    /// This record's Fisher (expected) weight under `residual`. Goes through
    /// [`ResidualError::fisher_weight_for_record`] rather than the prediction-only
    /// `fisher_weight`, because an aggregate record's weight reads its own sample size.
    ///
    /// A record whose residual variance is zero has no Fisher weight, and is refused by name
    /// (issue #312), never weighted against a floor.
    pub fn fisher_weight(&self, residual: &ResidualError) -> Result<f64> {
        zero_variance::require_positive_variance(self, residual)?;
        residual.try_fisher_weight_for_record(self.prediction, &self.likelihood_record())
    }

    /// This record's data beyond its observation (lag, summary statistics, time and clocks;
    /// issue #303), owned, for a consumer that keeps it beside the prediction.
    pub fn record_data(&self) -> mantra_model::RecordData {
        mantra_model::RecordData {
            lag: self.lag,
            summary: self.summary.clone(),
            time: Some(self.time),
            clocks: self.clocks.clone(),
            state: self.state.as_ref().map(|state| state.values.clone()),
            record_values: self.record_values.clone(),
        }
    }
}

/// The left (BLQ) limit of a record scored by a built-in Gaussian likelihood. Those likelihoods
/// implement only the lower-tail contribution, so a right- or interval-censored record is an
/// explicit error rather than being skipped or scored as something else.
pub(crate) fn gaussian_censoring_limit(prediction: &Prediction) -> Result<Option<f64>> {
    match prediction.censoring().direction() {
        None | Some(mantra_types::CensoringDirection::Left) => Ok(prediction.lloq),
        Some(direction) => Err(MantraError::Unsupported(format!(
            "the built-in Gaussian likelihoods support only left (BLQ) censoring, but subject {} \
source row {} is {}-censored; use the `distribution` likelihood family `normal`, which supports \
left, right and interval censoring",
            prediction.subject.0,
            prediction.source_row,
            direction.as_str()
        ))),
    }
}

/// Rejects an aggregate (summary-statistic) record that `residual` cannot score (issue #206).
///
/// An aggregate record's reported value summarizes an underlying sample; scoring it with a
/// per-observation likelihood would read it as though it were one draw from that sample, which is
/// wrong by a factor of the sample size and silently so. Every scoring entry point calls this
/// before dispatching, the same way [`gaussian_censoring_limit`] rejects a censoring direction a
/// built-in Gaussian family cannot express.
pub(crate) fn require_scorable_record(
    prediction: &Prediction,
    residual: &ResidualError,
) -> Result<()> {
    let aggregate_record = prediction.record_state == PredictionRecordState::Aggregate;
    let aggregate_likelihood = residual.scores_aggregate_records();
    if aggregate_record == aggregate_likelihood {
        // A time_to_event record sits at its event or censoring time (issue #387).
        if let ResidualError::Custom(custom) = residual {
            if custom.family == mantra_model::LikelihoodFamily::TimeToEvent {
                time_to_event::check_record(prediction)?;
            }
        }
        // Issue #312: a record at zero residual variance has no density to score; refused by name
        // here, the gate every per-record scoring path passes, never read against a floor.
        return zero_variance::require_positive_variance(prediction, residual);
    }
    if aggregate_record {
        return Err(MantraError::Unsupported(format!(
            "subject {} source row {} is an aggregate (summary-statistic) record, which only an \
aggregate likelihood can score; scoring it with a per-observation likelihood would read a summary \
of {} underlying observations as though it were one of them",
            prediction.subject.0,
            prediction.source_row,
            prediction
                .summary
                .as_ref()
                .and_then(|summary| summary.iter().find(|(id, _)| id.0 == "n"))
                .map_or_else(|| "its".to_string(), |(_, n)| format!("{n}")),
        )));
    }
    // The converse, and just as wrong: an aggregate likelihood reads statistics an ordinary
    // observation does not report, so it would either fail on a missing leaf or -- worse, once a
    // model guards its reads -- score a single observation as though it summarized a sample.
    Err(MantraError::Unsupported(format!(
        "subject {} source row {} is an ordinary {} record on an endpoint whose likelihood scores \
aggregate (summary-statistic) records; an aggregate endpoint's records declare the summary \
statistics it reads, so record it as an `aggregate_observation`",
        prediction.subject.0,
        prediction.source_row,
        match prediction.record_state {
            PredictionRecordState::Censored => "censored",
            PredictionRecordState::Observed => "observed",
            PredictionRecordState::Aggregate => "aggregate",
            PredictionRecordState::Missing => "missing",
            PredictionRecordState::Excluded => "excluded",
        },
    )))
}

/// A prediction and its exact forward sensitivities in the compiled plan's coordinate orders.
/// `fixed_log_derivatives` follows `ExecutableModelPlan::fixed_parameter_ids`; eta derivatives
/// follow `ExecutableModelPlan::eta_ids`.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionSensitivity {
    pub prediction: Prediction,
    pub fixed_log_derivatives: Vec<f64>,
    pub eta_derivatives: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PopulationStatus {
    /// All subjects evaluated and their conditional modes converged.
    Converged,
    /// All subjects evaluated, but at least one subject's conditional mode did not converge within tolerance.
    Unconverged,
    /// Some subjects evaluated successfully, but at least one subject failed numerical evaluation and was accepted/bypassed.
    PartialSuccess,
    /// The population evaluation failed completely (all subjects failed, or the population model itself could not be evaluated).
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationStage {
    IdentifiabilityCheck,
    ConditionalModeSearch,
    FinalHessian,
    LaplaceLogDeterminant,
    Predictions,
    /// One node of an adaptive Gauss-Hermite grid (issue #252). The failure's `partial_state`
    /// carries the node's ordinal in `iteration` and its random-effect coordinates in `eta`.
    QuadratureNode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SubjectErrorKind {
    UnidentifiableRandomEffect,
    NonPositiveDefiniteHessian,
    NumericalDivergence,
    LineSearchFailed,
    CurvatureSolveFailed,
    PredictionFailed,
    /// The `generic_ode` ODE solver itself failed (issue #137 phase 3) — distinct from
    /// `NumericalDivergence`, which covers the *outer* conditional-mode Newton search diverging.
    /// `kind` carries the specific diffsol-sourced (or MANTRA step-budget) failure family; see
    /// [`mantra_types::OdeSolverFailureKind`].
    OdeSolverFailure(mantra_types::OdeSolverFailureKind),
    /// A scored record's residual variance is zero where the subject was evaluated (issue #312),
    /// such as a proportional error at a zero prediction; the message names every such row.
    ZeroResidualVariance,
    Unsupported,
    Other,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectPartialState {
    pub iteration: usize,
    pub eta: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_norm: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectFailure {
    pub subject: SubjectId,
    pub stage: EvaluationStage,
    pub error_kind: SubjectErrorKind,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_state: Option<SubjectPartialState>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectEvaluation {
    pub subject: SubjectId,
    pub eta: Vec<f64>,
    pub conditional_nll: f64,
    /// This subject's term of the population objective under the evaluation's declared marginal
    /// approximation. It is the Laplace term `Q(eta_hat) + 1/2 ln|H| - q/2 ln 2 pi` unless
    /// `quadrature` is present, in which case it is the adaptive Gauss-Hermite marginal (issue
    /// #252; the same convention a `population_mixture` evaluation uses for its marginal) and the
    /// one-node Laplace term is `quadrature.laplace_nll`. The field name is historical: read
    /// `PopulationEvaluation::objective_name` / `marginal_approximation` for what it is.
    pub laplace_nll: f64,
    pub hessian_log_determinant: f64,
    pub iterations: usize,
    pub converged: bool,
    /// `converged` is `true`, but because the conditional-mode search reached the objective's
    /// numerical resolution (a `generic_ode` solve at its tolerance, or any kernel's rounding
    /// error when `eta_tolerance` is set below what the gradient itself resolves) with the
    /// gradient norm still above `eta_tolerance` — never silently merged with a
    /// gradient-tolerance convergence (issues #253, #273).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stopped_at_noise_floor: bool,
    pub gradient_norm: f64,
    pub predictions: Vec<Prediction>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identified_dimensions: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clamped_etas: Vec<String>,
    /// Present only when `model.population_mixture` is declared (issue #175): the full per-class
    /// breakdown behind the fields above, which report the marginalized/MAP-class summary — see
    /// `SubjectMixtureEvaluation`'s own doc comment for exactly what the outer fields mean in that
    /// case.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture: Option<SubjectMixtureEvaluation>,
    /// Present only for an adaptive Gauss-Hermite evaluation (issue #252): the grid byproducts
    /// behind `laplace_nll`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quadrature: Option<agq::SubjectQuadrature>,
    /// Present only for a `LaplaceExpectedCurvatureContinuous` evaluation (issue #222): `ln|H_E|`,
    /// the expected-information curvature behind `laplace_nll`. `hessian_log_determinant` stays
    /// the exact conditional Hessian's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_curvature_log_determinant: Option<f64>,
    /// `eta` in the basis where Omega is the identity, `z` with `eta = L z`, as the search left
    /// it (issue #278). Not part of the report: it is for the consumers that differentiate at the
    /// mode, which work in that basis. They used to recover it as `L^-1 eta`, and a latent vector
    /// cannot hold it: along a direction whose pivot `p` is small the mode is `z = O(p)`, its
    /// latent image is rounding next to the other components of `eta`, and `L^-1 eta` returns it
    /// to `eps |eta| / p`, which the prior's derivatives then divide by `p` again (the Omega
    /// gradient of the Laplace closure was off by `1.6e-3` at a pivot of `1e-8` and by `4e5` at
    /// `1e-12`, on a gradient of order 500). `None` where the search did not run over every eta
    /// in that basis (held-zero effects, `ShrinkToPriorMean`, a mixture's marginal summary) and
    /// after a round trip through the wire.
    #[serde(skip)]
    #[schemars(skip)]
    pub eta_whitened: Option<Vec<f64>>,
    /// `W^-1`, the inverse of the whitened conditional Hessian `W = I + L^T A L` at the mode, in
    /// the basis of [`Self::eta_whitened`] (issue #307): the conditional covariance of `z` under the
    /// Gaussian approximation at the mode, from the Cholesky factor the Laplace term was read from,
    /// by triangular solves. Present only where the policy asks for it
    /// (`RuntimePolicy::retain_conditional_covariance`) and `eta_whitened` is present; never part of
    /// the report.
    #[serde(skip)]
    #[schemars(skip)]
    pub conditional_covariance_whitened: Option<Vec<Vec<f64>>>,
    /// The observation term's eta gradient at `eta`, where the conditional-mode search converged
    /// there on its gradient test, with the parameter values it was computed under (issue
    /// #434): what a later search from `eta` under the same values reads at its first test,
    /// which [`warm_start_converged`] takes without a pass. Never part of the report, and never
    /// part of what the evaluation says: two evaluations compare equal whatever it holds.
    #[serde(skip)]
    #[schemars(skip)]
    pub mode_observation_gradient: ModeRecord,
    /// On a FREM plan (issue #212), the part of `laplace_nll` that does not depend on the
    /// response data: the observed covariates' marginal density `-ln phi(z_O; mu_O, Omega_OO)`
    /// minus the transform's log-Jacobian in recorded units. `laplace_nll` minus it is the
    /// subject's response objective given its observed covariates. Absent for every other plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariate_density_nll: Option<f64>,
    /// `laplace_nll` decomposed into each endpoint's conditional data term at this subject's
    /// joint mode and the shared terms (issue #225). Always present on a new evaluation; absent
    /// on one written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_decomposition:
        Option<Box<objective_decomposition::SubjectObjectiveDecomposition>>,
}

/// A subject's evaluation under a `population_mixture` (issue #175): every declared class's own
/// full `SubjectEvaluation` (that class's `eta`/`conditional_nll`/`laplace_nll`/etc., exactly as
/// if the class's overrides were the whole model), its mixing weight, and its posterior
/// probability `P(k | y_i) = w_k * exp(-laplace_nll_ik) / sum_j w_j * exp(-laplace_nll_ij)`.
///
/// The *outer* `SubjectEvaluation`'s `laplace_nll` is the true marginal
/// `-logsumexp_k(ln w_k - laplace_nll_ik)` — the only field every consumer summing across
/// subjects for a population objective *value* (e.g. `Rtr`'s trust-region acceptance test) needs
/// to be correct; `conditional_nll`, `eta`, `hessian_log_determinant`, `gradient_norm`, and
/// `predictions` are the MAP class's own values (posterior-highest `k`), a reasonable single-point
/// summary for reporting/diagnostics but not a further marginal quantity of their own.
/// `converged` is true only when every class's own conditional-mode search converged — the
/// marginal is not trustworthy otherwise.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectMixtureEvaluation {
    pub classes: Vec<SubjectMixtureClassEvaluation>,
    /// The class with the highest posterior probability — the outer `SubjectEvaluation`'s
    /// `eta`/`conditional_nll`/etc. are exactly this class's own.
    pub map_class: SemanticId,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectMixtureClassEvaluation {
    pub class: SemanticId,
    /// This class's mixing weight `w_k` — `MixtureWeights::Fixed`'s own value, or
    /// `MixtureWeights::Fit`'s current `initial` (issue #175: no fitter has adjusted it yet).
    pub weight: f64,
    /// The posterior probability `P(k | y_i)` this subject belongs to this class, given the
    /// data — the paper's (Krzyzanski 2026) Fig. 5 classification quantity.
    pub posterior_probability: f64,
    pub evaluation: SubjectEvaluation,
    /// `L_i - L_ik`, the subject's marginal term minus this class's own (issue #225): exactly
    /// `-ln w_k + ln P(k | y_i)`, so for every class `L_i = L_ik + mixture_marginalization_nll`.
    /// Absent on an evaluation written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture_marginalization_nll: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationEvaluation {
    pub objective_name: String,
    pub status: PopulationStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    pub total_subjects: usize,
    pub evaluated_subjects: usize,
    pub failed_subjects: usize,
    pub subjects: Vec<SubjectEvaluation>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<SubjectFailure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_failure: Option<String>,
    /// Present only when the objective is not the default `LaplaceContinuous` (issue #252): the
    /// full declaration of the marginal approximation behind `objective`, including failed
    /// subjects. A number from a multi-node grid is never reported without it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marginal_approximation: Option<Box<mantra_model::MarginalApproximationDeclaration>>,
    /// Identity of the model and events this evaluation was produced from. The engine leaves it
    /// `None`; the CLI stamps it so downstream consumers (`mantra outputs`, #100) can refuse an
    /// evaluation from a different model or scenario.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<EvaluationSource>,
    /// Present on a FREM plan (issue #212): `objective` is the joint observed-data objective
    /// over the responses and the observed baseline covariates, not a response-only one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frem: Option<Box<mantra_model::frem::FremObjectiveDeclaration>>,
    /// `objective` decomposed into each endpoint's conditional data term and the shared terms
    /// (issue #225), summed in the objective's own order. Always present on a new evaluation;
    /// absent on one written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_decomposition:
        Option<Box<objective_decomposition::PopulationObjectiveDecomposition>>,
    /// The effects a relation between effects (issue #98) makes dependents of: each subject's
    /// `eta` (and the conditional-mode search, the warm starts, every artifact read back) holds the
    /// latent effect, whose covariance is its source's, and the effect the model reads is
    /// `read_scale` times it, with the declared covariance `variance_scale` times the source's.
    /// Absent for every model without one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub latent_effects: Vec<LatentEffectScale>,
}

/// A dependent effect of a relation between effects (issue #98) and how its declared value is read
/// from the latent one an evaluation reports: `eta_declared = read_scale * eta_latent`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LatentEffectScale {
    pub effect: SemanticId,
    pub relation: SemanticId,
    pub read_scale: f64,
    pub variance_scale: f64,
}

/// Every relation between effects' dependents with their scales at the plan's values (issue #98);
/// empty for every model without one.
pub fn latent_effect_scales(model: &ExecutableModelPlan) -> Vec<LatentEffectScale> {
    model
        .parameter_relations
        .iter()
        .filter(|relation| {
            matches!(
                relation.target,
                mantra_model::parameter_relations::RelationTarget::Effects { .. }
            )
        })
        .flat_map(|relation| {
            let x = relation
                .auxiliary
                .as_ref()
                .and_then(|id| model.model.parameters.iter().find(|p| p.id == *id))
                .map_or(0.0, |p| p.value);
            let (scale, _) = mantra_model::parameter_relations::effect_variance_scale(relation, x);
            relation.dependents().map(move |effect| LatentEffectScale {
                effect: effect.clone(),
                relation: relation.id.clone(),
                read_scale: scale.sqrt(),
                variance_scale: scale,
            })
        })
        .collect()
}

/// Semantic hash of the model package and event fingerprint behind an evaluation artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EvaluationSource {
    pub model_hash: String,
    pub event_fingerprint: String,
}

impl PopulationEvaluation {
    /// Subjects whose conditional-mode search reported `converged` only by reaching the
    /// objective's numerical resolution (`SubjectEvaluation::stopped_at_noise_floor`), counted
    /// separately from gradient-tolerance convergences (issue #253).
    pub fn noise_floor_subjects(&self) -> usize {
        self.subjects
            .iter()
            .filter(|s| s.stopped_at_noise_floor)
            .count()
    }

    pub fn objective_value(&self) -> Result<f64> {
        self.objective.ok_or_else(|| {
            MantraError::Numerical(
                self.population_failure
                    .clone()
                    .unwrap_or_else(|| "population evaluation failed with no objective".into()),
            )
        })
    }

    pub fn is_success(&self) -> bool {
        matches!(
            self.status,
            PopulationStatus::Converged | PopulationStatus::PartialSuccess
        )
    }

    pub fn is_failed(&self) -> bool {
        self.status == PopulationStatus::Failed
    }
}

#[derive(Debug, Clone)]
struct State<T: DualNumber> {
    gut: T,
    central: T,
    infusion_rate: T,
    time: f64,
    /// The derivative carrier of `time` when it depends on a model parameter (a model-sourced
    /// dose lag or infusion duration, issue #99); `None` for an exactly-known data time.
    dual_time: Option<T>,
}

/// Applies a resolved dose action (issue #99) to a one-compartment state. Shared by every loop of
/// this kernel — plain, occasion-aware and `iov_lumped` — so a resolved dose changes the state
/// identically wherever it is executed. Whether the dose is accepted is the compiled route
/// table's decision (issue #259); this function only says where an accepted dose goes.
pub(crate) fn apply_one_compartment_action<T: DualNumber>(
    state: &mut State<T>,
    table: &mantra_model::RouteTable,
    action: dose_events::Action<T>,
) -> Result<()> {
    dose_route::admit_action(table, &action)?;
    match action {
        dose_events::Action::Bolus { amount } => {
            state.central = state.central.add(&amount);
        }
        dose_events::Action::Extravascular { amount, .. } => {
            state.gut = state.gut.add(&amount);
        }
        dose_events::Action::InfusionStart { rate, .. } => {
            state.infusion_rate = state.infusion_rate.add(&rate);
        }
        dose_events::Action::InfusionStop { rate, .. } => {
            if state.infusion_rate.value() + 1e-12 < rate.value() {
                return Err(MantraError::Validation(
                    "infusion stop exceeds active rate".into(),
                ));
            }
            state.infusion_rate = state.infusion_rate.subtract(&rate);
        }
    }
    Ok(())
}

/// The statically lowered counterpart of [`apply_one_compartment_action`], shared by every
/// one-compartment loop that receives lowered `BolusDose`/`ExtravascularDose`/`InfusionStart`/
/// `InfusionStop` records (issue #259: five copies of the route checks collapsed into this one).
/// `constant` builds the derivative-carrying constant of the caller's number type; `event` must be
/// one of those four dose records.
pub(crate) fn apply_one_compartment_static_dose<T: DualNumber>(
    state: &mut State<T>,
    table: &mantra_model::RouteTable,
    event: &EventKind,
    constant: impl Fn(f64) -> T,
) -> Result<()> {
    dose_route::admit_event(table, event)?;
    match event {
        EventKind::BolusDose { amount } => {
            state.central = state.central.add(&constant(*amount));
        }
        EventKind::ExtravascularDose { amount } => {
            state.gut = state.gut.add(&constant(*amount));
        }
        EventKind::InfusionStart { rate, .. } => {
            state.infusion_rate = state.infusion_rate.add(&constant(*rate));
        }
        EventKind::InfusionStop { rate, .. } => {
            if state.infusion_rate.value() + 1e-12 < *rate {
                return Err(MantraError::Validation(
                    "infusion stop exceeds active rate".into(),
                ));
            }
            state.infusion_rate = constant((state.infusion_rate.value() - rate).max(0.0));
        }
        _ => unreachable!("apply_one_compartment_static_dose is called with a dose record"),
    }
    Ok(())
}

/// The compartment amounts an event-scoped dose quantity reads on a one-compartment state:
/// `central`, plus `depot` (the kernel's `gut`) for an extravascular component.
pub(crate) fn one_compartment_amounts<T: DualNumber>(
    state: &State<T>,
    has_depot: bool,
) -> std::collections::BTreeMap<mantra_model::SemanticId, T> {
    let mut amounts = std::collections::BTreeMap::new();
    amounts.insert(
        mantra_model::SemanticId("central".into()),
        state.central.clone(),
    );
    if has_depot {
        amounts.insert(mantra_model::SemanticId("depot".into()), state.gut.clone());
    }
    amounts
}

fn propagate<T: DualNumber>(
    state: &mut State<T>,
    target: f64,
    rates: &OneCompartmentRates<T>,
) -> Result<()> {
    propagate_to(state, &dose_events::EventTime::fixed(target), rates)
}

/// [`kernel_program::higher_order_steps::advance`] where `T` is the higher-order carrier; `None`
/// for any other carrier.
fn higher_order_one_compartment_step<T: DualNumber>(
    state: &mut State<T>,
    interval: f64,
    rates: &OneCompartmentRates<T>,
) -> bool {
    let carriers = || {
        let mut carriers = vec![rates.v.as_higher_order()?, rates.k.as_higher_order()?];
        match (&rates.ka, rates.ka_minus_k()) {
            (Some(ka), Some(ka_minus_k)) => {
                carriers.extend([ka.as_higher_order()?, ka_minus_k.as_higher_order()?])
            }
            (None, None) => {}
            _ => return None,
        }
        carriers.extend([
            state.central.as_higher_order()?,
            state.gut.as_higher_order()?,
            state.infusion_rate.as_higher_order()?,
        ]);
        Some(carriers)
    };
    let Some(carriers) = carriers() else {
        return false;
    };
    let kernel = kernel_program::higher_order_steps::HigherOrderKernel::OneCompartment {
        depot: rates.ka.is_some(),
    };
    let Some([central, gut]) =
        kernel_program::higher_order_steps::advance(kernel, interval, &carriers)
            .and_then(|out| <[HigherOrderDual; 2]>::try_from(out).ok())
    else {
        return false;
    };
    match (
        state.central.as_higher_order_mut(),
        state.gut.as_higher_order_mut(),
    ) {
        (Some(central_amount), Some(gut_amount)) => {
            *central_amount = central;
            *gut_amount = gut;
            true
        }
        _ => false,
    }
}

/// Advances `state` to `target` under `rates`: the elapsed time of this subject's schedule, then
/// the step every one-compartment loop and lane pass shares
/// ([`kernel_steps::one_compartment::advance`]).
fn propagate_to<T: DualNumber>(
    state: &mut State<T>,
    target: &dose_events::EventTime<T>,
    rates: &OneCompartmentRates<T>,
) -> Result<()> {
    #[cfg(test)]
    if reference_step::in_force() {
        return reference_step::propagate_to(state, target, rates);
    }
    let from = dose_events::EventTime {
        value: state.time,
        dual: state.dual_time.clone(),
    };
    let elapsed = from.until(target)?;
    if elapsed.is_exactly_zero() {
        return Ok(());
    }
    // Issue #425: a step of the higher-order carrier runs as a compiled program where one holds
    // its arm, with the engine's bits; otherwise the engine's step below.
    if kernel_program::higher_order_steps::in_force() {
        if let kernel_steps::Elapsed::Fixed(interval) = &elapsed {
            if higher_order_one_compartment_step(state, *interval, rates) {
                state.time = target.value;
                state.dual_time = target.dual.clone();
                return Ok(());
            }
        }
    }
    kernel_steps::one_compartment::advance(
        &mut state.central,
        &mut state.gut,
        &state.infusion_rate,
        &elapsed,
        rates,
    );
    state.time = target.value;
    state.dual_time = target.dual.clone();
    Ok(())
}

/// The one-compartment step as it was before issue #17 took the repeated and the known-zero
/// work out of it: every rate formed on every step, every term computed and added. Tests switch
/// it in to hold the step above to its bits.
#[cfg(test)]
pub(crate) mod reference_step {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        static IN_FORCE: Cell<bool> = const { Cell::new(false) };
    }

    pub(crate) fn in_force() -> bool {
        IN_FORCE.with(Cell::get)
    }

    /// Runs `body` with every one-compartment step on this thread taken by the reference.
    pub(crate) fn with<R>(body: impl FnOnce() -> R) -> R {
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                IN_FORCE.with(|flag| flag.set(false));
            }
        }
        IN_FORCE.with(|flag| flag.set(true));
        let _restore = Restore;
        body()
    }

    pub(super) fn propagate_to<T: DualNumber>(
        state: &mut State<T>,
        target: &dose_events::EventTime<T>,
        rates: &OneCompartmentRates<T>,
    ) -> Result<()> {
        // The step took `cl` and `v` and divided them itself; `rates.k` is that quotient, and
        // the reference repeats every operation downstream of it.
        let (k, ka) = (&rates.k, rates.ka.as_ref());
        let from = dose_events::EventTime {
            value: state.time,
            dual: state.dual_time.clone(),
        };
        let elapsed = from.until(target)?;
        if elapsed.is_exactly_zero() {
            return Ok(());
        }
        let dimension = k.dimension();
        let one = T::constant(1.0, dimension);
        let exp_k = elapsed.decay(k);
        let infusion = if k.value() > 0.0 {
            state
                .infusion_rate
                .divide(k)
                .multiply_owned(&one.subtract(&exp_k))
        } else {
            elapsed.times(&state.infusion_rate)
        };
        let absorption = if let Some(ka) = ka {
            let scaled_rate_difference = elapsed.times_owned(ka.subtract(k));
            if scaled_rate_difference.value().abs() <= kernel_steps::PHI_SERIES_BAND {
                elapsed
                    .times_owned(ka.multiply(&state.gut).multiply_owned(&exp_k))
                    .multiply_owned(&one_minus_exp_neg_over(&scaled_rate_difference))
            } else {
                ka.multiply(&state.gut)
                    .multiply_owned(&exp_k.subtract(&elapsed.decay(ka)))
                    .divide_owned(&ka.subtract(k))
            }
        } else {
            T::constant(0.0, dimension)
        };
        state.central = state
            .central
            .multiply(&exp_k)
            .add_owned(&infusion)
            .add_owned(&absorption);
        if let Some(ka) = ka {
            state.gut = state.gut.multiply(&elapsed.decay(ka));
        }
        state.time = target.value;
        state.dual_time = target.dual.clone();
        Ok(())
    }
}

/// The directional (JVP), checkpointed-adjoint and conditional-mode sensitivity primitives seed
/// `[fixed; eta]` only, so neither a `sigma` read (a function of a residual coordinate) nor an
/// `omega` cell read would be differentiated (issue #97): reject a plan that reads either rather
/// than return a derivative that treats it as a constant.
pub fn reject_leaf_reads_without_derivative_support(
    model: &ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    if model.sigma_leaf_reads.is_empty() && model.omega_leaf_values.is_empty() {
        return Ok(());
    }
    // A read of a held `sigma`, or of a cell inside a held covariance group, is a genuine constant
    // and passes; `free_omega_sigma_reads` lists only the free ones.
    reject_unsupported_omega_sigma_reads(model, entry_point, false)
}

/// Refuses a plan whose inputs vary within a subject (a series-backed numeric or categorical
/// covariate, a marker series, or the event time, issue #303) at an entry point whose solver never
/// re-evaluates them: the directional and checkpointed-adjoint research primitives and the
/// decision probes solve every segment with the subject's initial `fixed` map, so such a plan would
/// silently read its first values throughout. An explicit, path-named error instead.
pub fn reject_time_varying_inputs(model: &ExecutableModelPlan, entry_point: &str) -> Result<()> {
    reject_time_varying_inputs_beyond(model, entry_point, false, false)
}

/// [`reject_time_varying_inputs`] for an entry point that carries a model-timed infusion as a
/// forcing of its own (issue #197): a model whose only read of the event time is a dose input's
/// slope passes; a spread dose, which that slope is for, is refused by the entry point itself.
pub(crate) fn reject_time_varying_inputs_except_dose_inputs(
    model: &ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    reject_time_varying_inputs_beyond(model, entry_point, true, false)
}

fn reject_time_varying_inputs_beyond(
    model: &ExecutableModelPlan,
    entry_point: &str,
    dose_inputs_carried: bool,
    step_series_carried: bool,
) -> Result<()> {
    if !model.model_events.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not carry model-triggered events (issue #194): their generated \
instants are stops of the subject-level generic_ode solves, which this entry point does not make"
        )));
    }
    let clocks;
    let what = if let Some(value) = model.processed.first() {
        clocks = format!(
            "{} (issue #317), set inside the subject's solve",
            value.label()
        );
        Some(clocks.as_str())
    } else if let Some(clock) = model.clocks.first() {
        clocks = format!("a clock (`{}`, issue #303)", clock.describe());
        Some(clocks.as_str())
    } else if model.reads_time
        && !(dose_inputs_carried && model.reads_time_through_dose_inputs_only())
    {
        Some("the event time (`time`, issue #303)")
    } else if step_series_carried && covariates::has_smooth_series_covariate(model) {
        Some("a smoothly interpolated series-backed covariate")
    } else if !step_series_carried
        && (!model.series_backed_covariates.is_empty()
            || !model.series_backed_categorical_covariates.is_empty()
            || !model.has_covariate_occurred_series.is_empty())
    {
        Some("a series-backed covariate or marker")
    } else {
        None
    };
    match what {
        Some(what) => Err(MantraError::Unsupported(format!(
            "{entry_point} does not evaluate inputs that vary within a subject, and this model reads {what}; its segments would hold the subject's first value"
        ))),
        None => Ok(()),
    }
}

/// Rejects a plan that declares an occasion-level random-effect block on an eta-only path, as
/// `ExecutableModelPlan::occasion_block`'s contract requires (issue #52). Only
/// `occasion_execution` and the latent-treatment modules built on it understand occasions; every
/// other kernel, Laplace, information and fit entry point would otherwise fail later on an
/// unresolved kappa, or worse, on a path that never reads the individual parameters.
/// Refuses a FREM plan (issue #212) at an entry point that does not score its covariates: its
/// value would be the response-only objective, which is plausible and wrong. Every consumer that
/// is not taught the joint objective calls this; the ones that are say so in `docs/frem.md`.
pub fn reject_frem_covariate_density(model: &ExecutableModelPlan, entry_point: &str) -> Result<()> {
    if model.frem().is_some() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support FREM covariates: it would evaluate the response \
             model without the joint covariate density (issue #212; docs/frem.md lists what \
             does)"
        )));
    }
    Ok(())
}

/// Where a plan's random effects sit (issue #185): the one classification every fit, score test
/// and screen routes a plan by, so a fit reaches the fitter of its plan's structure and no other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LatentStructure {
    /// Every random effect at the subject level (a population mixture included).
    SingleLevel,
    /// An occasion-level block (and possibly a period-level one) within each subject.
    Occasion,
    /// One group tier above the subjects.
    Group,
    /// A tree of group tiers deeper than one.
    GroupChain,
    /// One group tier above the subjects and an occasion-level block within them.
    GroupOccasion,
    /// An inferred occasion process within each subject (issue #293): the occasion boundaries
    /// are latent and integrated out over the segmentations a segmentation request admits
    /// (`SegmentedIovMixtureLaplace`, `docs/segmented-iov.md`).
    SegmentedOccasion,
}

impl LatentStructure {
    pub const ALL: [Self; 6] = [
        Self::SingleLevel,
        Self::Occasion,
        Self::Group,
        Self::GroupChain,
        Self::GroupOccasion,
        Self::SegmentedOccasion,
    ];

    /// The structure as prose names it ("an occasion-level plan").
    pub fn name(self) -> &'static str {
        match self {
            Self::SingleLevel => "single-level",
            Self::Occasion => "occasion-level",
            Self::Group => "group-level",
            Self::GroupChain => "group-chain",
            Self::GroupOccasion => "group- and occasion-level",
            Self::SegmentedOccasion => "segmented occasion-level",
        }
    }
}

/// Classifies `model` by where its random effects sit. A combination no fitter fits is refused
/// by name: a group tree deeper than one tier with an occasion block, a forest of group tiers,
/// and a population mixture above the subject level.
pub fn latent_structure(model: &ExecutableModelPlan, entry_point: &str) -> Result<LatentStructure> {
    let inferred = model
        .occasion_block
        .as_ref()
        .is_some_and(|block| block.inferred().is_some());
    let structure = match (model.group_chain.len(), model.occasion_block.is_some()) {
        // Compilation refuses an inferred block beside a group tier (issue #293).
        (0, true) if inferred => LatentStructure::SegmentedOccasion,
        (0, false) => LatentStructure::SingleLevel,
        (0, true) => LatentStructure::Occasion,
        (1, false) => LatentStructure::Group,
        (1, true) => LatentStructure::GroupOccasion,
        (_, occasion) => {
            group_membership::require_connected_group_tree(model, entry_point)?;
            if occasion {
                return Err(MantraError::Unsupported(format!(
                    "{entry_point}: a plan with a group tree deeper than one tier and an \
                     occasion-level block has no fitter; the group- and occasion-level fitter \
                     takes one group tier (issue #185)"
                )));
            }
            LatentStructure::GroupChain
        }
    };
    if structure != LatentStructure::SingleLevel && model.population_mixture.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point}: a population mixture is fitted over subject-level random effects \
             only, and this plan is {} (issue #185)",
            structure.name()
        )));
    }
    Ok(structure)
}

pub fn reject_occasion_level_random_effects(
    model: &ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    if model.occasion_block.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support occasion-level random effects; use the occasion-aware \
             evaluators in mantra_engine::occasion_execution (issue #52)"
        )));
    }
    Ok(())
}

/// Rejects a plan that declares a group-level random-effect block, as
/// `ExecutableModelPlan::group_chain`'s contract requires (issue #81 axis 1). Unlike an
/// occasion/period block, a group-level draw is subject-constant (exactly like `eta`), so no
/// kernel-execution path needs to change — but the population objective, information operators and
/// fit paths all currently assume subjects are independent given only `(theta, Omega)`, which a
/// shared group draw breaks. Real support for a single, unparented group tier now exists at a
/// small set of entry points, which perform their own narrower checks instead of calling this
/// blanket guard: `mantra_engine::simulate_subject_with_group`/stochastic simulation (phase 4b-i),
/// `mantra_information::group_population_closure`/`mantra fit` (phase 4b-ii onward),
/// `mantra_information::group_occasion_population_closure`/`mantra fit` (issue #81
/// axis 1 item C), and — issue #81 axis 1 item C, phase C-xv — `mantra_engine::
/// group_occasion_population::{evaluate_population_group_aware, evaluate_population_group_occasion_
/// aware}`/`mantra diagnostics`, the first entry point to give group-only diagnostics real support
/// of any kind (it was previously rejected here just like every other group-only path, not merely
/// missing the group+occasion combination). Every other entry point in
/// `mantra-engine`/`mantra-information`/`mantra-fit`/`mantra-geometry` still assumes plain subject
/// independence and calls this blanket guard; mirrors `reject_occasion_level_random_effects`'s own
/// template exactly.
pub fn reject_group_level_random_effects(
    model: &ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    if !model.group_chain.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support group-level random effects (issue #81 axis 1)"
        )));
    }
    Ok(())
}

/// Rejects a plan that declares a residual-effect binding, as
/// `ExecutableModelPlan::residual_effect_bindings`'s contract requires (issue #81 axis 3 phase
/// 2). Unlike `Period` (which always has a parent `Occasion` block
/// `reject_occasion_level_random_effects` already blocks), a residual-effect binding's `effect`
/// may be plain `Subject`-level, which has no existing tripwire to piggyback on — so this guard,
/// like `reject_group_level_random_effects` above, must be called explicitly at every entry
/// point without real support. As of axis 3 phase 3, this blanket guard is retired from the
/// stochastic-simulation entry points that now understand `Subject`/`Group` bindings for real
/// (see `reject_occasion_or_period_residual_effect_bindings` below); every other production path
/// still calls this one unchanged.
pub fn reject_residual_effect_bindings(
    model: &ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    if !model.residual_effect_bindings.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support residual-effect random-effect bindings (issue #81 axis 3)"
        )));
    }
    Ok(())
}

/// Rejects a plan that declares an `Occasion`- or `Period`-level residual-effect binding (issue
/// #81 axis 3 phase 3). `Subject`/`Group` bindings are understood by every stochastic-simulation
/// entry point that calls this narrower guard instead of the blanket
/// `reject_residual_effect_bindings` above; `Occasion`/`Period` need per-occasion/period-instance
/// value resolution `add_residual_noise` does not have yet (which occasion/period instance a
/// given record falls in isn't available where residual noise is added), so they still reject
/// explicitly and by name here rather than only failing deep inside
/// `ExecutableModelPlan::resolved_endpoint_residual` the first time a matching record happens to
/// sample noise.
pub fn reject_occasion_or_period_residual_effect_bindings(
    model: &ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    if model.residual_effect_bindings.iter().any(|binding| {
        matches!(
            binding.level,
            ResidualEffectLevel::Occasion | ResidualEffectLevel::Period
        )
    }) {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support Occasion- or Period-level residual-effect random-\
effect bindings yet (issue #81 axis 3 phase 3 covers Subject/Group only)"
        )));
    }
    Ok(())
}

/// Rejects a plan that declares an `Occasion`-, `Period`-, or `Group`-level residual-effect
/// binding (issue #81 axis 3 phase 4a). `Subject`-level bindings are understood by every entry
/// point that calls this narrower guard instead of the blanket `reject_residual_effect_bindings`
/// above. Unlike `reject_occasion_or_period_residual_effect_bindings` (which also permits
/// `Group`, since stochastic simulation already resolves a `Group` value), `Group` still needs new
/// closure/information-module structure this phase does not add — a group draw lives outside the
/// per-subject eta block every conditional-NLL derivative entry point already owns — so it is
/// rejected here by name, not silently misread as a no-op.
pub fn reject_non_subject_residual_effect_bindings(
    model: &ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    if model
        .residual_effect_bindings
        .iter()
        .any(|binding| binding.level != ResidualEffectLevel::Subject)
    {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support Occasion-, Period-, or Group-level residual-effect \
random-effect bindings yet (issue #81 axis 3 phase 4a covers Subject only)"
        )));
    }
    Ok(())
}

/// Rejects a plan that declares a `Group`-level residual-effect binding (issue #81 axis 3 phase
/// 8d). `Subject`, `Occasion`, and `Period` bindings are understood by every entry point that
/// calls this narrower guard instead of `reject_non_subject_residual_effect_bindings` above —
/// phase 8b/8d extended the occasion-aware joint carrier, its latent-only sibling, and the
/// occasion-aware expected-information linearization to resolve a binding at whichever occasion/
/// period group a record's own active latent draw belongs to. `Group` still needs its own
/// block-elimination-aware closure structure (phase 9): a group draw is shared *across* subjects,
/// unlike Occasion/Period, which live inside one subject's own record stream — so it is rejected
/// here by name, not silently misread as a no-op.
pub fn reject_group_residual_effect_bindings(
    model: &ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    if model
        .residual_effect_bindings
        .iter()
        .any(|binding| matches!(binding.level, ResidualEffectLevel::Group(_)))
    {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support a Group-level residual-effect random-effect binding \
yet (issue #81 axis 3 phase 8d covers Subject/Occasion/Period only)"
        )));
    }
    Ok(())
}

/// Rejects a plan that declares `iov_lumped` on a path that evaluates individual parameters
/// once per subject rather than once per occasion segment (issue #183). Without this guard, a
/// caller unaware of `iov_lumped` would silently fall through to naive full-eta evaluation — the
/// exact known-unsound "sum every occasion group's eta into one expression" pattern
/// `validation/iov/README.md` flags — rather than an explicit error. Entry points that dispatch
/// to `mantra_engine::iov_lumped`'s masked evaluation do not call this; every other entry point
/// that would otherwise misapply plain per-subject evaluation must call it first.
pub fn reject_iov_lumped(model: &ExecutableModelPlan, entry_point: &str) -> Result<()> {
    if !model.iov_lumped.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support iov_lumped declarations, which require per-occasion-\
segment masked evaluation; use mantra_engine::iov_lumped::simulate_subject_with_iov_lumped \
(issue #183 research spike)"
        )));
    }
    Ok(())
}

/// Rejects a plan with no random effect (issue #389) at an entry point that only has a meaning
/// over random effects (an integral over them, their modes, their states): a fixed-effects model
/// has one objective, the likelihood of its records, `FixedEffectsLikelihood`.
pub fn reject_fixed_effects_model(model: &ExecutableModelPlan, entry_point: &str) -> Result<()> {
    if model.eta_dimension() == 0 {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} works over the random effects, and the plan declares none: a model \
             with no random effect has one objective, {}, the likelihood of its records (issue \
             #389)",
            mantra_model::FIXED_EFFECTS_LIKELIHOOD_NAME
        )));
    }
    Ok(())
}

/// Rejects a `population_mixture`-bearing plan at a *fitting* entry point (issue #175). Point
/// evaluation/simulation of a mixture model IS supported (`evaluate_subject_seeded`/
/// `evaluate_population_with_predicted_seed`/`simulate_population_stochastic` marginalize over
/// classes correctly), but no optimizer's gradient/Hessian machinery
/// (`mantra-information`'s implicit-function-theorem closures) has been extended to differentiate
/// the K-way `logsumexp` marginalization yet — an optimizer that silently used a single-class
/// gradient/Hessian while `evaluate_population_with_predicted_seed`'s trust-region acceptance
/// check compared the true mixture-marginalized objective value would not fail loudly; it would
/// converge to a point that is not actually stationary for the real objective, which is exactly
/// the kind of silently-wrong scientific kernel this project's invariants prohibit. Every fitting
/// entry point must call this explicitly (issue #175 tracks the follow-up gradient/Hessian work).
pub fn reject_population_mixture_for_fitting(
    model: &ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    reject_free_omega_sigma_reads(model, entry_point)?;
    if model.population_mixture.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not yet support fitting a population_mixture model (issue #175): \
class-marginalized gradients/Hessians are not implemented, so no optimizer can safely use this \
plan yet — evaluate_subject_seeded/evaluate_population_with_predicted_seed/simulation already \
support it for point evaluation, diagnostics, and simulation"
        )));
    }
    Ok(())
}

/// Rejects a plan that reads a free `omega` cell or a `sigma` leaf at a path that does not
/// differentiate it (issue #97). Either read makes the structural prediction a function of the
/// covariance or of a residual parameter, so a gradient, Hessian or information computed with the
/// read seeded as a constant would silently omit `d(prediction)/d(omega, sigma)`. A plan whose
/// omega reads are all held passes; a `sigma` inside an endpoint's own likelihood is dual-seeded
/// with the residual coordinates and never counts.
///
/// `differentiated` says the calling entry point sits on the plain single-level Laplace derivative
/// chain, which does differentiate both: a `sigma` read is folded onto its residual coordinate
/// inside the engine's joint derivative functions (stage 2), and an `omega` cell is promoted to a
/// fixed coordinate whose derivatives the information crate folds onto the covariance chart
/// (stage 3, `mantra-information::omega_cell_fold`). That chain is only defined for one
/// subject-level random-effect block with continuous endpoints, so a read next to anything else
/// is rejected by name.
fn reject_unsupported_omega_sigma_reads(
    model: &ExecutableModelPlan,
    entry_point: &str,
    differentiated: bool,
) -> Result<()> {
    let mut reads = model.free_omega_sigma_reads();
    reads.sort();
    reads.dedup();
    if reads.is_empty() {
        return Ok(());
    }
    if differentiated {
        let unsupported_structure =
            if model.occasion_block.is_some() || model.period_block.is_some() {
                Some("occasion/period-level random effects")
            } else if !model.group_chain.is_empty() {
                Some("group-level random effects")
            } else if !model.iov_lumped.is_empty() {
                Some("iov_lumped")
            } else if model.population_mixture.is_some() {
                Some("a population_mixture")
            } else if model
                .endpoints
                .iter()
                .any(|endpoint| hidden_markov::is_hidden_markov(&endpoint.residual))
            {
                Some("a hidden_markov_likelihood endpoint")
            } else {
                None
            };
        let Some(structure) = unsupported_structure else {
            return Ok(());
        };
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not yet differentiate {} together with {structure} (issue #97): \
only the plain single-level Laplace derivative chain carries the omega/sigma coordinates",
            reads.join(", ")
        )));
    }
    Err(MantraError::Unsupported(format!(
        "{entry_point} does not yet differentiate through omega/sigma leaves (issue #97): {} \
is read by an expression but seeded as a constant here, so its gradient/information would omit \
d(prediction)/d(omega, sigma). Hold the referenced parameter(s) or evaluate/simulate only",
        reads.join(", ")
    )))
}

/// The joint derivative functions below fold a `sigma` read themselves, but an `omega` cell read
/// needs the covariance chart, which lives downstream: the information crate promotes each cell to
/// a fixed coordinate before calling here. A plan that still carries a free cell read reached this
/// function unfolded, so it is rejected instead of differentiated as a constant.
fn reject_unfolded_omega_reads(model: &ExecutableModelPlan, entry_point: &str) -> Result<()> {
    if model.free_omega_cell_reads().is_empty() {
        return Ok(());
    }
    Err(MantraError::Unsupported(format!(
        "{entry_point} was given a plan that reads a free omega cell (issue #97): promote the cell \
to a fixed coordinate with ExecutableModelPlan::with_omega_cell_coordinates and fold the result \
onto the covariance chart, or its gradient would silently omit d(prediction)/d(omega)"
    )))
}

/// The guard for a fitting entry point and for the Laplace gradient/Hessian closures a fit is built
/// on: the plain Laplace chain differentiates a `sigma` read (see
/// [`reject_unsupported_omega_sigma_reads`]); a free `omega` read is still rejected.
pub fn reject_free_omega_sigma_reads(model: &ExecutableModelPlan, entry_point: &str) -> Result<()> {
    reject_unsupported_omega_sigma_reads(model, entry_point, true)
}

/// As [`reject_population_mixture_for_information`], for the exact Laplace gradient/Hessian
/// closures (`mantra-information::population_conditional_nll_closure`), which a fit consumes and
/// which differentiate a `sigma` read; the expected-information kinds do not, and keep the
/// stricter guard.
pub fn reject_population_mixture_for_laplace_derivatives(
    model: &ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    reject_free_omega_sigma_reads(model, entry_point)?;
    reject_population_mixture_for_information_core(model, entry_point)
}

/// Rejects a `population_mixture`-bearing plan at an *information/Fisher* entry point (issue
/// #175). Unlike a `hidden_markov_likelihood` endpoint (whose Monte Carlo score support is
/// declared per-endpoint via `ExpectedInformationSupport`), `population_mixture` is a whole-plan
/// structural property shared across every endpoint, so no per-endpoint dispatch catches it —
/// `mantra-information`'s dense/closed-form/Monte-Carlo-score paths would otherwise silently
/// compute single-class information for a K-way marginal plan. This is currently a real,
/// unguarded gap: `mantra-fit`'s own `reject_population_mixture_for_fitting` protects every
/// fitting entry point transitively, but `mantra-geometry` calls
/// `population_laplace_nll_implicit_adjoint_gradient`/`_closure` directly, bypassing that guard
/// entirely. Every information entry point must call this explicitly until the class-marginalized
/// information support lands (issue #175 tracks the follow-up).
pub fn reject_population_mixture_for_information(
    model: &ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    reject_unsupported_omega_sigma_reads(model, entry_point, false)?;
    reject_population_mixture_for_information_core(model, entry_point)
}

fn reject_population_mixture_for_information_core(
    model: &ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    if model.population_mixture.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not yet support information/Fisher computation for a \
population_mixture model (issue #175): the class-marginalized gradient this closure needs is not \
implemented yet"
        )));
    }
    Ok(())
}

/// [`simulate_subject`], additionally returning the value of every event-scoped parameter (an
/// individual parameter reading `State`, issue #99) at each observation-like record and reset,
/// evaluated from the compartment amounts after all earlier events. Supported for the analytical
/// kernels and a `generic_ode` executed by the matrix exponential (issue #139); a `generic_ode` on
/// its integrator batches its observation records through one continuous solve that never stops
/// at them, so it is rejected explicitly rather than returning a partial trace.
pub fn simulate_subject_with_event_scoped_values(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(Vec<Prediction>, Vec<EventScopedValues>)> {
    if !model.event_scoped_parameters.is_empty()
        && model.is_numerically_integrated(generic_ode_solver.backend)
    {
        return Err(MantraError::Unsupported(
            "event-scoped values at observation records are not available for generic_ode \
models: their observation records are integrated in one continuous run (issue #99)"
                .into(),
        ));
    }
    let (predictions, rows) = dose_events::with_event_scoped_trace(|| {
        simulate_subject(model, subject, eta, generic_ode_solver)
    });
    Ok((predictions?, rows))
}

pub fn simulate_subject(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<Prediction>> {
    reject_occasion_level_random_effects(model, "simulate_subject")?;
    reject_group_level_random_effects(model, "simulate_subject")?;
    reject_residual_effect_bindings(model, "simulate_subject")?;
    // A latent vector of another length is an error, never an index out of bounds.
    if eta.len() != model.eta_dimension() {
        return Err(MantraError::Validation(format!(
            "eta dimension {} does not match model dimension {}",
            eta.len(),
            model.eta_dimension()
        )));
    }
    simulate_subject_predictions(model, subject, eta, generic_ode_solver)
}

/// Whether `record` is the observation-class record a prediction or a simulated record at
/// `source_row` on endpoint index `endpoint` was made for. A source row alone does not name a
/// record: one row of a CSV can carry a response and a covariate measurement (issue #212), two
/// records on two endpoints under one row.
pub fn is_record_at(
    plan: &ExecutableModelPlan,
    record: &mantra_data::EventRecord,
    source_row: usize,
    endpoint: usize,
) -> bool {
    record.source_row == source_row
        && plan
            .endpoint_index(record.endpoint.as_ref())
            .is_ok_and(|index| index == endpoint)
}

/// [`is_record_at`] for a simulated record, which names its endpoint by id (or not at all, on a
/// single-endpoint plan).
pub fn is_simulated_record_of(
    plan: &ExecutableModelPlan,
    record: &mantra_data::EventRecord,
    simulated: &simulate::SimulatedRecord,
) -> bool {
    plan.endpoint_index(simulated.endpoint.as_ref())
        .is_ok_and(|endpoint| is_record_at(plan, record, simulated.source_row, endpoint))
}

/// The mean-prediction core of [`simulate_subject`], without its residual-effect-binding guard: a
/// residual-effect binding only ever perturbs a downstream residual *scale* (issue #81 axis 3),
/// never the mean prediction computed here, so `simulate::simulate_subject_stochastic` (phase 3)
/// calls this directly to get predictions it then adds binding-aware noise to itself, rather than
/// going through the public `simulate_subject`, which still rejects a binding-bearing plan
/// outright — a deterministic-only caller would otherwise silently show no sign of the declared
/// residual heterogeneity at all, so that guard stays on the public, no-noise entry point. Public
/// (not `pub(crate)`) since `mantra-geometry`'s own eta=0 baseline-prediction helper (issue #81
/// axis 3 phase 7) has the identical "never touches the residual scale" reasoning and needs it
/// from outside this crate; unlike `simulate_subject_stochastic`, that caller never surfaces these
/// predictions to a user as "the simulation output," so the same misleading-silence concern does
/// not apply.
pub fn simulate_subject_predictions(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<Prediction>> {
    // Bind this subject's declared covariate and categorical covariate values, if the model reads
    // either (issue #60, Stage 1; issue #187 Stage 3; issue #219) — a provable no-op (no clone,
    // same `model` reference) for every model that reads neither.
    let bound;
    let model = if let Some(plan) = covariates::bind_subject_covariates(model, subject)? {
        bound = plan;
        &bound
    } else {
        model
    };
    if !model.iov_lumped.is_empty() {
        return iov_lumped::simulate_subject_with_iov_lumped(model, subject, eta);
    }
    kernel_dispatch(&model.kernel).simulate_subject(model, subject, eta, generic_ode_solver)
}

/// Group-aware sibling of [`simulate_subject`] (issue #81 axis 1, phase 4b-i): `group` is this
/// subject's resolved flat vector across every tier of `group_chain`, in `group_chain` order (see
/// `ExecutableModelPlan::group_dimension` and `mantra_engine::group_membership`). Unlike an
/// occasion/period draw, a group draw never switches within a subject, so this takes one flat
/// vector rather than a per-record schedule — the caller (typically
/// `simulate_population_stochastic`) resolves group membership and draws each distinct group
/// label's value once per population, then looks up and passes each subject's own resolved
/// vector here. `simulate_subject` itself is untouched and still rejects any group-bearing plan,
/// since it has no way to receive one.
pub fn simulate_subject_with_group(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    group: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<Prediction>> {
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "simulate_subject_with_group requires a compiled plan with a non-empty group_chain \
(issue #81 axis 1); use simulate_subject for a plan with no group-level block"
                .into(),
        ));
    }
    if group.len() != model.group_dimension() {
        return Err(MantraError::Validation(format!(
            "group dimension {} does not match the compiled group chain's dimension {}",
            group.len(),
            model.group_dimension()
        )));
    }
    if model.occasion_block.is_some() || model.period_block.is_some() {
        return Err(MantraError::Unsupported(
            "simulate_subject_with_group does not support a group-level random-effect block \
(issue #81 axis 1) together with an occasion- or period-level random-effect block: only the \
subject/group two-tier case is implemented so far"
                .into(),
        ));
    }
    if !model.iov_lumped.is_empty() {
        return Err(MantraError::Unsupported(
            "simulate_subject_with_group does not support a group-level random-effect block \
(issue #81 axis 1) together with iov_lumped"
                .into(),
        ));
    }
    // Bind this subject's declared covariate and categorical covariate values, exactly like
    // `simulate_subject` (issue #60, Stage 1; issue #187 Stage 3; issue #219).
    let bound;
    let model = if let Some(plan) = covariates::bind_subject_covariates(model, subject)? {
        bound = plan;
        &bound
    } else {
        model
    };
    kernel_dispatch(&model.kernel).simulate_subject_with_group(
        model,
        subject,
        eta,
        group,
        generic_ode_solver,
    )
}

/// Uniform per-kernel-kind interface replacing a repeated `match &model.kernel { 7 arms }` in
/// every derivative-order entry point below with one virtual call through a dispatch table built
/// once from `&model.kernel` (issue #60 Stage 2 follow-up: analytical-kernel cleanup done
/// alongside that stage's own per-kernel breakpoint work, so both land in the same place per
/// kernel instead of split across this file's dispatchers and each kernel's own module).
///
/// Every method here is a **pure relocation** of what used to be inlined per dispatcher: the body
/// of `OneCompartmentLinearDispatch::simulate_subject` below is byte-for-byte the same code that
/// used to sit in `simulate_subject`'s `CompiledComponent::OneCompartmentLinear` match arm, not a
/// reimplementation. No derivative math changes here — only where the code lives.
pub(crate) trait KernelDispatch {
    fn simulate_subject(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<Prediction>>;
    /// Group-aware sibling of `simulate_subject` (issue #81 axis 1, phase 4b-i): `group` is a
    /// subject's resolved flat group vector (see `ExecutableModelPlan::group_dimension`), scoped
    /// identically to eta since a group draw never switches within a subject. Only the value-only
    /// method gains this sibling this phase — sensitivities/second-order/joint/higher-order
    /// derivatives of a group-bearing plan still go through `reject_group_level_random_effects`.
    fn simulate_subject_with_group(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        group: &[f64],
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<Prediction>> {
        self.simulate_subject_with_group_probing(
            model,
            subject,
            eta,
            group,
            generic_ode_solver,
            None,
        )
    }
    /// [`Self::simulate_subject_with_group`] that also answers runtime-only
    /// `EventKind::AnalysisProbe` records into `probes` (issue #100): the group-bearing sibling of
    /// the `evaluate_probes_*` readouts, sharing the kernel's own forward core.
    fn simulate_subject_with_group_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        group: &[f64],
        generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<Prediction>>;
    /// Every prediction with its first-order gradient in the joint `[fixed_log_coordinates();
    /// eta]` coordinate, the kernel's forward value's own derivative vector moved out (issue
    /// #341: one vector per record, where splitting it into [`PredictionSensitivity`]'s two and
    /// joining them again made three).
    fn simulate_subject_with_joint_gradients_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<(Prediction, Vec<f64>)>>;
    fn simulate_subject_with_sensitivities(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<PredictionSensitivity>> {
        let p = model.fixed_parameter_ids.len();
        Ok(self
            .simulate_subject_with_joint_gradients_probing(
                model,
                subject,
                eta,
                generic_ode_solver,
                None,
            )?
            .into_iter()
            .map(|(prediction, gradient)| PredictionSensitivity {
                prediction,
                fixed_log_derivatives: gradient[..p].to_vec(),
                eta_derivatives: gradient[p..].to_vec(),
            })
            .collect())
    }
    /// The kernel's second-order pass in the coordinate `seeding` names (issue #17). A closed-form
    /// kernel describes it once and `carrier::run_second_order` picks the carrier it runs over;
    /// `generic_ode` runs its augmented solve. The three methods below are this pass under the
    /// field names their callers read.
    #[allow(clippy::too_many_arguments)]
    fn second_order_pass(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        seeding: SecondOrderSeeding<'_>,
        generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
        carrier: CarrierChoice,
    ) -> Result<Vec<SecondOrderPrediction>>;
    fn simulate_subject_with_second_order_sensitivities(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<PredictionSecondOrderSensitivity>> {
        Ok(self
            .second_order_pass(
                model,
                subject,
                eta,
                SecondOrderSeeding::Eta,
                generic_ode_solver,
                None,
                CarrierChoice::ByWidth,
            )?
            .into_iter()
            .map(|pass| PredictionSecondOrderSensitivity {
                prediction: pass.prediction,
                eta_gradient: pass.gradient,
                eta_hessian: pass.hessian,
            })
            .collect())
    }
    fn simulate_subject_with_joint_second_order_sensitivities(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<PredictionJointSecondOrderSensitivity>> {
        Ok(self
            .second_order_pass(
                model,
                subject,
                eta,
                SecondOrderSeeding::Joint,
                generic_ode_solver,
                None,
                CarrierChoice::ByWidth,
            )?
            .into_iter()
            .map(PredictionJointSecondOrderSensitivity::from)
            .collect())
    }
    /// Group-aware sibling of `simulate_subject_with_joint_second_order_sensitivities` (issue #81
    /// axis 1 phase 4b-ii-A): exact gradient/Hessian in the joint `[fixed_log; eta; group]`
    /// coordinate — the prerequisite `conditional_nll_with_group_joint_gradient_hessian` needs to
    /// compute a subject's own joint Hessian including its resolved group vector.
    /// Group-aware joint sensitivities that also answer runtime-only `AnalysisProbe` records into
    /// `probes` (issue #65): each probe carries the joint `[fixed_log; eta; group]` gradient of the
    /// endpoint read-out.
    fn simulate_subject_with_joint_second_order_sensitivities_with_group_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        group: &[f64],
        generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<PredictionJointSecondOrderSensitivity>> {
        Ok(self
            .second_order_pass(
                model,
                subject,
                eta,
                SecondOrderSeeding::JointWithGroup(group),
                generic_ode_solver,
                probes,
                CarrierChoice::ByWidth,
            )?
            .into_iter()
            .map(PredictionJointSecondOrderSensitivity::from)
            .collect())
    }
    #[allow(clippy::too_many_arguments)]
    fn simulate_subject_with_joint_derivatives_through_order_directed(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        max_order: u8,
        policy: GradingPolicy,
        fixed_direction: Option<&[f64]>,
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<PredictionJointHigherOrderSensitivity>>;
}

/// The dispatch table itself: one zero-sized marker type per `CompiledComponent` kind, matched
/// once here instead of once per derivative-order entry point.
pub(crate) fn kernel_dispatch(kernel: &CompiledComponent) -> &'static dyn KernelDispatch {
    match kernel {
        CompiledComponent::OneCompartmentLinear(_) => &OneCompartmentLinearDispatch,
        CompiledComponent::GenericOde(_) => &GenericOdeDispatch,
        CompiledComponent::MammillaryLinear(_) => &MammillaryLinearDispatch,
        CompiledComponent::OneCompartmentMichaelisMenten(_) => {
            &OneCompartmentMichaelisMentenDispatch
        }
        CompiledComponent::OneCompartmentZeroOrderElimination(_) => {
            &OneCompartmentZeroOrderEliminationDispatch
        }
        CompiledComponent::TransitAbsorptionLinear(_) => &TransitAbsorptionLinearDispatch,
        CompiledComponent::MatrixExponential(_) => &MatrixExponentialDispatch,
    }
}

struct OneCompartmentLinearDispatch;
struct GenericOdeDispatch;
struct MammillaryLinearDispatch;
struct OneCompartmentMichaelisMentenDispatch;
struct OneCompartmentZeroOrderEliminationDispatch;
struct TransitAbsorptionLinearDispatch;
struct MatrixExponentialDispatch;

impl KernelDispatch for OneCompartmentLinearDispatch {
    fn simulate_subject(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<Prediction>> {
        let (breakpoints, categorical_breakpoints, active_covariates) =
            initial_series_covariate_state(model, subject)?;
        let bound;
        let covariate_model = if model.series_backed_covariates.is_empty()
            && model.series_backed_categorical_covariates.is_empty()
            && model.has_covariate_occurred_series.is_empty()
        {
            model
        } else {
            bound = model
                .with_covariates(&active_covariates.numeric)?
                .with_categorical_covariates(&active_covariates.categorical)?;
            &bound
        };
        let individual = covariate_model.individual_values(eta)?;
        let initial = initial_state::value_style(model, subject, eta)?;
        let recompute = |covariate_values: &ActiveCovariates| -> Result<(ForwardValue, ForwardValue, Option<ForwardValue>)> {
            let individual = model.with_covariates(&covariate_values.numeric)?
                .with_categorical_covariates(&covariate_values.categorical)?.individual_values(eta)?;
            Ok((individual.clearance, individual.volume, individual.absorption_rate))
        };
        Ok(simulate_subject_forward(
            model,
            subject,
            individual.clearance,
            individual.volume,
            individual.absorption_rate,
            &initial,
            dose_events::styles::value_style(model, eta).as_ref(),
            breakpoints,
            categorical_breakpoints,
            active_covariates,
            &recompute,
            None,
        )?
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect())
    }
    fn simulate_subject_with_group_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        group: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<Prediction>> {
        let (breakpoints, categorical_breakpoints, active_covariates) =
            initial_series_covariate_state(model, subject)?;
        let bound;
        let covariate_model = if model.series_backed_covariates.is_empty()
            && model.series_backed_categorical_covariates.is_empty()
            && model.has_covariate_occurred_series.is_empty()
        {
            model
        } else {
            bound = model
                .with_covariates(&active_covariates.numeric)?
                .with_categorical_covariates(&active_covariates.categorical)?;
            &bound
        };
        let individual = covariate_model.individual_values_with_group(eta, group)?;
        let initial = initial_state::InitialState::evaluate(model, subject, |time| {
            model.initial_state_with_group_value(eta, group, time)
        })?;
        let recompute = |covariate_values: &ActiveCovariates| -> Result<(ForwardValue, ForwardValue, Option<ForwardValue>)> {
            let individual = model.with_covariates(&covariate_values.numeric)?
                .with_categorical_covariates(&covariate_values.categorical)?.individual_values_with_group(eta, group)?;
            Ok((individual.clearance, individual.volume, individual.absorption_rate))
        };
        Ok(simulate_subject_forward(
            model,
            subject,
            individual.clearance,
            individual.volume,
            individual.absorption_rate,
            &initial,
            dose_events::styles::group_value(model, eta, group)?.as_ref(),
            breakpoints,
            categorical_breakpoints,
            active_covariates,
            &recompute,
            probes,
        )?
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect())
    }
    fn simulate_subject_with_joint_gradients_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<(Prediction, Vec<f64>)>> {
        let (breakpoints, categorical_breakpoints, active_covariates) =
            initial_series_covariate_state(model, subject)?;
        let bound;
        let covariate_model = if model.series_backed_covariates.is_empty()
            && model.series_backed_categorical_covariates.is_empty()
            && model.has_covariate_occurred_series.is_empty()
        {
            model
        } else {
            bound = model
                .with_covariates(&active_covariates.numeric)?
                .with_categorical_covariates(&active_covariates.categorical)?;
            &bound
        };
        let individual = covariate_model.differentiated_individual_values(eta)?;
        let cl = individual.clearance;
        let v = individual.volume;
        let ka = individual.absorption_rate;
        let initial = initial_state::first_order(model, subject, eta)?;
        let dose_context = dose_events::styles::first_order(model, eta);
        let recompute = |covariate_values: &ActiveCovariates| -> Result<(ForwardValue, ForwardValue, Option<ForwardValue>)> {
            let individual = model
                .with_covariates(&covariate_values.numeric)?
                .with_categorical_covariates(&covariate_values.categorical)?
                .differentiated_individual_values(eta)?;
            Ok((individual.clearance, individual.volume, individual.absorption_rate))
        };
        Ok(simulate_subject_forward(
            model,
            subject,
            cl,
            v,
            ka,
            &initial,
            dose_context.as_ref(),
            breakpoints,
            categorical_breakpoints,
            active_covariates,
            &recompute,
            probes,
        )?
        .into_iter()
        .map(|(prediction, value)| (prediction, value.derivatives))
        .collect())
    }
    #[allow(clippy::too_many_arguments)]
    fn simulate_subject_with_joint_derivatives_through_order_directed(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        max_order: u8,
        policy: GradingPolicy,
        fixed_direction: Option<&[f64]>,
        _generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<PredictionJointHigherOrderSensitivity>> {
        Ok(one_compartment_joint_through_order(
            model,
            subject,
            eta,
            max_order,
            policy,
            fixed_direction,
            |value| value,
        )?
        .into_iter()
        .map(|(prediction, dual)| PredictionJointHigherOrderSensitivity { prediction, dual })
        .collect())
    }
    #[allow(clippy::too_many_arguments)]
    fn second_order_pass(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        seeding: SecondOrderSeeding<'_>,
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
        carrier: CarrierChoice,
    ) -> Result<Vec<SecondOrderPrediction>> {
        second_order_pass::one_compartment(model, subject, eta, seeding, probes, carrier)
    }
}
/// The `one_compartment_linear` kernel's joint pass through `max_order` over the carrier `lift`
/// takes its seeded values into: the plain carrier (`|value| value`, the production pass) or the
/// log-space one (issue #357's rerun). The same seeds and the same kernel loop either way.
#[allow(clippy::too_many_arguments)]
pub(crate) fn one_compartment_joint_through_order<C: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
    lift: impl Fn(HigherOrderDual) -> C + Copy,
) -> Result<Vec<(Prediction, C)>> {
    let seeding = mantra_model::JointJetSeeding {
        policy,
        fixed_direction,
        max_order,
    };
    let truncate = move |value: HigherOrderDual| {
        if max_order == 3 {
            value.truncate_to_third_order()
        } else {
            value
        }
    };
    let (breakpoints, categorical_breakpoints, active_covariates) =
        initial_series_covariate_state(model, subject)?;
    let bound;
    let covariate_model = if model.series_backed_covariates.is_empty()
        && model.series_backed_categorical_covariates.is_empty()
        && model.has_covariate_occurred_series.is_empty()
    {
        model
    } else {
        bound = model
            .with_covariates(&active_covariates.numeric)?
            .with_categorical_covariates(&active_covariates.categorical)?;
        &bound
    };
    let individual = covariate_model.joint_higher_order_individual_values_seeded(eta, &seeding)?;
    let initial: initial_state::InitialState<C> =
        initial_state::joint_higher_order(model, subject, eta, max_order, policy, fixed_direction)?
            .map(|amounts| {
                amounts
                    .into_iter()
                    .map(|amount| amount.map(|value| lift(truncate(value))))
                    .collect()
            });
    let cl = lift(truncate(individual.clearance));
    let v = lift(truncate(individual.volume));
    let ka = individual
        .absorption_rate
        .map(|value| lift(truncate(value)));
    let recompute = |covariate_values: &ActiveCovariates| -> Result<(C, C, Option<C>)> {
        let individual = model
            .with_covariates(&covariate_values.numeric)?
            .with_categorical_covariates(&covariate_values.categorical)?
            .joint_higher_order_individual_values_seeded(eta, &seeding)?;
        Ok((
            lift(truncate(individual.clearance)),
            lift(truncate(individual.volume)),
            individual
                .absorption_rate
                .map(|value| lift(truncate(value))),
        ))
    };
    simulate_subject_forward(
        model,
        subject,
        cl,
        v,
        ka,
        &initial,
        dose_events::styles::joint_higher_order(model, eta, max_order, policy, fixed_direction)
            .map(|context| context.lowered(lift))
            .as_ref(),
        breakpoints,
        categorical_breakpoints,
        active_covariates,
        &recompute,
        None,
    )
}
impl KernelDispatch for GenericOdeDispatch {
    fn simulate_subject(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<Prediction>> {
        // Plain `bdf` (no sensitivity equations) via `solve_ode_segment_value_only` (issue
        // #117). This used to always route through the sensitivity-computing `bdf_sens` path
        // and discard the derivatives, on the premise that diffsol's native sensitivities were
        // "natively and cheaply" computed regardless; solver telemetry (issues #112/#116)
        // measured that premise false for this workload (~7.4 Newton iterations/step on
        // `bdf_sens`, close to diffsol's default cap of 10, vs ~1.1-1.15 for this module's
        // hand-rolled second/higher-order paths) and found this exact call site — value-only,
        // no need for `d(state)/d(theta)` at all — responsible for the majority of a fit's
        // total BDF step count.
        if generic_ode_exponential::selected(model, generic_ode_solver) {
            // Values only, so no tangent (issue #434): the exponential's scaling and every value
            // it computes read the value parts alone, so these are the bits a first-order seed
            // gives, without carrying and discarding a tangent per parameter and effect through
            // every matrix product (about half of an `lbfgs` fit on `warfarin_ode_laplace`).
            let (fixed, random) = model.seed_value(eta, None, None, None, &[]);
            return generic_ode_exponential::simulate_subject_values(
                model, subject, &fixed, &random, None,
            );
        }
        let (fixed, random) = ode::seed_for_values(model, eta, None);
        Ok(ode::simulate_subject_ode_forward(
            model,
            subject,
            &fixed,
            &random,
            true,
            generic_ode_solver,
            None,
        )?
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect())
    }
    fn simulate_subject_with_group_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        group: &[f64],
        generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<Prediction>> {
        // Same value-only path as `simulate_subject` (issue #117's own rationale above applies
        // unchanged); `random` here additionally carries the subject's resolved group vector
        // (issue #81 axis 1, phase 4b-i), which `initial_state_forward` and every `individual`/
        // `state` leaf inside the ODE's own derivative/individual-parameter expressions resolve
        // exactly like any other id in the map — no change needed to `simulate_subject_ode_forward`
        // itself.
        if generic_ode_exponential::selected(model, generic_ode_solver) {
            // Values only, at no tangent width, as `simulate_subject` (issue #434).
            let (fixed, random) = model.seed_value(eta, None, None, Some(group), &[]);
            return generic_ode_exponential::simulate_subject_values(
                model, subject, &fixed, &random, probes,
            );
        }
        // A probe reports its gradient, whose width is the seed's.
        let (fixed, random) = match &probes {
            None => ode::seed_for_values(model, eta, Some(group)),
            Some(_) => ode::seed_fixed_and_random_with_group(model, eta, group),
        };
        Ok(ode::simulate_subject_ode_forward(
            model,
            subject,
            &fixed,
            &random,
            true,
            generic_ode_solver,
            probes,
        )?
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect())
    }
    fn simulate_subject_with_joint_gradients_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<(Prediction, Vec<f64>)>> {
        let (fixed, random) = ode::seed_fixed_and_random(model, eta);
        let predictions = if generic_ode_exponential::selected(model, generic_ode_solver) {
            generic_ode_exponential::simulate_subject_forward(
                model, subject, &fixed, &random, probes,
            )?
        } else {
            ode::simulate_subject_ode_forward(
                model,
                subject,
                &fixed,
                &random,
                false,
                generic_ode_solver,
                probes,
            )?
        };
        Ok(predictions
            .into_iter()
            .map(|(prediction, value)| (prediction, value.derivatives))
            .collect())
    }
    #[allow(clippy::too_many_arguments)]
    fn simulate_subject_with_joint_derivatives_through_order_directed(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        max_order: u8,
        policy: GradingPolicy,
        fixed_direction: Option<&[f64]>,
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<PredictionJointHigherOrderSensitivity>> {
        let (fixed, random) = ode::seed_joint_higher_order_through_directed(
            model,
            eta,
            max_order,
            policy,
            fixed_direction,
        );
        let predictions = if generic_ode_exponential::selected(model, generic_ode_solver) {
            generic_ode_exponential::simulate_subject_forward(
                model, subject, &fixed, &random, None,
            )?
        } else {
            ode::simulate_subject_ode_forward_higher_order(
                model,
                subject,
                &fixed,
                &random,
                generic_ode_solver,
            )?
        };
        Ok(predictions
            .into_iter()
            .map(|(prediction, dual)| PredictionJointHigherOrderSensitivity { prediction, dual })
            .collect())
    }
    #[allow(clippy::too_many_arguments)]
    fn second_order_pass(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        seeding: SecondOrderSeeding<'_>,
        generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
        carrier: CarrierChoice,
    ) -> Result<Vec<SecondOrderPrediction>> {
        if generic_ode_exponential::selected(model, generic_ode_solver) {
            return second_order_pass::generic_ode_exponential(
                model, subject, eta, seeding, probes, carrier,
            );
        }
        // The augmented solve has its own fixed-width path (`ode::FixedWidthRhs`). A group vector
        // widens the seeded `random` map and nothing else: every leaf resolves a group id like
        // any other (issue #81 axis 1 phase 4b-ii-A).
        let (fixed, random) = seeding.leaf_maps(model, eta);
        Ok(ode::simulate_subject_ode_forward_second_order_probing(
            model,
            subject,
            &fixed,
            &random,
            generic_ode_solver,
            telemetry::SolveOrder::Second,
            probes,
        )?
        .into_iter()
        .map(|(prediction, value)| {
            let (gradient, hessian) = value.into_gradient_and_hessian();
            SecondOrderPrediction {
                prediction,
                gradient,
                hessian,
                binary_units: None,
            }
        })
        .collect())
    }
}
impl KernelDispatch for MammillaryLinearDispatch {
    fn simulate_subject(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<Prediction>> {
        let CompiledComponent::MammillaryLinear(kernel) = &model.kernel else {
            unreachable!("kernel_dispatch only calls this for a MammillaryLinear plan")
        };
        let (breakpoints, categorical_breakpoints, active_covariates) =
            initial_series_covariate_state(model, subject)?;
        let bound;
        let covariate_model = if model.series_backed_covariates.is_empty()
            && model.series_backed_categorical_covariates.is_empty()
            && model.has_covariate_occurred_series.is_empty()
        {
            model
        } else {
            bound = model
                .with_covariates(&active_covariates.numeric)?
                .with_categorical_covariates(&active_covariates.categorical)?;
            &bound
        };
        let values = covariate_model.mammillary_values(eta)?;
        let (central_cl, central_v, peripherals, depots, absorption_values) =
            mammillary::unpack(values, kernel);
        let initial = initial_state::value_style(model, subject, eta)?;
        let recompute =
            |covariate_values: &ActiveCovariates| -> Result<MammillaryValues<ForwardValue>> {
                let values = model
                    .with_covariates(&covariate_values.numeric)?
                    .with_categorical_covariates(&covariate_values.categorical)?
                    .mammillary_values(eta)?;
                Ok(mammillary::unpack(values, kernel))
            };
        Ok(mammillary::simulate_subject_forward(
            model,
            subject,
            central_cl,
            central_v,
            peripherals,
            depots,
            absorption_values,
            &initial,
            dose_events::styles::value_style(model, eta).as_ref(),
            breakpoints,
            categorical_breakpoints,
            active_covariates,
            &recompute,
            None,
        )?
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect())
    }
    fn simulate_subject_with_group_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        group: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<Prediction>> {
        let CompiledComponent::MammillaryLinear(kernel) = &model.kernel else {
            unreachable!("kernel_dispatch only calls this for a MammillaryLinear plan")
        };
        let (breakpoints, categorical_breakpoints, active_covariates) =
            initial_series_covariate_state(model, subject)?;
        let bound;
        let covariate_model = if model.series_backed_covariates.is_empty()
            && model.series_backed_categorical_covariates.is_empty()
            && model.has_covariate_occurred_series.is_empty()
        {
            model
        } else {
            bound = model
                .with_covariates(&active_covariates.numeric)?
                .with_categorical_covariates(&active_covariates.categorical)?;
            &bound
        };
        let values = covariate_model.mammillary_values_with_group(eta, group)?;
        let (central_cl, central_v, peripherals, depots, absorption_values) =
            mammillary::unpack(values, kernel);
        let initial = initial_state::InitialState::evaluate(model, subject, |time| {
            model.initial_state_with_group_value(eta, group, time)
        })?;
        let recompute =
            |covariate_values: &ActiveCovariates| -> Result<MammillaryValues<ForwardValue>> {
                let values = model
                    .with_covariates(&covariate_values.numeric)?
                    .with_categorical_covariates(&covariate_values.categorical)?
                    .mammillary_values_with_group(eta, group)?;
                Ok(mammillary::unpack(values, kernel))
            };
        Ok(mammillary::simulate_subject_forward(
            model,
            subject,
            central_cl,
            central_v,
            peripherals,
            depots,
            absorption_values,
            &initial,
            dose_events::styles::group_value(model, eta, group)?.as_ref(),
            breakpoints,
            categorical_breakpoints,
            active_covariates,
            &recompute,
            probes,
        )?
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect())
    }
    fn simulate_subject_with_joint_gradients_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<(Prediction, Vec<f64>)>> {
        let CompiledComponent::MammillaryLinear(kernel) = &model.kernel else {
            unreachable!("kernel_dispatch only calls this for a MammillaryLinear plan")
        };
        let (breakpoints, categorical_breakpoints, active_covariates) =
            initial_series_covariate_state(model, subject)?;
        let bound;
        let covariate_model = if model.series_backed_covariates.is_empty()
            && model.series_backed_categorical_covariates.is_empty()
            && model.has_covariate_occurred_series.is_empty()
        {
            model
        } else {
            bound = model
                .with_covariates(&active_covariates.numeric)?
                .with_categorical_covariates(&active_covariates.categorical)?;
            &bound
        };
        let values = covariate_model.differentiated_mammillary_values(eta)?;
        let (central_cl, central_v, peripherals, depots, absorption_values) =
            mammillary::unpack(values, kernel);
        let initial = initial_state::first_order(model, subject, eta)?;
        let recompute =
            |covariate_values: &ActiveCovariates| -> Result<MammillaryValues<ForwardValue>> {
                let values = model
                    .with_covariates(&covariate_values.numeric)?
                    .with_categorical_covariates(&covariate_values.categorical)?
                    .differentiated_mammillary_values(eta)?;
                Ok(mammillary::unpack(values, kernel))
            };
        Ok(mammillary::simulate_subject_forward(
            model,
            subject,
            central_cl,
            central_v,
            peripherals,
            depots,
            absorption_values,
            &initial,
            dose_events::styles::first_order(model, eta).as_ref(),
            breakpoints,
            categorical_breakpoints,
            active_covariates,
            &recompute,
            probes,
        )?
        .into_iter()
        .map(|(prediction, value)| (prediction, value.derivatives))
        .collect())
    }
    #[allow(clippy::too_many_arguments)]
    fn simulate_subject_with_joint_derivatives_through_order_directed(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        max_order: u8,
        policy: GradingPolicy,
        fixed_direction: Option<&[f64]>,
        _generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<PredictionJointHigherOrderSensitivity>> {
        Ok(mammillary_joint_through_order(
            model,
            subject,
            eta,
            max_order,
            policy,
            fixed_direction,
            |value| value,
        )?
        .into_iter()
        .map(|(prediction, dual)| PredictionJointHigherOrderSensitivity {
            prediction,
            dual: if max_order == 3 {
                dual.truncate_to_third_order()
            } else {
                dual
            },
        })
        .collect())
    }
    #[allow(clippy::too_many_arguments)]
    fn second_order_pass(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        seeding: SecondOrderSeeding<'_>,
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
        carrier: CarrierChoice,
    ) -> Result<Vec<SecondOrderPrediction>> {
        second_order_pass::mammillary(model, subject, eta, seeding, probes, carrier)
    }
}
/// The `mammillary_linear` kernel's joint pass through `max_order` over the carrier `lift` takes
/// its seeded values into, as [`one_compartment_joint_through_order`]: the plain carrier in
/// production, the log-space one in issue #357's rerun. A third-order pass's rows are truncated by
/// the caller, as before.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mammillary_joint_through_order<C: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
    lift: impl Fn(HigherOrderDual) -> C + Copy,
) -> Result<Vec<(Prediction, C)>> {
    let seeding = mantra_model::JointJetSeeding {
        policy,
        fixed_direction,
        max_order,
    };
    let CompiledComponent::MammillaryLinear(kernel) = &model.kernel else {
        unreachable!("kernel_dispatch only calls this for a MammillaryLinear plan")
    };
    let (breakpoints, categorical_breakpoints, active_covariates) =
        initial_series_covariate_state(model, subject)?;
    let bound;
    let covariate_model = if model.series_backed_covariates.is_empty()
        && model.series_backed_categorical_covariates.is_empty()
        && model.has_covariate_occurred_series.is_empty()
    {
        model
    } else {
        bound = model
            .with_covariates(&active_covariates.numeric)?
            .with_categorical_covariates(&active_covariates.categorical)?;
        &bound
    };
    let values = covariate_model.joint_higher_order_mammillary_values_seeded(eta, &seeding)?;
    let (central_cl, central_v, peripherals, depots, absorption_values) =
        mammillary::unpack(values.into_iter().map(lift).collect(), kernel);
    let initial = {
        let amounts = initial_state::joint_higher_order(
            model,
            subject,
            eta,
            max_order,
            policy,
            fixed_direction,
        )?;
        amounts.map(|amounts| {
            amounts
                .into_iter()
                .map(|amount| {
                    amount.map(|value| {
                        lift(if max_order == 3 {
                            value.truncate_to_third_order()
                        } else {
                            value
                        })
                    })
                })
                .collect()
        })
    };
    let recompute = |covariate_values: &ActiveCovariates| -> Result<MammillaryValues<C>> {
        let values = model
            .with_covariates(&covariate_values.numeric)?
            .with_categorical_covariates(&covariate_values.categorical)?
            .joint_higher_order_mammillary_values_seeded(eta, &seeding)?;
        Ok(mammillary::unpack(
            values.into_iter().map(lift).collect(),
            kernel,
        ))
    };
    mammillary::simulate_subject_forward(
        model,
        subject,
        central_cl,
        central_v,
        peripherals,
        depots,
        absorption_values,
        &initial,
        dose_events::styles::joint_higher_order(model, eta, max_order, policy, fixed_direction)
            .map(|context| context.lowered(lift))
            .as_ref(),
        breakpoints,
        categorical_breakpoints,
        active_covariates,
        &recompute,
        None,
    )
}
/// The joint pass's declared initial amounts through `max_order`, each taken into the carrier
/// `lift` takes seeded values into (issue #357), a third-order pass's truncated first, as each
/// kernel's pass truncates them.
#[allow(clippy::too_many_arguments)]
fn joint_initial_through_order<C: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
    lift: impl Fn(HigherOrderDual) -> C + Copy,
) -> Result<initial_state::InitialState<C>> {
    Ok(
        initial_state::joint_higher_order(model, subject, eta, max_order, policy, fixed_direction)?
            .map(|amounts| {
                amounts
                    .into_iter()
                    .map(|amount| {
                        amount.map(|value| {
                            lift(if max_order == 3 {
                                value.truncate_to_third_order()
                            } else {
                                value
                            })
                        })
                    })
                    .collect()
            }),
    )
}

/// The `one_compartment_michaelis_menten` kernel's joint pass through `max_order` over the
/// carrier `lift` takes its seeded values into, as [`one_compartment_joint_through_order`]: the
/// plain carrier in production, the log-space one in issue #357's rerun. A third-order pass's
/// rows are truncated by the caller.
#[allow(clippy::too_many_arguments)]
pub(crate) fn michaelis_menten_joint_through_order<C: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
    lift: impl Fn(HigherOrderDual) -> C + Copy,
) -> Result<Vec<(Prediction, C)>> {
    let seeding = mantra_model::JointJetSeeding {
        policy,
        fixed_direction,
        max_order,
    };
    let values = model.joint_higher_order_michaelis_menten_values_seeded(eta, &seeding)?;
    let (vmax, km, volume) = michaelis_menten::unpack(values.into_iter().map(lift).collect());
    let initial = joint_initial_through_order(
        model,
        subject,
        eta,
        max_order,
        policy,
        fixed_direction,
        lift,
    )?;
    michaelis_menten::simulate_subject_forward(
        model,
        subject,
        vmax,
        km,
        volume,
        &initial,
        dose_events::styles::joint_higher_order(model, eta, max_order, policy, fixed_direction)
            .map(|context| context.lowered(lift))
            .as_ref(),
        None,
    )
}

/// The `one_compartment_zero_order_elimination` kernel's joint pass through `max_order` over the
/// carrier `lift` takes its seeded values into, as [`michaelis_menten_joint_through_order`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn zero_order_elimination_joint_through_order<C: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
    lift: impl Fn(HigherOrderDual) -> C + Copy,
) -> Result<Vec<(Prediction, C)>> {
    let seeding = mantra_model::JointJetSeeding {
        policy,
        fixed_direction,
        max_order,
    };
    let values = model.joint_higher_order_zero_order_elimination_values_seeded(eta, &seeding)?;
    let (k0, volume) = zero_order_elimination::unpack(values.into_iter().map(lift).collect());
    let initial = joint_initial_through_order(
        model,
        subject,
        eta,
        max_order,
        policy,
        fixed_direction,
        lift,
    )?;
    zero_order_elimination::simulate_subject_forward(
        model,
        subject,
        k0,
        volume,
        &initial,
        dose_events::styles::joint_higher_order(model, eta, max_order, policy, fixed_direction)
            .map(|context| context.lowered(lift))
            .as_ref(),
        None,
    )
}

/// The `transit_absorption_linear` kernel's joint pass through `max_order` over the carrier
/// `lift` takes its seeded values into, as [`michaelis_menten_joint_through_order`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn transit_absorption_joint_through_order<C: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
    lift: impl Fn(HigherOrderDual) -> C + Copy,
) -> Result<Vec<(Prediction, C)>> {
    let seeding = mantra_model::JointJetSeeding {
        policy,
        fixed_direction,
        max_order,
    };
    let values = model.higher_order_dual_transit_absorption_values_seeded(eta, &seeding)?;
    let initial = joint_initial_through_order(
        model,
        subject,
        eta,
        max_order,
        policy,
        fixed_direction,
        lift,
    )?;
    transit_absorption::simulate_subject_forward(
        model,
        subject,
        lift(values.central_clearance),
        lift(values.central_volume),
        values
            .peripherals
            .into_iter()
            .map(|(clearance, volume)| (lift(clearance), lift(volume)))
            .collect(),
        lift(values.transit_rate),
        lift(values.transit_shape),
        values.bioavailability.map(lift),
        &initial,
        dose_events::styles::joint_higher_order(model, eta, max_order, policy, fixed_direction)
            .map(|context| context.lowered(lift))
            .as_ref(),
        None,
    )
}
impl KernelDispatch for OneCompartmentMichaelisMentenDispatch {
    fn simulate_subject(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<Prediction>> {
        let values = model.michaelis_menten_values(eta)?;
        let (vmax, km, volume) = michaelis_menten::unpack(values);
        let initial = initial_state::value_style(model, subject, eta)?;
        Ok(michaelis_menten::simulate_subject_forward(
            model,
            subject,
            vmax,
            km,
            volume,
            &initial,
            dose_events::styles::value_style(model, eta).as_ref(),
            None,
        )?
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect())
    }
    fn simulate_subject_with_group_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        group: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<Prediction>> {
        let values = model.michaelis_menten_values_with_group(eta, group)?;
        let (vmax, km, volume) = michaelis_menten::unpack(values);
        let initial = initial_state::InitialState::evaluate(model, subject, |time| {
            model.initial_state_with_group_value(eta, group, time)
        })?;
        Ok(michaelis_menten::simulate_subject_forward(
            model,
            subject,
            vmax,
            km,
            volume,
            &initial,
            dose_events::styles::group_value(model, eta, group)?.as_ref(),
            probes,
        )?
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect())
    }
    fn simulate_subject_with_joint_gradients_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<(Prediction, Vec<f64>)>> {
        let values = model.differentiated_michaelis_menten_values(eta)?;
        let (vmax, km, volume) = michaelis_menten::unpack(values);
        let initial = initial_state::first_order(model, subject, eta)?;
        Ok(michaelis_menten::simulate_subject_forward(
            model,
            subject,
            vmax,
            km,
            volume,
            &initial,
            dose_events::styles::first_order(model, eta).as_ref(),
            probes,
        )?
        .into_iter()
        .map(|(prediction, value)| (prediction, value.derivatives))
        .collect())
    }
    #[allow(clippy::too_many_arguments)]
    fn simulate_subject_with_joint_derivatives_through_order_directed(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        max_order: u8,
        policy: GradingPolicy,
        fixed_direction: Option<&[f64]>,
        _generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<PredictionJointHigherOrderSensitivity>> {
        Ok(michaelis_menten_joint_through_order(
            model,
            subject,
            eta,
            max_order,
            policy,
            fixed_direction,
            |value| value,
        )?
        .into_iter()
        .map(|(prediction, dual)| PredictionJointHigherOrderSensitivity {
            prediction,
            dual: if max_order == 3 {
                dual.truncate_to_third_order()
            } else {
                dual
            },
        })
        .collect())
    }
    #[allow(clippy::too_many_arguments)]
    fn second_order_pass(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        seeding: SecondOrderSeeding<'_>,
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
        carrier: CarrierChoice,
    ) -> Result<Vec<SecondOrderPrediction>> {
        second_order_pass::michaelis_menten(model, subject, eta, seeding, probes, carrier)
    }
}
impl KernelDispatch for OneCompartmentZeroOrderEliminationDispatch {
    fn simulate_subject(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<Prediction>> {
        let values = model.zero_order_elimination_values(eta)?;
        let (k0, volume) = zero_order_elimination::unpack(values);
        let initial = initial_state::value_style(model, subject, eta)?;
        Ok(zero_order_elimination::simulate_subject_forward(
            model,
            subject,
            k0,
            volume,
            &initial,
            dose_events::styles::value_style(model, eta).as_ref(),
            None,
        )?
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect())
    }
    fn simulate_subject_with_group_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        group: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<Prediction>> {
        let values = model.zero_order_elimination_values_with_group(eta, group)?;
        let (k0, volume) = zero_order_elimination::unpack(values);
        let initial = initial_state::InitialState::evaluate(model, subject, |time| {
            model.initial_state_with_group_value(eta, group, time)
        })?;
        Ok(zero_order_elimination::simulate_subject_forward(
            model,
            subject,
            k0,
            volume,
            &initial,
            dose_events::styles::group_value(model, eta, group)?.as_ref(),
            probes,
        )?
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect())
    }
    fn simulate_subject_with_joint_gradients_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<(Prediction, Vec<f64>)>> {
        let values = model.differentiated_zero_order_elimination_values(eta)?;
        let (k0, volume) = zero_order_elimination::unpack(values);
        let initial = initial_state::first_order(model, subject, eta)?;
        Ok(zero_order_elimination::simulate_subject_forward(
            model,
            subject,
            k0,
            volume,
            &initial,
            dose_events::styles::first_order(model, eta).as_ref(),
            probes,
        )?
        .into_iter()
        .map(|(prediction, value)| (prediction, value.derivatives))
        .collect())
    }
    #[allow(clippy::too_many_arguments)]
    fn simulate_subject_with_joint_derivatives_through_order_directed(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        max_order: u8,
        policy: GradingPolicy,
        fixed_direction: Option<&[f64]>,
        _generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<PredictionJointHigherOrderSensitivity>> {
        Ok(zero_order_elimination_joint_through_order(
            model,
            subject,
            eta,
            max_order,
            policy,
            fixed_direction,
            |value| value,
        )?
        .into_iter()
        .map(|(prediction, dual)| PredictionJointHigherOrderSensitivity {
            prediction,
            dual: if max_order == 3 {
                dual.truncate_to_third_order()
            } else {
                dual
            },
        })
        .collect())
    }
    #[allow(clippy::too_many_arguments)]
    fn second_order_pass(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        seeding: SecondOrderSeeding<'_>,
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
        carrier: CarrierChoice,
    ) -> Result<Vec<SecondOrderPrediction>> {
        second_order_pass::zero_order_elimination(model, subject, eta, seeding, probes, carrier)
    }
}
impl KernelDispatch for TransitAbsorptionLinearDispatch {
    fn simulate_subject(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<Prediction>> {
        let values = model.transit_absorption_values(eta)?;
        let initial = initial_state::value_style(model, subject, eta)?;
        Ok(transit_absorption::simulate_subject_forward(
            model,
            subject,
            values.central_clearance,
            values.central_volume,
            values.peripherals,
            values.transit_rate,
            values.transit_shape,
            values.bioavailability,
            &initial,
            dose_events::styles::value_style(model, eta).as_ref(),
            None,
        )?
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect())
    }
    fn simulate_subject_with_group_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        group: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<Prediction>> {
        let values = model.transit_absorption_values_with_group(eta, group)?;
        let initial = initial_state::InitialState::evaluate(model, subject, |time| {
            model.initial_state_with_group_value(eta, group, time)
        })?;
        Ok(transit_absorption::simulate_subject_forward(
            model,
            subject,
            values.central_clearance,
            values.central_volume,
            values.peripherals,
            values.transit_rate,
            values.transit_shape,
            values.bioavailability,
            &initial,
            dose_events::styles::group_value(model, eta, group)?.as_ref(),
            probes,
        )?
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect())
    }
    fn simulate_subject_with_joint_gradients_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<(Prediction, Vec<f64>)>> {
        let values = model.differentiated_transit_absorption_values(eta)?;
        let initial = initial_state::first_order(model, subject, eta)?;
        Ok(transit_absorption::simulate_subject_forward(
            model,
            subject,
            values.central_clearance,
            values.central_volume,
            values.peripherals,
            values.transit_rate,
            values.transit_shape,
            values.bioavailability,
            &initial,
            dose_events::styles::first_order(model, eta).as_ref(),
            probes,
        )?
        .into_iter()
        .map(|(prediction, value)| (prediction, value.derivatives))
        .collect())
    }
    #[allow(clippy::too_many_arguments)]
    fn simulate_subject_with_joint_derivatives_through_order_directed(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        max_order: u8,
        policy: GradingPolicy,
        fixed_direction: Option<&[f64]>,
        _generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<PredictionJointHigherOrderSensitivity>> {
        Ok(transit_absorption_joint_through_order(
            model,
            subject,
            eta,
            max_order,
            policy,
            fixed_direction,
            |value| value,
        )?
        .into_iter()
        .map(|(prediction, dual)| PredictionJointHigherOrderSensitivity {
            prediction,
            dual: if max_order == 3 {
                dual.truncate_to_third_order()
            } else {
                dual
            },
        })
        .collect())
    }
    #[allow(clippy::too_many_arguments)]
    fn second_order_pass(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        seeding: SecondOrderSeeding<'_>,
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
        carrier: CarrierChoice,
    ) -> Result<Vec<SecondOrderPrediction>> {
        second_order_pass::transit_absorption(model, subject, eta, seeding, probes, carrier)
    }
}
impl KernelDispatch for MatrixExponentialDispatch {
    fn simulate_subject(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<Prediction>> {
        let (fixed, random) = ode::seed_for_values(model, eta, None);
        Ok(matrix_exponential::simulate_subject_forward(
            model,
            subject,
            &fixed,
            &random,
            dose_events::styles::seeded(model, &fixed, &random).as_ref(),
            None,
        )?
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect())
    }
    fn simulate_subject_with_group_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        group: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<Prediction>> {
        let (fixed, random) = match &probes {
            None => ode::seed_for_values(model, eta, Some(group)),
            Some(_) => ode::seed_fixed_and_random_with_group(model, eta, group),
        };
        Ok(matrix_exponential::simulate_subject_forward(
            model,
            subject,
            &fixed,
            &random,
            dose_events::styles::seeded(model, &fixed, &random).as_ref(),
            probes,
        )?
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect())
    }
    fn simulate_subject_with_joint_gradients_probing(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
    ) -> Result<Vec<(Prediction, Vec<f64>)>> {
        let (fixed, random) = ode::seed_fixed_and_random(model, eta);
        Ok(matrix_exponential::simulate_subject_forward(
            model,
            subject,
            &fixed,
            &random,
            dose_events::styles::seeded(model, &fixed, &random).as_ref(),
            probes,
        )?
        .into_iter()
        .map(|(prediction, value)| (prediction, value.derivatives))
        .collect())
    }
    #[allow(clippy::too_many_arguments)]
    fn simulate_subject_with_joint_derivatives_through_order_directed(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        max_order: u8,
        policy: GradingPolicy,
        fixed_direction: Option<&[f64]>,
        _generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<PredictionJointHigherOrderSensitivity>> {
        let (fixed, random) = ode::seed_joint_higher_order_through_directed(
            model,
            eta,
            max_order,
            policy,
            fixed_direction,
        );
        Ok(matrix_exponential::simulate_subject_forward(
            model,
            subject,
            &fixed,
            &random,
            dose_events::styles::seeded(model, &fixed, &random).as_ref(),
            None,
        )?
        .into_iter()
        .map(|(prediction, dual)| PredictionJointHigherOrderSensitivity {
            prediction,
            dual: if max_order == 3 {
                dual.truncate_to_third_order()
            } else {
                dual
            },
        })
        .collect())
    }
    #[allow(clippy::too_many_arguments)]
    fn second_order_pass(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        seeding: SecondOrderSeeding<'_>,
        _generic_ode_solver: GenericOdeSolverPolicy,
        probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
        carrier: CarrierChoice,
    ) -> Result<Vec<SecondOrderPrediction>> {
        second_order_pass::matrix_exponential(model, subject, eta, seeding, probes, carrier)
    }
}
pub fn simulate_subject_with_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionSensitivity>> {
    reject_occasion_level_random_effects(model, "simulate_subject_with_sensitivities")?;
    reject_group_level_random_effects(model, "simulate_subject_with_sensitivities")?;
    // Issue #81 axis 3 phase 4a: this function only differentiates `pred` w.r.t. `eta` — it never
    // touches `ResidualError` at all, so a Subject-level residual-effect binding is already fully
    // transparent to it; the narrower guard just lets its real callers (`conditional_nll_gradient`,
    // `subject_data_fisher_information` via `eta_first_order_sensitivities`) reach it.
    reject_non_subject_residual_effect_bindings(model, "simulate_subject_with_sensitivities")?;
    reject_iov_lumped(model, "simulate_subject_with_sensitivities")?;
    kernel_dispatch(&model.kernel).simulate_subject_with_sensitivities(
        model,
        subject,
        eta,
        generic_ode_solver,
    )
}

/// Trajectory probes with their exact first-order gradient (issue #65, parametric sensitivity):
/// the first-order sibling of [`evaluate_probes`]. `subject` must already carry its
/// `EventKind::AnalysisProbe` records. Each returned [`derived_metrics::probe::TrajectoryPoint`]'s
/// `gradient` is the derivative of the endpoint read-out in the joint
/// `[fixed_log_coordinates(); eta_ids]` coordinate of [`PredictionSensitivity`], through the very
/// same forward pass `simulate_subject_with_sensitivities` runs (never a second implementation),
/// and carries the same rejections (occasion, group, IOV-lumped and non-subject residual bindings).
pub(crate) fn evaluate_probes_with_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<derived_metrics::probe::TrajectoryPoint>> {
    const WHO: &str = "evaluate_probes_with_sensitivities";
    reject_occasion_level_random_effects(model, WHO)?;
    reject_group_level_random_effects(model, WHO)?;
    reject_non_subject_residual_effect_bindings(model, WHO)?;
    reject_iov_lumped(model, WHO)?;
    let bound;
    let model = if let Some(plan) = covariates::bind_subject_covariates(model, subject)? {
        bound = plan;
        &bound
    } else {
        model
    };
    let mut probes = Vec::new();
    kernel_dispatch(&model.kernel).simulate_subject_with_joint_gradients_probing(
        model,
        subject,
        eta,
        generic_ode_solver,
        Some(&mut probes),
    )?;
    Ok(probes)
}

/// A prediction and its exact directional (Jacobian-vector-product) forward sensitivities — the
/// matrix-free sibling of `PredictionSensitivity` (issue #128). `directional_derivatives[j]` is
/// `d(prediction)/dv` for the caller-supplied direction `directions[j]` passed to
/// `simulate_subject_with_directional_sensitivities`, a vector in the same
/// `[fixed_log_coordinates(); eta_ids]` joint coordinate `PredictionSensitivity` uses — never the
/// full dense Jacobian, regardless of how many directions are requested.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionDirectionalSensitivity {
    pub prediction: Prediction,
    pub directional_derivatives: Vec<f64>,
}

/// The directional (matrix-free) sibling of `simulate_subject_with_sensitivities` (issue #128):
/// computes `d(prediction)/dv` for each of `directions` via one augmented diffsol solve carrying
/// `directions.len()` tangent columns (`ode::solve_ode_segment_directional`/
/// `solve_ode_run_directional`), instead of diffsol's native dense sensitivity augmentation, which
/// always integrates `fixed_parameter_ids.len() + eta_ids.len()` columns regardless of how many a
/// caller actually needs. `GenericOde`-only, matching this primitive's scope (issue #128's title) —
/// the five analytical kernels' dense sensitivity matrices are already cheap, so a directional
/// primitive was never the point for them.
pub fn simulate_subject_with_directional_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    directions: &[Vec<f64>],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionDirectionalSensitivity>> {
    generic_ode_exponential::reject(
        model,
        generic_ode_solver,
        "simulate_subject_with_directional_sensitivities",
    )?;
    reject_occasion_level_random_effects(model, "simulate_subject_with_directional_sensitivities")?;
    reject_group_level_random_effects(model, "simulate_subject_with_directional_sensitivities")?;
    reject_residual_effect_bindings(model, "simulate_subject_with_directional_sensitivities")?;
    reject_leaf_reads_without_derivative_support(
        model,
        "simulate_subject_with_directional_sensitivities",
    )?;
    reject_iov_lumped(model, "simulate_subject_with_directional_sensitivities")?;
    reject_time_varying_inputs_except_dose_inputs(
        model,
        "simulate_subject_with_directional_sensitivities",
    )?;
    // A direction is a tangent of the joint `[fixed; eta]` coordinate: one of another length is
    // refused by name, never indexed past its end.
    let joint = model.fixed_parameter_ids.len() + model.eta_ids.len();
    if eta.len() != model.eta_ids.len() {
        return Err(MantraError::Validation(format!(
            "simulate_subject_with_directional_sensitivities: {} random-effect values for the \
             model's {}",
            eta.len(),
            model.eta_ids.len()
        )));
    }
    if let Some((j, direction)) = directions
        .iter()
        .enumerate()
        .find(|(_, d)| d.len() != joint)
    {
        return Err(MantraError::Validation(format!(
            "simulate_subject_with_directional_sensitivities: direction {j} has {} entries; a \
             direction is a tangent of the joint coordinate (the {} fixed parameters, then the \
             {} random effects), {joint} entries",
            direction.len(),
            model.fixed_parameter_ids.len(),
            model.eta_ids.len()
        )));
    }
    match &model.kernel {
        CompiledComponent::GenericOde(_) => {
            let (fixed, random) = ode::seed_fixed_and_random_directional(model, eta, directions);
            Ok(ode::simulate_subject_ode_forward_directional(
                model,
                subject,
                &fixed,
                &random,
                generic_ode_solver,
            )?
            .into_iter()
            .map(|(prediction, value)| PredictionDirectionalSensitivity {
                prediction,
                directional_derivatives: value.derivatives,
            })
            .collect())
        }
        CompiledComponent::OneCompartmentLinear(_)
        | CompiledComponent::MammillaryLinear(_)
        | CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::TransitAbsorptionLinear(_)
        | CompiledComponent::MatrixExponential(_) => Err(MantraError::Unsupported(
            "directional sensitivities are a generic_ode-only research primitive (issue #128)"
                .into(),
        )),
    }
}

/// Exact directional derivative of the per-subject conditional-mode objective (`conditional_nll`)
/// along each of `directions` — the matrix-free sibling of `conditional_nll_joint_gradient_hessian`
/// (issue #128 round 2; round 1 was eta-prior-only). `directions` are vectors in the joint
/// `[fixed_log; residual_log; eta]` coordinate `conditional_nll_joint_gradient_hessian` uses
/// (`n = p + r + q`), not the `[fixed_log; eta]` coordinate `simulate_subject_with_directional_sensitivities`
/// itself takes — residual parameters never enter the `generic_ode` RHS, so they cannot be seeded
/// through `ode_derivative_forward` the way fixed/eta directions are, and are instead handled the
/// same "applied post hoc" way `conditional_nll_joint_gradient_hessian` handles them.
///
/// For a scalar objective `F`, the exact directional derivative along `v` is `gradient(F) . v`; no
/// cross term is needed here the way `conditional_nll_joint_gradient_hessian`'s Hessian needs one
/// (that Hessian's fixed/eta-residual cross block only exists because IT differentiates twice — a
/// first-order directional derivative never needs it). So this chains:
/// - the structural (fixed+eta) block through `simulate_subject_with_directional_sensitivities`'s
///   per-record `directional_derivatives`, exactly as round 1 did (`record_nll_joint_derivatives`'s
///   `local_gradient[0]` is the same `d(nll)/d(pred)` quantity round 1's `record_nll_derivatives`
///   already returned as `d1`);
/// - a new residual block, `local_gradient[1 + a] * sigma[a] * direction[p + a]` per residual
///   parameter `a`, the same post-hoc log-chart multiplier
///   `conditional_nll_joint_gradient_hessian`'s `gradient[p + a] += local_gradient[1 + a] * sigma[a]`
///   applies, here dotted with the direction's residual component instead of expanded per basis
///   coordinate;
/// - the eta prior's own exact directional derivative (`Omega^-1 eta` dotted with each direction's
///   eta block, now at offset `p + r` instead of round 1's `p`).
pub fn conditional_nll_directional_derivative(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    directions: &[Vec<f64>],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<f64>> {
    reject_occasion_level_random_effects(model, "conditional_nll_directional_derivative")?;
    reject_group_level_random_effects(model, "conditional_nll_directional_derivative")?;
    reject_residual_effect_bindings(model, "conditional_nll_directional_derivative")?;
    reject_leaf_reads_without_derivative_support(model, "conditional_nll_directional_derivative")?;
    reject_iov_lumped(model, "conditional_nll_directional_derivative")?;
    reject_time_varying_inputs_except_dose_inputs(model, "conditional_nll_directional_derivative")?;
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_count();
    // A residual relation's dependent slot (issue #98) moves with its source and auxiliary: each
    // direction is written over the slots first.
    let forwarded = forward_residual_directions(model, directions, p);
    let directions: &[Vec<f64>] = forwarded.as_deref().unwrap_or(directions);
    // `d(residual)/d(coordinate)` per residual coordinate: `sigma` on the log chart, but the
    // logit/identity/shifted-log Jacobian for a `bounded`/`real`/`greater_than` residual.
    let sigma: Vec<f64> = model
        .residual_chart_derivatives()
        .into_iter()
        .map(|(d1, ..)| d1)
        .collect();
    // The ODE-facing sub-direction drops each direction's residual slice: [fixed_log; eta], the
    // coordinate `simulate_subject_with_directional_sensitivities` itself takes.
    let ode_directions: Vec<Vec<f64>> = directions
        .iter()
        .map(|v| v[..p].iter().chain(&v[p + r..]).copied().collect())
        .collect();
    let sensitivities = simulate_subject_with_directional_sensitivities(
        model,
        subject,
        eta,
        &ode_directions,
        generic_ode_solver,
    )?;
    let mut directional_gradient = vec![0.0; directions.len()];
    for sensitivity in &sensitivities {
        let endpoint = &model.endpoints[sensitivity.prediction.endpoint];
        if hidden_markov::is_hidden_markov(&endpoint.residual) {
            continue;
        }
        if state_likelihood::reads_state(&sensitivity.prediction) {
            // A likelihood that reads the state (issue #197): the record's NLL as a dual along
            // every direction at once, the residual parameters moving along each direction's
            // residual slice on their charts.
            let ResidualError::Custom(custom) = &endpoint.residual else {
                unreachable!("a state-reading likelihood is custom")
            };
            let sigma_duals: Vec<ForwardValue> = endpoint
                .residual_range
                .clone()
                .zip(&custom.parameter_values)
                .map(|(a, value)| ForwardValue {
                    value: *value,
                    derivatives: directions.iter().map(|v| sigma[a] * v[p + a]).collect(),
                })
                .collect();
            let pred = ForwardValue {
                value: sensitivity.prediction.prediction,
                derivatives: sensitivity.directional_derivatives.clone(),
            };
            let state = state_likelihood::carried_first(&sensitivity.prediction)?;
            if let Some(nll) = state_likelihood::record_nll(
                model,
                &sensitivity.prediction,
                &endpoint.residual,
                &pred,
                &sigma_duals,
                state,
            )? {
                for (g, d) in directional_gradient.iter_mut().zip(&nll.derivatives) {
                    *g += d;
                }
            }
            continue;
        }
        let Some((_, local_gradient, _, scale)) =
            record_nll_joint_derivatives(&sensitivity.prediction, &endpoint.residual)?
        else {
            continue;
        };
        for (g, dv) in directional_gradient
            .iter_mut()
            .zip(in_record_units(&sensitivity.directional_derivatives, scale).iter())
        {
            *g += local_gradient[0] * dv;
        }
        for (local, a) in endpoint.residual_range.clone().enumerate() {
            for (g, direction) in directional_gradient.iter_mut().zip(directions) {
                *g += local_gradient[1 + local] * sigma[a] * direction[p + a];
            }
        }
    }
    for (g, d) in directional_gradient
        .iter_mut()
        .zip(hidden_markov::directional(
            model,
            &sensitivities,
            directions,
            p,
        )?)
    {
        *g += d;
    }
    let omega_lower = model.omega_lower()?;
    let omega_inv_eta = solve_cholesky(omega_lower, eta)?;
    for (g, direction) in directional_gradient.iter_mut().zip(directions) {
        let eta_direction = &direction[p + r..];
        *g += omega_inv_eta
            .iter()
            .zip(eta_direction)
            .map(|(a, b)| a * b)
            .sum::<f64>();
    }
    Ok(directional_gradient)
}

/// Each direction written over the residual slots (issue #98): `None` where the plan has no
/// residual relation, so the caller keeps its own directions untouched.
pub(crate) fn forward_residual_directions(
    model: &ExecutableModelPlan,
    directions: &[Vec<f64>],
    residual_offset: usize,
) -> Option<Vec<Vec<f64>>> {
    let fold = model.residual_fold();
    if fold.is_empty() {
        return None;
    }
    Some(
        directions
            .iter()
            .map(|direction| {
                let mut direction = direction.clone();
                fold.forward_direction(&mut direction, residual_offset);
                direction
            })
            .collect(),
    )
}

/// Exact gradient of the per-subject conditional-mode objective (`conditional_nll`) with respect
/// to the joint `[fixed_log; residual_log; eta]` coordinate, via a checkpointed discrete adjoint
/// (issue #129 round 1) — the transpose/reverse-mode counterpart to
/// `conditional_nll_directional_derivative`'s forward JVP. Where that function needs one forward
/// solve per requested direction, this needs exactly **one backward solve total**, regardless of
/// `p + r + q`, at the cost of the round-1 single-continuous-segment restriction documented on
/// `ode::simulate_subject_ode_forward_adjoint`.
///
/// Composes with issue #128's primitive by construction: for any direction `v` in the same
/// coordinate, `conditional_nll_adjoint_gradient(..) . v` and
/// `conditional_nll_directional_derivative(.., &[v], ..)[0]` are the same directional derivative
/// computed by opposite AD sweeps — this identity is the composability check both issues' round
/// comments flagged as blocked pending a concrete #129 API (see
/// `validation/checkpointed_adjoint_spike/`).
///
/// Residual parameters and the eta prior are handled exactly like
/// `conditional_nll_directional_derivative`: residual parameters never enter the `generic_ode`
/// RHS, so their gradient contribution (`local_gradient[1 + a] * sigma[a]`) is accumulated
/// post hoc from the same per-record `record_nll_joint_derivatives` call that supplies the
/// adjoint's own `dgdu` seed (`local_gradient[0]`), rather than routed through the ODE adjoint
/// itself; the eta prior's exact closed-form gradient (`Omega^-1 eta`) is added after.
pub fn conditional_nll_adjoint_gradient(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<f64>> {
    let (_, mut gradient) = observation_adjoint_pass(model, subject, eta, generic_ode_solver)?;
    let omega_inv_eta = solve_cholesky(model.omega_lower()?, eta)?;
    let offset = gradient.len() - eta.len();
    for (g, value) in gradient[offset..].iter_mut().zip(&omega_inv_eta) {
        *g += value;
    }
    Ok(gradient)
}

/// The observation term of [`conditional_nll_adjoint_gradient`] with its value: what
/// [`observation_nll_joint_gradient`] returns, over the same `[fixed_log; residual_log; eta]`
/// coordinate, by one backward solve (issue #177). The value is scored from the adjoint's own
/// forward solve, so a line search compares a value and a gradient of one trajectory. It agrees
/// with the forward pass to the solver's tolerance, never to its bits.
pub fn observation_nll_adjoint_gradient(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>)> {
    let (predictions, gradient) =
        observation_adjoint_pass(model, subject, eta, generic_ode_solver)?;
    Ok((
        observation_nll_for_plan_with_eta(&predictions, model, eta)?,
        gradient,
    ))
}

/// The adjoint's forward predictions and the observation term's gradient over
/// `[fixed_log; residual_log; eta]`, with no eta prior.
fn observation_adjoint_pass(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(Vec<Prediction>, Vec<f64>)> {
    generic_ode_exponential::reject(
        model,
        generic_ode_solver,
        "conditional_nll_adjoint_gradient",
    )?;
    reject_occasion_level_random_effects(model, "conditional_nll_adjoint_gradient")?;
    reject_group_level_random_effects(model, "conditional_nll_adjoint_gradient")?;
    reject_residual_effect_bindings(model, "conditional_nll_adjoint_gradient")?;
    reject_leaf_reads_without_derivative_support(model, "conditional_nll_adjoint_gradient")?;
    reject_iov_lumped(model, "conditional_nll_adjoint_gradient")?;
    // A step-imputed series-backed covariate changes the binding at its breakpoints, each of which
    // opens an adjoint chunk (issue #329, slice 5); a smooth one, the event time and a clock are
    // read at each chunk's own time, and model events and moving switches open a chunk at each
    // jump (issue #451). A processed value is set inside the forward solve and is refused.
    if let Some(value) = model.processed.first() {
        return Err(MantraError::Unsupported(format!(
            "conditional_nll_adjoint_gradient does not evaluate {} (issue #317), set inside the \
subject's forward solve; the forward sensitivities do",
            value.label()
        )));
    }
    match &model.kernel {
        CompiledComponent::GenericOde(_) => {}
        CompiledComponent::OneCompartmentLinear(_)
        | CompiledComponent::MammillaryLinear(_)
        | CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::TransitAbsorptionLinear(_)
        | CompiledComponent::MatrixExponential(_) => {
            return Err(MantraError::Unsupported(
                "the checkpointed adjoint is a generic_ode-only research primitive (issue #129)"
                    .into(),
            ))
        }
    }
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_count();
    let q = model.eta_ids.len();
    // `d(residual)/d(coordinate)` per residual coordinate: `sigma` on the log chart, but the
    // logit/identity/shifted-log Jacobian for a `bounded`/`real`/`greater_than` residual.
    let sigma: Vec<f64> = model
        .residual_chart_derivatives()
        .into_iter()
        .map(|(d1, ..)| d1)
        .collect();
    let (mut fixed, random) = ode::plain_fixed_and_random(model, eta);
    // The subject's time-invariant covariates, as the forward path binds them; series-backed ones
    // are entered at their breakpoints by the chain.
    fixed.extend(
        model
            .binding
            .resolved_covariates
            .iter()
            .chain(model.binding.resolved_mixture_class.iter())
            .chain(model.omega_leaf_values.iter())
            .map(|(id, value)| (id.clone(), *value)),
    );
    let residual_gradient = std::cell::RefCell::new(vec![0.0; r]);
    // A hidden-Markov chain's cotangent for one record depends on every record, so the seed is
    // computed once, subject-wide, from a forward pass before the backward sweep starts.
    let chain_seed = if model
        .endpoints
        .iter()
        .any(|endpoint| hidden_markov::is_hidden_markov(&endpoint.residual))
    {
        let predictions = simulate_subject(model, subject, eta, generic_ode_solver)?;
        Some(hidden_markov::adjoint_seed(model, &predictions)?)
    } else {
        None
    };
    if let Some(seed) = &chain_seed {
        let mut residual_gradient = residual_gradient.borrow_mut();
        for (a, g) in &seed.residual_gradient {
            residual_gradient[*a] += g;
        }
    }
    let (predictions, ode_gradient) = ode::simulate_subject_ode_forward_adjoint(
        model,
        subject,
        &fixed,
        &random,
        |prediction| {
            let endpoint = &model.endpoints[prediction.endpoint];
            let scalar = |value: f64| ode::RecordCotangent {
                prediction: value,
                state: Vec::new(),
            };
            if hidden_markov::is_hidden_markov(&endpoint.residual) {
                let seed = chain_seed.as_ref().expect("a hidden-Markov seed exists");
                let key = (prediction.source_row, prediction.endpoint);
                return Ok(ode::RecordCotangent {
                    prediction: seed.prediction_gradient.get(&key).copied().unwrap_or(0.0),
                    // The chain's expression logits are read from its first scored record's state
                    // (issue #385), so their cotangent enters there.
                    state: seed.state_gradient.get(&key).cloned().unwrap_or_default(),
                });
            }
            if state_likelihood::reads_state(prediction) {
                // A likelihood that reads the state (issue #197): its local derivatives in the
                // prediction, its residual parameters and the amounts it reads.
                let (local, reads) =
                    state_likelihood::record_local_gradient(model, prediction, &endpoint.residual)?;
                let Some(local) = local else {
                    return Ok(ode::RecordCotangent {
                        prediction: 0.0,
                        state: vec![0.0; reads],
                    });
                };
                let mut residual_gradient = residual_gradient.borrow_mut();
                let r_local = endpoint.residual_range.len();
                for (la, a) in endpoint.residual_range.clone().enumerate() {
                    residual_gradient[a] += local[1 + la] * sigma[a];
                }
                return Ok(ode::RecordCotangent {
                    prediction: local[0],
                    state: local[1 + r_local..].to_vec(),
                });
            }
            let Some((_, local_gradient, _, scale)) =
                record_nll_joint_derivatives(prediction, &endpoint.residual)?
            else {
                return Ok(scalar(0.0));
            };
            // `local_gradient` indexes this endpoint's own residual parameters; the accumulator
            // is plan-wide (endpoints own disjoint, ordered slices of it).
            let mut residual_gradient = residual_gradient.borrow_mut();
            for (local, a) in endpoint.residual_range.clone().enumerate() {
                residual_gradient[a] += local_gradient[1 + local] * sigma[a];
            }
            // The adjoint takes the cotangent in the prediction itself (issue #356: back from
            // `prediction / scale`, exactly, where it is a normal number).
            Ok(scalar(local_gradient[0] / scale))
        },
        generic_ode_solver,
    )?;
    let residual_gradient = residual_gradient.into_inner();

    let mut gradient = vec![0.0; p + r + q];
    gradient[..p].copy_from_slice(&ode_gradient[..p]);
    gradient[p..p + r].copy_from_slice(&residual_gradient);
    gradient[p + r..].copy_from_slice(&ode_gradient[p..]);
    // A residual relation's dependent slot (issue #98) folds onto its source and auxiliary.
    model.residual_fold().fold_gradient(&mut gradient, p);
    Ok((predictions, gradient))
}

/// A prediction plus the exact eta-gradient and the mixed second-order cross term against one
/// caller-chosen fixed-effect directional tangent (issue #129 research question 2).
/// `eta_theta_directional_cross[k] = d^2(pred)/d(eta_k)/d(theta_fixed direction v)`;
/// `theta_directional_derivative = d(pred)/d(theta_fixed direction v)` (the same first-order
/// quantity `conditional_nll_directional_derivative` computes, exposed here because the single
/// augmented `(q+1)`-width solve produces both at no extra cost).
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionConditionalModeDirectionalSensitivity {
    pub prediction: Prediction,
    pub eta_gradient: Vec<f64>,
    pub eta_theta_directional_cross: Vec<f64>,
    pub theta_directional_derivative: f64,
}

/// The `(q+1)`-wide forward-over-forward solve underlying `conditional_nll_eta_theta_fixed_cross_directional`
/// (issue #129 research question 2): `q` dense eta-basis columns (as `simulate_subject_with_second_order_sensitivities`
/// already seeds) plus exactly one extra column carrying a caller-chosen fixed-effect directional
/// tangent `theta_fixed_direction` (length `p`, in the fixed-effect optimization coordinate) — see
/// `ode::seed_eta_second_order_theta_directional`'s doc comment for the seeding and why it needs no
/// new ODE-solving code beyond the existing `simulate_subject_ode_forward_second_order` machinery.
/// `GenericOde`-only, mirroring `conditional_nll_adjoint_gradient`'s dispatch and rejection — this
/// is a research primitive, not a general one.
pub fn simulate_subject_with_conditional_mode_directional_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    theta_fixed_direction: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionConditionalModeDirectionalSensitivity>> {
    generic_ode_exponential::reject(
        model,
        generic_ode_solver,
        "simulate_subject_with_conditional_mode_directional_sensitivities",
    )?;
    reject_occasion_level_random_effects(
        model,
        "simulate_subject_with_conditional_mode_directional_sensitivities",
    )?;
    reject_group_level_random_effects(
        model,
        "simulate_subject_with_conditional_mode_directional_sensitivities",
    )?;
    reject_residual_effect_bindings(
        model,
        "simulate_subject_with_conditional_mode_directional_sensitivities",
    )?;
    reject_leaf_reads_without_derivative_support(
        model,
        "simulate_subject_with_conditional_mode_directional_sensitivities",
    )?;
    reject_iov_lumped(
        model,
        "simulate_subject_with_conditional_mode_directional_sensitivities",
    )?;
    match &model.kernel {
        CompiledComponent::GenericOde(_) => {}
        CompiledComponent::OneCompartmentLinear(_)
        | CompiledComponent::MammillaryLinear(_)
        | CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::TransitAbsorptionLinear(_)
        | CompiledComponent::MatrixExponential(_) => {
            return Err(MantraError::Unsupported(
                "the conditional-mode directional cross term is a generic_ode-only research \
primitive (issue #129)"
                    .into(),
            ))
        }
    }
    let q = model.eta_ids.len();
    let (fixed, random) =
        ode::seed_eta_second_order_theta_directional(model, eta, theta_fixed_direction);
    Ok(ode::simulate_subject_ode_forward_second_order(
        model,
        subject,
        &fixed,
        &random,
        generic_ode_solver,
        telemetry::SolveOrder::ConditionalModeDirectional,
    )?
    .into_iter()
    .map(
        |(prediction, value)| PredictionConditionalModeDirectionalSensitivity {
            prediction,
            eta_gradient: value.gradient[..q].to_vec(),
            eta_theta_directional_cross: (0..q).map(|k| value.hessian[k][q]).collect(),
            theta_directional_derivative: value.gradient[q],
        },
    )
    .collect())
}

/// Issue #129 research question 2: `Qηθ_fixed . v` for a caller-chosen fixed-effect
/// optimization-coordinate direction `v` (length `p`) — i.e.
/// `d/d(theta direction v)[grad_eta conditional_nll(theta, eta)]`, held at fixed `eta`, without
/// ever forming the `p x q` (or full joint) Hessian block. One augmented `(q+1)`-wide solve,
/// independent of `p`'s magnitude — the second-order generalization of issue #128's "seed k
/// directions instead of the full parameter basis" trick (`k = q + 1` here, not tied to `p`).
///
/// **Scope: only the fixed-effect sub-block of theta.** `mantra-information`'s
/// `subject_implicit_function_theorem_closure_with_precomputed_cached` (the production consumer
/// this composes with, not replaces — see that function's own doc) needs three different
/// `Qηθ` sub-blocks: fixed effects (the one computed here, since predictions genuinely depend on
/// fixed effects through the nonlinear ODE), residual parameters (cheap: only the first-order
/// eta-gradient of `pred` is needed, already available from `simulate_subject_with_second_order_sensitivities`),
/// and Omega log-Cholesky parameters (closed-form, via the eta prior's chain rule — predictions
/// never depend on Omega at all). This function covers none of the residual/Omega sub-blocks; a
/// caller composes this with those existing cheap terms rather than expecting one function to
/// cover all of `theta_dim`. No eta-prior term either: the prior's `0.5 eta^T Omega^-1 eta` term
/// never depends on the fixed-effect direction `v`, so its contribution to this specific cross
/// block is exactly zero (unlike `conditional_nll_gradient_hessian`'s full `Hηη`, which does need
/// the prior).
pub fn conditional_nll_eta_theta_fixed_cross_directional(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    theta_fixed_direction: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<f64>> {
    reject_occasion_level_random_effects(
        model,
        "conditional_nll_eta_theta_fixed_cross_directional",
    )?;
    reject_group_level_random_effects(model, "conditional_nll_eta_theta_fixed_cross_directional")?;
    reject_residual_effect_bindings(model, "conditional_nll_eta_theta_fixed_cross_directional")?;
    reject_leaf_reads_without_derivative_support(
        model,
        "conditional_nll_eta_theta_fixed_cross_directional",
    )?;
    reject_iov_lumped(model, "conditional_nll_eta_theta_fixed_cross_directional")?;
    let q = eta.len();
    let sensitivities = simulate_subject_with_conditional_mode_directional_sensitivities(
        model,
        subject,
        eta,
        theta_fixed_direction,
        generic_ode_solver,
    )?;
    let mut cross = vec![0.0; q];
    for sensitivity in &sensitivities {
        let residual = model.endpoint_residual(sensitivity.prediction.endpoint);
        if hidden_markov::is_hidden_markov(residual) {
            continue;
        }
        let Some((_, local_gradient, local_hessian, scale)) =
            record_nll_joint_derivatives(&sensitivity.prediction, residual)?
        else {
            continue;
        };
        let theta_directional_derivative = sensitivity.theta_directional_derivative / scale;
        for ((c, eta_gradient), eta_theta_cross) in cross
            .iter_mut()
            .zip(in_record_units(&sensitivity.eta_gradient, scale).iter())
            .zip(in_record_units(&sensitivity.eta_theta_directional_cross, scale).iter())
        {
            *c += local_hessian[0][0] * eta_gradient * theta_directional_derivative
                + local_gradient[0] * eta_theta_cross;
        }
    }
    for (c, extra) in
        cross
            .iter_mut()
            .zip(hidden_markov::eta_theta_cross(model, &sensitivities, q)?)
    {
        *c += extra;
    }
    Ok(cross)
}

/// Solves `Hηη . Dη̂[v] = -Qηθ_fixed . v` (issue #129 research question 2) given a caller-supplied
/// Cholesky factor of `Hηη` — reusable across many directions `v` at the same `eta_hat`. Follows
/// the `_with_precomputed_cached` naming convention `mantra-information`'s
/// `population_conditional_nll_closure.rs` already uses for exactly this kind of reuse.
pub fn conditional_mode_eta_theta_directional_sensitivity_with_precomputed_cholesky(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    theta_fixed_direction: &[f64],
    eta_eta_cholesky_lower: &[Vec<f64>],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<f64>> {
    reject_occasion_level_random_effects(
        model,
        "conditional_mode_eta_theta_directional_sensitivity_with_precomputed_cholesky",
    )?;
    reject_group_level_random_effects(
        model,
        "conditional_mode_eta_theta_directional_sensitivity_with_precomputed_cholesky",
    )?;
    reject_residual_effect_bindings(
        model,
        "conditional_mode_eta_theta_directional_sensitivity_with_precomputed_cholesky",
    )?;
    reject_leaf_reads_without_derivative_support(
        model,
        "conditional_mode_eta_theta_directional_sensitivity_with_precomputed_cholesky",
    )?;
    reject_iov_lumped(
        model,
        "conditional_mode_eta_theta_directional_sensitivity_with_precomputed_cholesky",
    )?;
    let cross = conditional_nll_eta_theta_fixed_cross_directional(
        model,
        subject,
        eta,
        theta_fixed_direction,
        generic_ode_solver,
    )?;
    let rhs: Vec<f64> = cross.iter().map(|c| -c).collect();
    solve_cholesky(eta_eta_cholesky_lower, &rhs)
}

/// `Dη̂[v] = -Hηη⁻¹ Qηθ_fixed v` without a caller's factor: `Hηη⁻¹` is applied as `L W⁻¹ Lᵀ` in
/// the basis where the eta prior is the identity (issue #280), from the factor every other
/// consumer of the Laplace posterior reads. (For many directions at one `eta_hat` the
/// `_with_precomputed_cholesky` variant reuses a factor of `Hηη` the caller holds, in the eta
/// basis.)
pub fn conditional_mode_eta_theta_directional_sensitivity(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    theta_fixed_direction: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<f64>> {
    reject_occasion_level_random_effects(
        model,
        "conditional_mode_eta_theta_directional_sensitivity",
    )?;
    reject_group_level_random_effects(model, "conditional_mode_eta_theta_directional_sensitivity")?;
    reject_residual_effect_bindings(model, "conditional_mode_eta_theta_directional_sensitivity")?;
    reject_leaf_reads_without_derivative_support(
        model,
        "conditional_mode_eta_theta_directional_sensitivity",
    )?;
    reject_iov_lumped(model, "conditional_mode_eta_theta_directional_sensitivity")?;
    let cross = conditional_nll_eta_theta_fixed_cross_directional(
        model,
        subject,
        eta,
        theta_fixed_direction,
        generic_ode_solver,
    )?;
    let rhs: Vec<f64> = cross.iter().map(|c| -c).collect();
    EtaPosterior::at(model, subject, eta, generic_ode_solver)?.solve(&rhs)
}

/// A prediction and its exact eta-gradient/eta-Hessian, from second-order forward-mode AD
/// through the same event-propagation kernel `simulate_subject_with_sensitivities` uses.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionSecondOrderSensitivity {
    pub prediction: Prediction,
    pub eta_gradient: Vec<f64>,
    pub eta_hessian: Vec<Vec<f64>>,
}

/// Exact eta-gradient/eta-Hessian of every prediction, dispatching on component kind exactly like
/// `simulate_subject_with_sensitivities`. For `GenericOde`, the second-order sensitivities come
/// from `ode::simulate_subject_ode_forward_second_order`'s forward-over-forward augmented diffsol
/// solve (issue #30) rather than from `SecondOrderDual`-instantiated closed-form propagation, but
/// produce the identical `(eta_gradient, eta_hessian)` output shape this function's callers
/// (`conditional_nll_gradient_hessian`, `evaluate_subject`) already consume unchanged.
pub fn simulate_subject_with_second_order_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionSecondOrderSensitivity>> {
    reject_occasion_level_random_effects(
        model,
        "simulate_subject_with_second_order_sensitivities",
    )?;
    reject_group_level_random_effects(model, "simulate_subject_with_second_order_sensitivities")?;
    // Issue #81 axis 3 phase 4a: transparent to a Subject-level binding (see
    // `simulate_subject_with_sensitivities`'s own doc comment) — its real caller,
    // `conditional_nll_gradient_hessian_internal`, needs this narrower guard to reach it.
    reject_non_subject_residual_effect_bindings(
        model,
        "simulate_subject_with_second_order_sensitivities",
    )?;
    if !model.held_zero_omega_indices().is_empty() {
        return held_zero_eta::simulate_subject_with_held_zero_second_order_sensitivities(
            model, subject, eta,
        );
    }
    if !model.iov_lumped.is_empty() {
        return iov_lumped::simulate_subject_with_iov_lumped_second_order_sensitivities(
            model, subject, eta,
        );
    }
    kernel_dispatch(&model.kernel).simulate_subject_with_second_order_sensitivities(
        model,
        subject,
        eta,
        generic_ode_solver,
    )
}

/// A prediction and its exact gradient/Hessian in the *joint* `[fixed_log; eta]` coordinate
/// (`fixed_parameter_ids` order, then `eta_ids` order — the same convention
/// `PredictionSensitivity` uses), from second-order forward-mode AD through the same
/// event-propagation kernel `simulate_subject_with_second_order_sensitivities` uses. The
/// population-level (issue #25) extension of `PredictionSecondOrderSensitivity`, which treats
/// fixed effects as constants.
#[derive(Clone, PartialEq)]
pub struct PredictionJointSecondOrderSensitivity {
    pub prediction: Prediction,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
    /// `(exponent, unit value)` where the pass ran over the log-space carrier (issue #357): the
    /// prediction is `2^exponent * unit` (`prediction.prediction` is that number rounded to
    /// `f64`, possibly zero), and `gradient`/`hessian` are the unit's. `None` for every other pass.
    pub binary_units: Option<(i64, f64)>,
}

/// The derived rendering, with `binary_units` left out where it is `None`: every pass but the
/// log-space rerun (issue #357) prints what it printed before the field existed, which the
/// golden files' digests read.
impl std::fmt::Debug for PredictionJointSecondOrderSensitivity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut row = f.debug_struct("PredictionJointSecondOrderSensitivity");
        row.field("prediction", &self.prediction)
            .field("gradient", &self.gradient)
            .field("hessian", &self.hessian);
        if let Some(units) = &self.binary_units {
            row.field("binary_units", units);
        }
        row.finish()
    }
}

impl From<SecondOrderPrediction> for PredictionJointSecondOrderSensitivity {
    fn from(pass: SecondOrderPrediction) -> Self {
        Self {
            prediction: pass.prediction,
            gradient: pass.gradient,
            hessian: pass.hessian,
            binary_units: pass.binary_units,
        }
    }
}

/// Exact gradient/Hessian of every prediction in the joint `[fixed_log; eta]` coordinate,
/// dispatching on component kind exactly like `simulate_subject_with_second_order_sensitivities`.
/// For `GenericOde`, `ode::seed_joint_second_order` + `ode::simulate_subject_ode_forward_second_order`
/// (the same augmented-diffsol machinery `simulate_subject_with_second_order_sensitivities` uses,
/// just seeded at the wider `p + q` dimension) supply the second-order sensitivities (issue #30).
pub fn simulate_subject_with_joint_second_order_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionJointSecondOrderSensitivity>> {
    reject_occasion_level_random_effects(
        model,
        "simulate_subject_with_joint_second_order_sensitivities",
    )?;
    reject_group_level_random_effects(
        model,
        "simulate_subject_with_joint_second_order_sensitivities",
    )?;
    // Issue #81 axis 3 phase 4a: transparent to a Subject-level binding (see
    // `simulate_subject_with_sensitivities`'s own doc comment) — its real caller,
    // `conditional_nll_joint_gradient_hessian`, needs this narrower guard to reach it.
    reject_non_subject_residual_effect_bindings(
        model,
        "simulate_subject_with_joint_second_order_sensitivities",
    )?;
    if !model.iov_lumped.is_empty() {
        return iov_lumped::simulate_subject_with_iov_lumped_joint_second_order_sensitivities(
            model, subject, eta,
        );
    }
    kernel_dispatch(&model.kernel).simulate_subject_with_joint_second_order_sensitivities(
        model,
        subject,
        eta,
        generic_ode_solver,
    )
}

/// [`simulate_subject_with_joint_second_order_sensitivities`] of one subject at each of `etas`,
/// the points lanes of the explicit jet steppers' lane drive (issue #437,
/// `ode::simulate_subject_ode_forward_second_order_lanes`): each point's result is that
/// function's, bit for bit. `None` where the function would not reach an integrated `generic_ode`
/// solve, or where the lane loop does not take the subject: the caller then takes each point
/// through the function.
pub(crate) fn joint_second_order_sensitivities_in_ode_lanes(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    etas: &[&[f64]],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Option<Vec<Result<Vec<PredictionJointSecondOrderSensitivity>>>> {
    let name = "simulate_subject_with_joint_second_order_sensitivities";
    if reject_occasion_level_random_effects(model, name).is_err()
        || reject_group_level_random_effects(model, name).is_err()
        || reject_non_subject_residual_effect_bindings(model, name).is_err()
        || !model.iov_lumped.is_empty()
        || !matches!(model.kernel, CompiledComponent::GenericOde(_))
        || generic_ode_exponential::selected(model, generic_ode_solver)
    {
        return None;
    }
    let points: Vec<_> = etas
        .iter()
        .map(|eta| second_order_pass::SecondOrderSeeding::Joint.leaf_maps(model, eta))
        .collect();
    let lanes = ode::simulate_subject_ode_forward_second_order_lanes(
        model,
        subject,
        &points,
        generic_ode_solver,
        telemetry::SolveOrder::Second,
    )?;
    Some(
        lanes
            .into_iter()
            .map(|lane| {
                lane.map(|rows| {
                    rows.into_iter()
                        .map(|(prediction, value)| {
                            let (gradient, hessian) = value.into_gradient_and_hessian();
                            PredictionJointSecondOrderSensitivity::from(SecondOrderPrediction {
                                prediction,
                                gradient,
                                hessian,
                                binary_units: None,
                            })
                        })
                        .collect()
                })
            })
            .collect(),
    )
}

/// Group-aware sibling of `simulate_subject_with_joint_second_order_sensitivities` (issue #81
/// axis 1 phase 4b-ii-A): exact gradient/Hessian in the joint `[fixed_log; eta; group]`
/// coordinate — a subject's own contribution to a group's joint `(theta, eta, kappa_g)` Hessian,
/// the prerequisite `conditional_nll_with_group_joint_gradient_hessian` builds on. Mirrors
/// `simulate_subject_with_group`'s own guards: requires a non-empty group chain forming a single
/// tree (`require_connected_group_tree`, issue #81 axis 1 item D1 — any depth/branching, not only
/// one unparented tier), rejects combination with an occasion/period block or `iov_lumped`. `group`
/// is `model.group_dimension()`-wide regardless of chain depth: `seed_joint_second_order` already
/// flattens every declared tier's own `group_effect_ids` into one seeded block.
pub fn simulate_subject_with_joint_second_order_sensitivities_with_group(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    group: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionJointSecondOrderSensitivity>> {
    simulate_subject_with_joint_second_order_sensitivities_with_group_probing(
        model,
        subject,
        eta,
        group,
        generic_ode_solver,
        None,
    )
}

/// Trajectory probes with their exact first-order gradient for a group-bearing plan without an
/// occasion block (issue #65): the first-order sibling of [`evaluate_probes_with_group`]. Each
/// probe's `gradient` is over `[fixed_log; eta; group]`, through the very pass
/// [`simulate_subject_with_joint_second_order_sensitivities_with_group`] runs.
pub(crate) fn evaluate_probes_with_group_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    group: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<derived_metrics::probe::TrajectoryPoint>> {
    let mut probes = Vec::new();
    simulate_subject_with_joint_second_order_sensitivities_with_group_probing(
        model,
        subject,
        eta,
        group,
        generic_ode_solver,
        Some(&mut probes),
    )?;
    Ok(probes)
}

fn simulate_subject_with_joint_second_order_sensitivities_with_group_probing(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    group: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
    probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<PredictionJointSecondOrderSensitivity>> {
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "simulate_subject_with_joint_second_order_sensitivities_with_group requires a \
compiled plan with a non-empty group_chain (issue #81 axis 1); use \
simulate_subject_with_joint_second_order_sensitivities for a plan with no group-level block"
                .into(),
        ));
    }
    group_membership::require_connected_group_tree(
        model,
        "simulate_subject_with_joint_second_order_sensitivities_with_group",
    )?;
    if group.len() != model.group_dimension() {
        return Err(MantraError::Validation(format!(
            "group dimension {} does not match the compiled group chain's dimension {}",
            group.len(),
            model.group_dimension()
        )));
    }
    if model.occasion_block.is_some() || model.period_block.is_some() {
        return Err(MantraError::Unsupported(
            "simulate_subject_with_joint_second_order_sensitivities_with_group does not support \
a group-level random-effect block (issue #81 axis 1) together with an occasion- or period-level \
random-effect block: only the subject/group two-tier case is implemented so far"
                .into(),
        ));
    }
    if !model.iov_lumped.is_empty() {
        return Err(MantraError::Unsupported(
            "simulate_subject_with_joint_second_order_sensitivities_with_group does not support \
a group-level random-effect block (issue #81 axis 1) together with iov_lumped"
                .into(),
        ));
    }
    let bound;
    let model = if let Some(plan) = covariates::bind_subject_covariates(model, subject)? {
        bound = plan;
        &bound
    } else {
        model
    };
    kernel_dispatch(&model.kernel)
        .simulate_subject_with_joint_second_order_sensitivities_with_group_probing(
            model,
            subject,
            eta,
            group,
            generic_ode_solver,
            probes,
        )
}

/// A prediction and its full `HigherOrderDual` (value plus gradient/Hessian/third-/fourth-order
/// tensors) in the joint `[fixed_log; eta]` coordinate — the issue #27 extension of
/// `PredictionJointSecondOrderSensitivity`, from the *same* event-propagation kernel
/// (`propagate`/`simulate_subject_forward`, generic over `DualNumber`, reused unchanged) just
/// instantiated at `HigherOrderDual` instead of `SecondOrderDual`. The one-compartment analytical
/// PK closed form is never hand-differentiated for this or any other order — see
/// `mantra_model::HigherOrderDual`'s module doc and `docs/architecture.md`.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionJointHigherOrderSensitivity {
    pub prediction: Prediction,
    pub dual: HigherOrderDual,
}

/// Exact `HigherOrderDual` (value/gradient/Hessian/third/fourth tensors) of every prediction in
/// the joint `[fixed_log; eta]` coordinate, dispatching on component kind exactly like
/// `simulate_subject_with_joint_second_order_sensitivities`. For `GenericOde`,
/// `ode::seed_joint_higher_order` + `ode::simulate_subject_ode_forward_higher_order` supply the
/// third-/fourth-order sensitivities (issue #30 milestone 3), needed for
/// `conditional_nll_joint_higher_order_derivatives`'s Laplace log-determinant `theta`-sensitivity.
///
/// `policy` (issue #119, theta-graded jets) is honored by the `GenericOde`/`MatrixExponential`
/// arms, which seed via `ode::seed_joint_higher_order_through_directed` at this coordinate's own
/// `theta_count = p`; every other component kind still seeds dense regardless of `policy` (a
/// scoped fast-follow, not yet graded) — callers must not assume `policy` took effect and should
/// derive any downstream grading from the returned duals' own `.d3.grading()`/`.d4.grading()`
/// rather than from `policy` itself.
pub fn simulate_subject_with_joint_higher_order_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    policy: GradingPolicy,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionJointHigherOrderSensitivity>> {
    reject_occasion_level_random_effects(
        model,
        "simulate_subject_with_joint_higher_order_sensitivities",
    )?;
    reject_group_level_random_effects(
        model,
        "simulate_subject_with_joint_higher_order_sensitivities",
    )?;
    // Issue #81 axis 3 phase 4b: transparent to a Subject-level binding, exactly like
    // `simulate_subject_with_sensitivities` (never touches `ResidualError`) — its real caller,
    // `conditional_nll_joint_derivatives_through_order`, needs this narrower guard to reach it.
    reject_non_subject_residual_effect_bindings(
        model,
        "simulate_subject_with_joint_higher_order_sensitivities",
    )?;
    simulate_subject_with_joint_derivatives_through_order(
        model,
        subject,
        eta,
        4,
        policy,
        generic_ode_solver,
    )
}

/// Third-order-only sibling used by the implicit-adjoint Laplace gradient. It deliberately omits
/// fourth-order storage and ODE augmentation because a gradient of the Laplace log-determinant
/// needs third derivatives, while fourth derivatives are required only by its Hessian.
pub fn simulate_subject_with_joint_third_order_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    policy: GradingPolicy,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionJointHigherOrderSensitivity>> {
    reject_occasion_level_random_effects(
        model,
        "simulate_subject_with_joint_third_order_sensitivities",
    )?;
    reject_group_level_random_effects(
        model,
        "simulate_subject_with_joint_third_order_sensitivities",
    )?;
    // Issue #81 axis 3 phase 4b: see `simulate_subject_with_joint_higher_order_sensitivities`'s
    // own doc comment.
    reject_non_subject_residual_effect_bindings(
        model,
        "simulate_subject_with_joint_third_order_sensitivities",
    )?;
    simulate_subject_with_joint_derivatives_through_order(
        model,
        subject,
        eta,
        3,
        policy,
        generic_ode_solver,
    )
}

fn simulate_subject_with_joint_derivatives_through_order(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionJointHigherOrderSensitivity>> {
    simulate_subject_with_joint_derivatives_through_order_directed(
        model,
        subject,
        eta,
        max_order,
        policy,
        None,
        generic_ode_solver,
    )
}

/// Same as [`simulate_subject_with_joint_derivatives_through_order`], but when
/// `fixed_direction` is `Some`, seeds one trailing eta-typed direction column carrying that
/// fixed-effect tangent through every kernel's own jet — the exact Laplace Hessian-vector-product
/// primitive (issue #129 research question 3). With `fixed_direction: None` this is bit-identical
/// to the undirected sibling.
#[allow(clippy::too_many_arguments)]
fn simulate_subject_with_joint_derivatives_through_order_directed(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionJointHigherOrderSensitivity>> {
    // `max_order` must match what the analytical/mammillary/MM/zero-order/transit seeders
    // actually build (issue #129 round 3 fix): `GradingPolicy::Gradient`'s own contract requires
    // `max_order <= 3` (its `d4` grading is unconditionally dense, valid only when `d4` is never
    // actually built) — passing the historical implicit `4` here regardless of the caller's real
    // `max_order` silently mixed a dense `d4` with a degree-capped `d3` and panicked the first
    // time a non-`GenericOde`/`MatrixExponential` kernel was exercised under `Gradient` grading.
    if !model.iov_lumped.is_empty() {
        return iov_lumped::simulate_subject_with_iov_lumped_joint_derivatives_through_order(
            model,
            subject,
            eta,
            max_order,
            policy,
            fixed_direction,
        );
    }
    kernel_dispatch(&model.kernel).simulate_subject_with_joint_derivatives_through_order_directed(
        model,
        subject,
        eta,
        max_order,
        policy,
        fixed_direction,
        generic_ode_solver,
    )
}

/// Recomputes clearance/volume/absorption-rate at a series-covariate breakpoint (issue #60, Stage
/// 2): given `model` (already bound to this subject's time-invariant covariates, per
/// `simulate_subject`'s own top-level `with_covariates` call) and an updated covariate value map
/// (that same `resolved_covariates` plus every series-backed value in force so far), returns fresh
/// `(clearance, volume, absorption_rate)` at the same derivative order and dimension the caller's
/// initial values were computed at. Each `KernelDispatch` method builds this from the exact same
/// `model.*_individual_values(eta)`-family call it already uses once at subject entry — re-running
/// it against an updated covariate map is the same computation, not a different one, so a subject
/// with no series-backed covariate still gets bit-identical cl/v/ka to before this closure existed
/// (it is simply never invoked, since `breakpoints` is then empty).
type RecomputeClearanceVolume<'a, T> = dyn Fn(&ActiveCovariates) -> Result<(T, T, Option<T>)> + 'a;

/// The `mammillary_linear` sibling of [`RecomputeClearanceVolume`]'s return shape: `unpack`'s own
/// `(central_clearance, central_volume, peripherals, depots, absorption_values)` tuple, named here
/// purely to keep clippy's `type_complexity` lint quiet at each `MammillaryLinearDispatch` closure
/// — not a new abstraction over `mammillary::unpack`'s own return type.
#[allow(clippy::type_complexity)]
type MammillaryValues<T> = (T, T, Vec<(T, T)>, Vec<mammillary::DepotSpec<T>>, Vec<T>);

/// The active covariate value map a closed-form kernel's per-segment recompute closure resolves
/// against (issue #187 Stage 3 follow-up, series-backed categorical covariates): `numeric` feeds
/// `ExecutableModelPlan::with_covariates` exactly as before this landing; `categorical` feeds the
/// new second call to `with_categorical_covariates`, finishing whichever `CategoricalSelect` node
/// a series-backed categorical id left deferred (see that method's own doc comment). Empty
/// `categorical` for every model that reads no series-backed categorical covariate is a provable
/// no-op: `with_categorical_covariates` with an empty map and nothing deferred just re-walks an
/// already-fully-resolved expression tree and returns it unchanged.
#[derive(Debug, Clone, Default)]
struct ActiveCovariates {
    numeric: BTreeMap<SemanticId, f64>,
    categorical: BTreeMap<SemanticId, String>,
}

/// Drains every series-covariate breakpoint (numeric and categorical) at or before `at_time` into
/// `active` (issue #60, Stage 2's closed-form-kernel sibling of `ode::apply_due_series_breakpoints`,
/// extended by issue #187 Stage 3's follow-up): mutates a plain value map fed to
/// `ExecutableModelPlan::with_covariates`/`with_categorical_covariates` rather than an
/// already-`T`-typed `fixed` map, since a closed-form kernel recomputes clearance/volume/
/// absorption-rate wholesale at each breakpoint instead of consulting a map at every RHS
/// evaluation like `generic_ode` does.
fn apply_due_series_breakpoints_map(
    breakpoints: &mut Vec<covariates::SeriesCovariateBreakpoint>,
    categorical_breakpoints: &mut Vec<covariates::CategoricalCovariateBreakpoint>,
    active: &mut ActiveCovariates,
    at_time: f64,
) {
    while breakpoints.first().is_some_and(|bp| bp.time <= at_time) {
        let bp = breakpoints.remove(0);
        active.numeric.insert(bp.id, bp.value);
    }
    while categorical_breakpoints
        .first()
        .is_some_and(|bp| bp.time <= at_time)
    {
        let bp = categorical_breakpoints.remove(0);
        active.categorical.insert(bp.id, bp.value);
    }
}

/// The earlier of `breakpoints`' and `categorical_breakpoints`' own next due time, if either queue
/// is nonempty — the combined-queue sibling of peeking a single breakpoint vector's front, since a
/// segment must end at whichever kind of covariate change comes first.
fn next_breakpoint_time(
    breakpoints: &[covariates::SeriesCovariateBreakpoint],
    categorical_breakpoints: &[covariates::CategoricalCovariateBreakpoint],
) -> Option<f64> {
    match (
        breakpoints.first().map(|bp| bp.time),
        categorical_breakpoints.first().map(|bp| bp.time),
    ) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

/// A subject's series-covariate breakpoint queues (numeric and categorical) plus the covariate
/// value maps clearance/volume/absorption-rate's *first* evaluation must already reflect (issue
/// #60, Stage 2; issue #187 Stage 3's series-backed-categorical follow-up): every breakpoint due at
/// or before t=0 is folded in immediately, since a closed-form kernel computes cl/v/ka once up
/// front rather than consulting a live map during propagation like `generic_ode` does. Returns
/// `model.binding.resolved_covariates` itself, unmodified, and an empty categorical map, when the model
/// reads neither kind of series-backed covariate — a provable no-op for every model that doesn't
/// use either feature, matching every other empty-is-inert precedent in this landing.
///
/// Uses `merged_series_breakpoints_with_smooth_resampling`, not `merged_series_breakpoints` alone
/// (issue #60, Stage 3): a closed-form kernel's solution has no continuously-varying-coefficient
/// form, so a `Smooth`-imputed covariate is resampled at every one of the subject's own event
/// times instead — both closed-form kernels (`one_compartment_linear` here, `mammillary_linear` in
/// `mammillary.rs`) share this one call site, since both receive their breakpoint queue from
/// whichever of `lib.rs`'s dispatch functions calls this first. `mantra_cli` surfaces the resulting
/// approximation as an explicit warning (`covariates::has_smooth_series_covariate`), never
/// silently. `merged_categorical_series_breakpoints` has no such resampling sibling: `smooth`
/// imputation is rejected for a categorical covariate at binding time (issue #187), so no
/// approximation question exists for it.
fn initial_series_covariate_state(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<(
    Vec<covariates::SeriesCovariateBreakpoint>,
    Vec<covariates::CategoricalCovariateBreakpoint>,
    ActiveCovariates,
)> {
    if model.series_backed_covariates.is_empty()
        && model.series_backed_categorical_covariates.is_empty()
        && model.has_covariate_occurred_series.is_empty()
    {
        return Ok((
            Vec::new(),
            Vec::new(),
            ActiveCovariates {
                numeric: model.binding.resolved_covariates.clone(),
                categorical: BTreeMap::new(),
            },
        ));
    }
    let mut breakpoints =
        covariates::merged_series_breakpoints_with_smooth_resampling(model, subject)?;
    let mut categorical_breakpoints =
        covariates::merged_categorical_series_breakpoints(model, subject)?;
    let mut active = ActiveCovariates {
        numeric: model.binding.resolved_covariates.clone(),
        categorical: BTreeMap::new(),
    };
    apply_due_series_breakpoints_map(
        &mut breakpoints,
        &mut categorical_breakpoints,
        &mut active,
        0.0,
    );
    Ok((breakpoints, categorical_breakpoints, active))
}

#[allow(clippy::too_many_arguments)]
fn simulate_subject_forward<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    cl: T,
    v: T,
    ka: Option<T>,
    initial: &crate::initial_state::InitialState<T>,
    dose_context: Option<&dose_events::DoseContext<T>>,
    mut breakpoints: Vec<covariates::SeriesCovariateBreakpoint>,
    mut categorical_breakpoints: Vec<covariates::CategoricalCovariateBreakpoint>,
    mut active_covariates: ActiveCovariates,
    recompute: &RecomputeClearanceVolume<'_, T>,
    // Issue #64 stage 1: when `Some`, an `EventKind::AnalysisProbe` record (injected only by
    // `derived_metrics::probe::lower_probes_for_execution`) pushes a `TrajectoryPoint` here
    // instead of a `Prediction`, using the exact same `state.central.divide(&rates.v)` readout an
    // `Observation` of the same endpoint would use. Every existing caller passes `None`.
    mut probes: Option<&mut Vec<derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, T)>> {
    let table = match &model.kernel {
        CompiledComponent::OneCompartmentLinear(_) => model.kernel.route_table(),
        CompiledComponent::GenericOde(_)
        | CompiledComponent::MammillaryLinear(_)
        | CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::TransitAbsorptionLinear(_)
        | CompiledComponent::MatrixExponential(_) => {
            return Err(MantraError::Unsupported(
                "simulate_subject_forward requires a one_compartment_linear component".into(),
            ))
        }
    };
    let dimension = cl.dimension();
    // Compartment order is `CompiledComponent::compartment_names`: `central`, then `depot` for an
    // extravascular component (the kernel's `gut`).
    let mut state = State {
        gut: initial_state::amount_or_zero(initial.at_start(), 1, dimension),
        central: initial_state::amount_or_zero(initial.at_start(), 0, dimension),
        infusion_rate: T::constant(0.0, dimension),
        time: subject.state_start(),
        dual_time: None,
    };
    let mut predictions = Vec::new();
    // A model with `dose_values` keeps each unified dose at its nominal time and resolves it from
    // the pre-dose amounts (issue #99); every other model is lowered statically as before.
    let events = dose_events::events_for_execution(model, subject)?;
    let mut scheduler = dose_events::EventScheduler::new(model, &events, dose_context)?;
    let mut rates = OneCompartmentRates::new((cl, v, ka));
    loop {
        // A pending series-covariate breakpoint at or before the next scheduled record's time ends
        // the current segment early (issue #60, Stage 2): propagate up to the breakpoint on the
        // still-active coefficients (state is continuous across it — see
        // `validation/covariate_series_breakpoint_spike/README.md`), recompute clearance/volume/
        // absorption-rate against the newly-updated covariate map, and re-check before touching the
        // scheduler at all. A model with no series-backed covariate never enters this branch, since
        // `breakpoints` is then always empty.
        if let Some(bp_time) = next_breakpoint_time(&breakpoints, &categorical_breakpoints) {
            if scheduler.peek_time().is_none_or(|next| bp_time <= next) {
                propagate(&mut state, bp_time, &rates)?;
                apply_due_series_breakpoints_map(
                    &mut breakpoints,
                    &mut categorical_breakpoints,
                    &mut active_covariates,
                    bp_time,
                );
                rates = OneCompartmentRates::new(recompute(&active_covariates)?);
                continue;
            }
        }
        let Some(step) = scheduler.pop() else {
            break;
        };
        propagate_to(&mut state, &step.time, &rates)?;
        let has_depot = rates.ka.is_some();
        let Some(slot) = scheduler.settle(step.slot, &step.time, &mut || {
            one_compartment_amounts(&state, has_depot)
        })?
        else {
            continue;
        };
        let record = match slot {
            dose_events::Slot::Action(action) => {
                apply_one_compartment_action(&mut state, &table, action)?;
                continue;
            }
            dose_events::Slot::Record(record) => record,
            dose_events::Slot::Deferred(_) => {
                unreachable!("deferred doses are resolved before the record match")
            }
        };
        match record.event {
            // A state start (issue #303) carries no action: the state already begins at its time.
            EventKind::StateStart { .. } => {}
            EventKind::Dose { .. }
            | EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::CalendarOrigin { .. }
            | EventKind::CovariateMeasurement { .. }
            | EventKind::OccasionSwitch { .. } => {
                unreachable!("unified doses, series events, and occasion switches are lowered before execution")
            }
            // Issue #64 stage 1: the exact same readout `EventKind::Observation` uses below,
            // pushed to the caller's probe sink instead of a `Prediction` — never scored, never
            // in a `SimulationReport`.
            EventKind::AnalysisProbe { side } => {
                let ratio = state.central.divide(&rates.v);
                if let Some(sink) = probes.as_mut() {
                    sink.push(derived_metrics::probe::TrajectoryPoint {
                        time: record.time,
                        amounts: None,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        value: ratio.value(),
                        gradient: ratio.gradient_vector(),
                        side,
                        state: Some(if has_depot {
                            vec![state.central.value(), state.gut.value()]
                        } else {
                            vec![state.central.value()]
                        }),
                        generator: Some(derived_metrics::probe::LinearGenerator::one_compartment(
                            rates.k.value(),
                            rates.ka.as_ref().map(|ka| ka.value()),
                            rates.v.value(),
                            state.infusion_rate.value(),
                        )),
                    });
                }
            }
            EventKind::Reset {
                ref compartments,
                ref assignment,
            } => {
                for index in
                    initial_state::reset_indices(model, compartments, assignment.as_deref())?
                {
                    let amount = initial_state::amount_or_zero(
                        initial.at_reset(record.time, assignment.as_deref()),
                        index,
                        dimension,
                    );
                    match index {
                        0 => state.central = amount,
                        _ => state.gut = amount,
                    }
                }
            }
            EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::InfusionStart { .. }
            | EventKind::InfusionStop { .. } => {
                apply_one_compartment_static_dose(&mut state, &table, &record.event, |value| {
                    T::constant(value, dimension)
                })?;
            }
            EventKind::Observation { .. }
            | EventKind::CensoredObservation { .. }
            | EventKind::AggregateObservation { .. }
            | EventKind::MissingObservation
            | EventKind::ExcludedObservation { .. } => {
                let ratio = state.central.divide(&rates.v);
                let prediction =
                    observation_class_prediction(model, subject, record, ratio.value())?
                        .expect("an observation-class record");
                predictions.push((prediction, ratio));
            }
        }
    }
    crate::record_data::attach_record_data(
        model,
        subject,
        predictions.iter_mut().map(|(prediction, _)| prediction),
    )?;
    Ok(predictions)
}

/// The prediction row of an observation-class record at a kernel's read-out `prediction`: an
/// observation, a censored, aggregate or missing observation, or an excluded one, each in its own
/// record state. `None` for any other record. The one-compartment scalar loop and its lane pass
/// build their rows here, so a row cannot differ between them (issue #17).
pub(crate) fn observation_class_prediction(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    record: &mantra_data::EventRecord,
    prediction: f64,
) -> Result<Option<Prediction>> {
    let Some(r) = observation_class_record(model, record)? else {
        return Ok(None);
    };
    Ok(Some(Prediction {
        record_values: Default::default(),
        state: None,
        clocks: None,
        subject: subject.subject.clone(),
        time: record.time,
        source_row: record.source_row,
        endpoint: r.endpoint,
        prediction,
        record_state: r.record_state,
        observation: r.observation,
        lloq: r.lloq,
        uloq: r.uloq,
        exclusion_reason: r.exclusion_reason,
        lag: None,
        summary: None,
    }))
}

/// An observation-class record as the design states it, with no prediction: its endpoint (an
/// index into `ExecutableModelPlan::endpoints`), its record state, value and limits. A predictive
/// check reads the design's records through this without running the model (issue #393).
#[derive(Debug, Clone, PartialEq)]
pub struct ObservationClassRecord {
    pub endpoint: usize,
    pub record_state: PredictionRecordState,
    pub observation: Option<f64>,
    pub lloq: Option<f64>,
    pub uloq: Option<f64>,
    pub exclusion_reason: Option<String>,
}

/// The observation-class record `record` is (an observation, a censored, aggregate or missing
/// observation, or an excluded one, each in its own record state), or `None` for any other record.
/// The one mapping from an event to a record state: [`observation_class_prediction`] builds its
/// rows from it.
pub fn observation_class_record(
    model: &ExecutableModelPlan,
    record: &mantra_data::EventRecord,
) -> Result<Option<ObservationClassRecord>> {
    let (record_state, observation, lloq, uloq, exclusion_reason) = match record.event {
        EventKind::Observation { value } => (
            PredictionRecordState::Observed,
            Some(value),
            None,
            None,
            None,
        ),
        EventKind::CensoredObservation { lloq, uloq, .. } => {
            (PredictionRecordState::Censored, None, lloq, uloq, None)
        }
        EventKind::AggregateObservation {
            value, lloq, uloq, ..
        } => (PredictionRecordState::Aggregate, value, lloq, uloq, None),
        EventKind::MissingObservation => (PredictionRecordState::Missing, None, None, None, None),
        EventKind::ExcludedObservation { value, ref reason } => (
            PredictionRecordState::Excluded,
            value,
            None,
            None,
            Some(reason.clone()),
        ),
        _ => return Ok(None),
    };
    Ok(Some(ObservationClassRecord {
        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
        record_state,
        observation,
        lloq,
        uloq,
        exclusion_reason,
    }))
}

/// Batched trajectory-probe evaluation for `one_compartment_linear` (issue #64 stage 1): the
/// value-only analogue of `OneCompartmentLinearDispatch::simulate_subject` (this file's own
/// `KernelDispatch` impl), returning every probe in `subject`'s own event stream — already merged
/// by `derived_metrics::probe::lower_probes_for_execution` — instead of predictions. Shares the
/// exact same `simulate_subject_forward` call every other one-compartment-linear entry point
/// uses, so a probe's readout can never drift from a real prediction's.
fn evaluate_probes_one_compartment_linear(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<derived_metrics::probe::TrajectoryPoint>> {
    let (breakpoints, categorical_breakpoints, active_covariates) =
        initial_series_covariate_state(model, subject)?;
    let bound;
    let covariate_model = if model.series_backed_covariates.is_empty()
        && model.series_backed_categorical_covariates.is_empty()
        && model.has_covariate_occurred_series.is_empty()
    {
        model
    } else {
        bound = model
            .with_covariates(&active_covariates.numeric)?
            .with_categorical_covariates(&active_covariates.categorical)?;
        &bound
    };
    let individual = covariate_model.individual_values(eta)?;
    let initial = initial_state::value_style(model, subject, eta)?;
    let recompute = |covariate_values: &ActiveCovariates| -> Result<(
        ForwardValue,
        ForwardValue,
        Option<ForwardValue>,
    )> {
        let individual = model
            .with_covariates(&covariate_values.numeric)?
            .with_categorical_covariates(&covariate_values.categorical)?
            .individual_values(eta)?;
        Ok((individual.clearance, individual.volume, individual.absorption_rate))
    };
    let mut probes = Vec::new();
    simulate_subject_forward(
        model,
        subject,
        individual.clearance,
        individual.volume,
        individual.absorption_rate,
        &initial,
        dose_events::styles::value_style(model, eta).as_ref(),
        breakpoints,
        categorical_breakpoints,
        active_covariates,
        &recompute,
        Some(&mut probes),
    )?;
    Ok(probes)
}

/// Phase-change times of an absorption-model `mammillary_linear` response (see
/// [`mammillary::absorption_phase_times`]); empty for every other kernel.
pub(crate) fn absorption_phase_times(
    model: &ExecutableModelPlan,
    scenario: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<f64>> {
    let CompiledComponent::MammillaryLinear(kernel) = &model.kernel else {
        return Ok(Vec::new());
    };
    // A complex administration's split and a depot release open windows at parameter-dependent
    // times (issue #171), which no quadrature cut list here knows: refused by name.
    if matches!(
        kernel.dosing,
        mantra_model::MammillaryDosing::Complex { .. }
    ) || kernel
        .dosing
        .depots()
        .iter()
        .any(|depot| depot.release.is_some())
    {
        return Err(MantraError::Unsupported(
            "decision sensitivities do not support a complex administration or a depot release \
(issue #171): their absorption phases change at parameter-dependent times this quadrature does \
not cut at"
                .into(),
        ));
    }
    if !matches!(
        kernel.dosing,
        mantra_model::MammillaryDosing::Absorption { .. }
    ) {
        return Ok(Vec::new());
    }
    let (_, _, active_covariates) = initial_series_covariate_state(model, scenario)?;
    let bound = model
        .with_covariates(&active_covariates.numeric)?
        .with_categorical_covariates(&active_covariates.categorical)?;
    let (_, _, _, _, absorption_values) = mammillary::unpack(bound.mammillary_values(eta)?, kernel);
    // A `dose_values` source of a transit submodel's amount or lag (issue #197) evaluates under
    // the covariates bound above.
    let context = dose_events::styles::value_style(&bound, eta);
    mammillary::absorption_phase_times(&bound, scenario, &absorption_values, context.as_ref())
}

fn evaluate_probes_mammillary(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<derived_metrics::probe::TrajectoryPoint>> {
    let CompiledComponent::MammillaryLinear(kernel) = &model.kernel else {
        unreachable!("evaluate_probes only calls this for a MammillaryLinear plan")
    };
    let (breakpoints, categorical_breakpoints, active_covariates) =
        initial_series_covariate_state(model, subject)?;
    let bound;
    let covariate_model = if model.series_backed_covariates.is_empty()
        && model.series_backed_categorical_covariates.is_empty()
        && model.has_covariate_occurred_series.is_empty()
    {
        model
    } else {
        bound = model
            .with_covariates(&active_covariates.numeric)?
            .with_categorical_covariates(&active_covariates.categorical)?;
        &bound
    };
    let values = covariate_model.mammillary_values(eta)?;
    let (central_cl, central_v, peripherals, depots, absorption_values) =
        mammillary::unpack(values, kernel);
    let initial = initial_state::value_style(model, subject, eta)?;
    let recompute =
        |covariate_values: &ActiveCovariates| -> Result<MammillaryValues<ForwardValue>> {
            let values = model
                .with_covariates(&covariate_values.numeric)?
                .with_categorical_covariates(&covariate_values.categorical)?
                .mammillary_values(eta)?;
            Ok(mammillary::unpack(values, kernel))
        };
    let mut probes = Vec::new();
    mammillary::simulate_subject_forward(
        model,
        subject,
        central_cl,
        central_v,
        peripherals,
        depots,
        absorption_values,
        &initial,
        dose_events::styles::value_style(model, eta).as_ref(),
        breakpoints,
        categorical_breakpoints,
        active_covariates,
        &recompute,
        Some(&mut probes),
    )?;
    Ok(probes)
}

fn evaluate_probes_michaelis_menten(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<derived_metrics::probe::TrajectoryPoint>> {
    let values = model.michaelis_menten_values(eta)?;
    let (vmax, km, volume) = michaelis_menten::unpack(values);
    let initial = initial_state::value_style(model, subject, eta)?;
    let mut probes = Vec::new();
    michaelis_menten::simulate_subject_forward(
        model,
        subject,
        vmax,
        km,
        volume,
        &initial,
        dose_events::styles::value_style(model, eta).as_ref(),
        Some(&mut probes),
    )?;
    Ok(probes)
}

fn evaluate_probes_zero_order_elimination(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<derived_metrics::probe::TrajectoryPoint>> {
    let values = model.zero_order_elimination_values(eta)?;
    let (k0, volume) = zero_order_elimination::unpack(values);
    let initial = initial_state::value_style(model, subject, eta)?;
    let mut probes = Vec::new();
    zero_order_elimination::simulate_subject_forward(
        model,
        subject,
        k0,
        volume,
        &initial,
        dose_events::styles::value_style(model, eta).as_ref(),
        Some(&mut probes),
    )?;
    Ok(probes)
}

fn evaluate_probes_transit_absorption(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<derived_metrics::probe::TrajectoryPoint>> {
    let values = model.transit_absorption_values(eta)?;
    let initial = initial_state::value_style(model, subject, eta)?;
    let mut probes = Vec::new();
    transit_absorption::simulate_subject_forward(
        model,
        subject,
        values.central_clearance,
        values.central_volume,
        values.peripherals,
        values.transit_rate,
        values.transit_shape,
        values.bioavailability,
        &initial,
        dose_events::styles::value_style(model, eta).as_ref(),
        Some(&mut probes),
    )?;
    Ok(probes)
}

/// [`evaluate_probes`] for a group-bearing plan without an occasion block (issue #100): the same
/// kernel forward cores answer the probes, with the subject's resolved `group` vector in scope.
/// Returns the trajectory reads and the ordinary predictions of the same execution.
pub(crate) fn evaluate_probes_with_group(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    group: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(
    Vec<derived_metrics::probe::TrajectoryPoint>,
    Vec<Prediction>,
)> {
    if group.len() != model.group_dimension() || model.group_chain.is_empty() {
        return Err(MantraError::Validation(format!(
            "group dimension {} does not match the compiled group chain's dimension {}",
            group.len(),
            model.group_dimension()
        )));
    }
    let bound;
    let model = if let Some(plan) = covariates::bind_subject_covariates(model, subject)? {
        bound = plan;
        &bound
    } else {
        model
    };
    let mut probes = Vec::new();
    let predictions = kernel_dispatch(&model.kernel).simulate_subject_with_group_probing(
        model,
        subject,
        eta,
        group,
        generic_ode_solver,
        Some(&mut probes),
    )?;
    Ok((probes, predictions))
}

/// Batched trajectory-probe evaluation across every closed-form kernel kind (issue #64 stage 1):
/// dispatches on `model.kernel` to the per-kernel entry point that threads a probe sink through
/// that kernel's own `simulate_subject_forward`. `subject` must already carry its
/// `EventKind::AnalysisProbe` records, merged by
/// `derived_metrics::probe::lower_probes_for_execution`.
pub(crate) fn evaluate_probes(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<derived_metrics::probe::TrajectoryPoint>> {
    // Bind this subject's declared covariate values, exactly as `simulate_subject_predictions`
    // does — a provable no-op for a model that reads none.
    let bound;
    let model = if let Some(plan) = covariates::bind_subject_covariates(model, subject)? {
        bound = plan;
        &bound
    } else {
        model
    };
    match &model.kernel {
        CompiledComponent::OneCompartmentLinear(_) => {
            evaluate_probes_one_compartment_linear(model, subject, eta)
        }
        CompiledComponent::MammillaryLinear(_) => evaluate_probes_mammillary(model, subject, eta),
        CompiledComponent::OneCompartmentMichaelisMenten(_) => {
            evaluate_probes_michaelis_menten(model, subject, eta)
        }
        CompiledComponent::OneCompartmentZeroOrderElimination(_) => {
            evaluate_probes_zero_order_elimination(model, subject, eta)
        }
        CompiledComponent::TransitAbsorptionLinear(_) => {
            evaluate_probes_transit_absorption(model, subject, eta)
        }
        CompiledComponent::MatrixExponential(_) => {
            matrix_exponential::evaluate_probes(model, subject, eta)
        }
        CompiledComponent::GenericOde(_)
            if generic_ode_exponential::selected(model, generic_ode_solver) =>
        {
            generic_ode_exponential::evaluate_probes(model, subject, eta)
        }
        CompiledComponent::GenericOde(_) => {
            let mut probes = Vec::new();
            if model.decision_seeds.is_some() {
                // Issue #66 stage 3: the decision block rides the directional solver's tangent
                // columns, in the decision block's own coordinates.
                let (fixed, random) = model.seed_value(eta, None, None, None, &[]);
                ode::simulate_subject_ode_decision_probes(
                    model,
                    subject,
                    &fixed,
                    &random,
                    generic_ode_solver,
                    &mut probes,
                )?;
            } else {
                let (fixed, random) = ode::seed_fixed_and_random(model, eta);
                ode::simulate_subject_ode_forward(
                    model,
                    subject,
                    &fixed,
                    &random,
                    true,
                    generic_ode_solver,
                    Some(&mut probes),
                )?;
            }
            Ok(probes)
        }
    }
}

/// The error-controlled integral of what one endpoint observes (its compartment, or its declared
/// output, issue #420) over `integral`'s window, through diffsol's output integration (issue #64
/// stage 4). `subject` must already carry the
/// `analysis_probe` records that put the window edges in the event stream. `generic_ode` only:
/// every other kernel's trajectory is answered by `evaluate_probes` and integrated by the common
/// adaptive-probe path.
pub(crate) fn evaluate_ode_window_integral(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
    integral: &mut ode::WindowIntegral,
) -> Result<()> {
    let bound;
    let model = if let Some(plan) = covariates::bind_subject_covariates(model, subject)? {
        bound = plan;
        &bound
    } else {
        model
    };
    let CompiledComponent::GenericOde(_) = &model.kernel else {
        return Err(MantraError::Unsupported(
            "integration_method `ode_output_integral` needs a `generic_ode` component; every \
             other kernel uses `adaptive_probe`"
                .into(),
        ));
    };
    // On the matrix-exponential backend a compartment's integral is exact (issue #139); an
    // output's, a nonlinear function of the state, is integrated as on the integrator.
    if generic_ode_exponential::selected(model, generic_ode_solver)
        && generic_ode_exponential::window_integral(model, subject, eta, integral)?
    {
        return Ok(());
    }
    let generic_ode_solver = GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..generic_ode_solver
    };
    let (fixed, random) = ode::seed_fixed_and_random(model, eta);
    ode::simulate_subject_ode_forward_integrating(
        model,
        subject,
        &fixed,
        &random,
        true,
        generic_ode_solver,
        None,
        Some(integral),
    )?;
    Ok(())
}

/// Abramowitz-Stegun 7.1.26 standard-normal CDF (absolute error up to 7.5e-8, no tail branch).
/// Only the PIT-style `pde` diagnostic uses it; every likelihood contribution, including the
/// censored `-ln Phi(z)`, goes through the tail-stable `log_standard_normal_cdf_with_mills`
/// (issue #249).
fn normal_cdf(z: f64) -> f64 {
    let x = z.abs();
    let t = 1.0 / (1.0 + 0.231_641_9 * x);
    let poly = t
        * (0.319_381_530
            + t * (-0.356_563_782
                + t * (1.781_477_937 + t * (-1.821_255_978 + t * 1.330_274_429))));
    let upper = math::exp(-0.5 * x * x) * poly / (2.0 * PI).sqrt();
    if z >= 0.0 {
        1.0 - upper
    } else {
        upper
    }
}

/// The data-term NLL of `predictions` under `model`: each record is scored by the error model of
/// the endpoint it was observed on (issue #46), so endpoints factorize as an exact sum over
/// records. For a single-endpoint plan this is bitwise `observation_nll` with that endpoint's
/// residual.
pub fn observation_nll_for_plan(
    predictions: &[Prediction],
    model: &ExecutableModelPlan,
) -> Result<f64> {
    // Issue #312: name every zero-variance record of the subject, not only the first.
    zero_variance::require_positive_variances(predictions, |p| {
        Ok(model.endpoint_residual(p.endpoint).clone())
    })?;
    let mut nll = 0.0;
    for row in predictions {
        let residual = model.endpoint_residual(row.endpoint);
        if hidden_markov::is_hidden_markov(residual) {
            continue;
        }
        nll += observation_nll(std::slice::from_ref(row), residual)?;
    }
    Ok(nll + hidden_markov::value_for_plan(model, predictions)?)
}

/// `observation_nll_for_plan`, but resolving each record's residual via
/// `model.resolved_endpoint_residual(row.endpoint, eta, &[])` instead of
/// `model.endpoint_residual(row.endpoint)` — the eta-aware sibling `conditional_nll` needs so a
/// Subject-level residual-effect binding's value contribution is correct (issue #81 axis 3 phase
/// 4a). Passing `&[]` for `group` is always valid here: every caller has already called
/// `reject_group_level_random_effects`, so `group_chain` is empty. A provable bitwise no-op versus
/// `observation_nll_for_plan` whenever `model.residual_effect_bindings` is empty, since
/// `resolved_endpoint_residual` then returns exactly `endpoint_residual(...).clone()`.
pub(crate) fn observation_nll_for_plan_with_eta(
    predictions: &[Prediction],
    model: &ExecutableModelPlan,
    eta: &[f64],
) -> Result<f64> {
    // Issue #312: name every zero-variance record of the subject, not only the first.
    zero_variance::require_positive_variances(predictions, |p| {
        model.resolved_endpoint_residual(p.endpoint, eta, &[])
    })?;
    let mut nll = 0.0;
    for row in predictions {
        let residual = model.resolved_endpoint_residual(row.endpoint, eta, &[])?;
        if hidden_markov::is_hidden_markov(&residual) {
            continue;
        }
        nll += observation_nll(std::slice::from_ref(row), &residual)?;
    }
    Ok(nll + hidden_markov::value_for_plan(model, predictions)?)
}

/// `observation_nll_for_plan_with_eta`'s Group-aware sibling (issue #81 axis 3 phase 9):
/// `conditional_nll_with_group` needs `resolved_endpoint_residual(row.endpoint, eta, group)`
/// rather than `&[]` for `group`, since a residual-effect binding here may resolve to `Subject` or
/// `Group`. A provable bitwise no-op versus `observation_nll_for_plan` whenever
/// `model.residual_effect_bindings` is empty, for the identical reason
/// `observation_nll_for_plan_with_eta` is.
pub(crate) fn observation_nll_for_plan_with_eta_and_group(
    predictions: &[Prediction],
    model: &ExecutableModelPlan,
    eta: &[f64],
    group: &[f64],
) -> Result<f64> {
    // Issue #312: name every zero-variance record of the subject, not only the first.
    zero_variance::require_positive_variances(predictions, |p| {
        model.resolved_endpoint_residual(p.endpoint, eta, group)
    })?;
    let mut nll = 0.0;
    for row in predictions {
        let residual = model.resolved_endpoint_residual(row.endpoint, eta, group)?;
        if hidden_markov::is_hidden_markov(&residual) {
            continue;
        }
        nll += observation_nll(std::slice::from_ref(row), &residual)?;
    }
    Ok(nll + hidden_markov::value_for_plan(model, predictions)?)
}

/// Data-term NLL of `predictions` under one error model. Multi-endpoint callers use
/// `observation_nll_for_plan`, which selects the error model per record.
pub fn observation_nll(predictions: &[Prediction], residual: &ResidualError) -> Result<f64> {
    let mut nll = 0.0;
    for row in predictions {
        if row.record_state == PredictionRecordState::Excluded
            || row.record_state == PredictionRecordState::Missing
        {
            continue;
        }
        require_scorable_record(row, residual)?;
        if let ResidualError::Custom(ref custom) = residual {
            nll += custom_likelihood::evaluate_custom_nll(row, custom)?;
            continue;
        }
        if let Some(value) = row.observation {
            if matches!(residual, ResidualError::LogNormal { .. })
                && (value <= 0.0 || row.prediction <= 0.0)
            {
                return Err(MantraError::Numerical(
                    "lognormal observations and predictions must be positive".into(),
                ));
            }
            // One source with what a device runs (`residual_law`, issue #480).
            nll += match GaussianLaw::of(residual) {
                Some((law, scales)) => law.term_of_value(value, row.prediction, scales),
                None => gaussian_term_of_value(
                    value - row.prediction,
                    residual.variance(row.prediction, row.lag),
                ),
            };
        } else if let Some(lloq) = gaussian_censoring_limit(row)? {
            if matches!(residual, ResidualError::LogNormal { .. }) && row.prediction <= 0.0 {
                return Err(MantraError::Numerical(
                    "lognormal prediction must be positive".into(),
                ));
            }
            nll += match GaussianLaw::of(residual) {
                Some((law, scales)) => law.censored_term(lloq, row.prediction, scales).0,
                None => {
                    let sd = residual.variance(row.prediction, row.lag).sqrt();
                    -mantra_model::log_standard_normal_cdf((lloq - row.prediction) / sd)
                }
            };
        }
    }
    Ok(nll)
}

/// Solves `L y = rhs` via forward substitution where `L` is lower triangular.
pub fn solve_cholesky_forward_substitution(lower: &[Vec<f64>], rhs: &[f64]) -> Result<Vec<f64>> {
    let n = lower.len();
    if rhs.len() != n {
        return Err(MantraError::Validation(
            "linear solve dimension mismatch".into(),
        ));
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        y[i] = (rhs[i] - (0..i).map(|j| lower[i][j] * y[j]).sum::<f64>()) / lower[i][i];
    }
    Ok(y)
}

pub fn solve_cholesky(lower: &[Vec<f64>], rhs: &[f64]) -> Result<Vec<f64>> {
    let y = solve_cholesky_forward_substitution(lower, rhs)?;
    solve_cholesky_transpose_back_substitution(lower, &y)
}

/// Solves `L^T x = rhs` via back substitution alone — the second half of `solve_cholesky`'s
/// full `L L^T x = rhs` solve. Sampling a correlated normal from a Cholesky-factored precision
/// matrix only needs this half: if `H = L L^T` is a precision matrix and `z ~ N(0, I)`, setting
/// `L^T x = z` gives `x = L^{-T} z`, so `Cov(x) = L^{-T} Cov(z) (L^{-T})^T = L^{-T} L^{-1}
/// = (L L^T)^{-1} = H^{-1}` — i.e. `x ~ N(0, H^{-1})`.
pub fn solve_cholesky_transpose_back_substitution(
    lower: &[Vec<f64>],
    rhs: &[f64],
) -> Result<Vec<f64>> {
    let n = lower.len();
    if rhs.len() != n {
        return Err(MantraError::Validation(
            "linear solve dimension mismatch".into(),
        ));
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        x[i] = (rhs[i] - (i + 1..n).map(|j| lower[j][i] * x[j]).sum::<f64>()) / lower[i][i];
    }
    Ok(x)
}

pub fn logdet_from_cholesky(lower: &[Vec<f64>]) -> f64 {
    2.0 * (0..lower.len()).map(|i| math::ln(lower[i][i])).sum::<f64>()
}

/// The Gaussian eta-prior term `0.5*eta'*Omega^-1*eta + 0.5*log|Omega| + 0.5*q*log(2*pi)`,
/// generalized for held-zero eta indices (issue #199): those dimensions are excluded from the
/// Cholesky factorization/inversion entirely (a literal zero row/column would make `cholesky`
/// fail outright) and contribute no entropy term — a deterministic quantity has none. Passing an
/// empty `held_zero` reproduces the pre-#199 formula bit-for-bit. Held-zero `eta` components must
/// already be exactly `0.0` (the masking machinery that guarantees this lives in
/// `crate::iov_lumped`'s generalization, `crate::held_zero_eta`); this function does not check
/// that itself, but the quadratic form's held-zero row/column of `Omega^-1` is exactly zero
/// regardless, so a nonzero held-zero eta component would silently be ignored here rather than
/// caught — callers must guarantee it.
///
/// Production reads the factor from the plan ([`plan_eta_prior_nll`], issue #278); this form,
/// which factors the matrix it is given, is what the tests compare against.
#[cfg(test)]
pub(crate) fn eta_prior_nll_held(
    eta: &[f64],
    omega: &[Vec<f64>],
    held_zero: &BTreeSet<usize>,
) -> Result<f64> {
    let (lower, free) = omega_reduced_cholesky(omega, held_zero)?;
    eta_prior_nll_from_reduced_factor(eta, &lower, &free)
}

/// [`eta_prior_nll_held`] from the factor of Omega's non-held-zero block and the indices it is
/// over. A plan's own is `ExecutableModelPlan::omega_reduced_lower` (issue #278): the factor Omega
/// was declared by where it was, and the factor of the matrix otherwise.
fn eta_prior_nll_from_reduced_factor(
    eta: &[f64],
    lower: &[Vec<f64>],
    free: &[usize],
) -> Result<f64> {
    let solved = omega_reduced_solve(lower, free, eta.len(), eta)?;
    let quad = eta.iter().zip(&solved).map(|(a, b)| a * b).sum::<f64>();
    let logdet = logdet_from_cholesky(lower);
    let free_count = free.len();
    Ok(0.5 * quad + 0.5 * logdet + 0.5 * free_count as f64 * math::ln(2.0 * PI))
}

/// The eta prior's negative log density under a plan's Omega, held-zero effects excluded.
fn plan_eta_prior_nll(model: &ExecutableModelPlan, eta: &[f64]) -> Result<f64> {
    let (lower, free) = model.omega_reduced_lower()?;
    eta_prior_nll_from_reduced_factor(eta, lower, free)
}

/// [`eta_prior_nll_held`] with an empty held-zero set — the exact pre-#199 formula, kept under its
/// original name because `latent_prior.rs`'s own cross-check test imports it by name to prove
/// `LatentPrior::nll` reproduces it bit-for-bit at `k=0` (see that module's doc comment on why its
/// call sites are deliberately left untouched). No production code calls this any more (every
/// production call site now threads its own held-zero set through `eta_prior_nll_held` directly),
/// so it is test-only.
#[cfg(test)]
pub(crate) fn eta_prior_nll(eta: &[f64], omega: &[Vec<f64>]) -> Result<f64> {
    eta_prior_nll_held(eta, omega, &BTreeSet::new())
}

pub fn conditional_nll(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<f64> {
    Ok(
        observation_nll_at_eta(model, subject, eta, generic_ode_solver)?
            + plan_eta_prior_nll(model, eta)?,
    )
}

/// The observation term of [`conditional_nll`]: the subject's observation NLL at `eta`, with no
/// eta prior. The conditional-mode search adds the prior in the basis where it is the identity
/// (issue #280, [`prior_whitening`]).
pub fn observation_nll_at_eta(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<f64> {
    reject_occasion_level_random_effects(model, "conditional_nll")?;
    reject_group_level_random_effects(model, "conditional_nll")?;
    reject_non_subject_residual_effect_bindings(model, "conditional_nll")?;
    telemetry::record_conditional_nll_call(telemetry::ConditionalOrder::Value);
    // Issue #22: a plan with process noise is scored by the subject-level Kalman innovation law.
    if sde_kalman::applies(model) {
        return sde_kalman::observation_nll(model, subject, eta);
    }
    // Where a back end solved and scored this item (issue #480), its number is this one's.
    if let Some(scored) = ode_batch::score(model, eta) {
        return Ok(scored);
    }
    // `simulate_subject_predictions` (not the public `simulate_subject`) — a residual-effect
    // binding only ever perturbs a downstream residual *scale*, never the mean prediction computed
    // here (issue #81 axis 3 phase 4a, mirroring phase 3's own `simulate_subject_stochastic`
    // precedent, see that function's own doc comment).
    let predictions = simulate_subject_predictions(model, subject, eta, generic_ode_solver)?;
    let found = observation_nll_for_plan_with_eta(&predictions, model, eta).or_else(|error| {
        // Issue #357: a prediction below `f64`'s range, read by a logarithm.
        log_space::observation_nll_rerun(
            model,
            subject,
            eta,
            &predictions,
            generic_ode_solver,
            error,
        )
    });
    ode_batch::note_term(&found);
    found
}

/// Group-aware sibling of `conditional_nll` (issue #81 axis 1 phase 4b-ii-A): data NLL plus the
/// subject-private `eta` prior, evaluated with a resolved group vector in scope. Like
/// `conditional_nll_with_group_joint_gradient_hessian`, this deliberately **excludes** the shared
/// group-level prior (`kappa_g`'s own `N(0, Sigma_group)` term) — see that function's own doc
/// comment for why a group's prior belongs to the caller summing over a group's member subjects
/// exactly once, not to a per-subject evaluator called once per member.
pub fn conditional_nll_with_group(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    group: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<f64> {
    reject_occasion_level_random_effects(model, "conditional_nll_with_group")?;
    group_membership::require_single_group_tier(model, "conditional_nll_with_group")?;
    let predictions = simulate_subject_with_group(model, subject, eta, group, generic_ode_solver)?;
    let observation = observation_nll_for_plan_with_eta_and_group(&predictions, model, eta, group)
        .or_else(|error| {
            // Issue #357: a prediction below `f64`'s range, read by a logarithm, is taken again
            // over the log-space carrier: the joint pass's rerun, whose value is the term's.
            log_space::structured_rerun(
                model,
                || Ok(predictions.clone()),
                error,
                || {
                    observation_nll_with_group_joint_terms_over(
                        model,
                        subject,
                        eta,
                        group,
                        generic_ode_solver,
                        CarrierChoice::Scaled,
                    )
                    .map(|(nll, ..)| nll)
                },
            )
        })?;
    Ok(observation + plan_eta_prior_nll(model, eta)?)
}

/// [`record_nll_derivatives`] of a record whose pass may have run over the log-space carrier
/// (issue #357): with `binary_units`, the record's derivatives in its prediction's unit, in which
/// its sensitivities already are (scale one); without, [`record_nll_derivatives`] itself.
pub(crate) fn record_nll_derivatives_in(
    prediction: &Prediction,
    residual: &ResidualError,
    binary_units: Option<(i64, f64)>,
) -> Result<Option<(f64, f64, f64, f64)>> {
    match binary_units {
        None => record_nll_derivatives(prediction, residual),
        Some(units) => Ok(log_space::record_nll_joint_derivatives_in_binary_units(
            prediction, residual, units,
        )?
        .map(|(nll, gradient, hessian, scale)| (nll, gradient[0], hessian[0][0], scale))),
    }
}

/// [`record_nll_joint_derivatives`] of a record whose pass may have run over the log-space
/// carrier (issue #357), as [`record_nll_derivatives_in`].
#[allow(clippy::type_complexity)]
pub(crate) fn record_nll_joint_derivatives_in(
    prediction: &Prediction,
    residual: &ResidualError,
    binary_units: Option<(i64, f64)>,
) -> Result<Option<(f64, Vec<f64>, Vec<Vec<f64>>, f64)>> {
    match binary_units {
        None => record_nll_joint_derivatives(prediction, residual),
        Some(units) => {
            log_space::record_nll_joint_derivatives_in_binary_units(prediction, residual, units)
        }
    }
}

/// The power of two a record's derivatives in its prediction are held in (issue #356): a custom
/// likelihood's derivatives are taken with respect to `u = prediction / scale`, `scale` the
/// prediction's [`mantra_model::binary_scale::binary_scale`] (one wherever the prediction is
/// within `2^128` of one), because in the prediction itself they can overflow where the value is
/// finite (a Poisson record's `y / lambda^2` once `lambda` is below about `1e-154`). Every site
/// composes them with the prediction's sensitivities divided by the scale ([`in_record_units`]),
/// so the composed derivative is the same number and the prediction's scale cancels before any
/// quantity leaves the normal numbers. The log-normal kernel is held the same way (its `1 /
/// pred^2`); the other built-in normal-family kernels are held in units of one.
fn record_prediction_scale(prediction: &Prediction, residual: &ResidualError) -> f64 {
    match residual {
        ResidualError::Custom(_) | ResidualError::LogNormal { .. } => {
            mantra_model::binary_scale::binary_scale(prediction.prediction)
        }
        _ => 1.0,
    }
}

/// `values / scale`, a prediction's sensitivities in the units its record's derivatives are held
/// in ([`record_prediction_scale`]); the values themselves, borrowed, where the scale is one.
pub(crate) fn in_record_units(values: &[f64], scale: f64) -> std::borrow::Cow<'_, [f64]> {
    if scale == 1.0 {
        std::borrow::Cow::Borrowed(values)
    } else {
        std::borrow::Cow::Owned(values.iter().map(|value| value / scale).collect())
    }
}

/// [`in_record_units`] of a matrix of sensitivities.
pub(crate) fn rows_in_record_units(
    rows: &[Vec<f64>],
    scale: f64,
) -> std::borrow::Cow<'_, [Vec<f64>]> {
    if scale == 1.0 {
        std::borrow::Cow::Borrowed(rows)
    } else {
        std::borrow::Cow::Owned(
            rows.iter()
                .map(|row| row.iter().map(|value| value / scale).collect())
                .collect(),
        )
    }
}

/// [`in_record_units`] of a flat square matrix of sensitivities.
pub(crate) fn square_in_record_units(
    square: &mantra_model::FlatSquare,
    scale: f64,
) -> std::borrow::Cow<'_, mantra_model::FlatSquare> {
    if scale == 1.0 {
        std::borrow::Cow::Borrowed(square)
    } else {
        std::borrow::Cow::Owned(mantra_model::FlatSquare::from_flat(
            square.len(),
            square.as_flat().iter().map(|value| value / scale).collect(),
        ))
    }
}

/// Per-record `(nll, d1, d2, scale)`, or `None` if the record doesn't contribute: the record's NLL
/// and its first two derivatives with respect to `prediction / scale`
/// ([`record_prediction_scale`]), shared by `conditional_nll_gradient_hessian` and
/// `conditional_nll_gradient` so the two stay consistent about which records contribute — mirrors
/// `observation_nll`'s own exclusion logic exactly (skip `Excluded`/`Missing`; branch on
/// `observation` vs `lloq`). A site composes `d1`, `d2` with the sensitivities
/// [`in_record_units`].
fn record_nll_derivatives(
    prediction: &Prediction,
    residual: &ResidualError,
) -> Result<Option<(f64, f64, f64, f64)>> {
    if matches!(
        prediction.record_state,
        PredictionRecordState::Excluded | PredictionRecordState::Missing
    ) {
        return Ok(None);
    }
    require_scorable_record(prediction, residual)?;
    let scale = record_prediction_scale(prediction, residual);
    let (nll, d1, d2) = if let ResidualError::Custom(ref custom) = residual {
        custom_likelihood::evaluate_custom_nll_derivatives_in_units(prediction, custom, scale)?
    } else if let Some(value) = prediction.observation {
        likelihood_derivatives::observed_nll_derivatives_in_units(
            value,
            prediction.prediction,
            residual,
            scale,
        )?
    } else if let Some(lloq) = gaussian_censoring_limit(prediction)? {
        likelihood_derivatives::censored_nll_derivatives_in_units(
            lloq,
            prediction.prediction,
            residual,
            scale,
        )?
    } else {
        return Ok(None);
    };
    Ok(Some((nll, d1, d2, scale)))
}

/// Exact gradient and Hessian of the per-subject conditional-mode objective (`conditional_nll`)
/// with respect to `eta`, assembled via the chain rule from
/// `simulate_subject_with_second_order_sensitivities`'s exact second-order prediction
/// Progressively enriched subject conditional-mode evaluation carrier (issue #135).
#[derive(Debug, Clone)]
pub(crate) struct SubjectModeCarrier {
    pub conditional_nll: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
    pub predictions: Vec<Prediction>,
    /// The observation term's records by endpoint (issue #225), accumulated beside
    /// `conditional_nll`'s own fold; never part of it.
    pub endpoints: objective_decomposition::EndpointTerms,
}

/// Exact gradient and Hessian of the per-subject conditional-mode objective (`conditional_nll`)
/// with respect to `eta`, assembled via the chain rule from
/// `simulate_subject_with_second_order_sensitivities`'s exact second-order prediction
/// sensitivities and `likelihood_derivatives`'s closed-form per-record NLL derivatives, plus the
/// eta prior's exact `Omega^-1` gradient/Hessian (the same Cholesky machinery
/// `eta_fisher_information` already uses for its prior term). No finite differencing anywhere in
/// this chain. The returned value and predictions are obtained directly from the second-order
/// sensitivity pass, avoiding an independent 0th-order simulation (issue #135).
pub(crate) fn conditional_nll_gradient_hessian_internal(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    let SubjectModeCarrier {
        conditional_nll: observation_nll_val,
        mut gradient,
        mut hessian,
        predictions,
        endpoints,
    } = observation_nll_gradient_hessian_internal(model, subject, eta, generic_ode_solver)?;
    let q = eta.len();
    let (lower, free) = model.omega_reduced_lower()?;
    let logdet = logdet_from_cholesky(lower);
    let free_count = free.len();
    // Direct triangular solve against `eta` itself, not a matrix-vector product against a
    // separately-computed `Omega^-1` — bit-identical to the pre-#199 `solve_cholesky(&omega_lower,
    // eta)` when `held_zero` is empty (see `omega_reduced_solve`'s doc comment for why this
    // distinction matters).
    let omega_inv_eta = omega_reduced_solve(lower, free, q, eta)?;
    let quad = eta
        .iter()
        .zip(&omega_inv_eta)
        .map(|(a, b)| a * b)
        .sum::<f64>();
    let prior_nll =
        0.5 * quad + 0.5 * logdet + 0.5 * free_count as f64 * math::ln(2.0 * std::f64::consts::PI);
    let total_nll = observation_nll_val + prior_nll;

    for (g, o) in gradient.iter_mut().zip(&omega_inv_eta) {
        *g += o;
    }
    for &a in free {
        let mut basis = vec![0.0; q];
        basis[a] = 1.0;
        let column = omega_reduced_solve(lower, free, q, &basis)?;
        for (b, value) in column.into_iter().enumerate() {
            hessian[b][a] += value;
        }
    }
    Ok(SubjectModeCarrier {
        conditional_nll: total_nll,
        gradient,
        hessian,
        predictions,
        endpoints,
    })
}

/// The observation term of [`conditional_nll_gradient_hessian_internal`]: its value (in
/// `conditional_nll`), gradient and Hessian with respect to `eta`, with no eta prior (issue #280).
/// A held-zero eta's row and column are zero: its sensitivities are masked.
#[allow(clippy::needless_range_loop)]
pub(crate) fn observation_nll_gradient_hessian_internal(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    // Issue #22: the Kalman innovation law's own value, gradient and Hessian in eta.
    if sde_kalman::applies(model) {
        return sde_kalman::mode_carrier(model, subject, eta);
    }
    // Issue #357: a prediction below `f64`'s range, read by a logarithm, is taken again over the
    // log-space carrier.
    observation_nll_gradient_hessian_in_f64(model, subject, eta, generic_ode_solver)
        .or_else(|error| log_space::mode_rerun(model, subject, eta, generic_ode_solver, error))
}

fn observation_nll_gradient_hessian_in_f64(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    let sensitivities =
        simulate_subject_with_second_order_sensitivities(model, subject, eta, generic_ode_solver)?;
    observation_nll_gradient_hessian_of(model, eta, &sensitivities)
}

/// [`observation_nll_gradient_hessian_internal`] through `sensitivities`, the subject's
/// second-order eta sensitivities as [`kernel_program::SubjectModeSensitivities`] gives them:
/// the per-subject function where the subject has no program, and the same bits where it has
/// one (issue #425).
pub(crate) fn observation_nll_gradient_hessian_through(
    sensitivities: &mut kernel_program::SubjectModeSensitivities<'_>,
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    if sde_kalman::applies(model) {
        return sde_kalman::mode_carrier(model, subject, eta);
    }
    sensitivities
        .at(eta)
        .and_then(|computed| observation_nll_gradient_hessian_of(model, eta, &computed))
        .or_else(|error| log_space::mode_rerun(model, subject, eta, generic_ode_solver, error))
}

/// The observation term and its eta gradient and Hessian from the subject's second-order eta
/// sensitivities.
fn observation_nll_gradient_hessian_of(
    model: &ExecutableModelPlan,
    eta: &[f64],
    sensitivities: &[PredictionSecondOrderSensitivity],
) -> Result<SubjectModeCarrier> {
    telemetry::record_conditional_nll_call(telemetry::ConditionalOrder::Hessian);
    let q = eta.len();
    let mut observation_nll_val = 0.0;
    let mut gradient = vec![0.0; q];
    let mut hessian = vec![vec![0.0; q]; q];
    let mut predictions = Vec::with_capacity(sensitivities.len());
    let mut endpoints = objective_decomposition::EndpointTerms::new(model.endpoints.len());
    for sensitivity in sensitivities {
        predictions.push(sensitivity.prediction.clone());
        let endpoint_idx = sensitivity.prediction.endpoint;
        // Issue #81 axis 3 phase 4a: a Subject-level residual-effect binding on this record's
        // endpoint makes its residual scale depend on `eta` directly, not only through `pred` —
        // the direct-effect terms below account for that; the no-binding path is untouched.
        let bindings: Vec<&CompiledResidualEffectBinding> = model
            .residual_effect_bindings
            .iter()
            .filter(|b| b.endpoint == endpoint_idx && b.level == ResidualEffectLevel::Subject)
            .collect();
        // A hidden chain reads its expression logits from the state (issue #385), but its records
        // are scored by the forward recursion below, never one by one.
        if state_likelihood::reads_state(&sensitivity.prediction)
            && !hidden_markov::is_hidden_markov(model.endpoint_residual(endpoint_idx))
        {
            // The likelihood reads the state too (issue #197): the record's NLL as a dual in eta,
            // through the prediction and the state the pass carried.
            if !bindings.is_empty() {
                return Err(state_and_binding_refusal());
            }
            let residual = model.endpoint_residual(endpoint_idx);
            let pred = mantra_model::SecondOrderDual {
                value: sensitivity.prediction.prediction,
                gradient: sensitivity.eta_gradient.clone(),
                hessian: mantra_model::FlatSquare::from_rows(&sensitivity.eta_hessian),
            };
            let Some(nll) = state_likelihood::record_nll_mixed_second_order(
                model,
                &sensitivity.prediction,
                residual,
                &pred,
                None,
            )?
            else {
                continue;
            };
            observation_nll_val += nll.value;
            endpoints.record(endpoint_idx, nll.value);
            for (i, row) in hessian.iter_mut().enumerate() {
                gradient[i] += nll.gradient[i];
                for (j, cell) in row.iter_mut().enumerate() {
                    *cell += nll.hessian[i][j];
                }
            }
            continue;
        }
        if bindings.is_empty() {
            let residual = model.endpoint_residual(endpoint_idx);
            if hidden_markov::is_hidden_markov(residual) {
                continue;
            }
            let Some((record_nll, d1, d2, scale)) =
                record_nll_derivatives(&sensitivity.prediction, residual)?
            else {
                continue;
            };
            observation_nll_val += record_nll;
            endpoints.record(endpoint_idx, record_nll);
            let eta_gradient = in_record_units(&sensitivity.eta_gradient, scale);
            let eta_hessian = rows_in_record_units(&sensitivity.eta_hessian, scale);
            for i in 0..q {
                gradient[i] += d1 * eta_gradient[i];
                for j in 0..q {
                    hessian[i][j] +=
                        d2 * (eta_gradient[i] * eta_gradient[j]) + d1 * eta_hessian[i][j];
                }
            }
            continue;
        }
        let residual = model.resolved_endpoint_residual(endpoint_idx, eta, &[])?;
        if hidden_markov::is_hidden_markov(&residual) {
            continue;
        }
        let Some((record_nll, joint_gradient, joint_hessian, scale)) =
            record_nll_joint_derivatives(&sensitivity.prediction, &residual)?
        else {
            continue;
        };
        observation_nll_val += record_nll;
        endpoints.record(endpoint_idx, record_nll);
        let effects: Vec<(usize, f64)> = bindings
            .iter()
            .map(|b| (b.scale_index, residual.scale_value(b.scale_index)))
            .collect();
        let (g, h) = likelihood_derivatives::reduce_joint_derivatives_to_effects(
            &joint_gradient,
            &joint_hessian,
            &effects,
        );
        let eta_gradient = in_record_units(&sensitivity.eta_gradient, scale);
        let eta_hessian = rows_in_record_units(&sensitivity.eta_hessian, scale);
        for i in 0..q {
            gradient[i] += g[0] * eta_gradient[i];
            for j in 0..q {
                hessian[i][j] +=
                    h[0][0] * (eta_gradient[i] * eta_gradient[j]) + g[0] * eta_hessian[i][j];
            }
        }
        for (t, binding) in bindings.iter().enumerate() {
            let k = binding.effect_index;
            gradient[k] += g[1 + t];
            for i in 0..q {
                let cross = h[0][1 + t] * eta_gradient[i];
                hessian[i][k] += cross;
                hessian[k][i] += cross;
            }
            for (u, other) in bindings.iter().enumerate() {
                hessian[k][other.effect_index] += h[1 + t][1 + u];
            }
        }
    }
    let (chain_nll, chain_gradient, chain_hessian) =
        hidden_markov::eta_second_order(model, sensitivities, q, &mut endpoints)?;
    observation_nll_val += chain_nll;
    for i in 0..q {
        gradient[i] += chain_gradient[i];
        for j in 0..q {
            hessian[i][j] += chain_hessian[i][j];
        }
    }
    Ok(SubjectModeCarrier {
        conditional_nll: observation_nll_val,
        gradient,
        hessian,
        predictions,
        endpoints,
    })
}

/// Exact gradient and Hessian of the per-subject conditional-mode objective (`conditional_nll`)
/// with respect to `eta`. See [`conditional_nll_gradient_hessian_internal`].
#[allow(clippy::needless_range_loop)]
pub fn conditional_nll_gradient_hessian(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    reject_occasion_level_random_effects(model, "conditional_nll_gradient_hessian")?;
    reject_group_level_random_effects(model, "conditional_nll_gradient_hessian")?;
    reject_non_subject_residual_effect_bindings(model, "conditional_nll_gradient_hessian")?;
    let carrier =
        conditional_nll_gradient_hessian_internal(model, subject, eta, generic_ode_solver)?;
    Ok((carrier.conditional_nll, carrier.gradient, carrier.hessian))
}

/// The observation term's value and gradient with respect to `eta` alone, with no eta prior: the
/// gradient of [`conditional_nll_gradient_hessian`]'s second-order eta pass. An integrated
/// `generic_ode` has no first-order pass over the random effects only
/// ([`eta_first_order_sensitivities`] carries every fixed effect beside them), so with few random
/// effects and many fixed ones, a network's weights above all, this is the cheaper exact one.
pub fn observation_nll_eta_gradient(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>)> {
    reject_occasion_level_random_effects(model, "observation_nll_eta_gradient")?;
    reject_group_level_random_effects(model, "observation_nll_eta_gradient")?;
    reject_non_subject_residual_effect_bindings(model, "observation_nll_eta_gradient")?;
    let carrier =
        observation_nll_gradient_hessian_internal(model, subject, eta, generic_ode_solver)?;
    Ok((carrier.conditional_nll, carrier.gradient))
}

/// Per-record `(nll, gradient, hessian, scale)` in the local `[pred / scale, sigma_1, ..,
/// sigma_r]` coordinate (see `likelihood_derivatives::observed_nll_joint_derivatives`'s doc for the
/// ordering convention, and [`record_prediction_scale`] for the scale), or `None` if the record
/// doesn't contribute — the residual-parameter-aware sibling of `record_nll_derivatives`, sharing
/// the same exclusion logic. A site composes index 0 with the sensitivities [`in_record_units`].
#[allow(clippy::type_complexity)]
fn record_nll_joint_derivatives(
    prediction: &Prediction,
    residual: &ResidualError,
) -> Result<Option<(f64, Vec<f64>, Vec<Vec<f64>>, f64)>> {
    if matches!(
        prediction.record_state,
        PredictionRecordState::Excluded | PredictionRecordState::Missing
    ) {
        return Ok(None);
    }
    require_scorable_record(prediction, residual)?;
    let scale = record_prediction_scale(prediction, residual);
    let (nll, gradient, hessian) = if let ResidualError::Custom(ref custom) = residual {
        custom_likelihood::evaluate_custom_nll_joint_derivatives_in_units(
            prediction, custom, scale,
        )?
    } else if let Some(value) = prediction.observation {
        likelihood_derivatives::observed_nll_joint_derivatives_in_units(
            value,
            prediction.prediction,
            residual,
            scale,
        )?
    } else if let Some(lloq) = gaussian_censoring_limit(prediction)? {
        likelihood_derivatives::censored_nll_joint_derivatives_in_units(
            lloq,
            prediction.prediction,
            residual,
            scale,
        )?
    } else {
        return Ok(None);
    };
    Ok(Some((nll, gradient, hessian, scale)))
}

/// [`record_nll_joint_derivatives`]' value, gradient and scale alone (issue #341): a built-in
/// family's record takes its gradient-only closed form, bit for bit the joint one's gradient,
/// and builds no Hessian; a custom likelihood still takes the joint pass and drops its Hessian.
fn record_nll_joint_gradient(
    prediction: &Prediction,
    residual: &ResidualError,
) -> Result<Option<(f64, Vec<f64>, f64)>> {
    if let ResidualError::Custom(_) = residual {
        return Ok(record_nll_joint_derivatives(prediction, residual)?
            .map(|(nll, gradient, _, scale)| (nll, gradient, scale)));
    }
    if matches!(
        prediction.record_state,
        PredictionRecordState::Excluded | PredictionRecordState::Missing
    ) {
        return Ok(None);
    }
    require_scorable_record(prediction, residual)?;
    let scale = record_prediction_scale(prediction, residual);
    let (nll, gradient) = if let Some(value) = prediction.observation {
        likelihood_derivatives::observed_nll_joint_gradient_in_units(
            value,
            prediction.prediction,
            residual,
            scale,
        )?
    } else if let Some(lloq) = gaussian_censoring_limit(prediction)? {
        likelihood_derivatives::censored_nll_joint_gradient_in_units(
            lloq,
            prediction.prediction,
            residual,
            scale,
        )?
    } else {
        return Ok(None);
    };
    Ok(Some((nll, gradient, scale)))
}

/// `Omega^-1`, computed once via the shared Cholesky factorization and used by
/// `eta_prior_omega_natural_derivatives`'s closed-form matrix calculus. Does not support
/// held-zero indices (issue #199) — callers that must (the per-subject conditional-mode search)
/// use `omega_inverse_and_logdet` instead; callers that don't yet (the population-level exact
/// Laplace closure's Omega-natural-derivative chain rule) reject a held-zero plan before ever
/// reaching here (`ExecutableModelPlan::reject_held_zero_omega`).
fn omega_inverse(omega: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    Ok(omega_inverse_and_logdet(omega, &BTreeSet::new())?.0)
}

/// The Cholesky lower factor of Omega's *reduced* principal submatrix over the non-held-zero
/// indices, plus that index list itself (issue #199) — the single factorization
/// `omega_inverse_and_logdet` and `omega_reduced_solve` both build on, so every consumer computes
/// `Omega^-1` (however it's used downstream) from the *same* factor rather than independently
/// re-deriving it. Passing an empty `held_zero` reduces to `cholesky(omega)` over every index.
fn omega_reduced_cholesky(
    omega: &[Vec<f64>],
    held_zero: &BTreeSet<usize>,
) -> Result<(Vec<Vec<f64>>, Vec<usize>)> {
    let free: Vec<usize> = (0..omega.len())
        .filter(|i| !held_zero.contains(i))
        .collect();
    let reduced: Vec<Vec<f64>> = free
        .iter()
        .map(|&i| free.iter().map(|&j| omega[i][j]).collect())
        .collect();
    Ok((cholesky(&reduced)?, free))
}

/// Solves `Omega @ x = rhs` for the non-held-zero dimensions only, scattered back to the full
/// length with an exact `0.0` at every held-zero position (issue #199) — a direct triangular
/// solve via `solve_cholesky` against the *reduced* right-hand side, not a matrix-vector product
/// against a separately-computed `Omega^-1`. This distinction is load-bearing, not stylistic: the
/// two are mathematically identical but **not bit-identical** (different floating-point operation
/// order), and an adversarial/chaotic optimizer trajectory can and does diverge under that
/// difference (`joint_simultaneous`'s own per-subject-safeguard stress test caught this during
/// development). Passing an empty `held_zero` reproduces `solve_cholesky(&cholesky(omega)?, rhs)`
/// bit-for-bit — every consumer switching to this function is a provable no-op on every model
/// without a held-zero group.
fn omega_reduced_solve(
    lower: &[Vec<f64>],
    free: &[usize],
    n: usize,
    rhs: &[f64],
) -> Result<Vec<f64>> {
    let reduced_rhs: Vec<f64> = free.iter().map(|&i| rhs[i]).collect();
    let solved = solve_cholesky(lower, &reduced_rhs)?;
    let mut full = vec![0.0; n];
    for (position, &i) in free.iter().enumerate() {
        full[i] = solved[position];
    }
    Ok(full)
}

/// `Omega^-1` (scattered to the full `d`x`d` shape, with any `held_zero` row/column set to exactly
/// `0.0` rather than inverted) and Omega's log-determinant (summed only over the non-held-zero
/// reduced dimension), built column-by-column via `omega_reduced_solve` against each standard
/// basis vector — exactly how the pre-#199 code built the (then always-full) inverse, so this is
/// bit-identical to it whenever `held_zero` is empty (issue #199). A literal zero row/column in
/// `omega` makes `cholesky(omega)` fail outright, so held-zero dimensions must never reach it —
/// they contribute deterministically instead (see `crate::iov_lumped`'s masking, generalized for
/// this case). Used where the full matrix (not just one right-hand side) is genuinely needed — the
/// per-subject Hessian's Omega block; a single right-hand side (the eta-prior gradient/quadratic
/// form) should use `omega_reduced_solve` directly instead, for the bit-identity reason its own
/// doc comment explains.
fn omega_inverse_and_logdet(
    omega: &[Vec<f64>],
    held_zero: &BTreeSet<usize>,
) -> Result<(Vec<Vec<f64>>, f64)> {
    let (lower, free) = omega_reduced_cholesky(omega, held_zero)?;
    omega_inverse_and_logdet_from_reduced_factor(&lower, &free, omega.len())
}

/// [`omega_inverse_and_logdet`] from the factor of the non-held-zero block and its indices
/// (a plan's own: `ExecutableModelPlan::omega_reduced_lower`).
fn omega_inverse_and_logdet_from_reduced_factor(
    lower: &[Vec<f64>],
    free: &[usize],
    n: usize,
) -> Result<(Vec<Vec<f64>>, f64)> {
    let logdet = logdet_from_cholesky(lower);
    let mut inverse = vec![vec![0.0; n]; n];
    for &a in free {
        let mut basis = vec![0.0; n];
        basis[a] = 1.0;
        let column = omega_reduced_solve(lower, free, n, &basis)?;
        for (i, value) in column.into_iter().enumerate() {
            inverse[i][a] = value;
        }
    }
    Ok((inverse, logdet))
}

/// Closed-form gradient of the eta-prior term `eta_prior_nll` with respect to Omega's
/// *natural-scale independent lower triangle* entries (row-major `(a,b)`, `a >= b` — the ordering
/// `SpdPoint::natural_lower_triangle_and_coordinate_jacobian` (`mantra-manifolds`) uses, reused
/// rather than re-derived by callers composing this with that Jacobian), plus the eta-Omega cross
/// Hessian `d^2(eta_prior_nll)/d(eta_k)d(Omega_ab)`. The eta prior never touches the ODE kernel, so
/// this is pure closed-form matrix calculus from `Omega^-1` — no AD needed.
#[allow(clippy::needless_range_loop)]
pub fn eta_prior_omega_natural_derivatives(
    eta: &[f64],
    omega: &[Vec<f64>],
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let d = eta.len();
    let inverse = omega_inverse(omega)?;
    let u: Vec<f64> = (0..d)
        .map(|k| (0..d).map(|m| inverse[k][m] * eta[m]).sum())
        .collect();
    let mut gradient = Vec::with_capacity(d * (d + 1) / 2);
    let mut cross = Vec::with_capacity(d * (d + 1) / 2);
    for a in 0..d {
        for b in 0..=a {
            if a == b {
                gradient.push(-0.5 * u[a] * u[a] + 0.5 * inverse[a][a]);
                cross.push((0..d).map(|k| -inverse[k][a] * u[a]).collect());
            } else {
                gradient.push(-u[a] * u[b] + inverse[a][b]);
                cross.push(
                    (0..d)
                        .map(|k| -inverse[k][a] * u[b] - inverse[k][b] * u[a])
                        .collect(),
                );
            }
        }
    }
    Ok((gradient, cross))
}

/// Closed-form Hessian of the eta-prior term with respect to *two* Omega natural-scale
/// independent lower-triangle entries (same row order as `eta_prior_omega_natural_derivatives`'s
/// gradient), completing the natural-scale Omega block `eta_prior_omega_natural_derivatives`
/// leaves out. Built from the unconstrained (asymmetric-matrix) second derivative
/// `d²f/dOmega[i][j]dOmega[k][l]`, summed over the (1, 2, or 4) unconstrained index combinations
/// each pair of independent symmetric parameters corresponds to — the same
/// "sum over the ways the parameter appears" pattern `eta_prior_omega_natural_derivatives`'s own
/// gradient formula already uses for off-diagonal entries.
pub fn eta_prior_omega_natural_hessian(eta: &[f64], omega: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let d = eta.len();
    let inverse = omega_inverse(omega)?;
    let u: Vec<f64> = (0..d)
        .map(|k| (0..d).map(|m| inverse[k][m] * eta[m]).sum())
        .collect();
    let unconstrained = |i: usize, j: usize, k: usize, l: usize| -> f64 {
        0.5 * u[l] * (inverse[i][k] * u[j] + inverse[j][k] * u[i])
            - 0.5 * inverse[i][k] * inverse[l][j]
    };
    let mut rows = Vec::new();
    for a in 0..d {
        for b in 0..=a {
            rows.push((a, b));
        }
    }
    let n = rows.len();
    let mut hessian = vec![vec![0.0; n]; n];
    for (row_c, &(a, b)) in rows.iter().enumerate() {
        let s_ab: Vec<(usize, usize)> = if a == b {
            vec![(a, b)]
        } else {
            vec![(a, b), (b, a)]
        };
        for (row_e, &(c, dd)) in rows.iter().enumerate() {
            let s_cd: Vec<(usize, usize)> = if c == dd {
                vec![(c, dd)]
            } else {
                vec![(c, dd), (dd, c)]
            };
            let mut total = 0.0;
            for &(i, j) in &s_ab {
                for &(k, l) in &s_cd {
                    total += unconstrained(i, j, k, l);
                }
            }
            hessian[row_c][row_e] = total;
        }
    }
    Ok(hessian)
}

/// `d(Omega^-1[k][l])/d(omega_natural[a][b])` for every entry `(k,l)` and each independent
/// natural-scale lower-triangle direction `(a,b)`, `a >= b` (same row order as
/// `eta_prior_omega_natural_derivatives`'s gradient) — the standard matrix-inverse derivative
/// identity `d(M^-1) = -M^-1 dM M^-1`, summed over the (1 or 2) unconstrained index combinations
/// each independent symmetric parameter maps to, the same "sum over the ways the parameter
/// appears" pattern `eta_prior_omega_natural_hessian` already uses. Needed because `H_i`'s
/// eta-eta block is exactly `(data Hessian) + Omega^-1` — the eta-prior's Hessian in eta is
/// `Omega^-1` itself, independent of eta — so this is exactly `d(H_i)/d(omega)`'s closed-form
/// piece, chained by the caller through `SpdPoint`'s log-Cholesky chart Jacobian (issue #27).
#[allow(clippy::needless_range_loop)]
pub fn omega_inverse_natural_derivatives(omega: &[Vec<f64>]) -> Result<Vec<Vec<Vec<f64>>>> {
    let d = omega.len();
    let inverse = omega_inverse(omega)?;
    let mut rows = Vec::new();
    for a in 0..d {
        for b in 0..=a {
            rows.push((a, b));
        }
    }
    let unconstrained =
        |k: usize, l: usize, i: usize, j: usize| -> f64 { -inverse[k][i] * inverse[j][l] };
    let mut result = Vec::with_capacity(rows.len());
    for &(a, b) in &rows {
        let s_ab: Vec<(usize, usize)> = if a == b {
            vec![(a, b)]
        } else {
            vec![(a, b), (b, a)]
        };
        let mut derivative = vec![vec![0.0; d]; d];
        for k in 0..d {
            for l in 0..d {
                derivative[k][l] = s_ab.iter().map(|&(i, j)| unconstrained(k, l, i, j)).sum();
            }
        }
        result.push(derivative);
    }
    Ok(result)
}

/// `d²(Omega^-1[m][n])/d(omega_natural[a][b])/d(omega_natural[c][e])` for every entry `(m,n)` and
/// every pair of independent natural-scale lower-triangle directions (same row order as
/// `omega_inverse_natural_derivatives`) — the second-order extension of the same matrix-inverse
/// identity, `d²(M^-1[m][n])/dM_ij/dM_kl = M^-1[m][k]M^-1[l][i]M^-1[j][n] +
/// M^-1[m][i]M^-1[j][k]M^-1[l][n]` (obtained by differentiating `d(M^-1) = -M^-1 dM M^-1` once
/// more), summed over unconstrained index combinations exactly as
/// `eta_prior_omega_natural_hessian`/`omega_inverse_natural_derivatives` already do. Needed for
/// the direct (non-implicit) `theta_omega`-`theta_omega` second derivative of `H_i` — the one
/// piece of the Laplace log-determinant's exact curvature that's closed-form rather than a
/// genuine fourth-order `Q_i` derivative (issue #27; see `docs/architecture.md`).
#[allow(clippy::needless_range_loop)]
pub fn omega_inverse_natural_second_derivatives(
    omega: &[Vec<f64>],
) -> Result<Vec<Vec<Vec<Vec<f64>>>>> {
    let d = omega.len();
    let inverse = omega_inverse(omega)?;
    let mut rows = Vec::new();
    for a in 0..d {
        for b in 0..=a {
            rows.push((a, b));
        }
    }
    let unconstrained = |m: usize, n: usize, i: usize, j: usize, k: usize, l: usize| -> f64 {
        inverse[m][k] * inverse[l][i] * inverse[j][n]
            + inverse[m][i] * inverse[j][k] * inverse[l][n]
    };
    let n_rows = rows.len();
    let mut result = vec![vec![vec![vec![0.0; d]; d]; n_rows]; n_rows];
    for (row_c, &(a, b)) in rows.iter().enumerate() {
        let s_ab: Vec<(usize, usize)> = if a == b {
            vec![(a, b)]
        } else {
            vec![(a, b), (b, a)]
        };
        for (row_e, &(c, e)) in rows.iter().enumerate() {
            let s_ce: Vec<(usize, usize)> = if c == e {
                vec![(c, e)]
            } else {
                vec![(c, e), (e, c)]
            };
            for m in 0..d {
                for n in 0..d {
                    let mut total = 0.0;
                    for &(i, j) in &s_ab {
                        for &(k, l) in &s_ce {
                            total += unconstrained(m, n, i, j, k, l);
                        }
                    }
                    result[row_c][row_e][m][n] = total;
                }
            }
        }
    }
    Ok(result)
}

/// The joint `[fixed; residual; eta]` coordinate each axis of a structural sensitivity lands on
/// (issue #97, stage 2): the `p` fixed axes and the `q` eta axes as usual, with one shadow axis per
/// `sigma`-leaf read folded onto the residual coordinate it shadows. The fold is a plain sum
/// because a shadow is seeded through the same chart as the coordinate it shadows.
fn structural_coordinates(p: usize, r: usize, q: usize, shadow_residuals: &[usize]) -> Vec<usize> {
    (0..p)
        .chain(shadow_residuals.iter().map(|&a| p + a))
        .chain((0..q).map(|k| p + r + k))
        .collect()
}

fn reject_hidden_markov_with_structural_sigma(
    model: &ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    if model
        .endpoints
        .iter()
        .any(|endpoint| hidden_markov::is_hidden_markov(&endpoint.residual))
    {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support a sigma leaf in an individual-parameter or component \
expression together with a hidden_markov_likelihood endpoint (issue #97): the forward-algorithm \
chain rule does not carry the sigma coordinate"
        )));
    }
    Ok(())
}

/// Exact gradient and Hessian of the per-subject conditional-mode objective (`conditional_nll`)
/// with respect to the joint `[fixed_log; residual_log; eta]` coordinate — the population-level
/// (issue #25) closure's core, extending `conditional_nll_gradient_hessian` (eta-only) up the
/// stack. Reuses, rather than re-derives:
/// - `simulate_subject_with_joint_second_order_sensitivities`'s exact structural (fixed/eta)
///   prediction sensitivities,
/// - `likelihood_derivatives`'s closed-form joint `(pred, sigma)` NLL derivatives for the
///   residual-parameter blocks (sigma doesn't flow through the ODE, so no chain through the
///   structural sensitivities is needed there — only through `d(pred)/d(fixed, eta)` for the
///   fixed/eta-residual cross blocks),
/// - the same `Omega^-1` prior machinery `conditional_nll_gradient_hessian` uses, restricted to
///   the eta-eta block (Omega itself isn't part of this coordinate — its cross-derivatives are
///   `eta_prior_omega_natural_derivatives`'s job, composed by the caller with the Omega chart
///   Jacobian).
///
/// The eta-eta block of the returned Hessian is algebraically identical to
/// `conditional_nll_gradient_hessian`'s `H_i` (same formula, same inputs) — checked by
/// `joint_hessian_eta_eta_block_matches_conditional_nll_gradient_hessian`.
#[allow(clippy::needless_range_loop)]
pub fn conditional_nll_joint_gradient_hessian(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    if sde_kalman::applies(model) {
        let observation = sde_kalman::joint_gradient_hessian(model, subject, eta)?;
        return add_eta_prior_to_joint(model, eta, observation);
    }
    let joint = SecondOrderJoint::new(model)?;
    let sensitivities = simulate_subject_with_joint_second_order_sensitivities(
        joint.structural_model(),
        subject,
        eta,
        generic_ode_solver,
    )?;
    joint.compose(eta, &sensitivities).or_else(|error| {
        // Issue #357: a prediction below `f64`'s range, read by a logarithm.
        log_space::joint_rerun(
            model,
            joint.structural_model(),
            subject,
            eta,
            &sensitivities,
            generic_ode_solver,
            error,
            |rows| joint.compose(eta, rows),
        )
    })
}

/// [`conditional_nll_joint_gradient_hessian`] without the eta prior: the observation term's
/// value, joint gradient and joint Hessian alone (issue #280). [`add_eta_prior_to_joint`] applied
/// to this is that function's result bit for bit; a caller that needs the prior in another basis
/// of the random effects (one in which `Omega` is the identity, so that no `Omega^-1` is formed
/// when `Omega` is nearly singular) adds it there instead.
pub fn observation_nll_joint_gradient_hessian(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    if sde_kalman::applies(model) {
        return sde_kalman::joint_gradient_hessian(model, subject, eta);
    }
    let joint = SecondOrderJoint::new(model)?;
    let sensitivities = simulate_subject_with_joint_second_order_sensitivities(
        joint.structural_model(),
        subject,
        eta,
        generic_ode_solver,
    )?;
    joint
        .compose_observation_term(eta, &sensitivities)
        .or_else(|error| {
            // Issue #357: a prediction below `f64`'s range, read by a logarithm.
            log_space::joint_rerun(
                model,
                joint.structural_model(),
                subject,
                eta,
                &sensitivities,
                generic_ode_solver,
                error,
                |rows| joint.compose_observation_term(eta, rows),
            )
        })
}

/// Adds the eta prior `0.5 eta' Omega^-1 eta + 0.5 ln det Omega + q/2 ln 2 pi` to an observation
/// term over `[fixed_log; residual_log; eta]`: its value, `Omega^-1 eta` on the eta gradient and
/// `Omega^-1` on the eta-eta Hessian block. The one place the joint second-order derivative gets
/// its prior, so a caller composing the two parts itself reproduces
/// [`conditional_nll_joint_gradient_hessian`] exactly.
pub fn add_eta_prior_to_joint(
    model: &ExecutableModelPlan,
    eta: &[f64],
    (observation_nll, mut gradient, mut hessian): (f64, Vec<f64>, Vec<Vec<f64>>),
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_count();
    let q = eta.len();
    let omega_lower = model.omega_lower()?;
    let omega_inv_eta = solve_cholesky(omega_lower, eta)?;
    let quad = eta
        .iter()
        .zip(&omega_inv_eta)
        .map(|(a, b)| a * b)
        .sum::<f64>();
    let logdet = logdet_from_cholesky(omega_lower);
    let prior_nll =
        0.5 * quad + 0.5 * logdet + 0.5 * q as f64 * math::ln(2.0 * std::f64::consts::PI);
    let total_nll = observation_nll + prior_nll;

    for (k, o) in omega_inv_eta.into_iter().enumerate() {
        gradient[p + r + k] += o;
    }
    for a in 0..q {
        let mut basis = vec![0.0; q];
        basis[a] = 1.0;
        let column = solve_cholesky(omega_lower, &basis)?;
        for (b, value) in column.into_iter().enumerate() {
            hessian[p + r + b][p + r + a] += value;
        }
    }
    Ok((total_nll, gradient, hessian))
}

/// A plan a joint second-order conditional derivative is taken on: checked, and with the plan
/// its kernel pass runs on. The derivative is [`Self::compose`] of that pass, so a caller that
/// takes the pass some other way (several random effects of one subject in one lane pass,
/// `lane_passes`) composes with the source the per-subject function composes with.
pub(crate) struct SecondOrderJoint<'a> {
    model: &'a ExecutableModelPlan,
    /// Issue #97 stage 2: a `sigma` leaf in an individual-parameter/component expression makes the
    /// structural prediction a function of a residual coordinate, which the `[fixed; eta]` kernel
    /// seeds cannot express. The kernel runs on a plan with one shadow coordinate per such read
    /// and the composition folds each shadow axis onto the residual coordinate it shadows (an
    /// identity map when nothing is read).
    shadow: Option<mantra_model::StructuralSigmaCoordinates>,
}

impl<'a> SecondOrderJoint<'a> {
    pub(crate) fn new(model: &'a ExecutableModelPlan) -> Result<Self> {
        let joint = Self::for_passes(model)?;
        telemetry::record_conditional_nll_call(telemetry::ConditionalOrder::Joint);
        Ok(joint)
    }

    /// [`Self::new`] for a composition that serves many passes (issue #425): the same refusals,
    /// and no pass counted, since each pass taken through it counts itself.
    pub(crate) fn for_passes(model: &'a ExecutableModelPlan) -> Result<Self> {
        const NAME: &str = "conditional_nll_joint_gradient_hessian";
        reject_occasion_level_random_effects(model, NAME)?;
        reject_unfolded_omega_reads(model, NAME)?;
        reject_group_level_random_effects(model, NAME)?;
        reject_non_subject_residual_effect_bindings(model, NAME)?;
        let shadow = model.with_structural_sigma_coordinates();
        if shadow.is_some() {
            reject_hidden_markov_with_structural_sigma(model, NAME)?;
        }
        Ok(Self { model, shadow })
    }

    /// The plan the kernel pass runs on: the model, or its shadow where a residual parameter is
    /// read structurally.
    pub(crate) fn structural_model(&self) -> &ExecutableModelPlan {
        self.shadow.as_ref().map_or(self.model, |s| &s.plan)
    }

    /// `(nll, gradient, Hessian)` from the kernel pass of [`Self::structural_model`] at `eta`.
    #[allow(clippy::needless_range_loop, clippy::type_complexity)]
    pub(crate) fn compose(
        &self,
        eta: &[f64],
        sensitivities: &[PredictionJointSecondOrderSensitivity],
    ) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
        add_eta_prior_to_joint(
            self.model,
            eta,
            self.compose_observation_term(eta, sensitivities)?,
        )
    }

    /// [`Self::compose`] before the eta prior is added.
    pub(crate) fn compose_observation_term(
        &self,
        eta: &[f64],
        sensitivities: &[PredictionJointSecondOrderSensitivity],
    ) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
        let mut score = self.begin(eta);
        for sensitivity in sensitivities {
            score.add(
                &sensitivity.prediction,
                &sensitivity.gradient,
                &sensitivity.hessian,
                sensitivity.binary_units,
            )?;
        }
        // A hidden chain's forward marginal is taken over every row; a plan with no chain reads
        // none of them.
        let rows: Vec<hidden_markov::JointRow<'_>> = if hidden_markov::has_units(self.model) {
            sensitivities
                .iter()
                .map(|s| hidden_markov::JointRow {
                    prediction: &s.prediction,
                    gradient: &s.gradient,
                    hessian: std::borrow::Cow::Owned(mantra_model::FlatSquare::from_rows(
                        &s.hessian,
                    )),
                })
                .collect()
        } else {
            Vec::new()
        };
        score.finish(&rows)
    }

    /// A composition with no row added: [`Self::compose_observation_term`] taken a row at a
    /// time, for a pass that scores each read-out as it is made and keeps no rows (issue #425).
    pub(crate) fn begin<'f>(&'f self, eta: &'f [f64]) -> SecondOrderScore<'f, 'a> {
        let coords = structural_coordinates(
            self.model.fixed_parameter_ids.len(),
            self.model.residual_parameter_count(),
            eta.len(),
            self.shadow
                .as_ref()
                .map_or(&[][..], |s| &s.residual_indices),
        );
        self.begin_over(eta, coords)
    }

    /// [`Self::begin`] for rows whose sensitivities are over the coordinates `coords` of the
    /// joint `[fixed_log; residual_log; eta]` alone, in that order (issue #480).
    pub(crate) fn begin_over<'f>(
        &'f self,
        eta: &'f [f64],
        coords: Vec<usize>,
    ) -> SecondOrderScore<'f, 'a> {
        let model = self.model;
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_count();
        let q = eta.len();
        let n = p + r + q;
        // Residual parameters, like fixed effects, are carried in log-positive coordinates
        // (`residual_log_coordinates`); `likelihood_derivatives`'s joint functions differentiate
        // w.r.t. the *natural-scale* sigma directly, so each residual coordinate's own first- and
        // second-order chart multipliers (`residual_chart_derivatives`: `sigma`, `sigma` on the
        // log chart, the identity `mantra_manifolds::log_positive_coordinate_jacobian` names, and
        // the logit/identity/shifted-log values for `bounded`/`real`/`greater_than` residuals)
        // must be applied here: the same pattern `joint_second_order_individual_values` already
        // applies to fixed effects at the AD-seeding step, just applied post hoc since residual
        // parameters never flow through the AD kernel.
        let chart = model.residual_chart_derivatives();
        let mut endpoints: Vec<Option<FirstOrderEndpoint<'a>>> = Vec::new();
        endpoints.resize_with(model.endpoints.len(), || None);
        SecondOrderScore {
            model,
            eta,
            p,
            r,
            q,
            chart,
            coords,
            endpoints,
            observation_nll: 0.0,
            gradient: vec![0.0; n],
            hessian: vec![vec![0.0; n]; n],
        }
    }
}

/// The running observation term, joint gradient and joint Hessian of one subject's rows; see
/// [`SecondOrderJoint::begin`]. Rows are added in the kernel pass's order.
pub(crate) struct SecondOrderScore<'f, 'a> {
    model: &'a ExecutableModelPlan,
    eta: &'f [f64],
    p: usize,
    r: usize,
    q: usize,
    chart: Vec<(f64, f64, f64, f64)>,
    coords: Vec<usize>,
    endpoints: Vec<Option<FirstOrderEndpoint<'a>>>,
    observation_nll: f64,
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
}

impl SecondOrderScore<'_, '_> {
    /// Adds one row: a prediction, its gradient and its Hessian rows in the joint
    /// `[fixed_log; eta]` coordinate, and the binary units a log-space rerun holds them in.
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn add(
        &mut self,
        prediction: &Prediction,
        row_gradient: &[f64],
        row_hessian: &[Vec<f64>],
        binary_units: Option<(i64, f64)>,
    ) -> Result<()> {
        let Self {
            model,
            eta,
            p,
            r,
            chart,
            coords,
            endpoints,
            observation_nll,
            gradient,
            hessian,
            ..
        } = self;
        let (model, eta, p, r) = (*model, *eta, *p, *r);
        let chart: &[(f64, f64, f64, f64)] = chart;
        let coords: &[usize] = coords;
        let endpoint_idx = prediction.endpoint;
        let endpoint = &model.endpoints[endpoint_idx];
        if hidden_markov::is_hidden_markov(&endpoint.residual) {
            return Ok(());
        }
        // Issue #81 axis 3 phase 4a: this endpoint's residual at `eta` and its Subject-level
        // residual-effect bindings, resolved on the endpoint's first record (issue #341).
        let resolved = match &mut endpoints[endpoint_idx] {
            Some(resolved) => resolved,
            slot => slot.insert(FirstOrderEndpoint::resolve(model, endpoint_idx, eta)?),
        };
        let residual: &ResidualError = resolved.residual.as_ref();
        let bindings: &[&CompiledResidualEffectBinding] = &resolved.bindings;
        let mult: &[f64] = &resolved.mult;
        if state_likelihood::reads_state(prediction) {
            // The likelihood reads the state too (issue #197).
            if !bindings.is_empty() {
                return Err(state_and_binding_refusal());
            }
            let placement = state_likelihood::JointPlacement {
                coords,
                p,
                residual_start: endpoint.residual_range.start,
                r_local: endpoint.residual_range.len(),
                charts: chart,
            };
            if let Some(record_nll) = placement.add_second_order(
                model,
                prediction,
                residual,
                row_gradient,
                row_hessian,
                gradient,
                hessian,
            )? {
                *observation_nll += record_nll;
            }
            return Ok(());
        }
        // A log-space rerun's record (issue #357) is scored at its binary units, in which its
        // sensitivities already are; every other record as before.
        let derivatives = match binary_units {
            Some(units) => log_space::record_nll_joint_derivatives_in_binary_units(
                prediction, residual, units,
            )?,
            None => record_nll_joint_derivatives(prediction, residual)?,
        };
        let Some((record_nll, local_gradient, local_hessian, scale)) = derivatives else {
            return Ok(());
        };
        *observation_nll += record_nll;
        // The sensitivities in the units the record's derivatives are held in (issue #356).
        let structural_gradient = in_record_units(row_gradient, scale);
        let structural_hessian = rows_in_record_units(row_hessian, scale);
        for i in 0..coords.len() {
            for j in 0..coords.len() {
                hessian[coords[i]][coords[j]] += local_hessian[0][0]
                    * (structural_gradient[i] * structural_gradient[j])
                    + local_gradient[0] * structural_hessian[i][j];
            }
        }
        // `local_*` index this endpoint's own residual parameters; `a`/`b` are the plan-wide
        // residual coordinates (endpoints own disjoint, ordered slices of them). `mult[la]`
        // chains a bound scale's own resolved value (already baked into `residual`/`local_*`
        // above) back to its *base* coordinate: `d(sigma_eff)/d(sigma_base) = exp(effect)` at
        // fixed `effect`, a genuine constant (no extra second-order term of its own, unlike the
        // log chart's own `chart[a].1`).
        let residual_start = endpoint.residual_range.start;
        let r_local = endpoint.residual_range.len();
        add_record_joint_gradient(
            gradient,
            &RecordGradientTerms {
                coords,
                structural_gradient: &structural_gradient,
                local_gradient: &local_gradient,
                p,
                r,
                residual_start,
                mult,
                chart,
                bindings,
                residual,
            },
        );
        for la in 0..r_local {
            let a = residual_start + la;
            for i in 0..coords.len() {
                let cross =
                    local_hessian[0][1 + la] * mult[la] * chart[a].0 * structural_gradient[i];
                hessian[coords[i]][p + a] += cross;
                hessian[p + a][coords[i]] += cross;
            }
        }
        residual_term::add_residual_curvature(
            hessian,
            p,
            residual_start,
            &local_gradient,
            &local_hessian,
            mult,
            chart,
        );
        // Issue #81 axis 3 phase 4a: each Subject-level binding's own bound `eta` coordinate is a
        // further, direct argument of `sigma_eff = sigma_base * exp(effect)`, independent of the
        // `pred`/`sigma_base` chain above.
        for binding in bindings {
            let la0 = binding.scale_index;
            let s = residual.scale_value(la0);
            let target = p + r + binding.effect_index;
            hessian[target][target] +=
                local_hessian[1 + la0][1 + la0] * s * s + local_gradient[1 + la0] * s;
            for i in 0..coords.len() {
                let cross = local_hessian[0][1 + la0] * s * structural_gradient[i];
                hessian[coords[i]][target] += cross;
                hessian[target][coords[i]] += cross;
            }
            // Cross with every one of this endpoint's own residual coordinates, not only the
            // bound one: `nll` depends jointly on all of the endpoint's residual parameters, so a
            // heteroscedastic kernel's own residual/residual curvature (e.g. `combined_normal`'s
            // `sigma_add`/`sigma_prop` cross term) propagates into this binding's eta coordinate
            // too, chained through `mult[la]`/the log chart exactly like the residual/residual
            // block above. At `la == la0` this also picks up the second-order composition term
            // from `sigma_la0_eff` depending on *both* `x_la0` and `effect` at once (absent for
            // `la != la0`, where the two arguments are independent).
            for la in 0..r_local {
                let a = residual_start + la;
                let mut cross = local_hessian[1 + la][1 + la0] * chart[a].0 * mult[la] * s;
                if la == la0 {
                    cross += local_gradient[1 + la0] * chart[a].0 * mult[la0];
                }
                hessian[p + a][target] += cross;
                hessian[target][p + a] += cross;
            }
        }
        for (ta, binding_a) in bindings.iter().enumerate() {
            for binding_b in bindings.iter().skip(ta + 1) {
                let (la_a, la_b) = (binding_a.scale_index, binding_b.scale_index);
                let (s_a, s_b) = (residual.scale_value(la_a), residual.scale_value(la_b));
                let cross = local_hessian[1 + la_a][1 + la_b] * s_a * s_b;
                let (target_a, target_b) = (
                    p + r + binding_a.effect_index,
                    p + r + binding_b.effect_index,
                );
                hessian[target_a][target_b] += cross;
                hessian[target_b][target_a] += cross;
            }
        }
        Ok(())
    }

    /// The composition of the rows added, with the hidden chains' forward marginal over `rows`:
    /// every row of the pass where the plan has a chain, none otherwise.
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn finish(
        self,
        rows: &[hidden_markov::JointRow<'_>],
    ) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
        let Self {
            model,
            p,
            r,
            q,
            mut observation_nll,
            mut gradient,
            mut hessian,
            ..
        } = self;
        let n = p + r + q;
        let (chain_nll, chain_gradient, chain_hessian) =
            hidden_markov::joint_second_order(model, rows, p, r, q)?;
        observation_nll += chain_nll;
        for i in 0..n {
            gradient[i] += chain_gradient[i];
            for j in 0..n {
                hessian[i][j] += chain_hessian[i][j];
            }
        }
        // A residual relation's dependent slot (issue #98) folds onto its source and auxiliary.
        model
            .residual_fold()
            .fold_gradient_hessian(&mut gradient, &mut hessian, p);
        Ok((observation_nll, gradient, hessian))
    }
}

/// One record's first-order terms of the joint `[fixed_log; residual_log; eta]` gradient: its
/// structural prediction chain (`d nll / d pred` times the prediction's coordinate gradient), the
/// endpoint's residual-parameter chain (`mult` carries a bound scale's `exp(effect)`; `chart` the
/// log-chart multiplier) and each Subject-level residual-effect binding's own `eta` coordinate.
/// Shared by `conditional_nll_joint_gradient_hessian` and `conditional_nll_joint_gradient`, so the
/// two cannot disagree on the first-order chain rule.
struct RecordGradientTerms<'a> {
    coords: &'a [usize],
    structural_gradient: &'a [f64],
    local_gradient: &'a [f64],
    p: usize,
    r: usize,
    residual_start: usize,
    mult: &'a [f64],
    chart: &'a [(f64, f64, f64, f64)],
    bindings: &'a [&'a CompiledResidualEffectBinding],
    residual: &'a ResidualError,
}

fn add_record_joint_gradient(gradient: &mut [f64], terms: &RecordGradientTerms<'_>) {
    let RecordGradientTerms {
        coords,
        structural_gradient,
        local_gradient,
        p,
        r,
        residual_start,
        mult,
        chart,
        bindings,
        residual,
    } = *terms;
    for (i, &slot) in coords.iter().enumerate() {
        gradient[slot] += local_gradient[0] * structural_gradient[i];
    }
    for (la, &m) in mult.iter().enumerate() {
        let a = residual_start + la;
        gradient[p + a] += local_gradient[1 + la] * m * chart[a].0;
    }
    for binding in bindings {
        let la0 = binding.scale_index;
        let s = residual.scale_value(la0);
        gradient[p + r + binding.effect_index] += local_gradient[1 + la0] * s;
    }
}

/// Exact gradient of the per-subject conditional-mode objective in the joint
/// `[fixed_log; residual_log; eta]` coordinate: the first-order sibling of
/// [`conditional_nll_joint_gradient_hessian`], whose gradient it reproduces. It differentiates the
/// structural prediction once instead of twice (`simulate_subject_with_sensitivities`, the
/// first-order kernels every component kind already has, including `generic_ode`'s native
/// sensitivities), and scores each record with the same `record_nll_joint_derivatives` (a
/// two-variable `(pred, sigma)` jet; only its gradient is read) and the same
/// [`add_record_joint_gradient`] chain.
///
/// The adaptive Gauss-Hermite gradient reads only `Q`, `Q_eta` and `Q_theta` at an off-mode node
/// (issue #252), so it calls this rather than paying for the second-order block there.
pub fn conditional_nll_joint_gradient(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>)> {
    let (observation_nll_val, mut gradient) =
        observation_nll_joint_gradient(model, subject, eta, generic_ode_solver)?;
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_count();
    let q = eta.len();
    let omega_lower = model.omega_lower()?;
    let omega_inv_eta = solve_cholesky(omega_lower, eta)?;
    let quad = eta
        .iter()
        .zip(&omega_inv_eta)
        .map(|(a, b)| a * b)
        .sum::<f64>();
    let logdet = logdet_from_cholesky(omega_lower);
    let prior_nll =
        0.5 * quad + 0.5 * logdet + 0.5 * q as f64 * math::ln(2.0 * std::f64::consts::PI);
    for (k, o) in omega_inv_eta.into_iter().enumerate() {
        gradient[p + r + k] += o;
    }
    Ok((observation_nll_val + prior_nll, gradient))
}

/// The observation term of [`conditional_nll_joint_gradient`]: its value and gradient over
/// `[fixed_log; residual_log; eta]` with no eta prior, which the caller adds in the basis it
/// works in (issue #280), as [`observation_nll_joint_gradient_hessian`] is for the second-order
/// carrier.
#[allow(clippy::needless_range_loop)]
pub fn observation_nll_joint_gradient(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>)> {
    if sde_kalman::applies(model) {
        return sde_kalman::joint_gradient(model, subject, eta);
    }
    let frame = FirstOrderFrame::new(model, eta.len())?;
    frame.pass_and_score(subject, eta, generic_ode_solver)
}

/// What [`observation_nll_joint_gradient`] holds around a subject's kernel pass: the plan's
/// refusals, made before the pass, the plan the pass runs on and the coordinates its gradient
/// is placed in, and the scoring of its rows, which is where the per-subject function and a
/// batch of passes taken in lanes ([`lane_passes::observation_nll_joint_gradients`], issue #362)
/// meet. A row is scored by the same source whichever pass computed it.
pub(crate) struct FirstOrderFrame<'a> {
    model: &'a ExecutableModelPlan,
    shadow: Option<mantra_model::StructuralSigmaCoordinates>,
    p: usize,
    r: usize,
    q: usize,
    chart: Vec<(f64, f64, f64, f64)>,
    coords: Vec<usize>,
}

impl<'a> FirstOrderFrame<'a> {
    /// The frame of a pass of `model` at random effects of dimension `q`, or the refusal the
    /// per-subject function makes before its kernel pass.
    pub(crate) fn new(model: &'a ExecutableModelPlan, q: usize) -> Result<Self> {
        let frame = Self::for_passes(model, q)?;
        telemetry::record_conditional_nll_call(telemetry::ConditionalOrder::Joint);
        Ok(frame)
    }

    /// [`Self::new`] for a frame that serves many passes (issue #425): the same refusals, and
    /// no pass counted, since each pass taken through the frame counts itself.
    pub(crate) fn for_passes(model: &'a ExecutableModelPlan, q: usize) -> Result<Self> {
        const WHO: &str = "conditional_nll_joint_gradient";
        // Issue #22: a lane pass scores records one by one.
        sde_kalman::refuse(model, "a first-order pass over several subjects (lanes)")?;
        reject_occasion_level_random_effects(model, WHO)?;
        reject_unfolded_omega_reads(model, WHO)?;
        reject_group_level_random_effects(model, WHO)?;
        reject_non_subject_residual_effect_bindings(model, WHO)?;
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_count();
        let chart = model.residual_chart_derivatives();
        let shadow = model.with_structural_sigma_coordinates();
        let coords = structural_coordinates(
            p,
            r,
            q,
            shadow.as_ref().map_or(&[][..], |s| &s.residual_indices),
        );
        if shadow.is_some() {
            reject_hidden_markov_with_structural_sigma(model, WHO)?;
        }
        Ok(Self {
            model,
            shadow,
            p,
            r,
            q,
            chart,
            coords,
        })
    }

    /// The plan the kernel pass runs on: the plan, or its copy with the structural sigma
    /// coordinates (issue #97).
    pub(crate) fn kernel_model(&self) -> &ExecutableModelPlan {
        self.shadow.as_ref().map_or(self.model, |s| &s.plan)
    }

    /// The kernel pass of `subject` at `eta` and its [`Self::score`]; a pass that fails at a
    /// prediction below `f64`'s range read by a logarithm is taken again in log space (issue
    /// #357, [`log_space::first_order_rerun`]).
    pub(crate) fn pass_and_score(
        &self,
        subject: &SubjectEvents,
        eta: &[f64],
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<(f64, Vec<f64>)> {
        let sensitivities =
            joint_first_order_sensitivities(self.kernel_model(), subject, eta, generic_ode_solver)?;
        self.score(eta, &sensitivities).or_else(|error| {
            log_space::first_order_rerun(
                self.model,
                subject,
                eta,
                sensitivities.iter().map(|row| &row.prediction),
                generic_ode_solver,
                error,
            )
        })
    }

    /// The observation term and its joint gradient from the kernel pass's rows.
    pub(crate) fn score(
        &self,
        eta: &[f64],
        sensitivities: &[JointFirstOrderRow],
    ) -> Result<(f64, Vec<f64>)> {
        let mut score = self.begin(eta);
        for sensitivity in sensitivities {
            score.add(&sensitivity.prediction, &sensitivity.gradient)?;
        }
        let rows: Vec<(&Prediction, &[f64])> = sensitivities
            .iter()
            .map(|s| (&s.prediction, s.gradient.as_slice()))
            .collect();
        score.finish(&rows)
    }

    /// A score with no row added: [`Self::score`] taken a row at a time, for a pass that scores
    /// each read-out as it is made and keeps no rows (issue #425).
    pub(crate) fn begin<'f>(&'f self, eta: &'f [f64]) -> FirstOrderScore<'f, 'a> {
        let mut endpoints: Vec<Option<FirstOrderEndpoint<'a>>> = Vec::new();
        endpoints.resize_with(self.model.endpoints.len(), || None);
        FirstOrderScore {
            frame: self,
            eta,
            observation_nll: 0.0,
            gradient: vec![0.0; self.p + self.r + self.q],
            endpoints,
        }
    }
}

/// The running observation term and joint gradient of one subject's rows; see
/// [`FirstOrderFrame::begin`]. Rows are added in the kernel pass's order.
pub(crate) struct FirstOrderScore<'f, 'a> {
    frame: &'f FirstOrderFrame<'a>,
    eta: &'f [f64],
    observation_nll: f64,
    gradient: Vec<f64>,
    // An endpoint's residual at `eta` and its subject-level bindings are the same for each of its
    // records: resolved on the endpoint's first record, not on every record (issue #341).
    endpoints: Vec<Option<FirstOrderEndpoint<'a>>>,
}

impl FirstOrderScore<'_, '_> {
    /// Adds one row: a prediction and its gradient in the joint `[fixed_log; eta]` coordinate.
    pub(crate) fn add(&mut self, prediction: &Prediction, row_gradient: &[f64]) -> Result<()> {
        let frame = self.frame;
        let model = frame.model;
        let (p, r) = (frame.p, frame.r);
        let chart = &frame.chart;
        let coords = &frame.coords;
        let endpoint_idx = prediction.endpoint;
        let endpoint = &model.endpoints[endpoint_idx];
        if hidden_markov::is_hidden_markov(&endpoint.residual) {
            return Ok(());
        }
        let resolved = match &mut self.endpoints[endpoint_idx] {
            Some(resolved) => resolved,
            slot => slot.insert(FirstOrderEndpoint::resolve(model, endpoint_idx, self.eta)?),
        };
        let FirstOrderEndpoint {
            residual,
            bindings,
            mult,
        } = &*resolved;
        let residual = residual.as_ref();
        if state_likelihood::reads_state(prediction) {
            // The likelihood reads the state too (issue #197).
            if !bindings.is_empty() {
                return Err(state_and_binding_refusal());
            }
            let placement = state_likelihood::JointPlacement {
                coords,
                p,
                residual_start: endpoint.residual_range.start,
                r_local: endpoint.residual_range.len(),
                charts: chart,
            };
            if let Some(record_nll) = placement.add_first_order(
                model,
                prediction,
                residual,
                row_gradient,
                &mut self.gradient,
            )? {
                self.observation_nll += record_nll;
            }
            return Ok(());
        }
        let Some((record_nll, local_gradient, scale)) =
            record_nll_joint_gradient(prediction, residual)?
        else {
            return Ok(());
        };
        self.observation_nll += record_nll;
        let residual_start = endpoint.residual_range.start;
        add_record_joint_gradient(
            &mut self.gradient,
            &RecordGradientTerms {
                coords,
                structural_gradient: &in_record_units(row_gradient, scale),
                local_gradient: &local_gradient,
                p,
                r,
                residual_start,
                mult,
                chart,
                bindings,
                residual,
            },
        );
        Ok(())
    }

    /// The score of the rows added. `rows` is every row of the pass, which a hidden chain's
    /// forward marginal is taken over; a plan with no chain reads none of them.
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn finish(self, rows: &[(&Prediction, &[f64])]) -> Result<(f64, Vec<f64>)> {
        let Self {
            frame,
            mut observation_nll,
            mut gradient,
            ..
        } = self;
        let (p, r, q) = (frame.p, frame.r, frame.q);
        let (chain_nll, chain_gradient) =
            hidden_markov::joint_first_order(frame.model, rows, p, r, q)?;
        observation_nll += chain_nll;
        for i in 0..p + r + q {
            gradient[i] += chain_gradient[i];
        }
        // A residual relation's dependent slot (issue #98) folds onto its source and auxiliary.
        frame.model.residual_fold().fold_gradient(&mut gradient, p);
        Ok((observation_nll, gradient))
    }
}

/// What [`observation_nll_joint_gradient`] reads of one endpoint for each of its records: its
/// residual at the subject's `eta` (borrowed from the plan where no binding scales it), its
/// subject-level residual-effect bindings and their multipliers `exp(eta)` per residual slot.
struct FirstOrderEndpoint<'a> {
    residual: std::borrow::Cow<'a, ResidualError>,
    bindings: Vec<&'a CompiledResidualEffectBinding>,
    mult: Vec<f64>,
}

impl<'a> FirstOrderEndpoint<'a> {
    fn resolve(model: &'a ExecutableModelPlan, endpoint: usize, eta: &[f64]) -> Result<Self> {
        let bindings: Vec<&CompiledResidualEffectBinding> = model
            .residual_effect_bindings
            .iter()
            .filter(|b| b.endpoint == endpoint && b.level == ResidualEffectLevel::Subject)
            .collect();
        let residual = if model
            .residual_effect_bindings
            .iter()
            .any(|b| b.endpoint == endpoint)
        {
            std::borrow::Cow::Owned(model.resolved_endpoint_residual(endpoint, eta, &[])?)
        } else {
            std::borrow::Cow::Borrowed(model.endpoint_residual(endpoint))
        };
        let mut mult = vec![1.0; model.endpoints[endpoint].residual_range.len()];
        for binding in &bindings {
            mult[binding.scale_index] = math::exp(eta[binding.effect_index]);
        }
        Ok(Self {
            residual,
            bindings,
            mult,
        })
    }
}

/// A prediction with its first-order gradient in the joint `[fixed_log; eta]` coordinate (the
/// layout [`hidden_markov::JointRow`] and the joint second-order sensitivities use).
pub(crate) struct JointFirstOrderRow {
    pub(crate) prediction: Prediction,
    pub(crate) gradient: Vec<f64>,
}

/// First-order joint `[fixed_log; eta]` sensitivities of every prediction, dispatching on the
/// plan as `simulate_subject_with_joint_second_order_sensitivities` does: a plan with
/// `iov_lumped` declarations takes the masked first-order pass, every other plan the kernels' own
/// first-order sensitivities.
pub(crate) fn joint_first_order_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<JointFirstOrderRow>> {
    if !model.iov_lumped.is_empty() {
        return Ok(
            iov_lumped::simulate_subject_with_iov_lumped_joint_first_order_sensitivities(
                model, subject, eta,
            )?
            .into_iter()
            .map(JointFirstOrderRow::from)
            .collect(),
        );
    }
    reject_occasion_level_random_effects(model, "simulate_subject_with_sensitivities")?;
    reject_group_level_random_effects(model, "simulate_subject_with_sensitivities")?;
    reject_non_subject_residual_effect_bindings(model, "simulate_subject_with_sensitivities")?;
    Ok(kernel_dispatch(&model.kernel)
        .simulate_subject_with_joint_gradients_probing(
            model,
            subject,
            eta,
            generic_ode_solver,
            None,
        )?
        .into_iter()
        .map(|(prediction, gradient)| JointFirstOrderRow {
            prediction,
            gradient,
        })
        .collect())
}

impl From<PredictionSensitivity> for JointFirstOrderRow {
    fn from(row: PredictionSensitivity) -> Self {
        Self {
            gradient: row
                .fixed_log_derivatives
                .iter()
                .chain(&row.eta_derivatives)
                .copied()
                .collect(),
            prediction: row.prediction,
        }
    }
}

/// Group-aware sibling of `conditional_nll_joint_gradient_hessian` (issue #81 axis 1 phase
/// 4b-ii-A): exact gradient and Hessian of one subject's own contribution to the joint
/// `[fixed_log; residual_log; eta; group]` coordinate (dimension `n = p + r + q + g`, `g =
/// model.group_dimension()`) — any `group_chain` forming a single tree
/// (`require_connected_group_tree`, issue #81 axis 1 item D1), any depth/branching. `group` is the
/// subject's own full-lineage vector (its own resolved instance at every tier, concatenated in
/// `group_chain`'s declaration order — `mantra_engine::group_chain_execution` gathers this from a
/// unit's wide hub); at depth 1 it degenerates to exactly `kappa_g`.
///
/// **This does not include the group-level prior term.** Unlike `eta`, which belongs privately to
/// one subject (so its `N(0, Omega)` prior is added exactly once per subject, correctly, by
/// `conditional_nll_joint_gradient_hessian`'s own final loop), a group's `kappa_g` is *shared* by
/// every subject the group resolves to — a group of size `m` calls this function once per member.
/// Adding `kappa_g`'s own `N(0, Sigma_group)` prior here would therefore over-count it by a factor
/// of `m`. This function returns the data-likelihood contribution only (structural predictions'
/// chain rule through `[fixed; eta; group]`, plus the residual-parameter blocks); the caller
/// (`mantra_engine::group_execution`, phase 4b-ii-B) is responsible for adding the shared group
/// prior exactly once per group, after summing every member subject's own contribution — the
/// mirror image of how `conditional_nll_joint_gradient_hessian` adds `eta`'s own prior once per
/// subject because nothing else in the population shares that subject's `eta`.
pub fn conditional_nll_with_group_joint_gradient_hessian(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    group: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let (observation_nll_val, mut gradient, mut hessian) =
        observation_nll_with_group_joint_gradient_hessian(
            model,
            subject,
            eta,
            group,
            generic_ode_solver,
        )?;
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_count();
    let q = model.eta_dimension();
    let omega_lower = model.omega_lower()?;
    let omega_inv_eta = solve_cholesky(omega_lower, eta)?;
    let quad = eta
        .iter()
        .zip(&omega_inv_eta)
        .map(|(a, b)| a * b)
        .sum::<f64>();
    let logdet = logdet_from_cholesky(omega_lower);
    let prior_nll =
        0.5 * quad + 0.5 * logdet + 0.5 * q as f64 * math::ln(2.0 * std::f64::consts::PI);
    let total_nll = observation_nll_val + prior_nll;

    for (k, o) in omega_inv_eta.into_iter().enumerate() {
        gradient[p + r + k] += o;
    }
    for a in 0..q {
        let mut basis = vec![0.0; q];
        basis[a] = 1.0;
        let column = solve_cholesky(omega_lower, &basis)?;
        for (b, value) in column.into_iter().enumerate() {
            hessian[p + r + b][p + r + a] += value;
        }
    }
    Ok((total_nll, gradient, hessian))
}

/// The observation term of [`conditional_nll_with_group_joint_gradient_hessian`]: the same
/// value, gradient and Hessian over `[fixed_log; residual_log; eta; group]` without the member's
/// `N(0, Omega)` prior, which the caller adds in the basis it works in (issue #280,
/// [`prior_whitening`]).
pub fn observation_nll_with_group_joint_gradient_hessian(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    group: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let (nll, gradient, hessian, _) =
        observation_nll_with_group_joint_terms(model, subject, eta, group, generic_ode_solver)?;
    Ok((nll, gradient, hessian))
}

/// [`observation_nll_with_group_joint_gradient_hessian`] with the observation term's records by
/// endpoint (issue #225).
#[allow(clippy::needless_range_loop, clippy::type_complexity)]
pub(crate) fn observation_nll_with_group_joint_terms(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    group: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(
    f64,
    Vec<f64>,
    Vec<Vec<f64>>,
    objective_decomposition::EndpointTerms,
)> {
    let over = |carrier| {
        observation_nll_with_group_joint_terms_over(
            model,
            subject,
            eta,
            group,
            generic_ode_solver,
            carrier,
        )
    };
    // Issue #357: a prediction below `f64`'s range, read by a logarithm, is taken again over the
    // log-space carrier.
    over(CarrierChoice::ByWidth).or_else(|error| {
        log_space::structured_rerun(
            model,
            || simulate_subject_with_group(model, subject, eta, group, generic_ode_solver),
            error,
            || over(CarrierChoice::Scaled),
        )
    })
}

/// [`observation_nll_with_group_joint_terms`] over `carrier`.
#[allow(clippy::needless_range_loop, clippy::type_complexity)]
fn observation_nll_with_group_joint_terms_over(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    group: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
    carrier: CarrierChoice,
) -> Result<(
    f64,
    Vec<f64>,
    Vec<Vec<f64>>,
    objective_decomposition::EndpointTerms,
)> {
    reject_leaf_reads_without_derivative_support(
        model,
        "conditional_nll_with_group_joint_gradient_hessian",
    )?;
    reject_occasion_level_random_effects(
        model,
        "conditional_nll_with_group_joint_gradient_hessian",
    )?;
    group_membership::require_connected_group_tree(
        model,
        "conditional_nll_with_group_joint_gradient_hessian",
    )?;
    if model
        .endpoints
        .iter()
        .any(|endpoint| hidden_markov::is_hidden_markov(&endpoint.residual))
    {
        return Err(MantraError::Unsupported(
            "conditional_nll_with_group_joint_gradient_hessian does not support a \
hidden_markov_likelihood endpoint together with a group-level random-effect block (issue #81 \
axis 1 phase 4b-ii-A): hidden_markov::joint_second_order's chain-rule contribution is not \
group-aware yet"
                .into(),
        ));
    }
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_count();
    let q = eta.len();
    let g = group.len();
    let n = p + r + q + g;
    let chart = model.residual_chart_derivatives();
    let sensitivities = match carrier {
        CarrierChoice::Scaled => {
            // The pass the plain one runs, over the log-space carrier (issue #357); its guards
            // were passed by the plain pass.
            let bound = covariates::bind_subject_covariates(model, subject)?;
            let model = bound.as_ref().unwrap_or(model);
            kernel_dispatch(&model.kernel)
                .second_order_pass(
                    model,
                    subject,
                    eta,
                    SecondOrderSeeding::JointWithGroup(group),
                    generic_ode_solver,
                    None,
                    carrier,
                )?
                .into_iter()
                .map(PredictionJointSecondOrderSensitivity::from)
                .collect()
        }
        CarrierChoice::ByWidth | CarrierChoice::Dynamic => {
            simulate_subject_with_joint_second_order_sensitivities_with_group(
                model,
                subject,
                eta,
                group,
                generic_ode_solver,
            )?
        }
    };
    let mut observation_nll_val = 0.0;
    let mut endpoints = objective_decomposition::EndpointTerms::new(model.endpoints.len());
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    // `[fixed(p); eta(q); group(g)]` (the sensitivity's own seeded order, `seed_joint_second_order`
    // with `kappa`/`period` both `None`) remaps into `[fixed(p); residual(r); eta(q); group(g)]`.
    let struct_index = |k: usize| {
        if k < p {
            k
        } else if k < p + q {
            p + r + (k - p)
        } else {
            p + r + q + (k - p - q)
        }
    };
    let pq = p + q + g;
    // Issue #81 axis 3 phase 9: a Subject- or Group-level residual-effect binding (Occasion/Period
    // can never reach this function — `reject_occasion_level_random_effects` above already
    // guarantees no occasion block exists, so no binding can ever resolve to those levels here).
    // `group`'s own target coordinate sits at `p + r + q + tier_offset + effect_index` — right
    // after eta, mirroring `struct_index`'s own tail branch — using the existing
    // `resolved_endpoint_residual` (already Group-aware since phase 3; no new resolution primitive
    // needed, since `group` is constant across this whole subject, unlike an occasion/period
    // group).
    let target_for = |level: &ResidualEffectLevel, effect_index: usize| -> usize {
        match level {
            ResidualEffectLevel::Subject => p + r + effect_index,
            ResidualEffectLevel::Group(tier) => {
                let tier_offset: usize = model.group_chain[..*tier]
                    .iter()
                    .map(|t| t.group_effect_ids.len())
                    .sum();
                p + r + q + tier_offset + effect_index
            }
            ResidualEffectLevel::Occasion | ResidualEffectLevel::Period => {
                unreachable!("no occasion block can exist here (rejected above)")
            }
        }
    };
    for sensitivity in &sensitivities {
        let endpoint_idx = sensitivity.prediction.endpoint;
        let endpoint = &model.endpoints[endpoint_idx];
        if hidden_markov::is_hidden_markov(&endpoint.residual) {
            continue;
        }
        let bindings: Vec<&CompiledResidualEffectBinding> = model
            .residual_effect_bindings
            .iter()
            .filter(|b| b.endpoint == endpoint_idx)
            .collect();
        let residual = if bindings.is_empty() {
            endpoint.residual.clone()
        } else {
            model.resolved_endpoint_residual(endpoint_idx, eta, group)?
        };
        if state_likelihood::reads_state(&sensitivity.prediction) {
            // The likelihood reads the state too (issue #197).
            if !bindings.is_empty() {
                return Err(state_and_binding_refusal());
            }
            let coords: Vec<usize> = (0..pq).map(struct_index).collect();
            let placement = state_likelihood::JointPlacement {
                coords: &coords,
                p,
                residual_start: endpoint.residual_range.start,
                r_local: endpoint.residual_range.len(),
                charts: &chart,
            };
            if let Some(record_nll) = placement.add_second_order(
                model,
                &sensitivity.prediction,
                &residual,
                &sensitivity.gradient,
                &sensitivity.hessian,
                &mut gradient,
                &mut hessian,
            )? {
                observation_nll_val += record_nll;
                endpoints.record(endpoint_idx, record_nll);
            }
            continue;
        }
        let Some((record_nll, local_gradient, local_hessian, scale)) =
            record_nll_joint_derivatives_in(
                &sensitivity.prediction,
                &residual,
                sensitivity.binary_units,
            )?
        else {
            continue;
        };
        observation_nll_val += record_nll;
        endpoints.record(endpoint_idx, record_nll);
        // The sensitivities in the units the record's derivatives are held in (issue #356).
        let structural_gradient = in_record_units(&sensitivity.gradient, scale);
        let structural_hessian = rows_in_record_units(&sensitivity.hessian, scale);
        for i in 0..pq {
            gradient[struct_index(i)] += local_gradient[0] * structural_gradient[i];
            for j in 0..pq {
                hessian[struct_index(i)][struct_index(j)] += local_hessian[0][0]
                    * (structural_gradient[i] * structural_gradient[j])
                    + local_gradient[0] * structural_hessian[i][j];
            }
        }
        let residual_start = endpoint.residual_range.start;
        let r_local = endpoint.residual_range.len();
        let mut mult = vec![1.0; r_local];
        for binding in &bindings {
            let effect_value = match binding.level {
                ResidualEffectLevel::Subject => eta[binding.effect_index],
                ResidualEffectLevel::Group(tier) => {
                    let tier_offset: usize = model.group_chain[..tier]
                        .iter()
                        .map(|t| t.group_effect_ids.len())
                        .sum();
                    group[tier_offset + binding.effect_index]
                }
                ResidualEffectLevel::Occasion | ResidualEffectLevel::Period => {
                    unreachable!("no occasion block can exist here (rejected above)")
                }
            };
            mult[binding.scale_index] = math::exp(effect_value);
        }
        for la in 0..r_local {
            let a = residual_start + la;
            gradient[p + a] += local_gradient[1 + la] * mult[la] * chart[a].0;
            for i in 0..pq {
                let cross =
                    local_hessian[0][1 + la] * mult[la] * chart[a].0 * structural_gradient[i];
                hessian[struct_index(i)][p + a] += cross;
                hessian[p + a][struct_index(i)] += cross;
            }
        }
        residual_term::add_residual_curvature(
            &mut hessian,
            p,
            residual_start,
            &local_gradient,
            &local_hessian,
            &mult,
            &chart,
        );
        // Issue #81 axis 3 phase 9: each binding's own bound coordinate is a further, direct
        // argument of `sigma_eff = sigma_base * exp(effect)` — mirrors
        // `conditional_nll_joint_gradient_hessian`'s identical block.
        for binding in &bindings {
            let la0 = binding.scale_index;
            let sv = residual.scale_value(la0);
            let target = target_for(&binding.level, binding.effect_index);
            gradient[target] += local_gradient[1 + la0] * sv;
            hessian[target][target] +=
                local_hessian[1 + la0][1 + la0] * sv * sv + local_gradient[1 + la0] * sv;
            for i in 0..pq {
                let cross = local_hessian[0][1 + la0] * sv * structural_gradient[i];
                hessian[struct_index(i)][target] += cross;
                hessian[target][struct_index(i)] += cross;
            }
            for la in 0..r_local {
                let a = residual_start + la;
                let mut cross = local_hessian[1 + la][1 + la0] * chart[a].0 * mult[la] * sv;
                if la == la0 {
                    cross += local_gradient[1 + la0] * chart[a].0 * mult[la0];
                }
                hessian[p + a][target] += cross;
                hessian[target][p + a] += cross;
            }
        }
        for (ta, binding_a) in bindings.iter().enumerate() {
            for binding_b in bindings.iter().skip(ta + 1) {
                let (la_a, la_b) = (binding_a.scale_index, binding_b.scale_index);
                let (s_a, s_b) = (residual.scale_value(la_a), residual.scale_value(la_b));
                let cross = local_hessian[1 + la_a][1 + la_b] * s_a * s_b;
                let target_a = target_for(&binding_a.level, binding_a.effect_index);
                let target_b = target_for(&binding_b.level, binding_b.effect_index);
                hessian[target_a][target_b] += cross;
                hessian[target_b][target_a] += cross;
            }
        }
    }
    // A residual relation's dependent slot (issue #98) folds onto its source and auxiliary.
    model
        .residual_fold()
        .fold_gradient_hessian(&mut gradient, &mut hessian, p);
    Ok((observation_nll_val, gradient, hessian, endpoints))
}

/// Widens a `p+q`-dimensional `[fixed_log; eta]` `HigherOrderDual` into the `n = p+r+q`-dimensional
/// joint `[fixed_log; residual_log; eta]` coordinate, zero-padding the residual-parameter block —
/// correct because structural predictions never depend on residual parameters at all (`pred`'s
/// residual-direction derivatives are exactly zero, not merely unmodeled). Mirrors
/// `conditional_nll_joint_gradient_hessian`'s `struct_index` remapping, generalized to every order.
///
/// The output's grading (issue #119) is `dual`'s own grading re-tagged from `theta_count = p` to
/// `theta_count = p + r` (`Grading::with_theta_count`) — sound because `struct_index` never turns
/// a theta-typed index into an eta-typed one or vice versa, so a retained source slot always maps
/// to a retained destination slot. `d3`/`d4` are populated by iterating the *output*'s retained
/// indices and reverse-mapping to a source index (`inverse_struct_index`); an output index that
/// touches the residual block (`[p, p+r)`, which has no source at all — residual parameters don't
/// exist in `dual`'s domain) is left at its zero-initialized default, which is exactly correct
/// (any mixed partial with a residual direction is zero, since `pred` doesn't depend on residual
/// parameters at any order).
/// [`widen_structural`] for a structural dual seeded on `[fixed; sigma_shadow; eta]`
/// ([`ExecutableModelPlan::with_structural_sigma_coordinates`]): each shadow axis is folded onto
/// the residual coordinate it shadows ([`HigherOrderDual::fold`]). With no shadows it is
/// `widen_structural`.
fn widen_structural_folded(
    dual: &HigherOrderDual,
    p: usize,
    r: usize,
    q: usize,
    shadow_residuals: &[usize],
) -> HigherOrderDual {
    if shadow_residuals.is_empty() {
        return widen_structural(dual, p, r, q);
    }
    dual.fold(
        &structural_coordinates(p, r, q, shadow_residuals),
        p + r + q,
        p + r,
    )
}

/// The rows of one kernel pass with every row stored under the pass's grading (issue #269).
///
/// The rows of a pass share the grading its policy seeds, except a row whose prediction no
/// parameter reaches: an amount read before the subject's first dose, or after a reset, with
/// nothing dividing it, is a literal, and a literal is stored with no grading whatever the
/// policy. A consumer that sizes its accumulator and seeds its residual carriers from a row's
/// grading has to be given the pass's, so such a row is restored here under the grading of the
/// rows that have one: the same value, with the same derivative entries, all zero. `None` for a
/// pass with no such row, and for one no row of which is graded (the dense policy): its rows are
/// read as they are. The occasion passes put a literal under their grading where they form it
/// (`occasion_execution`), so their rows need nothing here.
pub(crate) fn rows_under_the_pass_grading(
    rows: &[PredictionJointHigherOrderSensitivity],
) -> Option<Vec<PredictionJointHigherOrderSensitivity>> {
    let ungraded = |dual: &HigherOrderDual| {
        dual.d3.grading() == Grading::dense() && dual.d4.grading() == Grading::dense()
    };
    let graded = rows
        .iter()
        .map(|row| &row.dual)
        .find(|dual| !ungraded(dual));
    let graded = graded.filter(|_| rows.iter().any(|row| ungraded(&row.dual)))?;
    let width = graded.d1.len();
    let in_place: Vec<usize> = (0..width).collect();
    Some(
        rows.iter()
            .map(|row| {
                if !ungraded(&row.dual) {
                    return row.clone();
                }
                // As the pass's other rows are stored: under its gradings, and without a
                // fourth-order tensor where the pass is to third order.
                let dual = row.dual.embed_graded(
                    &in_place,
                    width,
                    graded.d3.grading(),
                    graded.d4.grading(),
                );
                PredictionJointHigherOrderSensitivity {
                    prediction: row.prediction.clone(),
                    dual: if graded.max_order == 3 {
                        dual.truncate_to_third_order()
                    } else {
                        dual
                    },
                }
            })
            .collect(),
    )
}

pub(crate) fn widen_structural(
    dual: &HigherOrderDual,
    p: usize,
    r: usize,
    q: usize,
) -> HigherOrderDual {
    let slot_map: Vec<usize> = (0..p).chain((p..p + q).map(|k| p + r + (k - p))).collect();
    dual.embed(&slot_map, p + r + q, p + r)
}

/// Seeds one residual-parameter direction (`position` in the `n`-dimensional joint coordinate) as
/// a `HigherOrderDual` carrying the log-positive chart's exact derivative at *every* order
/// (`d^k(sigma)/d(log sigma)^k = sigma` for all `k`, the same fixed-point identity
/// `joint_higher_order_individual_values` uses for fixed effects) — residual parameters never flow
/// through the AD kernel, so this seeding is applied directly rather than via the generic evaluator.
///
/// `d3_grading`/`d4_grading` (issue #119) are supplied explicitly by the caller, rather than
/// derived from a `GradingPolicy` here, because they must match whatever grading the *other*
/// duals this result will be arithmetic-combined with (`pred` in `record_nll_dual`) actually carry
/// — which is not always what `policy` requested, since not every component kind honors it yet.
///
/// `scale` (issue #146 round 2) is the residual coordinate's diagonal affine chart scale;
/// `1.0` (every caller before round 2, and the `chart_scale: None` default) is an exact no-op.
#[allow(clippy::too_many_arguments)]
fn seed_residual_log_positive_through(
    n: usize,
    position: usize,
    chart: (f64, f64, f64, f64),
    value: f64,
    max_order: u8,
    d3_grading: Grading,
    d4_grading: Grading,
    scale: f64,
) -> HigherOrderDual {
    seed_residual_log_positive_through_directed(
        n, position, chart, value, max_order, d3_grading, d4_grading, scale, None,
    )
}

/// Same as [`seed_residual_log_positive_through`], but when `direction` (`(t_position, v)`) is
/// `Some`, additionally seeds every mixed partial along a trailing direction column `t` — the
/// residual parameter is then a function of the single scalar `theta_position + t * v`, so a slot
/// with `a` copies of `position` and `b` copies of `t` is `v^b * scale^(a+b) * value` (the same
/// single-scalar chain rule `mantra_model::HigherOrderDual::seeded_coordinate_through_order` uses
/// for a fixed effect; issue #129 research question 3).
#[allow(clippy::too_many_arguments)]
fn seed_residual_log_positive_through_directed(
    n: usize,
    position: usize,
    chart: (f64, f64, f64, f64),
    value: f64,
    max_order: u8,
    d3_grading: Grading,
    d4_grading: Grading,
    scale: f64,
    direction: Option<(usize, f64)>,
) -> HigherOrderDual {
    let mut d = HigherOrderDual::dimension_zeros_graded(n, max_order, d3_grading, d4_grading);
    d.value = value;
    let mut slots: Vec<(usize, f64)> = vec![(position, scale)];
    if let Some((t, v)) = direction {
        slots.push((t, scale * v));
    }
    for &(i, si) in &slots {
        d.d1[i] = si * chart.0;
        for &(j, sj) in &slots {
            if d.d2.retains(i, j) {
                d.d2.set_symmetric(i, j, si * sj * chart.1);
            }
            for &(k, sk) in &slots {
                if d.d3.retains([i, j, k]) {
                    d.d3[[i, j, k]] = si * sj * sk * chart.2;
                }
                if max_order >= 4 {
                    for &(l, sl) in &slots {
                        if d.d4.retains([i, j, k, l]) {
                            d.d4[[i, j, k, l]] = si * sj * sk * sl * chart.3;
                        }
                    }
                }
            }
        }
    }
    d
}

/// Per-record `nll` as a full `HigherOrderDual` over the joint `[fixed_log; residual_log; eta]`
/// coordinate, or `None` if the record doesn't contribute — the `HigherOrderDual` sibling of
/// `record_nll_joint_derivatives`, sharing the same exclusion logic and dispatch. Generic over the
/// carrier for the log-space rerun (issue #357), which scores a record over
/// `Scaled<HigherOrderDual>`.
pub(crate) fn record_nll_dual<T: DualNumber>(
    prediction: &Prediction,
    residual: &ResidualError,
    pred: &T,
    sigma_duals: &[T],
) -> Result<Option<T>> {
    if !record_is_scored(prediction, residual)? {
        return Ok(None);
    }
    if let ResidualError::Custom(ref custom) = residual {
        return Ok(Some(custom_likelihood::evaluate_custom_nll_dual(
            prediction,
            custom,
            pred,
            sigma_duals,
        )?));
    }
    built_in_record_nll(prediction, residual, pred, sigma_duals)
}

/// Whether [`record_nll_dual`] scores the record: not an excluded or missing one, and refused by
/// name where it has no density (issue #312).
pub(crate) fn record_is_scored(prediction: &Prediction, residual: &ResidualError) -> Result<bool> {
    if matches!(
        prediction.record_state,
        PredictionRecordState::Excluded | PredictionRecordState::Missing
    ) {
        return Ok(false);
    }
    require_scorable_record(prediction, residual)?;
    Ok(true)
}

/// [`record_nll_dual`] of a record whose likelihood is a built-in kind (not `custom`), already
/// checked scorable ([`record_is_scored`]), on any carrier: the observed or censored term, or none.
pub(crate) fn built_in_record_nll<T: DualNumber>(
    prediction: &Prediction,
    residual: &ResidualError,
    pred: &T,
    sigma_duals: &[T],
) -> Result<Option<T>> {
    if let Some(value) = prediction.observation {
        Ok(Some(higher_order_likelihood::observed_nll_dual(
            value,
            pred,
            residual,
            sigma_duals,
        )?))
    } else if let Some(lloq) = gaussian_censoring_limit(prediction)? {
        Ok(Some(higher_order_likelihood::censored_nll_dual(
            lloq,
            pred,
            residual,
            sigma_duals,
        )?))
    } else {
        Ok(None)
    }
}

/// Exact third- and fourth-order derivative tensors of the per-subject conditional objective's
/// **data term** (`sum` over records of the per-record `nll`) with respect to the joint
/// `[fixed_log; residual_log; eta]` coordinate — the issue #27 extension of
/// `conditional_nll_joint_gradient_hessian` past second order, needed for the Laplace
/// log-determinant's exact `theta`-sensitivity (`d(logdet H_i)/d(theta)`,
/// `crates/mantra-information/src/population_conditional_nll_closure.rs`).
///
/// Returns the **full data-term `HigherOrderDual`** (value/gradient/dense Hessian and symmetric
/// packed third/fourth tensors, all dimension `n = p+r+q`) rather than just a restricted slice.
/// Callers retain tuple indexing for any mixed partial they need (for example the
/// `(eta,eta,A,A)` sub-block used by `d(logdet H_i)/d(theta)` curvature). Full fourth-order
/// materialization remains quartic in `n`; `validation/profiling/README.md` publishes exact byte
/// projections so callers can assess the method against their own workstation or HPC capacity.
///
/// Does **not** add the eta-prior term `conditional_nll_joint_gradient_hessian` adds after its own
/// record loop: the eta-prior is exactly quadratic in `eta` with `Omega^-1` coefficients, so its
/// third/fourth-order eta-derivatives (and all derivatives touching `theta`, since the eta-prior
/// never depends on fixed/residual parameters) are exactly zero — this function's `d3`/`d4` are
/// therefore already the **full** `Q_i`'s third/fourth-order tensors, not just the data term's;
/// only `value`/`d1`/`d2` differ from `conditional_nll_joint_gradient_hessian`'s result (by exactly
/// the eta-prior's own value/gradient/Hessian), which
/// `conditional_nll_joint_higher_order_derivatives_data_term_matches_joint_gradient_hessian_after_removing_eta_prior`
/// checks directly.
pub fn conditional_nll_joint_higher_order_derivatives(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    policy: GradingPolicy,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<HigherOrderDual> {
    reject_occasion_level_random_effects(model, "conditional_nll_joint_higher_order_derivatives")?;
    reject_group_level_random_effects(model, "conditional_nll_joint_higher_order_derivatives")?;
    reject_non_subject_residual_effect_bindings(
        model,
        "conditional_nll_joint_higher_order_derivatives",
    )?;
    conditional_nll_joint_derivatives_through_order(
        model,
        subject,
        eta,
        4,
        policy,
        generic_ode_solver,
    )
}

pub fn conditional_nll_joint_third_order_derivatives(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    policy: GradingPolicy,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<HigherOrderDual> {
    reject_occasion_level_random_effects(model, "conditional_nll_joint_third_order_derivatives")?;
    reject_group_level_random_effects(model, "conditional_nll_joint_third_order_derivatives")?;
    reject_non_subject_residual_effect_bindings(
        model,
        "conditional_nll_joint_third_order_derivatives",
    )?;
    conditional_nll_joint_derivatives_through_order(
        model,
        subject,
        eta,
        3,
        policy,
        generic_ode_solver,
    )
}

/// `policy` (issue #119) is passed down to the sensitivity seeding, but this function's own
/// widened-carrier grading is **derived from what the sensitivities actually carry**
/// (`sensitivities.first()`'s widened `d3`/`d4` grading), not assumed from `policy` — component
/// kinds `#119`'s fast-follow hasn't graded yet ignore `policy` and stay dense regardless, and
/// treating them as graded here would silently truncate their tensors in the `add_owned` loop
/// below. `seed_residual_log_positive_through`'s grading is derived the same way, so `sigma_duals`
/// always matches `pred`'s actual grading exactly.
fn conditional_nll_joint_derivatives_through_order(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<HigherOrderDual> {
    // Issue #22: the Kalman innovation law through `max_order`, on the same carrier.
    if sde_kalman::applies(model) {
        return sde_kalman::observation_joint(model, subject, eta, max_order)
            .map(|(total, _, _)| total);
    }
    let joint = ConditionalJoint::new(model)?;
    let plain = (|| {
        let sensitivities = if max_order >= 4 {
            simulate_subject_with_joint_higher_order_sensitivities(
                joint.structural_model(),
                subject,
                eta,
                policy,
                generic_ode_solver,
            )?
        } else {
            simulate_subject_with_joint_third_order_sensitivities(
                joint.structural_model(),
                subject,
                eta,
                policy,
                generic_ode_solver,
            )?
        };
        joint.compose(eta, max_order, &sensitivities)
    })();
    // Issue #357: a prediction below `f64`'s range, read by a logarithm, is taken again over the
    // log-space carrier; every other failure is the plain pass's own.
    plain.or_else(|error| {
        log_space::higher_order_rerun(
            model,
            &joint,
            subject,
            eta,
            max_order,
            policy,
            generic_ode_solver,
            error,
        )
    })
}

/// The third-order joint conditional derivative of one subject, as
/// [`conditional_nll_joint_third_order_derivatives`] gives it, together with the per-record
/// prediction jets it is composed from, from one kernel pass (issue #222): a caller that reads both
/// (the expected-curvature closure) simulates the subject once rather than twice. The pass is
/// graded `Hessian`: it drops only the slots with three fixed-effect indices, which neither the
/// conditional derivative's Hessian nor a reader of a record's latent derivatives uses. `None` for a plan whose pass runs on a
/// structural shadow (a free omega-cell or structural sigma read), whose records are not the
/// model's own; such a caller takes the two passes.
#[allow(clippy::type_complexity)]
pub fn conditional_nll_joint_third_order_with_records(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Option<(HigherOrderDual, Vec<PredictionJointHigherOrderSensitivity>)>> {
    sde_kalman::refuse(model, "the expected-curvature closure's per-record pass")?;
    if !ConditionalJoint::runs_on_the_model(model) {
        return Ok(None);
    }
    reject_occasion_level_random_effects(model, "conditional_nll_joint_third_order_derivatives")?;
    reject_group_level_random_effects(model, "conditional_nll_joint_third_order_derivatives")?;
    reject_non_subject_residual_effect_bindings(
        model,
        "conditional_nll_joint_third_order_derivatives",
    )?;
    let joint = ConditionalJoint::new(model)?;
    let records = simulate_subject_with_joint_third_order_sensitivities(
        model,
        subject,
        eta,
        GradingPolicy::Hessian,
        generic_ode_solver,
    )?;
    let value = joint.compose(eta, 3, &records)?;
    Ok(Some((value, records)))
}

/// The joint conditional derivative of one subject (the public functions above, by `max_order`)
/// for a caller that holds the order as a number. The guards and their messages are those of the
/// function it names.
pub fn conditional_nll_joint_derivatives(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<HigherOrderDual> {
    if max_order >= 4 {
        conditional_nll_joint_higher_order_derivatives(
            model,
            subject,
            eta,
            policy,
            generic_ode_solver,
        )
    } else {
        conditional_nll_joint_third_order_derivatives(
            model,
            subject,
            eta,
            policy,
            generic_ode_solver,
        )
    }
}

/// [`conditional_nll_joint_derivatives`] by the realization `joint_pass` names (issue #434):
/// the direct pass, or the factored one ([`factored_joint`]), which takes the kernel through its
/// individual values and agrees with the direct pass to rounding. A plan the factored pass does
/// not cover is refused by name, never passed to the direct one.
pub fn conditional_nll_joint_derivatives_realized(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    generic_ode_solver: GenericOdeSolverPolicy,
    joint_pass: mantra_types::JointPassRealization,
) -> Result<HigherOrderDual> {
    match joint_pass {
        mantra_types::JointPassRealization::Direct => conditional_nll_joint_derivatives(
            model,
            subject,
            eta,
            max_order,
            policy,
            generic_ode_solver,
        ),
        mantra_types::JointPassRealization::Factored => {
            let name = "conditional_nll_joint_derivatives (factored joint pass)";
            sde_kalman::refuse(model, name)?;
            reject_occasion_level_random_effects(model, name)?;
            reject_group_level_random_effects(model, name)?;
            reject_non_subject_residual_effect_bindings(model, name)?;
            let joint = ConditionalJoint::new(model)?;
            factored_joint::conditional_nll(
                &joint,
                subject,
                eta,
                max_order,
                policy,
                generic_ode_solver,
            )
        }
    }
}

/// The factored joint pass's two factors of the derivative
/// [`conditional_nll_joint_derivatives_realized`] gives under `JointPassRealization::Factored`:
/// the records summed over the individual values and residual parameters, and those coordinates'
/// joint jets (issue #434). A plan the factored pass does not cover is refused by name.
pub fn conditional_nll_joint_factors(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<factored_joint::JointFactors> {
    let name = "conditional_nll_joint_factors (factored joint pass)";
    sde_kalman::refuse(model, name)?;
    reject_occasion_level_random_effects(model, name)?;
    reject_group_level_random_effects(model, name)?;
    reject_non_subject_residual_effect_bindings(model, name)?;
    let joint = ConditionalJoint::new(model)?;
    factored_joint::factors(&joint, subject, eta, max_order, policy, generic_ode_solver)
        .map(|(factors, _)| factors)
}

/// A plan a joint conditional derivative is taken on: checked, and with the plan its kernel pass
/// runs on. The derivative is [`Self::compose`] of that pass, so a caller that takes the pass
/// some other way (several subjects in one lane pass, `lane_passes`) composes with the source the
/// per-subject function composes with.
pub(crate) struct ConditionalJoint<'a> {
    model: &'a ExecutableModelPlan,
    /// Issue #97 stage 2: see `conditional_nll_joint_gradient_hessian`.
    shadow: Option<mantra_model::StructuralSigmaCoordinates>,
}

impl<'a> ConditionalJoint<'a> {
    pub(crate) fn new(model: &'a ExecutableModelPlan) -> Result<Self> {
        reject_unfolded_omega_reads(model, "conditional_nll_joint_derivatives")?;
        telemetry::record_conditional_nll_call(telemetry::ConditionalOrder::JointHigher);
        let shadow = model.with_structural_sigma_coordinates();
        if shadow.is_some() {
            reject_hidden_markov_with_structural_sigma(model, "conditional_nll_joint_derivatives")?;
        }
        Ok(Self { model, shadow })
    }

    /// The plan the kernel pass runs on: the model, or its shadow where a residual parameter is
    /// read structurally.
    pub(crate) fn structural_model(&self) -> &ExecutableModelPlan {
        self.shadow.as_ref().map_or(self.model, |s| &s.plan)
    }

    /// Whether [`Self::new`] accepts `model` and its kernel pass runs on `model` itself.
    pub(crate) fn runs_on_the_model(model: &ExecutableModelPlan) -> bool {
        model.free_omega_cell_reads().is_empty() && model.structural_sigma_reads().is_empty()
    }

    /// The derivative, from the kernel pass of [`Self::structural_model`] at `eta`.
    pub(crate) fn compose(
        &self,
        eta: &[f64],
        max_order: u8,
        sensitivities: &[PredictionJointHigherOrderSensitivity],
    ) -> Result<HigherOrderDual> {
        let model = self.model;
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_count();
        let q = eta.len();
        let n = p + r + q;
        let shadow_residuals: &[usize] = self
            .shadow
            .as_ref()
            .map_or(&[][..], |s| &s.residual_indices);
        let regraded = rows_under_the_pass_grading(sensitivities);
        let sensitivities = regraded.as_deref().unwrap_or(sensitivities);
        let mut total = Self::zero_total(
            n,
            p + r,
            max_order,
            sensitivities.first().map(|first| &first.dual),
        );
        let sigma_duals = self.residual_duals(eta, max_order, &total);
        for sensitivity in sensitivities {
            let endpoint = &model.endpoints[sensitivity.prediction.endpoint];
            if hidden_markov::is_hidden_markov(&endpoint.residual) {
                continue;
            }
            let pred = widen_structural_folded(&sensitivity.dual, p, r, q, shadow_residuals);
            // A likelihood that reads the state (issue #197): the state as the pass carried it,
            // widened as the prediction is.
            let local = if state_likelihood::reads_state(&sensitivity.prediction) {
                let state: Vec<HigherOrderDual> =
                    state_likelihood::carried_higher(&sensitivity.prediction)?
                        .iter()
                        .map(|dual| widen_structural_folded(dual, p, r, q, shadow_residuals))
                        .collect();
                state_likelihood::record_nll(
                    model,
                    &sensitivity.prediction,
                    &endpoint.residual,
                    &pred,
                    &sigma_duals[endpoint.residual_range.clone()],
                    &state,
                )?
            } else {
                record_nll_dual(
                    &sensitivity.prediction,
                    &endpoint.residual,
                    &pred,
                    &sigma_duals[endpoint.residual_range.clone()],
                )?
            };
            let Some(local) = local else {
                continue;
            };
            total = total.add_owned(&local);
        }
        add_hidden_markov_dual(model, sensitivities, p, r, q, n, &sigma_duals, total)
    }

    /// The derivative's zero in the shape of the pass's rows (`first`, its gradings with `theta`
    /// the first `theta_count` coordinates), or dense to `max_order` for a subject with no row.
    pub(crate) fn zero_total(
        n: usize,
        theta_count: usize,
        max_order: u8,
        first: Option<&HigherOrderDual>,
    ) -> HigherOrderDual {
        match first {
            Some(first) => HigherOrderDual::dimension_zeros_graded(
                n,
                first.max_order,
                first.d3.grading().with_theta_count(theta_count),
                first.d4.grading().with_theta_count(theta_count),
            ),
            None => HigherOrderDual::dimension_zeros_graded(
                n,
                max_order,
                Grading::dense(),
                Grading::dense(),
            ),
        }
    }

    /// The residual parameters' indices the structural shadow reads (issue #97), empty where the
    /// pass runs on the model.
    pub(crate) fn shadow_residuals(&self) -> &[usize] {
        self.shadow
            .as_ref()
            .map_or(&[][..], |s| &s.residual_indices)
    }

    /// Every residual parameter's carrier in the joint `[fixed_log; residual_log; eta]`
    /// coordinate in `total`'s shape: seeded on its chart, a relation's dependent slot composed
    /// from its source, and a subject-level residual effect applied.
    pub(crate) fn residual_duals(
        &self,
        eta: &[f64],
        max_order: u8,
        total: &HigherOrderDual,
    ) -> Vec<HigherOrderDual> {
        let model = self.model;
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_count();
        let n = total.dimension();
        let chart = model.residual_chart_derivatives();
        let sigma: Vec<f64> = model
            .residual_parameter_values()
            .into_iter()
            .map(|(_, value)| value)
            .collect();
        let mut sigma_duals: Vec<HigherOrderDual> = sigma
            .iter()
            .zip(&chart)
            .enumerate()
            .map(|(a, (&value, &chart))| {
                let scale = model.chart_scale.as_ref().map_or(1.0, |cs| cs[p + a]);
                seed_residual_log_positive_through(
                    n,
                    p + a,
                    chart,
                    value,
                    max_order,
                    total.d3.grading(),
                    total.d4.grading(),
                    scale,
                )
            })
            .collect();
        // A residual relation's dependent slot (issue #98) is its source's and auxiliary's
        // function, through every order, and carries no derivative of its own; composed on the
        // base scales, before any residual-effect binding scales a slot.
        model.compose_residual_relation_duals(&mut sigma_duals);
        // Issue #81 axis 3 phase 4b: a Subject-level residual-effect binding's `sigma_eff = sigma_base
        // * exp(effect)` composition, applied to the already-seeded `sigma_base` dual. Since `effect`
        // is an ordinary eta coordinate, `seed_residual_log_positive_through`'s identity chart
        // `(1,0,0,0)` seeds it exactly (no chart transform); the third/fourth-order chain rule through
        // `exp`/`multiply` then falls out of `HigherOrderDual`'s own generic dual-number arithmetic —
        // no hand-derived tensor formula is needed here, unlike the second-order-only
        // `conditional_nll_joint_gradient_hessian`.
        for binding in model
            .residual_effect_bindings
            .iter()
            .filter(|b| b.level == ResidualEffectLevel::Subject)
        {
            let a = model.endpoints[binding.endpoint].residual_range.start + binding.scale_index;
            let effect_dual = seed_residual_log_positive_through(
                n,
                p + r + binding.effect_index,
                (1.0, 0.0, 0.0, 0.0),
                eta[binding.effect_index],
                max_order,
                total.d3.grading(),
                total.d4.grading(),
                1.0,
            );
            sigma_duals[a] = sigma_duals[a]
                .clone()
                .multiply_owned(&effect_dual.exp_owned());
        }
        sigma_duals
    }
}

/// The exact matrix-free Laplace Hessian-vector-product jet (issue #129 research question 3):
/// the joint `[fixed_log; residual_log; eta]` fourth-order `HigherOrderDual` of the per-subject
/// `conditional_nll` data term, plus one trailing eta-typed direction column `t` carrying a
/// caller-chosen `[fixed_log; residual_log]` direction `v` (length `p + r`) — dimension
/// `p + r + q + 1`. Every mixed partial along `t` is the exact contraction of the ordinary
/// `[fixed_log; residual_log; eta]` mixed partial against `v`
/// (`mantra_model::HigherOrderDual::seeded_coordinate_through_order`'s doc comment proves the
/// underlying single-scalar chain rule this relies on), retained under
/// `GradingPolicy::HessianVector` (at most 1 theta-typed index at *both* order 3 and 4 — the
/// slots `mantra_information::laplace_hessian_vector`'s operator actually reads, such as
/// `d4[[eta,eta,theta_c,t]]`).
///
/// Like `conditional_nll_joint_higher_order_derivatives`, this returns only the **data term**: no
/// eta-prior contribution (added by the caller from the closed-form `Omega^-1` quadratic, which
/// has no dependence on `v` restricted to `[fixed_log; residual_log]` at all).
pub fn conditional_nll_joint_hessian_vector_jet(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    fixed_residual_direction: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<HigherOrderDual> {
    reject_occasion_level_random_effects(model, "conditional_nll_joint_hessian_vector_jet")?;
    reject_unfolded_omega_reads(model, "conditional_nll_joint_hessian_vector_jet")?;
    reject_group_level_random_effects(model, "conditional_nll_joint_hessian_vector_jet")?;
    // Issue #81 axis 3 phase 4b: consistency pass, mirroring `conditional_nll_joint_derivatives_
    // through_order`'s own binding patch below — not independently validated for the (rare)
    // two-distinct-bindings-per-endpoint cross term under `GradingPolicy::HessianVector` (caps at
    // theta-degree 1); a caller needing that combination should use the dense `Hessian`-graded
    // `conditional_nll_joint_higher_order_derivatives` path instead.
    reject_non_subject_residual_effect_bindings(model, "conditional_nll_joint_hessian_vector_jet")?;
    telemetry::record_conditional_nll_call(telemetry::ConditionalOrder::JointHigher);
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_count();
    let q = eta.len();
    if fixed_residual_direction.len() != p + r {
        return Err(MantraError::Validation(format!(
            "fixed/residual direction has length {} but the model has {p} fixed effects and {r} \
             residual parameters (p + r = {})",
            fixed_residual_direction.len(),
            p + r
        )));
    }
    let n = p + r + q + 1;
    let t = n - 1;
    let chart = model.residual_chart_derivatives();
    let sigma: Vec<f64> = model
        .residual_parameter_values()
        .into_iter()
        .map(|(_, value)| value)
        .collect();
    // Issue #97 stage 2: see `conditional_nll_joint_gradient_hessian`. A shadow axis is seeded
    // along the direction component of the residual coordinate it shadows.
    let shadow = model.with_structural_sigma_coordinates();
    let structural_model = shadow.as_ref().map_or(model, |s| &s.plan);
    let shadow_residuals: &[usize] = shadow.as_ref().map_or(&[][..], |s| &s.residual_indices);
    if shadow.is_some() {
        reject_hidden_markov_with_structural_sigma(
            model,
            "conditional_nll_joint_hessian_vector_jet",
        )?;
    }
    let structural_direction: Vec<f64> = fixed_residual_direction[..p]
        .iter()
        .copied()
        .chain(
            shadow_residuals
                .iter()
                .map(|&a| fixed_residual_direction[p + a]),
        )
        .collect();
    let sensitivities = simulate_subject_with_joint_derivatives_through_order_directed(
        structural_model,
        subject,
        eta,
        4,
        GradingPolicy::HessianVector,
        Some(&structural_direction),
        generic_ode_solver,
    )?;
    let sensitivities = rows_under_the_pass_grading(&sensitivities).unwrap_or(sensitivities);
    let mut total = match sensitivities.first() {
        Some(first) => HigherOrderDual::dimension_zeros_graded(
            n,
            first.dual.max_order,
            first.dual.d3.grading().with_theta_count(p + r),
            first.dual.d4.grading().with_theta_count(p + r),
        ),
        None => HigherOrderDual::dimension_zeros_graded(
            n,
            4,
            Grading::gradient(p + r),
            Grading::gradient(p + r),
        ),
    };
    let mut sigma_duals: Vec<HigherOrderDual> = sigma
        .iter()
        .zip(&chart)
        .enumerate()
        .map(|(a, (&value, &chart))| {
            let scale = model.chart_scale.as_ref().map_or(1.0, |cs| cs[p + a]);
            seed_residual_log_positive_through_directed(
                n,
                p + a,
                chart,
                value,
                4,
                total.d3.grading(),
                total.d4.grading(),
                scale,
                Some((t, fixed_residual_direction[p + a])),
            )
        })
        .collect();
    // A residual relation's dependent slot (issue #98) is its source's and auxiliary's
    // function, through every order, and carries no derivative of its own; composed on the
    // base scales, before any residual-effect binding scales a slot.
    model.compose_residual_relation_duals(&mut sigma_duals);
    // Issue #81 axis 3 phase 4b: same `sigma_eff = sigma_base * exp(effect)` patch as
    // `conditional_nll_joint_derivatives_through_order`'s own doc comment — `effect` is an
    // ordinary eta coordinate, unrelated to the trailing direction column `t`, so `direction` is
    // `None` here.
    for binding in model
        .residual_effect_bindings
        .iter()
        .filter(|b| b.level == ResidualEffectLevel::Subject)
    {
        let a = model.endpoints[binding.endpoint].residual_range.start + binding.scale_index;
        let effect_dual = seed_residual_log_positive_through_directed(
            n,
            p + r + binding.effect_index,
            (1.0, 0.0, 0.0, 0.0),
            eta[binding.effect_index],
            4,
            total.d3.grading(),
            total.d4.grading(),
            1.0,
            None,
        );
        sigma_duals[a] = sigma_duals[a]
            .clone()
            .multiply_owned(&effect_dual.exp_owned());
    }
    for sensitivity in &sensitivities {
        // The structural jet carries `q + 1` eta-typed columns (`eta` then the direction column
        // `t`); `widen_structural(.., q + 1)` maps its trailing column to this carrier's own
        // trailing position exactly as it maps every ordinary eta column, since `struct_index`
        // treats every position `>= p` uniformly.
        let endpoint = &model.endpoints[sensitivity.prediction.endpoint];
        if hidden_markov::is_hidden_markov(&endpoint.residual) {
            continue;
        }
        let pred = widen_structural_folded(&sensitivity.dual, p, r, q + 1, shadow_residuals);
        let local = if state_likelihood::reads_state(&sensitivity.prediction) {
            // The state a likelihood reads (issue #197), widened as the prediction is.
            let state: Vec<HigherOrderDual> =
                state_likelihood::carried_higher(&sensitivity.prediction)?
                    .iter()
                    .map(|dual| widen_structural_folded(dual, p, r, q + 1, shadow_residuals))
                    .collect();
            state_likelihood::record_nll(
                model,
                &sensitivity.prediction,
                &endpoint.residual,
                &pred,
                &sigma_duals[endpoint.residual_range.clone()],
                &state,
            )?
        } else {
            record_nll_dual(
                &sensitivity.prediction,
                &endpoint.residual,
                &pred,
                &sigma_duals[endpoint.residual_range.clone()],
            )?
        };
        let Some(local) = local else {
            continue;
        };
        total = total.add_owned(&local);
    }
    add_hidden_markov_dual(model, &sensitivities, p, r, q + 1, n, &sigma_duals, total)
}

/// A record whose likelihood reads the state on an endpoint with a residual-effect binding (issue
/// #197): the binding's direct terms are chained by hand, which the state's are not.
pub(crate) fn state_and_binding_refusal() -> MantraError {
    MantraError::Unsupported(
        "a likelihood that reads the state at a record (issue #197) on an endpoint with a \
residual-effect binding is not differentiated"
            .into(),
    )
}

/// Adds every hidden-Markov endpoint's forward marginal, in the carrier of `total`, to `total`.
/// `eta_width` is the number of eta-typed columns the structural duals carry (`q`, or `q + 1` with
/// a Hessian-vector direction column), and `sigma_duals` the plan-wide residual duals.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_hidden_markov_dual(
    model: &ExecutableModelPlan,
    sensitivities: &[PredictionJointHigherOrderSensitivity],
    p: usize,
    r: usize,
    eta_width: usize,
    n: usize,
    sigma_duals: &[HigherOrderDual],
    mut total: HigherOrderDual,
) -> Result<HigherOrderDual> {
    for unit in hidden_markov::units(model) {
        let members = unit.select(sensitivities, |s| &s.prediction);
        let predictions: Vec<&Prediction> = members.iter().map(|s| &s.prediction).collect();
        let visits = unit.visits(&predictions)?;
        let mut parameters = unit.parameters(|_, _, a| sigma_duals[a].clone());
        // The chain's expression logits (issue #385), widened as the prediction is.
        hidden_markov::insert_logits(
            unit.tables,
            unit.label,
            &hidden_markov::Unit::scored_records(&visits, &predictions),
            &mut parameters,
            |first| {
                Ok(state_likelihood::carried_higher(first)?
                    .iter()
                    .map(|dual| widen_structural(dual, p, r, eta_width))
                    .collect())
            },
        )?;
        let visits = hidden_markov::with_duals(&visits, |i| {
            Ok(widen_structural(&members[i].dual, p, r, eta_width))
        })?;
        let nll = hidden_markov::forward_nll(&unit, &visits, &parameters, n)?;
        total = total.add_owned(&nll);
    }
    Ok(total)
}

/// First-order eta sensitivities for the eta-only entry points below. An `iov_lumped` model takes
/// the masked-eta path (each occasion group's eta drives only its own segment), because
/// `simulate_subject_with_sensitivities` itself stays guarded against the unmasked summed-eta
/// evaluation. Public for issue #50's first-order marginal-law separation; a caller binds the
/// subject's time-invariant covariates first (`covariates::bind_subject_covariates`).
pub fn eta_first_order_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionSensitivity>> {
    if !model.held_zero_omega_indices().is_empty() {
        return held_zero_eta::simulate_subject_with_held_zero_sensitivities(model, subject, eta);
    }
    if !model.iov_lumped.is_empty() {
        return iov_lumped::simulate_subject_with_iov_lumped_sensitivities(model, subject, eta);
    }
    simulate_subject_with_sensitivities(model, subject, eta, generic_ode_solver)
}

/// Exact gradient of the conditional-mode objective (first-order sensitivities only, no
/// Hessian) — backs `EtaOptimizerMode::FisherScoring`'s gradient step, which pairs it with the
/// exact Gauss-Newton `eta_fisher_information` for curvature, keeping Fisher scoring's
/// documented cheaper-per-iteration character relative to `DampedNewton`.
pub fn conditional_nll_gradient(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>)> {
    let (observation_nll_val, mut gradient) =
        observation_nll_gradient(model, subject, eta, generic_ode_solver)?;
    let q = eta.len();
    let (lower, free) = model.omega_reduced_lower()?;
    let logdet = logdet_from_cholesky(lower);
    let free_count = free.len();
    let omega_inv_eta = omega_reduced_solve(lower, free, q, eta)?;
    let quad = eta
        .iter()
        .zip(&omega_inv_eta)
        .map(|(a, b)| a * b)
        .sum::<f64>();
    let prior_nll =
        0.5 * quad + 0.5 * logdet + 0.5 * free_count as f64 * math::ln(2.0 * std::f64::consts::PI);
    let total_nll = observation_nll_val + prior_nll;

    for (g, o) in gradient.iter_mut().zip(&omega_inv_eta) {
        *g += o;
    }
    Ok((total_nll, gradient))
}

/// The observation term of [`conditional_nll_gradient`]: its value and gradient with respect to
/// `eta`, with no eta prior (issue #280).
pub(crate) fn observation_nll_gradient(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>)> {
    reject_occasion_level_random_effects(model, "conditional_nll_gradient")?;
    reject_group_level_random_effects(model, "conditional_nll_gradient")?;
    reject_non_subject_residual_effect_bindings(model, "conditional_nll_gradient")?;
    telemetry::record_conditional_nll_call(telemetry::ConditionalOrder::Gradient);
    let q = eta.len();
    let sensitivities = eta_first_order_sensitivities(model, subject, eta, generic_ode_solver)?;
    let mut observation_nll_val = 0.0;
    let mut gradient = vec![0.0; q];
    for sensitivity in &sensitivities {
        let endpoint_idx = sensitivity.prediction.endpoint;
        let bindings: Vec<&CompiledResidualEffectBinding> = model
            .residual_effect_bindings
            .iter()
            .filter(|b| b.endpoint == endpoint_idx && b.level == ResidualEffectLevel::Subject)
            .collect();
        // A hidden chain reads its expression logits from the state (issue #385), but its records
        // are scored by the forward recursion below, never one by one.
        if state_likelihood::reads_state(&sensitivity.prediction)
            && !hidden_markov::is_hidden_markov(model.endpoint_residual(endpoint_idx))
        {
            // The likelihood reads the state too (issue #197); the pass carried it over
            // `[fixed_log; eta]`, whose eta tail is this site's coordinate.
            if !bindings.is_empty() {
                return Err(state_and_binding_refusal());
            }
            let residual = model.endpoint_residual(endpoint_idx);
            let pred = ForwardValue {
                value: sensitivity.prediction.prediction,
                derivatives: sensitivity.eta_derivatives.clone(),
            };
            let Some(nll) = state_likelihood::record_nll_mixed_first_order(
                model,
                &sensitivity.prediction,
                residual,
                &pred,
                q,
                None,
            )?
            else {
                continue;
            };
            observation_nll_val += nll.value;
            for (g, d) in gradient.iter_mut().zip(&nll.derivatives) {
                *g += d;
            }
            continue;
        }
        if bindings.is_empty() {
            let residual = model.endpoint_residual(endpoint_idx);
            if hidden_markov::is_hidden_markov(residual) {
                continue;
            }
            let Some((record_nll, d1, _, scale)) =
                record_nll_derivatives(&sensitivity.prediction, residual)?
            else {
                continue;
            };
            observation_nll_val += record_nll;
            for (g, d) in gradient
                .iter_mut()
                .zip(in_record_units(&sensitivity.eta_derivatives, scale).iter())
            {
                *g += d1 * d;
            }
            continue;
        }
        let residual = model.resolved_endpoint_residual(endpoint_idx, eta, &[])?;
        if hidden_markov::is_hidden_markov(&residual) {
            continue;
        }
        let Some((record_nll, joint_gradient, joint_hessian, scale)) =
            record_nll_joint_derivatives(&sensitivity.prediction, &residual)?
        else {
            continue;
        };
        observation_nll_val += record_nll;
        let effects: Vec<(usize, f64)> = bindings
            .iter()
            .map(|b| (b.scale_index, residual.scale_value(b.scale_index)))
            .collect();
        let (g, _) = likelihood_derivatives::reduce_joint_derivatives_to_effects(
            &joint_gradient,
            &joint_hessian,
            &effects,
        );
        for (grad, d) in gradient
            .iter_mut()
            .zip(in_record_units(&sensitivity.eta_derivatives, scale).iter())
        {
            *grad += g[0] * d;
        }
        for (t, binding) in bindings.iter().enumerate() {
            gradient[binding.effect_index] += g[1 + t];
        }
    }
    let (chain_nll, chain_gradient) = hidden_markov::eta_first_order(model, &sensitivities, q)?;
    observation_nll_val += chain_nll;
    for (g, d) in gradient.iter_mut().zip(&chain_gradient) {
        *g += d;
    }
    Ok((observation_nll_val, gradient))
}

/// Individual subject data Fisher Information Matrix F_i = J_i^T \Sigma_i^-1 J_i,
/// excluding the Omega^-1 prior curvature. Evaluated at a specified eta (typically eta = 0
/// for identifiability screening).
pub fn subject_data_fisher_information(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<Vec<f64>>> {
    reject_occasion_level_random_effects(model, "subject_data_fisher_information")?;
    reject_group_level_random_effects(model, "subject_data_fisher_information")?;
    reject_non_subject_residual_effect_bindings(model, "subject_data_fisher_information")?;
    // Issue #22: the Kalman innovation law's exact information in eta, by the sensitivity filter.
    if sde_kalman::applies(model) {
        return sde_kalman::eta_information(
            model,
            subject,
            eta,
            sde_kalman::KalmanInformationRoute::default(),
        );
    }
    model.require_expected_information("subject_data_fisher_information")?;
    let q = eta.len();
    let sensitivities = eta_first_order_sensitivities(model, subject, eta, generic_ode_solver)?;
    let mut information = vec![vec![0.0; q]; q];
    for sensitivity in &sensitivities {
        let prediction = &sensitivity.prediction;
        if matches!(
            prediction.record_state,
            PredictionRecordState::Missing | PredictionRecordState::Excluded
        ) {
            continue;
        }
        let residual = model.resolved_endpoint_residual(prediction.endpoint, eta, &[])?;
        require_scorable_record(prediction, &residual)?;
        let weight = prediction.fisher_weight(&residual)?;
        for (row, left) in information.iter_mut().zip(&sensitivity.eta_derivatives) {
            for (cell, right) in row.iter_mut().zip(&sensitivity.eta_derivatives) {
                *cell += weight * left * right;
            }
        }
        // Issue #81 axis 3 phase 4a: a Subject-level residual-effect binding adds a pure-variance
        // Fisher term (the standard Gaussian-family block-diagonal identity between mean-type and
        // variance-type score directions) from the resolved scale's own dependence on its bound
        // `eta` coordinate. First-derivative only — no new Hessian is needed for an expected
        // (Fisher) weight.
        for binding in model.residual_effect_bindings.iter().filter(|b| {
            b.endpoint == prediction.endpoint && b.level == ResidualEffectLevel::Subject
        }) {
            let (v, dv_dpred, dv_deffect_scale) =
                likelihood_derivatives::variance_and_gradient_at_scale(
                    &residual,
                    prediction.prediction,
                    binding.scale_index,
                );
            // The record's weight above already refused a zero variance (issue #312).
            let v = zero_variance::positive_variance(v, "subject_data_fisher_information")?;
            let s = residual.scale_value(binding.scale_index);
            let dln_v_deffect = dv_deffect_scale * s / v;
            let dln_v_dpred = dv_dpred / v;
            let k = binding.effect_index;
            information[k][k] += 0.5 * dln_v_deffect * dln_v_deffect;
            for (j, dpred_dj) in sensitivity.eta_derivatives.iter().enumerate() {
                let cross = 0.5 * dln_v_deffect * dln_v_dpred * dpred_dj;
                information[k][j] += cross;
                information[j][k] += cross;
            }
        }
    }
    Ok(information)
}

/// Expected (Fisher) information for the conditional mode search: a Gauss-Newton
/// Jacobian-outer-product term for the observation model (exact forward sensitivity of
/// predictions w.r.t. eta, weighted by `ResidualError::fisher_weight` at each included
/// observed/censored row — the same continuous-outcome approximation
/// `mantra-information::expected_fim_eta_zero_decomposition` already applies to censored rows)
/// plus the exact `Omega^-1` prior curvature (the Gaussian eta prior's Hessian is exactly
/// `Omega^-1`, so no finite differencing is needed for that term). SPD by construction whenever
/// the weights are non-negative and Omega is SPD.
#[cfg(test)]
fn eta_fisher_information(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<Vec<f64>>> {
    let q = eta.len();
    let mut information = subject_data_fisher_information(model, subject, eta, generic_ode_solver)?;
    let (lower, free) = model.omega_reduced_lower()?;
    let (omega_inverse_matrix, _logdet) =
        omega_inverse_and_logdet_from_reduced_factor(lower, free, model.omega.len())?;
    for a in 0..q {
        for b in 0..q {
            information[b][a] += omega_inverse_matrix[b][a];
        }
    }
    Ok(information)
}

/// The Cholesky-damped Newton direction for a curvature matrix that may not be positive
/// definite (e.g. an observed Hessian away from the mode): first tries the caller's current
/// (persistent) damping as-is, and only when that fails to produce a PD matrix does it shrink
/// toward the identity by the smallest additional damping that restores a successful Cholesky
/// factorization (Gershgorin lower bound as a *floor*, geometric backoff up to 16 attempts) —
/// issue #154 found that computing the Gershgorin floor unconditionally, every call, forced
/// `damping` up to a wildly pessimistic value on dense (non-diagonally-dominant) curvature the
/// current damping already handled fine, turning Newton steps into near-steepest-descent ones on
/// a perfectly well-conditioned surface. `damping` is caller-owned and persists across outer
/// Newton iterations (classical Levenberg-Marquardt state, Nocedal & Wright §10.2): the
/// Gershgorin bound only raises `*damping` up to the floor it requires this call, it never resets
/// a larger inherited value back down — the caller (`damped_newton_eta_search`) shrinks it after
/// well-accepted steps and grows it after rejected/stalled ones. Whenever this returns `Ok`, the
/// regularized matrix `curvature + damping*I` is PD by construction, so the returned direction is
/// always a genuine descent direction (`gradient · direction = gradient^T H_d^-1 gradient > 0` for
/// nonzero `gradient`). Shared by `evaluate_subject`'s `DampedNewton`/`FisherScoring` loop for
/// every kernel, including `GenericOde` (issue #35 removed the `ode` module's own near-duplicate
/// conditional-mode loop).
pub(crate) fn damped_newton_direction(
    gradient: &[f64],
    curvature: &[Vec<f64>],
    damping: &mut f64,
) -> Result<Vec<f64>> {
    // Try the caller's current (persistent) damping first, before ever computing a Gershgorin
    // floor. On a dense, non-diagonally-dominant curvature — e.g. a rank-one data term plus a
    // diagonal prior, the exact shape exchangeable random effects produce (issue #154) — the
    // Gershgorin bound below can be wildly more pessimistic than the matrix's true minimum
    // eigenvalue (off-diagonal magnitudes scale with `q`, not with how negative any eigenvalue
    // actually is), so unconditionally forcing `damping` up to that floor every call, as this
    // function used to, turns an already-adequately-damped or already-PD Newton step into a
    // near-steepest-descent one on every single outer iteration, not just the ones that need it.
    // Only fall back to the Gershgorin-informed floor and geometric backoff when the current
    // damping genuinely fails to produce a PD matrix. Delegates the actual try-then-fall-back
    // logic to `mantra_model::cholesky_with_damping_floor` (issue #143), which generalizes this
    // exact pattern to any curvature matrix, not just an eta-hat Newton step.
    let lower = mantra_model::cholesky_with_damping_floor(curvature, damping).map_err(|_| {
        MantraError::Numerical("eta Hessian is not positive definite after damping".into())
    })?;
    solve_cholesky(&lower, gradient)
}

/// Outcome of an accepted [`BacktrackingSearch`] step: the new point, plus the objective
/// values at the starting and accepted points — exposed (rather than requiring the caller to
/// recompute them) so `damped_newton_eta_search` can form an actual/predicted reduction ratio for
/// its trust-radius/damping bookkeeping without an extra objective evaluation.
pub(crate) struct LineSearchOutcome {
    pub point: Vec<f64>,
    pub starting_objective: f64,
    pub accepted_objective: f64,
    /// `true` when the full step was taken without the objective confirming it: its predicted
    /// decrease was below the objective's resolution and the candidate was not evaluated (issue
    /// #253), or the candidate was evaluated and could not be told from the starting point
    /// ([`step_is_undecidable`]). `accepted_objective` is then just `starting_objective`.
    pub noise_step: bool,
}

/// The numerical resolution of the population objective `objective` under `policy`: how large
/// a change in it can be told apart from `generic_ode` solver error (`10 x rtol x max(1, |obj|)`,
/// see `ode::objective_noise_floor`), and exactly `0.0` for every other kernel, whose objective
/// is deterministic to rounding. Used by the outer line searches (issue #254) to stop where the
/// Armijo test can no longer be decided.
pub fn population_objective_noise_floor(
    model: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    objective: f64,
) -> f64 {
    ode::objective_noise_floor(model, policy.generic_ode_solver, objective)
}

/// Multiple of `f64::EPSILON * max(1, |objective|)` below which a predicted decrease of one
/// subject's conditional objective cannot be told apart from the rounding error of evaluating it.
/// A Newton step realises half its predicted decrease, and the two evaluations an acceptance
/// test compares may each be off by an ulp or two, so a predicted decrease of a few ulps is
/// undecidable; 8 leaves a factor of two over that. On `fixtures/one_compartment_oral` every
/// value from 2 to 64 gives the same modes and iteration counts at every `eta_tolerance` from
/// `1e-5` to `1e-14` (issue #273), so the result is not sensitive to it.
const CONDITIONAL_OBJECTIVE_ROUNDING_SAFETY: f64 = 8.0;

/// The rounding error of evaluating one subject's conditional objective at the value `objective`:
/// `CONDITIONAL_OBJECTIVE_ROUNDING_SAFETY * f64::EPSILON * max(1, |objective|)`, on every kernel.
///
/// "Deterministic to rounding" is not "exact": an analytical kernel's objective still cannot
/// resolve a decrease of a few ulps. A search that accepts a step only on an observed decrease
/// therefore stalls where the predicted decrease gets that small, which is short of a tight
/// `eta_tolerance` (issue #273: on `fixtures/one_compartment_oral` it gave up with the mode
/// gradient near `4e-7`, at a point whose Newton step predicted a decrease of `1.1e-15` against
/// one ulp of `6.9e-16`, while that step taken unchecked reaches `7e-14`), and short of the
/// default one wherever the conditional curvature is enormous (a numerically singular Omega,
/// where `eta_tolerance = 1e-5` is below what the gradient itself resolves and the search used
/// to end converged or unconverged by rounding luck). Below this floor the searches take the
/// step unevaluated and stop once the gradient no longer halves.
fn conditional_objective_rounding_floor(objective: f64) -> f64 {
    CONDITIONAL_OBJECTIVE_ROUNDING_SAFETY * f64::EPSILON * objective.abs().max(1.0)
}

/// The numerical resolution of one subject's conditional objective in the
/// `DampedNewton`/`FisherScoring` conditional-mode search: the `generic_ode` solver floor
/// (`ode::objective_noise_floor`) where there is one, and never less than
/// [`conditional_objective_rounding_floor`]. `TrustRegion` takes the rounding floor alone: at
/// the solver floor a failed step costs it one solve, not a line search of them (issue #253).
/// The population line searches keep [`population_objective_noise_floor`].
pub fn conditional_objective_resolution(
    model: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    objective: f64,
) -> f64 {
    ode::objective_noise_floor(model, policy.generic_ode_solver, objective)
        .max(conditional_objective_rounding_floor(objective))
}

/// How well a mode-search step's predicted decrease matched the observed one: the agreement ratio
/// the trust-region and damped-Newton searches size their radius and damping by.
///
/// The ratio is formed only where the objective resolves the predicted decrease (`floor`, its
/// numerical resolution where the step started). Below that the observed change is rounding and
/// the quotient is rounding over the prediction, so the step is scored by whether the objective
/// fell. The comparison used to be withheld below an absolute `1e-14` instead (issue #278), which
/// is under the rounding of any objective larger than about fifty, and a conditional objective
/// is as large as the units of its data make it: one rounding quantum of an objective of `1e6`
/// is `1e-10`, and a step predicted to gain `1e-9` there was scored as a tenth as good as
/// predicted, its radius cut and its damping raised.
fn agreement_ratio(starting: f64, accepted: f64, predicted: f64, floor: f64) -> f64 {
    if predicted.abs() > floor {
        (starting - accepted) / predicted
    } else if accepted < starting {
        1.0
    } else {
        0.0
    }
}

/// Relative size of the band around a conditional objective's value inside which two evaluations
/// of it are not ordered: `1e-12 * max(1, |objective|)`.
///
/// [`conditional_objective_rounding_floor`] is the rounding of the final sum, a few ulps, and
/// below it a step is taken without asking. The objective's real error can be orders larger than
/// that and is not known in advance: a residual standardized by a small sigma carries its
/// prediction's rounding error multiplied by `prediction / sigma`, summed over the subject's
/// records. Between the floor and this band the objective is therefore asked, and believed when
/// it confirms the step; when it does not, and the point it was asked about is inside the band
/// too, the refusal is not evidence ([`step_is_undecidable`]).
pub(crate) const CONDITIONAL_OBJECTIVE_ROUNDOFF_SLACK: f64 = 1e-12;

/// [`CONDITIONAL_OBJECTIVE_ROUNDOFF_SLACK`] at the value `objective`.
pub(crate) fn conditional_objective_roundoff_slack(objective: f64) -> f64 {
    CONDITIONAL_OBJECTIVE_ROUNDOFF_SLACK * objective.abs().max(1.0)
}

/// Whether a full step the objective did not confirm is one it could not have judged: the
/// decrease the step predicts and the change the objective showed are both inside the band its
/// own error occupies ([`conditional_objective_roundoff_slack`]).
///
/// Such a step is taken as a noise step, on the same terms as one below the rounding floor: the
/// gradient, which comes from the sensitivity equations and stays informative, decides at the
/// next point whether the search goes on. A search that instead backtracks it shortens a step
/// whose only fault is the objective's resolution until nothing is left of it, and ends
/// unconverged one Newton step from its mode. Issue #280: in the `validation/multi_endpoint` fit,
/// at an Omega variance of `2.8e-13`, a step predicting a decrease of `7.1e-14` on an objective
/// of `-4.24` (rounding floor `7.5e-15`) measured `+3.0e-14`; twenty halvings and twenty radius
/// reductions later, 420 evaluations, the search gave up with the eta gradient at `0.89`, where
/// the step itself leaves it at `1e-12`. The same merit rule is
/// `occasion_execution::LineSearchMerit::ObjectiveValueWithRoundoffSlack`, whose candidates carry
/// their gradient and are checked on the spot.
///
/// Only a Newton step can be one ([`SearchStep`]). A step shortened by its radius or its damping
/// predicts a small decrease because it is short, wherever the search is, and one short enough
/// leaves the objective inside the band too: taken for a step at the objective's resolution, it
/// would end a search that has merely stalled as one that converged there.
pub(crate) fn step_is_undecidable(current: f64, candidate: f64, predicted_decrease: f64) -> bool {
    let slack = conditional_objective_roundoff_slack(current);
    predicted_decrease.abs() <= slack && candidate.is_finite() && candidate <= current + slack
}

/// What a conditional-mode search's step is, for [`step_is_undecidable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SearchStep {
    /// The Newton step itself: undamped and inside the step radius.
    Newton,
    /// A step its damping or its radius made shorter than the Newton step.
    Shortened,
}

/// Backtracking line search along `direction` from `eta`, halving the step until an Armijo
/// sufficient-decrease condition is satisfied or 20 attempts are exhausted (`None`). Requires
/// `gradient · direction > 0` (guaranteed whenever `direction` came from
/// [`damped_newton_direction`], which only ever returns genuine descent directions) so the Armijo
/// condition is always satisfiable for small enough `alpha`. Shared by `evaluate_subject` for
/// every kernel.
///
/// It names the point it needs the objective at ([`Self::at`]) and takes the value
/// ([`Self::advance`]), so that one set of decisions serves a subject searched alone and many
/// searched together (issue #480).
///
/// `noise_floor` maps the objective value at `eta` to the smallest decrease the objective can
/// resolve (see [`conditional_objective_resolution`]: the solver floor for `generic_ode`, the
/// rounding error of the objective otherwise). When the predicted decrease
/// `gradient · direction` is below it, the Armijo test cannot be decided — the objective carries
/// solver or rounding error of that size — and each retry would
/// burn a whole-subject solve (issue #253: 21 solves per failed search, ~77% of line-search
/// solves on `warfarin_ode_laplace`). The full step is taken instead, unevaluated, and flagged
/// [`LineSearchOutcome::noise_step`] so the caller can decide when to stop.
///
/// A Newton step (`step`) the objective was asked about and could not judge
/// ([`step_is_undecidable`]) is taken on the same terms, after its one evaluation.
struct BacktrackingSearch {
    eta: Vec<f64>,
    direction: Vec<f64>,
    directional_derivative: f64,
    armijo_c1: f64,
    step: SearchStep,
    /// The objective at `eta`, once it is known.
    current: Option<f64>,
    alpha: f64,
    trial: u64,
    candidate: Vec<f64>,
}

impl BacktrackingSearch {
    /// The step lengths tried.
    const TRIALS: u64 = 20;

    fn new(
        eta: Vec<f64>,
        direction: Vec<f64>,
        gradient: &[f64],
        armijo_c1: f64,
        step: SearchStep,
    ) -> Self {
        let directional_derivative = gradient.iter().zip(&direction).map(|(g, d)| g * d).sum();
        Self {
            eta,
            direction,
            directional_derivative,
            armijo_c1,
            step,
            current: None,
            alpha: 1.0,
            trial: 0,
            candidate: Vec::new(),
        }
    }

    /// Where the search needs the objective next.
    fn at(&self) -> &[f64] {
        match self.current {
            None => &self.eta,
            Some(_) => &self.candidate,
        }
    }

    /// Takes the objective at [`Self::at`]: the search's end, or `None` where it goes on. A
    /// failure at the starting point is the search's; one at a candidate refuses the candidate.
    fn advance(
        &mut self,
        value: Result<f64>,
        noise_floor: impl Fn(f64) -> f64,
    ) -> Result<Option<Option<LineSearchOutcome>>> {
        let Some(current) = self.current else {
            let current = value?;
            self.propose();
            if self.directional_derivative.abs() < noise_floor(current) {
                telemetry::record_line_search(telemetry::LineSearchEnd::NoiseStep);
                return Ok(Some(Some(self.outcome(current, current, true))));
            }
            self.current = Some(current);
            return Ok(None);
        };
        if let Ok(value) = value {
            if value.is_finite()
                && value <= current - self.armijo_c1 * self.alpha * self.directional_derivative
            {
                telemetry::record_line_search(telemetry::LineSearchEnd::Accepted {
                    trials: self.trial,
                });
                return Ok(Some(Some(self.outcome(current, value, false))));
            }
            if self.trial == 1
                && self.step == SearchStep::Newton
                && step_is_undecidable(current, value, self.directional_derivative)
            {
                telemetry::record_line_search(telemetry::LineSearchEnd::Undecided);
                return Ok(Some(Some(self.outcome(current, current, true))));
            }
        }
        if self.trial == Self::TRIALS {
            telemetry::record_line_search(telemetry::LineSearchEnd::Exhausted {
                trials: Self::TRIALS,
            });
            return Ok(Some(None));
        }
        self.alpha *= 0.5;
        self.propose();
        Ok(None)
    }

    /// The next candidate, at the current step length.
    fn propose(&mut self) {
        self.trial += 1;
        let alpha = self.alpha;
        self.candidate.clear();
        self.candidate.extend(
            self.eta
                .iter()
                .zip(&self.direction)
                .map(|(x, d)| x - alpha * d),
        );
    }

    fn outcome(&mut self, starting: f64, accepted: f64, noise_step: bool) -> LineSearchOutcome {
        LineSearchOutcome {
            point: std::mem::take(&mut self.candidate),
            starting_objective: starting,
            accepted_objective: accepted,
            noise_step,
        }
    }
}

/// A [`BacktrackingSearch`] run on `objective` to its end.
#[cfg(test)]
pub(crate) fn backtracking_line_search<F: Fn(&[f64]) -> Result<f64>, N: Fn(f64) -> f64>(
    objective: F,
    noise_floor: N,
    eta: &[f64],
    direction: &[f64],
    gradient: &[f64],
    armijo_c1: f64,
    step: SearchStep,
) -> Result<Option<LineSearchOutcome>> {
    let mut search =
        BacktrackingSearch::new(eta.to_vec(), direction.to_vec(), gradient, armijo_c1, step);
    loop {
        let value = objective(search.at());
        if let Some(end) = search.advance(value, &noise_floor)? {
            return Ok(end);
        }
    }
}

/// Exact positive root `tau` of `||step + tau*p||^2 = delta^2` — the flat-Euclidean boundary
/// intersection used by [`eta_steihaug_toint_tcg`]. No metric weighting: see
/// `EtaOptimizerMode::TrustRegion`'s doc comment for why the per-subject eta coordinate needs
/// none (unlike `mantra-fit::rtr`'s population-level Riemannian tCG, which this mirrors
/// algorithmically but not numerically — the two are independent implementations at different
/// scales, not a shared/reused solver, since `mantra-engine` sits below `mantra-fit`).
fn eta_boundary_intersection(step: &[f64], p: &[f64], delta: f64) -> f64 {
    let p_dot_p: f64 = p.iter().map(|v| v * v).sum();
    let step_dot_p: f64 = step.iter().zip(p).map(|(s, pi)| s * pi).sum();
    let step_dot_step: f64 = step.iter().map(|v| v * v).sum();
    let c = step_dot_step - delta * delta;
    if p_dot_p <= 1e-16 {
        return 0.0;
    }
    let disc = (step_dot_p * step_dot_p - p_dot_p * c).max(0.0);
    (-step_dot_p + disc.sqrt()) / p_dot_p
}

/// Plain (non-Riemannian) Steihaug-Toint truncated CG: solves
/// `min_{||s|| <= delta} g^T s + 0.5 s^T H s` for the per-subject eta trust-region subproblem.
/// Positive-curvature directions take an interior CG step; non-positive curvature or a step that
/// would exit the trust region instead follows the current direction to the exact boundary via
/// [`eta_boundary_intersection`] and stops there. Returns `(step, hit_boundary)`, where `step` is
/// meant to be *added* to the current point (matching `mantra-fit::rtr`'s `x + eta` convention —
/// the opposite sign convention from [`damped_newton_direction`], which callers subtract).
///
/// The iteration stops once the model's residual gradient is under `cg_tolerance` in
/// `residual_norm`, the norm the caller's own convergence test is in (issue #278). A search runs
/// in coordinates where the prior is the identity and stops on the gradient with respect to the
/// latent vector, `L^-T` times the one here. Measured in the searched coordinates instead, the
/// residual along a direction whose prior pivot has collapsed is negligible at any tolerance while
/// it is the whole of the norm the search is held to, and the search then ends on a step the
/// objective cannot resolve with that gradient still standing (`0.095` at a correlation gap of
/// `1e-17` in `validation/conditional_mode_resolution`, where a Newton search reaches `1e-6`).
fn eta_steihaug_toint_tcg(
    gradient: &[f64],
    hessian: &[Vec<f64>],
    delta: f64,
    cg_tolerance: f64,
    residual_norm: &dyn Fn(&[f64]) -> f64,
) -> (Vec<f64>, bool) {
    let d = gradient.len();
    let mut step = vec![0.0; d];
    let mut r = gradient.to_vec();
    let mut p: Vec<f64> = r.iter().map(|&ri| -ri).collect();
    let mut r_dot_r: f64 = r.iter().map(|v| v * v).sum();
    if residual_norm(&r) < cg_tolerance {
        return (step, false);
    }

    for _ in 0..d.max(1) {
        let mut hp = vec![0.0; d];
        for i in 0..d {
            let mut sum = 0.0;
            for j in 0..d {
                sum += hessian[i][j] * p[j];
            }
            hp[i] = sum;
        }
        let kappa: f64 = (0..d).map(|i| p[i] * hp[i]).sum();

        if kappa <= 0.0 {
            let tau = eta_boundary_intersection(&step, &p, delta);
            for i in 0..d {
                step[i] += tau * p[i];
            }
            return (step, true);
        }

        let alpha = r_dot_r / kappa;
        let next_step: Vec<f64> = step.iter().zip(&p).map(|(s, pi)| s + alpha * pi).collect();
        let next_norm_sq: f64 = next_step.iter().map(|v| v * v).sum();
        if next_norm_sq >= delta * delta {
            let tau = eta_boundary_intersection(&step, &p, delta);
            for i in 0..d {
                step[i] += tau * p[i];
            }
            return (step, true);
        }
        step = next_step;

        for i in 0..d {
            r[i] += alpha * hp[i];
        }
        let next_r_dot_r: f64 = r.iter().map(|v| v * v).sum();
        if residual_norm(&r) < cg_tolerance {
            return (step, false);
        }
        let beta = next_r_dot_r / r_dot_r;
        for i in 0..d {
            p[i] = -r[i] + beta * p[i];
        }
        r_dot_r = next_r_dot_r;
    }
    (step, false)
}

struct TrustRegionOutcome {
    point: Vec<f64>,
    iterations: usize,
    converged: bool,
    /// `converged` is `true` but the gradient norm is still above `tolerance`: the search stopped
    /// because a step below the objective's resolution no longer halved it.
    stopped_at_noise_floor: bool,
    gradient_norm: Option<f64>,
}

struct TrustRegionFailure {
    error: MantraError,
    iterations: usize,
    point: Vec<f64>,
    gradient_norm: Option<f64>,
}

/// Per-subject conditional-mode search under `EtaOptimizerMode::TrustRegion`: plain
/// (non-Riemannian) Steihaug-Toint trust-region steps on the exact observed Hessian, with radius
/// bookkeeping mirroring `mantra-fit::rtr`'s population-level optimizer exactly (shrink
/// `rho<0.25`, grow `rho>0.75` when the step used most of the radius, accept `rho>1e-4`; initial
/// `delta=1.0`, `delta_min=1e-12`, `delta_max=100.0`). Generic over the coordinate space via
/// `objective`/`gradient_hessian` closures (mirroring [`BacktrackingSearch`]'s closure
/// convention) so both the identifiability-subspace loop and the full-dimension loop in
/// [`evaluate_subject_detailed_inner`] can share one implementation without duplicating the
/// accept/reject bookkeeping.
///
/// `noise_floor` is the objective's rounding error at a value (see
/// [`conditional_objective_rounding_floor`]). A step whose predicted reduction is below it cannot be
/// judged by `rho`, so it is taken unevaluated with the radius left alone, exactly as
/// [`BacktrackingSearch`]'s noise step is, and the search stops (converged, flagged) once
/// such a step no longer halves the gradient.
///
/// `gradient_norm_of` is the norm the search stops on and reports (see [`SearchNorms`]). The
/// trust region itself is a ball in the coordinates searched.
fn trust_region_eta_search<
    Obj: Fn(&[f64]) -> Result<f64>,
    Noise: Fn(f64) -> f64,
    GradHess: Fn(&[f64]) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)>,
>(
    objective: Obj,
    noise_floor: Noise,
    gradient_hessian: GradHess,
    initial: &[f64],
    tolerance: f64,
    max_iterations: usize,
    gradient_norm_of: &dyn Fn(&[f64]) -> f64,
) -> std::result::Result<TrustRegionOutcome, TrustRegionFailure> {
    const DELTA_MIN: f64 = 1e-12;
    const DELTA_MAX: f64 = 100.0;

    let mut point = initial.to_vec();
    let mut delta = 1.0_f64;
    let mut converged = false;
    let mut stopped_at_noise_floor = false;
    let mut pending_noise_step_from: Option<f64> = None;
    let mut iterations = 0;
    let mut last_gradient_norm = None;

    for iteration in 0..max_iterations {
        iterations = iteration + 1;
        let (current_obj, gradient, hessian) = match gradient_hessian(&point) {
            Ok(res) => res,
            Err(err) => {
                return Err(TrustRegionFailure {
                    error: err,
                    iterations,
                    point,
                    gradient_norm: last_gradient_norm,
                });
            }
        };
        let gradient_norm = gradient_norm_of(&gradient);
        last_gradient_norm = Some(gradient_norm);
        if gradient_norm <= tolerance {
            converged = true;
            break;
        }
        if let Some(previous_norm) = pending_noise_step_from.take() {
            if gradient_norm >= 0.5 * previous_norm {
                converged = true;
                stopped_at_noise_floor = true;
                break;
            }
        }
        if delta <= DELTA_MIN {
            break;
        }

        // The subproblem is solved in the searched coordinates, to a tolerance relative to the
        // gradient's norm in the measure this search stops on.
        let cg_tolerance = 0.1_f64.min(gradient_norm.sqrt()) * gradient_norm;
        let (step, hit_boundary) =
            eta_steihaug_toint_tcg(&gradient, &hessian, delta, cg_tolerance, gradient_norm_of);
        let step_norm = step.iter().map(|v| v * v).sum::<f64>().sqrt();

        let dim = gradient.len();
        let mut h_step = vec![0.0; dim];
        for i in 0..dim {
            for j in 0..dim {
                h_step[i] += hessian[i][j] * step[j];
            }
        }
        let g_dot_step: f64 = gradient.iter().zip(&step).map(|(g, s)| g * s).sum();
        let step_h_step: f64 = step.iter().zip(&h_step).map(|(s, hs)| s * hs).sum();
        let pred_reduction = -g_dot_step - 0.5 * step_h_step;

        let candidate: Vec<f64> = point.iter().zip(&step).map(|(x, s)| x + s).collect();
        if pred_reduction.abs() < noise_floor(current_obj) {
            pending_noise_step_from = Some(gradient_norm);
            point = candidate;
            continue;
        }
        let candidate_obj = objective(&candidate);

        let rho = match candidate_obj {
            Ok(obj) => agreement_ratio(current_obj, obj, pred_reduction, noise_floor(current_obj)),
            Err(_) => 0.0,
        };
        // A Newton step the objective was asked about and could not judge is a noise step too,
        // and says nothing about the radius.
        if rho <= 1e-4
            && !hit_boundary
            && candidate_obj
                .as_ref()
                .is_ok_and(|&obj| step_is_undecidable(current_obj, obj, pred_reduction))
        {
            pending_noise_step_from = Some(gradient_norm);
            point = candidate;
            continue;
        }

        if rho < 0.25 {
            delta = (0.25 * delta).max(DELTA_MIN);
        } else if rho > 0.75 && (hit_boundary || step_norm >= 0.8 * delta) {
            delta = (2.0 * delta).min(DELTA_MAX);
        }

        if rho > 1e-4 {
            point = candidate;
        }
    }

    Ok(TrustRegionOutcome {
        point,
        iterations,
        converged,
        stopped_at_noise_floor,
        gradient_norm: last_gradient_norm,
    })
}

/// The norms a conditional-mode search measures in, when it runs in other coordinates than the
/// random effects themselves (issue #280).
///
/// The search runs in the basis where the eta prior is the identity, which is where its linear
/// algebra is well scaled. What it stops on and reports is still the norm of the conditional
/// objective's gradient with respect to eta, and what its step radius bounds is still the length
/// of the step in eta, as before the search moved basis: `eta_tolerance` and the radius constants
/// keep their meaning, and a search of a well-conditioned problem ends where it did.
#[derive(Clone, Copy)]
struct SearchNorms<'a> {
    /// The norm of a gradient in the searched coordinates.
    gradient: &'a dyn Fn(&[f64]) -> f64,
    /// The length of a step in the searched coordinates.
    step: &'a dyn Fn(&[f64]) -> f64,
}

#[cfg(test)]
impl SearchNorms<'static> {
    /// Both Euclidean in the searched coordinates: a search in eta itself.
    const EUCLIDEAN: Self = Self {
        gradient: &|v| v.iter().map(|x| x * x).sum::<f64>().sqrt(),
        step: &|v| v.iter().map(|x| x * x).sum::<f64>().sqrt(),
    };
}

/// Per-iteration gradient/curvature result shared by [`damped_newton_eta_search`]'s
/// `GradCurv` closures and their call sites: the exact gradient and curvature at a point, plus
/// the exact-Hessian [`SubjectModeCarrier`] when available (`Some` for `DampedNewton`, always
/// `None` for `FisherScoring`), or the classified error on failure.
type GradientCurvatureResult = std::result::Result<
    (Vec<f64>, Vec<Vec<f64>>, Option<SubjectModeCarrier>),
    (MantraError, SubjectErrorKind),
>;

struct DampedNewtonSearchOutcome {
    point: Vec<f64>,
    iterations: usize,
    converged: bool,
    /// `converged` is `true` but the gradient norm is still above `tolerance`: the search stopped
    /// because a noise-floor step (see [`BacktrackingSearch`]) no longer halved it.
    stopped_at_noise_floor: bool,
    gradient_norm: Option<f64>,
    last_eval: Option<SubjectModeCarrier>,
}

struct DampedNewtonSearchFailure {
    error: MantraError,
    error_kind: SubjectErrorKind,
    iterations: usize,
    point: Vec<f64>,
    gradient_norm: Option<f64>,
}

/// Standard Armijo sufficient-decrease constant (Nocedal & Wright §3.1) for
/// [`BacktrackingSearch`]'s accept condition.
const DAMPED_NEWTON_ARMIJO_C1: f64 = 1e-4;

/// Ceiling on the Levenberg-Marquardt damping [`damped_newton_eta_search`] carries across
/// iterations: once damping this large still can't produce an accepted step, further escalation
/// is not going to help, so the search bails out early rather than burning the remaining
/// iterations — the same early-exit role `trust_region_eta_search`'s `delta <= DELTA_MIN` plays.
const DAMPED_NEWTON_DAMPING_CEILING: f64 = 1e12;

/// Initial/min/max step-length cap `damped_newton_eta_search` carries across iterations,
/// reusing `trust_region_eta_search`'s exact already-validated constants for this same flat,
/// unweighted per-subject eta coordinate (see [`eta_boundary_intersection`]'s doc comment: no
/// metric weighting is needed at this scale). Armijo sufficient-decrease alone bounds *how much
/// the objective must improve*, not *how far a single step may travel* — on a stiff surface a
/// full, undamped-enough Newton direction can still satisfy Armijo while jumping many units past
/// the true mode into a region where the *next* iteration's second-order-sensitivity evaluation
/// numerically fails (issue #150's seed-`1.0` divergence to `eta=18.5`), even though the cheaper
/// 0th-order objective the line search itself checks stayed finite there. Capping step length
/// directly, independent of the damping/Armijo bookkeeping above, closes that gap.
const DAMPED_NEWTON_INITIAL_RADIUS: f64 = 1.0;
const DAMPED_NEWTON_RADIUS_MIN: f64 = 1e-12;
const DAMPED_NEWTON_RADIUS_MAX: f64 = 100.0;

/// Per-subject conditional-mode search under `EtaOptimizerMode::DampedNewton` or
/// `::FisherScoring`: Cholesky-damped Newton steps, length-capped to a persistent trust radius,
/// with an Armijo-backtracking line search. Both the Levenberg-Marquardt damping and the step
/// radius are caller-owned and persist across outer iterations, driven by one quality signal —
/// the actual/predicted-reduction ratio `rho` for the step actually taken against the raw
/// (undamped) curvature, exactly as `trust_region_eta_search` computes it: `rho<0.25` shrinks
/// both (the local quadratic model was a poor predictor), `rho>0.75` shrinks the damping and, when
/// the step also used most/all of the radius, grows the radius (the model was accurate and the
/// radius was the binding constraint). Fixes issue #150: the previous per-call-fresh Gershgorin damping (see
/// [`damped_newton_direction`]) combined with a bare `objective decreased at all` line-search
/// accept rule (see [`BacktrackingSearch`]) let `DampedNewton` accept a long run of
/// negligible-progress steps on stiff `generic_ode` surfaces, exhausting `eta_max_iterations`
/// without ever reaching a stationary point on some seeds, while an unbounded full Newton step
/// from other seeds could satisfy Armijo yet still travel far enough to break the next
/// iteration's numerical evaluation. An earlier version of this function grew/shrunk purely from
/// whether the accepted step was uncapped and full-length (`alpha>=1`); that proxy was wrong in
/// exactly the case that matters here — it never grows the radius on a *capped* step, even one
/// that matched the quadratic model well, so on a stiff surface where most raw Newton steps are
/// oversized it perpetually shrinks the radius to its floor and exits early. Generic over
/// `objective`/`gradient_curvature` closures the same way [`trust_region_eta_search`] is, so both
/// the identifiability-subspace loop and the full-dimension loop in
/// [`evaluate_subject_detailed_inner`] share one implementation. `gradient_curvature` also
/// returns the exact-Hessian [`SubjectModeCarrier`] when available (`DampedNewton`; always `None`
/// under `FisherScoring`, whose curvature is the Fisher information instead) so the caller can
/// reuse the last iteration's exact Hessian at convergence instead of recomputing it, matching
/// prior behavior.
///
/// `norms` gives the gradient norm the search stops on and reports, and the step length its
/// radius caps (see [`SearchNorms`]).
fn damped_newton_eta_search<
    Obj: Fn(&[f64]) -> Result<f64>,
    Noise: Fn(f64) -> f64,
    GradCurv: FnMut(&[f64]) -> GradientCurvatureResult,
>(
    objective: Obj,
    noise_floor: Noise,
    mut gradient_curvature: GradCurv,
    initial: &[f64],
    tolerance: f64,
    max_iterations: usize,
    norms: SearchNorms<'_>,
) -> std::result::Result<DampedNewtonSearchOutcome, DampedNewtonSearchFailure> {
    let mut search = DampedNewtonSearch::new(initial.to_vec(), tolerance, max_iterations);
    loop {
        match search.need() {
            Some(ModePass::Curvature) => {
                let read = gradient_curvature(search.at());
                search.take_curvature(read, norms)?;
            }
            Some(ModePass::Objective) => {
                let value = objective(search.at());
                search.take_objective(value, &noise_floor, norms)?;
            }
            None => return Ok(search.finish()),
        }
    }
}

/// The pass a conditional-mode search needs next, at its own [`DampedNewtonSearch::at`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModePass {
    /// The conditional objective alone.
    Objective,
    /// Its gradient and curvature.
    Curvature,
}

/// [`damped_newton_eta_search`] as a machine that names the pass it needs next and takes its
/// result. Every decision of the search is here, so a subject searched alone and many searched
/// together, a pass of each at a time, take the same steps (issue #480).
struct DampedNewtonSearch {
    point: Vec<f64>,
    tolerance: f64,
    max_iterations: usize,
    damping: f64,
    radius: f64,
    converged: bool,
    iterations: usize,
    last_gradient_norm: Option<f64>,
    last_eval: Option<SubjectModeCarrier>,
    stopped_at_noise_floor: bool,
    /// Gradient norm at the point a noise-floor step was taken from, while the next gradient is
    /// still pending.
    pending_noise_step_from: Option<f64>,
    stage: DampedNewtonStage,
}

enum DampedNewtonStage {
    Curvature,
    LineSearch(DampedNewtonStep),
    Ended,
}

/// The step a line search is judging, with the local model that proposed it.
struct DampedNewtonStep {
    search: BacktrackingSearch,
    gradient: Vec<f64>,
    curvature: Vec<Vec<f64>>,
    gradient_norm: f64,
    capped: bool,
}

impl DampedNewtonSearch {
    fn new(initial: Vec<f64>, tolerance: f64, max_iterations: usize) -> Self {
        let mut search = Self {
            point: initial,
            tolerance,
            max_iterations,
            damping: 0.0,
            radius: DAMPED_NEWTON_INITIAL_RADIUS,
            converged: false,
            iterations: 0,
            last_gradient_norm: None,
            last_eval: None,
            stopped_at_noise_floor: false,
            pending_noise_step_from: None,
            stage: DampedNewtonStage::Ended,
        };
        search.next_iteration();
        search
    }

    /// The pass the search needs, or `None` where it has ended.
    fn need(&self) -> Option<ModePass> {
        match &self.stage {
            DampedNewtonStage::Curvature => Some(ModePass::Curvature),
            DampedNewtonStage::LineSearch(_) => Some(ModePass::Objective),
            DampedNewtonStage::Ended => None,
        }
    }

    /// Where it needs it.
    fn at(&self) -> &[f64] {
        match &self.stage {
            DampedNewtonStage::LineSearch(step) => step.search.at(),
            DampedNewtonStage::Curvature | DampedNewtonStage::Ended => &self.point,
        }
    }

    fn next_iteration(&mut self) {
        self.stage = if self.iterations < self.max_iterations {
            self.iterations += 1;
            DampedNewtonStage::Curvature
        } else {
            DampedNewtonStage::Ended
        };
    }

    fn failure(&mut self, error: MantraError, kind: SubjectErrorKind) -> DampedNewtonSearchFailure {
        self.stage = DampedNewtonStage::Ended;
        DampedNewtonSearchFailure {
            error,
            error_kind: kind,
            iterations: self.iterations,
            point: std::mem::take(&mut self.point),
            gradient_norm: self.last_gradient_norm,
        }
    }

    /// Takes the gradient and curvature at the point.
    fn take_curvature(
        &mut self,
        read: GradientCurvatureResult,
        norms: SearchNorms<'_>,
    ) -> std::result::Result<(), DampedNewtonSearchFailure> {
        // Ended, unless the end of this pass proposes a step.
        self.stage = DampedNewtonStage::Ended;
        let (gradient, curvature, eval) = match read {
            Ok(read) => read,
            Err((error, kind)) => return Err(self.failure(error, kind)),
        };
        if eval.is_some() {
            self.last_eval = eval;
        }

        let gradient_norm = (norms.gradient)(&gradient);
        self.last_gradient_norm = Some(gradient_norm);
        if gradient_norm <= self.tolerance {
            self.converged = true;
            return Ok(());
        }
        // A noise-floor step moved the point without an objective check. Gradients come from the
        // sensitivity equations and stay informative below the objective's resolution, so keep
        // stepping while the gradient at least halves, and stop (the mode is as precise as the
        // objective allows) once it does not.
        if let Some(previous_norm) = self.pending_noise_step_from.take() {
            if gradient_norm >= 0.5 * previous_norm {
                self.converged = true;
                self.stopped_at_noise_floor = true;
                return Ok(());
            }
        }
        if self.damping > DAMPED_NEWTON_DAMPING_CEILING || self.radius <= DAMPED_NEWTON_RADIUS_MIN {
            return Ok(());
        }

        let mut direction = match damped_newton_direction(&gradient, &curvature, &mut self.damping)
        {
            Ok(direction) => direction,
            Err(error) => return Err(self.failure(error, SubjectErrorKind::CurvatureSolveFailed)),
        };
        let direction_norm = (norms.step)(&direction);
        let capped = direction_norm > self.radius;
        if capped && direction_norm > 0.0 {
            let scale = self.radius / direction_norm;
            for component in &mut direction {
                *component *= scale;
            }
        }
        let step = if capped || self.damping > 0.0 {
            SearchStep::Shortened
        } else {
            SearchStep::Newton
        };
        self.stage = DampedNewtonStage::LineSearch(DampedNewtonStep {
            search: BacktrackingSearch::new(
                self.point.clone(),
                direction,
                &gradient,
                DAMPED_NEWTON_ARMIJO_C1,
                step,
            ),
            gradient,
            curvature,
            gradient_norm,
            capped,
        });
        Ok(())
    }

    /// Takes the objective at the line search's point.
    fn take_objective(
        &mut self,
        value: Result<f64>,
        noise_floor: impl Fn(f64) -> f64,
        norms: SearchNorms<'_>,
    ) -> std::result::Result<(), DampedNewtonSearchFailure> {
        let DampedNewtonStage::LineSearch(from) = &mut self.stage else {
            unreachable!("the search asked for no objective");
        };
        let end = match from.search.advance(value, &noise_floor) {
            Ok(None) => return Ok(()),
            Ok(Some(end)) => end,
            Err(error) => return Err(self.failure(error, SubjectErrorKind::LineSearchFailed)),
        };
        match end {
            // No objective was evaluated at the new point, so there is no actual reduction to
            // form `rho` from: leave the radius and damping alone.
            Some(outcome) if outcome.noise_step => {
                self.pending_noise_step_from = Some(from.gradient_norm);
                self.point = outcome.point;
            }
            Some(outcome) => {
                // Actual/predicted-reduction ratio for the step actually taken, against the raw
                // (undamped) curvature — same quality signal `trust_region_eta_search` uses to
                // grow/shrink its own radius, reused here to drive both the step-length radius
                // and the Levenberg-Marquardt damping from one principled source instead of the
                // coarser "was alpha==1" proxy (which grows the radius even when a capped step
                // made excellent progress, and shrinks it even when an uncapped step made none).
                let step: Vec<f64> = outcome
                    .point
                    .iter()
                    .zip(&self.point)
                    .map(|(new, old)| new - old)
                    .collect();
                let step_norm = (norms.step)(&step);
                let mut h_step = vec![0.0; step.len()];
                for (h, row) in h_step.iter_mut().zip(&from.curvature) {
                    for (c, s) in row.iter().zip(&step) {
                        *h += c * s;
                    }
                }
                let g_dot_step: f64 = from.gradient.iter().zip(&step).map(|(g, s)| g * s).sum();
                let step_h_step: f64 = step.iter().zip(&h_step).map(|(s, hs)| s * hs).sum();
                let pred_reduction = -g_dot_step - 0.5 * step_h_step;
                let rho = agreement_ratio(
                    outcome.starting_objective,
                    outcome.accepted_objective,
                    pred_reduction,
                    noise_floor(outcome.starting_objective),
                );

                if rho < 0.25 {
                    self.radius = (self.radius * 0.25).max(DAMPED_NEWTON_RADIUS_MIN);
                    self.damping *= 10.0;
                } else if rho > 0.75 {
                    // Damping relaxes on every well-predicted step; only the radius growth is
                    // gated on the step having used the radius. Gating both on the radius left
                    // the Gershgorin floor `damped_newton_direction` sets at an indefinite cold
                    // start (~1e4) permanently in place: the resulting tiny steps never reach
                    // 0.8 * radius, so damping never decayed and the search crept along at
                    // steepest-descent length until the iteration cap (issue #190).
                    if from.capped || step_norm >= 0.8 * self.radius {
                        self.radius = (self.radius * 2.0).min(DAMPED_NEWTON_RADIUS_MAX);
                    }
                    self.damping *= 0.1;
                }
                self.point = outcome.point;
            }
            None => {
                self.radius = (self.radius * 0.25).max(DAMPED_NEWTON_RADIUS_MIN);
                self.damping *= 10.0;
            }
        }
        self.next_iteration();
        Ok(())
    }

    fn finish(self) -> DampedNewtonSearchOutcome {
        DampedNewtonSearchOutcome {
            point: self.point,
            iterations: self.iterations,
            converged: self.converged,
            stopped_at_noise_floor: self.stopped_at_noise_floor,
            gradient_norm: self.last_gradient_norm,
            last_eval: self.last_eval,
        }
    }
}

fn classify_subject_error(err: &MantraError) -> SubjectErrorKind {
    match err {
        MantraError::OdeSolverFailure { kind, .. } => SubjectErrorKind::OdeSolverFailure(*kind),
        MantraError::Numerical(msg) => {
            if msg.starts_with(zero_variance::ZERO_RESIDUAL_VARIANCE) {
                SubjectErrorKind::ZeroResidualVariance
            } else if msg.contains("unidentifiable") {
                SubjectErrorKind::UnidentifiableRandomEffect
            } else if msg.contains("positive definite") || msg.contains("Cholesky") {
                SubjectErrorKind::NonPositiveDefiniteHessian
            } else if msg.contains("diverg")
                || msg.contains("step size")
                || msg.contains("NaN")
                || msg.contains("infinite")
            {
                SubjectErrorKind::NumericalDivergence
            } else if msg.contains("prediction") {
                SubjectErrorKind::PredictionFailed
            } else {
                SubjectErrorKind::Other
            }
        }
        MantraError::Unsupported(_) => SubjectErrorKind::Unsupported,
        _ => SubjectErrorKind::Other,
    }
}

struct SubspaceProjection {
    identified: Vec<usize>,
    unidentifiable: Vec<usize>,
    clamped_names: Vec<String>,
    w: Vec<Vec<f64>>,
    q: usize,
    q_a: usize,
}

impl SubspaceProjection {
    fn new(
        model: &ExecutableModelPlan,
        identified: Vec<usize>,
        unidentifiable: Vec<usize>,
    ) -> Result<Self> {
        let q = model.eta_dimension();
        let q_a = identified.len();
        let q_u = unidentifiable.len();
        let clamped_names = unidentifiable
            .iter()
            .map(|&k| model.eta_ids[k].0.clone())
            .collect();

        if q_u == 0 || q_a == 0 {
            return Ok(Self {
                identified,
                unidentifiable,
                clamped_names,
                // Nothing to condition on: every unsearched coordinate lifts to exactly zero.
                w: vec![Vec::new(); q_u],
                q,
                q_a,
            });
        }

        // The factor of Omega_AA (q_A x q_A), from the plan (issue #278).
        let omega_aa_lower = model.omega_sub_block_lower(&identified)?;

        let mut w = vec![vec![0.0; q_a]; q_u];
        for (u_idx, &u) in unidentifiable.iter().enumerate() {
            let rhs: Vec<f64> = identified.iter().map(|&a| model.omega[u][a]).collect();
            let solved = solve_cholesky(&omega_aa_lower, &rhs)?;
            w[u_idx] = solved;
        }

        Ok(Self {
            identified,
            unidentifiable,
            clamped_names,
            w,
            q,
            q_a,
        })
    }

    fn lift(&self, eta_a: &[f64]) -> Vec<f64> {
        let mut eta = vec![0.0; self.q];
        for (a_idx, &a) in self.identified.iter().enumerate() {
            eta[a] = eta_a[a_idx];
        }
        for (u_idx, &u) in self.unidentifiable.iter().enumerate() {
            let mut val = 0.0;
            for (a_idx, &weight) in self.w[u_idx].iter().enumerate() {
                val += weight * eta_a[a_idx];
            }
            eta[u] = val;
        }
        eta
    }

    fn project_gradient(&self, full_gradient: &[f64]) -> Vec<f64> {
        let mut g_a = vec![0.0; self.q_a];
        for (a_idx, &a) in self.identified.iter().enumerate() {
            let mut val = full_gradient[a];
            for (u_idx, &u) in self.unidentifiable.iter().enumerate() {
                val += self.w[u_idx][a_idx] * full_gradient[u];
            }
            g_a[a_idx] = val;
        }
        g_a
    }

    fn project_curvature(&self, full_curvature: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let mut t = vec![vec![0.0; self.q_a]; self.q];
        for i in 0..self.q {
            for (b_idx, &b) in self.identified.iter().enumerate() {
                let mut val = full_curvature[i][b];
                for (u_idx, &u) in self.unidentifiable.iter().enumerate() {
                    val += full_curvature[i][u] * self.w[u_idx][b_idx];
                }
                t[i][b_idx] = val;
            }
        }
        let mut c_a = vec![vec![0.0; self.q_a]; self.q_a];
        for (a_idx, &a) in self.identified.iter().enumerate() {
            for b_idx in 0..self.q_a {
                let mut val = t[a][b_idx];
                for (u_idx, &u) in self.unidentifiable.iter().enumerate() {
                    val += self.w[u_idx][a_idx] * t[u][b_idx];
                }
                c_a[a_idx][b_idx] = val;
            }
        }
        c_a
    }
}

/// The coordinates a single-level conditional-mode search runs in, and the Laplace term is read
/// in (issue #280, [`prior_whitening`]): `eta = P L_A w`.
///
/// `A` is the set of searched eta coordinates and `P` the lift from them to the full eta vector:
/// the identity on `A`, and on the rest the prior's conditional mean given `A`
/// (`Omega_UA Omega_AA^-1`), which is exactly zero for a held-zero eta. Under that lift the
/// searched coordinates have the prior `N(0, Omega_AA)`, since `(P a)' Omega^-1 (P a) =
/// a' Omega_AA^-1 a`, and `L_A` is its Cholesky factor. In `w` the prior is `0.5 w'w`, the
/// gradient `L_A^T P^T g + w` and the Hessian `I + L_A^T P^T A P L_A`, for the observation term's
/// own gradient `g` and Hessian `A` in eta.
///
/// Three searches are this one object: every free eta (`A` everything, `P` the identity), every
/// free eta of a plan with held-zero ones (`A` the free ones), and the identified subspace of
/// `UnidentifiableEtaPolicy::ShrinkToPriorMean`.
#[derive(Clone)]
pub(crate) struct EtaSearchBasis {
    projection: std::sync::Arc<SubspaceProjection>,
    pub(crate) whitening: prior_whitening::PriorWhitening,
    /// `0.5 ln|Omega| + 0.5 q ln 2 pi` over the free (not held-zero) etas: the prior's constant
    /// at any lifted point.
    prior_constant: f64,
    /// The eta seed a warm search starts from, with its coordinates: `eta(w)` is then the seed
    /// plus the lift of `L_A (w - w_0)`, so the seed itself is what is evaluated at `w_0`
    /// ([`prior_whitening::WhitenedStart`]).
    start: Option<(Vec<f64>, prior_whitening::WhitenedStart)>,
    /// A FREM subject's covariate term in the whitened coordinates `z` (issue #212): added to
    /// the objective, its gradient and its curvature exactly where the prior's are, through
    /// `z = C u`.
    frem: Option<std::sync::Arc<mantra_model::frem::FremSubjectTerm>>,
}

impl EtaSearchBasis {
    /// `searched` and `rest` partition the eta indices.
    pub(crate) fn new(
        model: &ExecutableModelPlan,
        searched: Vec<usize>,
        rest: Vec<usize>,
    ) -> Result<Self> {
        let whitening = if searched.is_empty() {
            prior_whitening::PriorWhitening::new(Vec::new(), 0)?
        } else {
            prior_whitening::PriorWhitening::single(model.omega_sub_block_lower(&searched)?)?
        };
        let (free_lower, free) = model.omega_reduced_lower()?;
        let prior_constant =
            0.5 * logdet_from_cholesky(free_lower) + 0.5 * free.len() as f64 * math::ln(2.0 * PI);
        let frem = match model.frem_subject_term()? {
            Some(term) => {
                // The term is a function of `z = Lee^-1 eta` over every response effect; a search
                // over a subset of them (held-zero effects, `ShrinkToPriorMean`) is not in that
                // basis.
                if !rest.is_empty() || searched.len() != model.eta_dimension() {
                    return Err(MantraError::Unsupported(
                        "a FREM plan searches every response effect: held-zero random effects \
                         and the ShrinkToPriorMean policy are not supported with FREM (issue \
                         #212)"
                            .into(),
                    ));
                }
                Some(std::sync::Arc::new(term))
            }
            None => None,
        };
        Ok(Self {
            projection: std::sync::Arc::new(SubspaceProjection::new(model, searched, rest)?),
            whitening,
            prior_constant,
            start: None,
            frem,
        })
    }

    /// This basis in a search's own coordinates
    /// ([`prior_whitening::PriorWhitening::for_search`]): to be taken before the search is given
    /// its start.
    fn for_search(mut self) -> Self {
        debug_assert!(self.start.is_none());
        self.whitening = self.whitening.for_search();
        self
    }

    /// This basis for a search that starts at the eta `seed`.
    fn started_at(mut self, seed: &[f64]) -> Result<Self> {
        let searched: Vec<f64> = self
            .projection
            .identified
            .iter()
            .map(|&a| seed[a])
            .collect();
        let start = self.whitening.warm_start(&searched)?;
        // A seed out of reach (`prior_whitening::WARM_START_REACH`) starts the search at the prior
        // mean, and the map is then the cold one.
        self.start = (start != self.whitening.cold_start() || searched.iter().all(|v| *v == 0.0))
            .then(|| (seed.to_vec(), start));
        Ok(self)
    }

    /// Where the search starts: the seed's coordinates, or the prior mean.
    fn start_coordinates(&self) -> Vec<f64> {
        match &self.start {
            Some((_, start)) => start.coordinates().to_vec(),
            None => vec![0.0; self.dimension()],
        }
    }

    fn dimension(&self) -> usize {
        self.whitening.dimension()
    }

    /// `eta = P L_A w`, or from a seed `eta_0 + P L_A (w - w_0)`.
    fn eta(&self, w: &[f64]) -> Vec<f64> {
        match &self.start {
            None => self.projection.lift(&self.whitening.latent(w)),
            Some((seed, start)) => {
                let moved: Vec<f64> = w
                    .iter()
                    .zip(start.coordinates())
                    .map(|(w, w_0)| w - w_0)
                    .collect();
                let mut eta = self.projection.lift(&self.whitening.latent(&moved));
                for (value, eta_0) in eta.iter_mut().zip(seed) {
                    *value += eta_0;
                }
                eta
            }
        }
    }

    /// `w = L_A^-1 eta_A`, the coordinates of the lifted point that agrees with `eta` on `A`.
    fn coordinates(&self, eta: &[f64]) -> Result<Vec<f64>> {
        let searched: Vec<f64> = self.projection.identified.iter().map(|&a| eta[a]).collect();
        self.whitening.coordinates(&searched)
    }

    /// The conditional objective at `w`, from the observation NLL at `eta(w)`.
    fn objective(&self, w: &[f64], observation_nll: f64) -> f64 {
        let covariates = self
            .frem
            .as_ref()
            .map_or(0.0, |term| term.value(&self.whitening.whitened(w)));
        observation_nll + self.whitening.prior_quadratic(w) + self.prior_constant + covariates
    }

    /// The parts [`Self::objective`] adds to the observation term at `w` (issue #225): the
    /// prior's quadratic and constant, and a FREM subject's covariate term.
    fn objective_terms(&self, w: &[f64]) -> (f64, f64, Option<f64>) {
        let covariates = self
            .frem
            .as_ref()
            .map(|term| term.value(&self.whitening.whitened(w)));
        (
            self.whitening.prior_quadratic(w),
            self.prior_constant,
            covariates,
        )
    }

    /// Its gradient in `w`, from the observation term's gradient in eta.
    fn gradient(&self, w: &[f64], observation_gradient: &[f64]) -> Vec<f64> {
        let mut gradient = self
            .whitening
            .covector(&self.projection.project_gradient(observation_gradient));
        self.whitening.add_prior_gradient(w, &mut gradient);
        if let Some(term) = &self.frem {
            // `dg/du = C dg/dz`.
            let covariates = term.gradient(&self.whitening.whitened(w));
            for ((g, c), value) in gradient
                .iter_mut()
                .zip(self.whitening.scale())
                .zip(covariates)
            {
                *g += c * value;
            }
        }
        gradient
    }

    /// The norm of a gradient in `w` as one with respect to the searched eta coordinates,
    /// `|L_A^-T g_w|`.
    fn gradient_norm(&self, gradient: &[f64]) -> f64 {
        self.whitening.latent_gradient_norm(gradient)
    }

    /// The length of a step in `w` in the searched eta coordinates, `|L_A d|`.
    fn step_norm(&self, step: &[f64]) -> f64 {
        self.whitening.latent_step_norm(step)
    }

    /// Its Hessian in `w` (or its expected-information counterpart) at `w`, from the
    /// observation term's own in eta. The FREM term's is constant but for an ordinal
    /// covariate's (issue #302), hence `w`.
    pub(crate) fn curvature(&self, w: &[f64], observation_curvature: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let mut curvature = self
            .whitening
            .curvature(&self.projection.project_curvature(observation_curvature));
        self.whitening.add_prior_hessian(&mut curvature);
        if let Some(term) = &self.frem {
            // `C M'M C`, and an ordinal term's `C D'HD C`.
            let scale = self.whitening.scale();
            let covariates = term.curvature(&self.whitening.whitened(w));
            for (i, row) in curvature.iter_mut().enumerate() {
                for (j, value) in row.iter_mut().enumerate() {
                    *value += scale[i] * covariates[i][j] * scale[j];
                }
            }
        }
        curvature
    }

    /// The FREM subject term this basis carries (issue #212).
    pub(crate) fn frem_term(&self) -> Option<&mantra_model::frem::FremSubjectTerm> {
        self.frem.as_deref()
    }
}

/// The Laplace posterior variance of each eta at `eta`: the diagonal of the inverse of the
/// conditional Hessian `H = A + Omega^-1` there, taken as `diag(L W^-1 L^T)` in the basis where
/// the prior is the identity (issue #280), `W = I + L^T A L`. A held-zero eta has none. An error
/// where `W` is not positive definite, as inverting `H` was.
pub(crate) fn eta_posterior_variances(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<f64>> {
    let posterior = EtaPosterior::at(model, subject, eta, generic_ode_solver)?;
    let mut variances = vec![0.0; model.eta_dimension()];
    for (&k, variance) in posterior.free.iter().zip(
        posterior
            .basis
            .whitening
            .latent_inverse_diagonal(&posterior.lower)?,
    ) {
        variances[k] = variance;
    }
    Ok(variances)
}

/// The Laplace posterior of eta at a point, held in the basis where the prior is the identity
/// (issue #280): the Cholesky factor of `W = I + L^T A L` over the free etas, from which
/// `H^-1 = L W^-1 L^T` is applied without forming `H = A + Omega^-1` or factoring it.
struct EtaPosterior {
    basis: EtaSearchBasis,
    free: Vec<usize>,
    lower: Vec<Vec<f64>>,
}

impl EtaPosterior {
    /// An error where `W` is not positive definite, as factoring `H` was.
    fn at(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Result<Self> {
        let q = model.eta_dimension();
        let held_zero = model.held_zero_omega_indices();
        let free: Vec<usize> = (0..q).filter(|k| !held_zero.contains(k)).collect();
        let basis = EtaSearchBasis::new(model, free.clone(), held_zero.iter().copied().collect())?;
        let observation =
            observation_nll_gradient_hessian_internal(model, subject, eta, generic_ode_solver)?;
        let w = basis.coordinates(eta)?;
        let lower = cholesky(&basis.curvature(&w, &observation.hessian))?;
        Ok(Self { basis, free, lower })
    }

    /// `H^-1 v` over the whole eta index: a held-zero eta's entry of `v` is not read, and its
    /// entry of the result is zero.
    fn solve(&self, covector: &[f64]) -> Result<Vec<f64>> {
        let free: Vec<f64> = self.free.iter().map(|&k| covector[k]).collect();
        let solved = self
            .basis
            .whitening
            .latent_solve(&self.lower, &self.basis.whitening.covector(&free))?;
        let mut out = vec![0.0; covector.len()];
        for (&k, value) in self.free.iter().zip(solved) {
            out[k] = value;
        }
        Ok(out)
    }
}

/// The Laplace posterior covariance of eta at `eta`: the inverse of the conditional Hessian
/// `H = A + Omega^-1` there, taken as `L W^-1 L^T` in the basis where the prior is the identity
/// (issue #280), symmetrized. A held-zero eta's row and column are zero. An error where the
/// conditional Hessian is not positive definite.
pub fn eta_posterior_covariance(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<Vec<f64>>> {
    reject_occasion_level_random_effects(model, "eta_posterior_covariance")?;
    reject_group_level_random_effects(model, "eta_posterior_covariance")?;
    let q = model.eta_dimension();
    let posterior = EtaPosterior::at(model, subject, eta, generic_ode_solver)?;
    // Column `j` of `H^-1` is the solve of the `j`-th unit vector.
    let columns: Vec<Vec<f64>> = (0..q)
        .map(|column| {
            let mut unit = vec![0.0; q];
            unit[column] = 1.0;
            posterior.solve(&unit)
        })
        .collect::<Result<_>>()?;
    Ok((0..q)
        .map(|i| {
            (0..q)
                .map(|j| 0.5 * (columns[j][i] + columns[i][j]))
                .collect()
        })
        .collect())
}

/// Thin telemetry wrapper over [`evaluate_subject_detailed_inner`].
///
/// Counting conditional-mode iterations here rather than at each of the three
/// `Ok(SubjectEvaluation)` sites keeps one place responsible for it and, more importantly, catches
/// the `Err(SubjectFailure)` paths too: a subject whose mode search burned 200 iterations and then
/// failed is exactly the kind of cost that must stay visible rather than vanishing from the
/// denominator (AGENTS.md — "estimator failures remain in denominators and reports").
pub fn evaluate_subject_detailed(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> std::result::Result<SubjectEvaluation, SubjectFailure> {
    evaluate_subject_detailed_seeded(model, subject, policy, None)
}

/// Same as [`evaluate_subject_detailed`], but warm-starts the conditional-mode search from
/// `seed` (this subject's `eta_hat` from a previous evaluation, typically the last *accepted*
/// outer-iteration coordinate) instead of zero. `seed` is ignored by the identifiability-check
/// and `ShrinkToPriorMean` paths; see the comment at the seed-application site in
/// [`evaluate_subject_detailed_inner`].
pub fn evaluate_subject_detailed_seeded(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    seed: Option<&[f64]>,
) -> std::result::Result<SubjectEvaluation, SubjectFailure> {
    let result = evaluate_subject_detailed_inner(model, subject, policy, seed)
        .map_err(|failure| zero_variance::name_every_row(model, subject, policy, seed, failure));
    if telemetry::is_recording() {
        match &result {
            Ok(evaluation) => {
                telemetry::record_subject_evaluation(evaluation.iterations, evaluation.converged)
            }
            Err(failure) => telemetry::record_subject_evaluation(
                failure
                    .partial_state
                    .as_ref()
                    .map_or(0, |state| state.iteration),
                false,
            ),
        }
    }
    result
}

/// Two joint objectives `-ln p(y | eta) - ln p(eta)` closer than this, relative to
/// `max(1, |value|)`, are one mode: two converged searches of one mode differ by about the square
/// of their gradient tolerance. The one resolution every comparison of two mode searches uses
/// (this crate's cold starts of a hidden chain, `mantra-fit`'s two-start closing evaluation).
pub const JOINT_OBJECTIVE_RESOLUTION: f64 = 1e-6;

/// The resolution [`JOINT_OBJECTIVE_RESOLUTION`] gives at `reference`.
pub fn joint_objective_gap(reference: f64) -> f64 {
    JOINT_OBJECTIVE_RESOLUTION * reference.abs().max(1.0)
}

/// A subject's conditional-mode search, from `seed` or cold. A cold search of a subject in a plan
/// with a hidden chain starts from the prior mean and from one, two and three prior standard
/// deviations either way along each whitened axis ([`HIDDEN_CHAIN_START_RADII`]), and keeps the
/// converged search with the lowest joint objective (issue #386): such a subject's conditional has
/// a mode for each reading of its records by the chain's states, and from the prior mean records
/// that look like the other state lead a local search to the mode that reads them so (a subject
/// whose level sits one shift away from the population's, read as in that state throughout). At
/// the shared-chain study's stalled fits the lower mode of three subjects lay two to three prior
/// SDs out, where no search from one SD reached it, and their Laplace terms were 3 to 11 nats too
/// high (issue #404, `validation/multimodal_conditionals`). A start whose search is not resolvably lower
/// than the prior mean's leaves the prior mean's, so a subject whose starts agree is unchanged,
/// and a prior-mean search that failed or did not converge is reported as it was. Each search is
/// keyed only by the subject, so the choice is the same on any number of threads.
fn evaluate_subject_detailed_inner(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    seed: Option<&[f64]>,
) -> std::result::Result<SubjectEvaluation, SubjectFailure> {
    let first = evaluate_subject_from_one_start(model, subject, policy, seed);
    if seed.is_some()
        || policy.unidentifiable_eta_policy == UnidentifiableEtaPolicy::ShrinkToPriorMean
        || !hidden_markov::has_units(model)
    {
        return first;
    }
    let Ok(mut best) = first else {
        return first;
    };
    if !best.converged || !best.conditional_nll.is_finite() {
        return Ok(best);
    }
    for start in hidden_chain_cold_starts(model) {
        let Ok(candidate) = evaluate_subject_from_one_start(model, subject, policy, Some(&start))
        else {
            continue;
        };
        if candidate.converged
            && candidate.conditional_nll.is_finite()
            && candidate.conditional_nll
                < best.conditional_nll - joint_objective_gap(best.conditional_nll)
        {
            best = candidate;
        }
    }
    Ok(best)
}

/// The distances, in prior standard deviations along a whitened axis, at which a hidden chain's
/// cold search starts besides the prior mean (issues #386, #404), nearest first.
pub const HIDDEN_CHAIN_START_RADII: [f64; 3] = [1.0, 2.0, 3.0];

/// The etas [`HIDDEN_CHAIN_START_RADII`] prior standard deviations either way of the prior mean
/// along each whitened axis of the free random effects: `L (+-r e_k)`, `L L^T` the free block of
/// Omega, nearest first. Empty where the basis cannot be formed; the prior-mean search then
/// reports why.
fn hidden_chain_cold_starts(model: &ExecutableModelPlan) -> Vec<Vec<f64>> {
    let q = model.eta_dimension();
    let held_zero = model.held_zero_omega_indices();
    let free: Vec<usize> = (0..q).filter(|k| !held_zero.contains(k)).collect();
    let held: Vec<usize> = held_zero.iter().copied().collect();
    let Ok(basis) = EtaSearchBasis::new(model, free, held) else {
        return Vec::new();
    };
    let basis = basis.for_search();
    let dimension = basis.dimension();
    let mut starts = Vec::with_capacity(2 * dimension * HIDDEN_CHAIN_START_RADII.len());
    for radius in HIDDEN_CHAIN_START_RADII {
        for axis in 0..dimension {
            for sign in [1.0, -1.0] {
                let mut w = vec![0.0; dimension];
                w[axis] = sign * radius;
                starts.push(basis.eta(&w));
            }
        }
    }
    starts
}

/// The observation term's eta gradient a conditional-mode search read at the mode it converged
/// on by its gradient test, and the plan's parameter values it read it under (issue #434).
#[derive(Debug, Clone, PartialEq)]
pub struct ModeObservationGradient {
    plan: mantra_model::PlanValueIdentity,
    eta: Vec<u64>,
    gradient: Vec<f64>,
}

/// What a converged search read at its mode, where it kept it
/// ([`SubjectEvaluation::mode_observation_gradient`]). A cache of the search, not a result: it
/// compares equal to any other, so an evaluation's equality is that of what it reports.
#[derive(Debug, Clone, Default)]
pub struct ModeRecord(Option<ModeObservationGradient>);

impl ModeRecord {
    /// What the search read at its mode, if it kept it.
    pub fn get(&self) -> Option<&ModeObservationGradient> {
        self.0.as_ref()
    }
}

impl PartialEq for ModeRecord {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl ModeObservationGradient {
    fn new(plan: mantra_model::PlanValueIdentity, eta: &[f64], gradient: Vec<f64>) -> Self {
        Self {
            plan,
            eta: eta.iter().map(|value| value.to_bits()).collect(),
            gradient,
        }
    }
}

/// A conditional-mode search of a subject from `seed` under `model` and `policy`, answered
/// without a pass where it stops at its first test (issue #434): the eta and whitened mode it
/// returns there, or `None`, and the caller runs the search.
///
/// `at_seed` is what a converged search read at `seed`. Under the same parameter values the
/// observation term at `seed` is the same bits, so its gradient is the one this search would
/// read at its first iterate, wherever that iterate's eta is `seed` to the bit. The basis, its
/// start and the convergence test are the search's own ([`evaluate_subject_from_one_start`]
/// under the damped Newton search and no identifiability screen): where the test passes the
/// search would return its start, and this returns what it would, bit for bit; anywhere it
/// cannot be sure it returns `None`. The whitened mode is `None` where the evaluation's would be
/// (a held-zero effect).
pub fn warm_start_converged(
    model: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    seed: &[f64],
    at_seed: &ModeObservationGradient,
) -> Option<(Vec<f64>, Option<Vec<f64>>)> {
    let q = model.eta_dimension();
    if policy.unidentifiable_eta_policy != UnidentifiableEtaPolicy::Ignore
        || policy.eta_optimizer != EtaOptimizerMode::DampedNewton
        || policy.eta_max_iterations == 0
        || model.population_mixture.is_some()
        // A FREM subject's curvature reads the whitened mode, so the evaluation after the
        // search could end otherwise at the trial's eta.
        || model.frem().is_some()
        || seed.len() != q
        || at_seed.gradient.len() != q
        || at_seed.eta.len() != q
        || seed
            .iter()
            .zip(&at_seed.eta)
            .any(|(value, bits)| value.to_bits() != *bits)
        || model.value_identity().as_ref() != Some(&at_seed.plan)
    {
        return None;
    }
    let held_zero = model.held_zero_omega_indices();
    let free: Vec<usize> = (0..q).filter(|k| !held_zero.contains(k)).collect();
    let held: Vec<usize> = held_zero.iter().copied().collect();
    let basis = EtaSearchBasis::new(model, free, held)
        .ok()?
        .for_search()
        .started_at(seed)
        .ok()?;
    if basis.dimension() == 0 {
        return None;
    }
    let start = basis.start_coordinates();
    let eta = basis.eta(&start);
    if eta
        .iter()
        .zip(seed)
        .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return None;
    }
    let gradient = basis.gradient(&start, &at_seed.gradient);
    // The search's own test, `norm <= tolerance`, so that a norm that is not a number fails it.
    let stops = basis.gradient_norm(&gradient) <= policy.eta_tolerance;
    if !stops {
        return None;
    }
    let z = basis.whitening.whitened(&start);
    let whitened = (z.len() == eta.len()).then_some(z);
    Some((eta, whitened))
}

/// A subject's conditional-mode search from one start: `seed`, or the prior mean.
fn evaluate_subject_from_one_start(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    seed: Option<&[f64]>,
) -> std::result::Result<SubjectEvaluation, SubjectFailure> {
    if let Err(err) = reject_occasion_level_random_effects(model, "evaluate_subject_detailed") {
        return Err(SubjectFailure {
            subject: subject.subject.clone(),
            stage: EvaluationStage::Predictions,
            error_kind: classify_subject_error(&err),
            message: err.to_string(),
            partial_state: None,
        });
    }
    if let Err(err) = reject_group_level_random_effects(model, "evaluate_subject_detailed") {
        return Err(SubjectFailure {
            subject: subject.subject.clone(),
            stage: EvaluationStage::Predictions,
            error_kind: classify_subject_error(&err),
            message: err.to_string(),
            partial_state: None,
        });
    }
    if let Err(err) =
        reject_non_subject_residual_effect_bindings(model, "evaluate_subject_detailed")
    {
        return Err(SubjectFailure {
            subject: subject.subject.clone(),
            stage: EvaluationStage::Predictions,
            error_kind: classify_subject_error(&err),
            message: err.to_string(),
            partial_state: None,
        });
    }
    // The plan as given, before a subject is bound to it (issue #434, [`warm_start_converged`]).
    let unbound = model;
    // Bind this subject's declared covariate and categorical covariate values, if the model reads
    // either (issue #60, Stage 1; issue #187 Stage 3; issue #219) — a provable no-op (no clone,
    // same `model` reference) for every model that reads neither. Re-validates a rare id
    // collision, but declaration existence/missingness are already checked once per run at
    // `mantra_engine::covariates::validate_plan_against_declarations`/`validate_plan_categorical_covariates`.
    let bound;
    let model = match covariates::bind_subject_covariates(model, subject) {
        Ok(Some(plan)) => {
            bound = plan;
            &bound
        }
        Ok(None) => model,
        Err(err) => {
            return Err(SubjectFailure {
                subject: subject.subject.clone(),
                stage: EvaluationStage::Predictions,
                error_kind: classify_subject_error(&err),
                message: err.to_string(),
                partial_state: None,
            })
        }
    };
    let q = model.eta_dimension();
    let cold = vec![0.0; q];
    let held_zero = model.held_zero_omega_indices();
    let free: Vec<usize> = (0..q).filter(|k| !held_zero.contains(k)).collect();
    let held: Vec<usize> = held_zero.iter().copied().collect();
    if model.frem().is_some() && policy.unidentifiable_eta_policy != UnidentifiableEtaPolicy::Ignore
    {
        let error = MantraError::Unsupported(
            "a FREM plan needs unidentifiable_eta_policy 'ignore': the identifiability screen \
             reads the response data alone, while a FREM subject's covariates inform its random \
             effects through the joint block (issue #212)"
                .into(),
        );
        return Err(SubjectFailure {
            subject: subject.subject.clone(),
            stage: EvaluationStage::IdentifiabilityCheck,
            error_kind: classify_subject_error(&error),
            message: error.to_string(),
            partial_state: None,
        });
    }
    let covariate_density_nll = match model.frem_covariate_density_nll() {
        Ok(value) => value,
        Err(err) => {
            return Err(SubjectFailure {
                subject: subject.subject.clone(),
                stage: EvaluationStage::Predictions,
                error_kind: classify_subject_error(&err),
                message: err.to_string(),
                partial_state: None,
            })
        }
    };

    let (identified, unidentifiable) = if policy.unidentifiable_eta_policy
        != UnidentifiableEtaPolicy::Ignore
    {
        let data_info =
            match subject_data_fisher_information(model, subject, &cold, policy.generic_ode_solver)
            {
                Ok(info) => info,
                Err(err) => {
                    return Err(SubjectFailure {
                        subject: subject.subject.clone(),
                        stage: EvaluationStage::IdentifiabilityCheck,
                        error_kind: classify_subject_error(&err),
                        message: err.to_string(),
                        partial_state: None,
                    });
                }
            };
        let mut id = Vec::new();
        let mut unid = Vec::new();
        for (k, row) in data_info.iter().enumerate().take(q) {
            if row[k] >= policy.identifiability_threshold {
                id.push(k);
            } else {
                unid.push(k);
            }
        }
        (id, unid)
    } else {
        ((0..q).collect(), Vec::new())
    };

    if !unidentifiable.is_empty()
        && policy.unidentifiable_eta_policy == UnidentifiableEtaPolicy::StrictError
    {
        let clamped_etas: Vec<String> = unidentifiable
            .iter()
            .map(|&k| model.eta_ids[k].0.clone())
            .collect();
        return Err(SubjectFailure {
            subject: subject.subject.clone(),
            stage: EvaluationStage::IdentifiabilityCheck,
            error_kind: SubjectErrorKind::UnidentifiableRandomEffect,
            message: format!(
                "subject {} has unidentifiable random effects along coordinates: {:?}",
                subject.subject.0, clamped_etas
            ),
            partial_state: Some(SubjectPartialState {
                iteration: 0,
                eta: cold,
                gradient_norm: None,
            }),
        });
    }

    // The search runs, and the Laplace term is read, in the basis where the eta prior is the
    // identity (issue #280, [`EtaSearchBasis`]). The Laplace term is always over every free eta;
    // `ShrinkToPriorMean` searches the identified ones only and lifts the rest to their
    // conditional prior mean.
    let shrinks = policy.unidentifiable_eta_policy == UnidentifiableEtaPolicy::ShrinkToPriorMean
        && !unidentifiable.is_empty();
    let basis_failure = |err: MantraError| SubjectFailure {
        subject: subject.subject.clone(),
        stage: EvaluationStage::ConditionalModeSearch,
        error_kind: classify_subject_error(&err),
        message: err.to_string(),
        partial_state: None,
    };
    let laplace_basis = EtaSearchBasis::new(model, free, held).map_err(basis_failure)?;
    // Identifiability screening and the ShrinkToPriorMean subspace search always run from a cold
    // start, regardless of `seed` (AGENTS.md: which etas are "identified" must be a fixed,
    // reproducible property of the subject's data, not a function of optimizer history). Only
    // the full-dimension search is warm-startable.
    let (search_basis, identified_dimensions, clamped_etas) = if shrinks {
        let dimensions = identified.len();
        let basis = EtaSearchBasis::new(model, identified, unidentifiable)
            .map_err(basis_failure)?
            .for_search();
        let clamped_etas = basis.projection.clamped_names.clone();
        (basis, Some(dimensions), clamped_etas)
    } else {
        let basis = match seed {
            Some(seed) => {
                debug_assert_eq!(
                    seed.len(),
                    q,
                    "eta warm-start seed dimension must match the subject's eta dimension"
                );
                if seed.len() == q {
                    laplace_basis
                        .clone()
                        .for_search()
                        .started_at(seed)
                        .map_err(basis_failure)?
                } else {
                    laplace_basis.clone().for_search()
                }
            }
            None => laplace_basis.clone().for_search(),
        };
        (
            basis,
            (policy.unidentifiable_eta_policy != UnidentifiableEtaPolicy::Ignore).then_some(q),
            Vec::new(),
        )
    };
    let start = search_basis.start_coordinates();

    // Issue #425: the search's passes run in the subject's programs, built once for the
    // search, where the plan and subject have them; each is the per-subject function's bits.
    let subject_value = std::cell::RefCell::new(kernel_program::SubjectValue::new(
        model,
        subject,
        policy.generic_ode_solver,
    ));
    let mode_sensitivities = std::cell::RefCell::new(
        kernel_program::SubjectModeSensitivities::new(model, subject, policy.generic_ode_solver),
    );
    let objective = |w: &[f64]| {
        subject_value
            .borrow_mut()
            .observation_nll(&search_basis.eta(w))
            .map(|value| search_basis.objective(w, value))
    };
    let search_failure = |error: &MantraError,
                          error_kind: SubjectErrorKind,
                          iterations: usize,
                          point: &[f64],
                          gradient_norm: Option<f64>| SubjectFailure {
        subject: subject.subject.clone(),
        stage: EvaluationStage::ConditionalModeSearch,
        error_kind,
        message: error.to_string(),
        partial_state: Some(SubjectPartialState {
            iteration: iterations,
            eta: search_basis.eta(point),
            gradient_norm,
        }),
    };

    let stopped_at_noise_floor;
    let (w, iterations, converged, last_gradient_norm, last_eval) = if search_basis.dimension() == 0
    {
        // Nothing is searched: every eta is held at zero or lifted from nothing.
        stopped_at_noise_floor = false;
        (Vec::new(), 0, true, None, None)
    } else if policy.eta_optimizer == EtaOptimizerMode::TrustRegion {
        let gradient_hessian = |w: &[f64]| {
            let carrier = observation_nll_gradient_hessian_through(
                &mut mode_sensitivities.borrow_mut(),
                model,
                subject,
                &search_basis.eta(w),
                policy.generic_ode_solver,
            )?;
            Ok((
                search_basis.objective(w, carrier.conditional_nll),
                search_basis.gradient(w, &carrier.gradient),
                search_basis.curvature(w, &carrier.hessian),
            ))
        };
        match trust_region_eta_search(
            objective,
            conditional_objective_rounding_floor,
            gradient_hessian,
            &start,
            policy.eta_tolerance,
            policy.eta_max_iterations,
            &|gradient| search_basis.gradient_norm(gradient),
        ) {
            Ok(outcome) => {
                stopped_at_noise_floor = outcome.stopped_at_noise_floor;
                (
                    outcome.point,
                    outcome.iterations,
                    outcome.converged,
                    outcome.gradient_norm,
                    None,
                )
            }
            Err(failure) => {
                return Err(search_failure(
                    &failure.error,
                    classify_subject_error(&failure.error),
                    failure.iterations,
                    &failure.point,
                    failure.gradient_norm,
                ));
            }
        }
    } else {
        let gradient_curvature = |w: &[f64]| -> GradientCurvatureResult {
            let classified = |err: MantraError| {
                let kind = classify_subject_error(&err);
                (err, kind)
            };
            let eta = search_basis.eta(w);
            match policy.eta_optimizer {
                EtaOptimizerMode::DampedNewton => {
                    let carrier = observation_nll_gradient_hessian_through(
                        &mut mode_sensitivities.borrow_mut(),
                        model,
                        subject,
                        &eta,
                        policy.generic_ode_solver,
                    )
                    .map_err(classified)?;
                    Ok((
                        search_basis.gradient(w, &carrier.gradient),
                        search_basis.curvature(w, &carrier.hessian),
                        Some(carrier),
                    ))
                }
                EtaOptimizerMode::FisherScoring => {
                    let (_, gradient) =
                        observation_nll_gradient(model, subject, &eta, policy.generic_ode_solver)
                            .map_err(classified)?;
                    let information = subject_data_fisher_information(
                        model,
                        subject,
                        &eta,
                        policy.generic_ode_solver,
                    )
                    .map_err(classified)?;
                    Ok((
                        search_basis.gradient(w, &gradient),
                        search_basis.curvature(w, &information),
                        None,
                    ))
                }
                EtaOptimizerMode::TrustRegion => unreachable!("handled above"),
            }
        };
        match damped_newton_eta_search(
            objective,
            |value| conditional_objective_resolution(model, policy, value),
            gradient_curvature,
            &start,
            policy.eta_tolerance,
            policy.eta_max_iterations,
            SearchNorms {
                gradient: &|gradient| search_basis.gradient_norm(gradient),
                step: &|step| search_basis.step_norm(step),
            },
        ) {
            Ok(outcome) => {
                stopped_at_noise_floor = outcome.stopped_at_noise_floor;
                (
                    outcome.point,
                    outcome.iterations,
                    outcome.converged,
                    outcome.gradient_norm,
                    outcome.last_eval,
                )
            }
            Err(failure) => {
                return Err(search_failure(
                    &failure.error,
                    failure.error_kind,
                    failure.iterations,
                    &failure.point,
                    failure.gradient_norm,
                ));
            }
        }
    };

    let eta = search_basis.eta(&w);
    // The observation term at the mode: the search's own last evaluation where it converged on
    // one, recomputed otherwise.
    let observation = match last_eval {
        Some(eval) if converged => eval,
        _ => match observation_nll_gradient_hessian_through(
            &mut mode_sensitivities.borrow_mut(),
            model,
            subject,
            &eta,
            policy.generic_ode_solver,
        ) {
            Ok(res) => res,
            Err(err) => {
                return Err(SubjectFailure {
                    subject: subject.subject.clone(),
                    stage: EvaluationStage::FinalHessian,
                    error_kind: classify_subject_error(&err),
                    message: err.to_string(),
                    partial_state: Some(SubjectPartialState {
                        iteration: iterations,
                        eta,
                        gradient_norm: last_gradient_norm,
                    }),
                });
            }
        },
    };

    // The Laplace term over every free eta, in that prior's own whitened basis `eta = L z`:
    // `ln|H| = ln|I + L^T A L| - ln|Omega|`.
    let z = if shrinks {
        match laplace_basis.coordinates(&eta) {
            Ok(z) => z,
            Err(err) => {
                return Err(SubjectFailure {
                    subject: subject.subject.clone(),
                    stage: EvaluationStage::FinalHessian,
                    error_kind: classify_subject_error(&err),
                    message: err.to_string(),
                    partial_state: Some(SubjectPartialState {
                        iteration: iterations,
                        eta,
                        gradient_norm: last_gradient_norm,
                    }),
                });
            }
        }
    } else {
        search_basis.whitening.whitened(&w)
    };
    // The conditional objective's gradient with respect to the free etas, at the reported mode.
    let gradient_norm =
        laplace_basis.gradient_norm(&laplace_basis.gradient(&z, &observation.gradient));
    let lower = match cholesky(&laplace_basis.curvature(&z, &observation.hessian)) {
        Ok(l) => l,
        Err(err) => {
            return Err(SubjectFailure {
                subject: subject.subject.clone(),
                stage: EvaluationStage::LaplaceLogDeterminant,
                error_kind: SubjectErrorKind::NonPositiveDefiniteHessian,
                message: err.to_string(),
                partial_state: Some(SubjectPartialState {
                    iteration: iterations,
                    eta,
                    gradient_norm: Some(gradient_norm),
                }),
            });
        }
    };
    let logdet = logdet_from_cholesky(&lower) - laplace_basis.whitening.prior_log_determinant();
    let free_q = laplace_basis.dimension();
    let conditional_nll = laplace_basis.objective(&z, observation.conditional_nll);
    let laplace = conditional_nll + 0.5 * logdet - 0.5 * free_q as f64 * math::ln(2.0 * PI);
    let objective_decomposition = {
        use objective_decomposition::{SharedPart, SharedTermKind, TermLevel};
        let (quadratic, constant, covariates) = laplace_basis.objective_terms(&z);
        let mut shared = vec![SharedPart::new(
            SharedTermKind::RandomEffectPrior,
            TermLevel::Subject,
            quadratic + constant,
            quadratic.abs() + constant.abs(),
        )
        .dimension(free_q)];
        if let Some(covariates) = covariates {
            shared.push(SharedPart::new(
                SharedTermKind::FremCovariateTerm,
                TermLevel::Subject,
                covariates,
                covariates.abs(),
            ));
        }
        shared.push(SharedPart::laplace_correction(
            TermLevel::Subject,
            logdet,
            free_q,
        ));
        let counts =
            objective_decomposition::endpoint_record_counts(model, subject).map_err(|err| {
                SubjectFailure {
                    subject: subject.subject.clone(),
                    stage: EvaluationStage::Predictions,
                    error_kind: classify_subject_error(&err),
                    message: err.to_string(),
                    partial_state: None,
                }
            })?;
        objective_decomposition::unit_decomposition(
            model,
            &counts,
            &observation.endpoints,
            shared,
            conditional_nll,
            laplace,
        )
    };
    let eta_whitened = (!shrinks && z.len() == eta.len()).then(|| z.clone());
    let conditional_covariance_whitened = match &eta_whitened {
        Some(_) if policy.retain_conditional_covariance => Some(
            prior_whitening::inverse_from_cholesky(&lower).map_err(|err| SubjectFailure {
                subject: subject.subject.clone(),
                stage: EvaluationStage::LaplaceLogDeterminant,
                error_kind: classify_subject_error(&err),
                message: err.to_string(),
                partial_state: None,
            })?,
        ),
        _ => None,
    };
    // The observation gradient at the mode the search converged on by its gradient test, for a
    // later search from this mode under the same parameter values (issue #434).
    let mode_observation_gradient = if converged
        && !stopped_at_noise_floor
        && !shrinks
        && policy.eta_optimizer == EtaOptimizerMode::DampedNewton
    {
        unbound
            .value_identity()
            .map(|plan| ModeObservationGradient::new(plan, &eta, observation.gradient.clone()))
    } else {
        None
    };

    Ok(SubjectEvaluation {
        quadrature: None,
        expected_curvature_log_determinant: None,
        eta_whitened,
        conditional_covariance_whitened,
        mode_observation_gradient: ModeRecord(mode_observation_gradient),
        subject: subject.subject.clone(),
        eta,
        conditional_nll,
        laplace_nll: laplace,
        hessian_log_determinant: logdet,
        iterations,
        converged,
        stopped_at_noise_floor,
        gradient_norm,
        predictions: observation.predictions,
        identified_dimensions,
        clamped_etas,
        mixture: None,
        covariate_density_nll,
        objective_decomposition: Some(Box::new(objective_decomposition)),
    })
}

pub fn evaluate_subject(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> Result<SubjectEvaluation> {
    evaluate_subject_seeded(model, subject, policy, None)
}

/// Same as [`evaluate_subject`], but warm-starts from `seed`; see
/// [`evaluate_subject_detailed_seeded`].
pub fn evaluate_subject_seeded(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    seed: Option<&[f64]>,
) -> Result<SubjectEvaluation> {
    reject_occasion_level_random_effects(model, "evaluate_subject_seeded")?;
    reject_group_level_random_effects(model, "evaluate_subject_seeded")?;
    reject_non_subject_residual_effect_bindings(model, "evaluate_subject_seeded")?;
    // Issue #175: `bind_mixture_class`'s `class_model` still carries `population_mixture: Some`
    // (only `resolved_mixture_class` changes — see `with_mixture_class`'s own doc), so a plan
    // *already* bound to one class must evaluate that class directly, not re-marginalize over
    // every class again as if it were still the unresolved outer plan. Without this,
    // `mantra-information::mixture_information`'s per-class closures (which reuse ordinary,
    // pre-mixture per-subject machinery that calls this function internally, e.g.
    // `subject_implicit_function_theorem_closure_with_precomputed_cached`) silently re-entered
    // `evaluate_subject_seeded_mixture` on an already-class-bound plan, computing a nested
    // mixture-of-the-mixture's MAP-class mode instead of that one class's own mode — wrong, but
    // not loudly so, since it still returned a plausible-looking `SubjectEvaluation`.
    if let Some(mixture) = &model.population_mixture {
        if model.binding.resolved_mixture_class.is_empty() {
            return evaluate_subject_seeded_mixture(
                model, mixture, subject, policy, seed, None, None,
            );
        }
    }
    evaluate_subject_detailed_seeded(model, subject, policy, seed).map_err(|failure| {
        MantraError::Numerical(format!(
            "subject {} failed during {:?}: {} (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it)",
            failure.subject.0, failure.stage, failure.message
        ))
    })
}

/// Binds `model` to one `population_mixture` class (issue #175): applies `class`'s
/// `random_effect_covariance_overrides` first, via `with_omega`, when the class declares one for
/// the plan's subject-level random-effect block, then `ExecutableModelPlan::with_mixture_class`.
/// Shared by the point-evaluation marginalization below, by
/// `simulate::simulate_subject_stochastic`'s class draw, and by `mantra-information`'s
/// class-marginalized gradient/Hessian composition, so every consumer binds a class identically.
pub fn bind_mixture_class(
    model: &ExecutableModelPlan,
    class: &mantra_model::MixtureClass,
) -> Result<ExecutableModelPlan> {
    telemetry::record_mixture_class_plan_bind();
    let subject_block_id = model
        .model
        .random_effects
        .iter()
        .find(|block| block.level.is_subject())
        .map(|block| &block.id);
    // A class that overrides Omega by its factor binds that factor (issue #278); its product is
    // already written out beside it.
    let class_model = match subject_block_id {
        Some(id) => match (
            class.random_effect_covariance_cholesky_overrides.get(id),
            class.random_effect_covariance_overrides.get(id),
        ) {
            (Some(override_lower), _) => model.with_omega_factor(override_lower)?,
            (None, Some(override_matrix)) => model.with_omega(override_matrix)?,
            (None, None) => model.clone(),
        },
        None => model.clone(),
    };
    class_model.with_mixture_class(&class.id)
}

/// The reporting/point-evaluation path for a `population_mixture`-bearing plan (issue #175):
/// runs the *unmodified* per-subject conditional-mode search once per declared class (each pass
/// on a plan bound to that class via `ExecutableModelPlan::with_mixture_class`, with that class's
/// `random_effect_covariance_overrides` applied first via `with_omega` when declared), then
/// combines the marginal `laplace_nll = -logsumexp_k(ln w_k - laplace_nll_ik)` — see
/// `SubjectMixtureEvaluation`'s own doc comment for exactly what the returned `SubjectEvaluation`'s
/// non-mixture fields mean. Calls `evaluate_subject_detailed_seeded` directly (not
/// `evaluate_subject_seeded`) for each class pass: the per-class plan still carries
/// `population_mixture` (only `resolved_mixture_class` changes), so routing back through
/// `evaluate_subject_seeded`'s own dispatch would recurse into this same branch forever.
///
/// **No gradient/Hessian support** (issue #175's deferred follow-up): this is exactly why every
/// fitting entry point calls `mantra_engine::reject_population_mixture_for_fitting` before ever
/// reaching here — this function's `laplace_nll` is the true marginal value, safe for any caller
/// that only needs the *objective value* (e.g. as a validated qualitative sanity check, or when
/// used outside the accept/reject compare that assumes an accompanying gradient), but the fitters
/// wired today drive their steps from a *separate* analytic gradient/Hessian path
/// (`mantra-information`) that does not know about `population_mixture` at all.
///
/// `mixture_cache`/`target_theta` (issue #175's rho-test seeding fix): when present, each class
/// warm-starts from *its own* predicted/last-accepted seed in `mixture_cache` rather than the
/// flat `seed` every class previously shared — `seed` remains only the cold-start fallback for a
/// class with no cache entry yet (mirroring `evaluate_population_with_predicted_seed`'s own
/// `resolve_seed` fallback chain).
fn evaluate_subject_seeded_mixture(
    model: &ExecutableModelPlan,
    mixture: &PopulationMixture,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    seed: Option<&[f64]>,
    mixture_cache: Option<&MixtureModeCache>,
    target_theta: Option<&[f64]>,
) -> Result<SubjectEvaluation> {
    evaluate_subject_mixture_classes(
        model,
        mixture,
        subject,
        policy,
        seed,
        mixture_cache,
        target_theta,
    )
    .map_err(|failure| match failure {
        MixtureFailure::Setup(err) => err,
        MixtureFailure::Class { class, failure } => MantraError::Numerical(format!(
            "subject {} failed evaluating mixture class {} during {:?}: {} (hint: to \
accept this failure and continue evaluating remaining subjects that support a stable model, \
rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in \
does not fix the error, it accepts and reports it)",
            failure.subject.0, class.0, failure.stage, failure.message
        )),
    })
}

/// [`evaluate_subject_seeded_mixture`] under `capture_subject_failures`: the same class-
/// marginalized evaluation, with a failure kept as the subject's [`SubjectFailure`] (its stage
/// and kind, the class named in the message, as `agq::evaluate_subject_mixture_agq` names it)
/// rather than an error that ends the population.
fn evaluate_subject_seeded_mixture_detailed(
    model: &ExecutableModelPlan,
    mixture: &PopulationMixture,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    seed: Option<&[f64]>,
    mixture_cache: Option<&MixtureModeCache>,
    target_theta: Option<&[f64]>,
) -> std::result::Result<SubjectEvaluation, SubjectFailure> {
    evaluate_subject_mixture_classes(
        model,
        mixture,
        subject,
        policy,
        seed,
        mixture_cache,
        target_theta,
    )
    .map_err(|failure| match failure {
        MixtureFailure::Setup(err) => SubjectFailure {
            subject: subject.subject.clone(),
            stage: EvaluationStage::Predictions,
            error_kind: classify_subject_error(&err),
            message: err.to_string(),
            partial_state: None,
        },
        MixtureFailure::Class { class, mut failure } => {
            failure.message = format!("mixture class {}: {}", class.0, failure.message);
            *failure
        }
    })
}

/// Why a mixture subject could not be evaluated: before any class was searched (its admissible
/// classes or a class binding), or in one class's own evaluation.
enum MixtureFailure {
    Setup(MantraError),
    Class {
        class: SemanticId,
        failure: Box<SubjectFailure>,
    },
}

/// Each admissible class bound, searched from its own seed and combined
/// ([`combine_mixture_classes`]); the one loop behind both failure treatments.
fn evaluate_subject_mixture_classes(
    model: &ExecutableModelPlan,
    mixture: &PopulationMixture,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    seed: Option<&[f64]>,
    mixture_cache: Option<&MixtureModeCache>,
    target_theta: Option<&[f64]>,
) -> std::result::Result<SubjectEvaluation, MixtureFailure> {
    let weights = mixture.weights.values();
    let admissible = frem::admissible_classes(model, subject).map_err(MixtureFailure::Setup)?;
    let mut classes = Vec::with_capacity(admissible.len());
    for (class, &weight) in admissible
        .iter()
        .map(|&index| (&mixture.classes[index], &weights[index]))
    {
        let class_model = bind_mixture_class(model, class).map_err(MixtureFailure::Setup)?;
        // Issue #175: each class has its own independent conditional mode, so it warm-starts from
        // its own predicted/last-accepted seed in `mixture_cache` (when the caller has one),
        // never from `seed` (a flat, blended value that previously served every class alike,
        // fine as a cold-start fallback but wrong once a per-class cache exists).
        let class_seed = mixture_cache
            .and_then(|cache| cache.class(&class.id))
            .and_then(|class_cache| {
                target_theta
                    .and_then(|theta| class_cache.predicted_seed_for(&subject.subject, theta))
                    .or_else(|| class_cache.seed_for(&subject.subject).map(<[f64]>::to_vec))
            });
        let class_seed = class_seed.as_deref().or(seed);
        let evaluation =
            evaluate_subject_detailed_seeded(&class_model, subject, policy, class_seed).map_err(
                |failure| MixtureFailure::Class {
                    class: class.id.clone(),
                    failure: Box::new(failure),
                },
            )?;
        classes.push((class.id.clone(), weight, evaluation));
    }
    Ok(combine_mixture_classes(classes))
}

/// The class-marginalized subject evaluation from each class's own evaluation, whose
/// `laplace_nll` is that class's term of the *declared* objective (the Laplace term, or the
/// adaptive Gauss-Hermite term, issue #252): `-logsumexp_k(ln w_k - nll_ik)` is the exact mixture
/// marginal of whichever per-class term the caller computed.
pub(crate) fn combine_mixture_classes(
    classes: Vec<(SemanticId, f64, SubjectEvaluation)>,
) -> SubjectEvaluation {
    let ln_terms: Vec<f64> = classes
        .iter()
        .map(|(_, weight, evaluation)| math::ln(*weight) - evaluation.laplace_nll)
        .collect();
    let log_marginal = mantra_types::math::log_sum_exp(&ln_terms);
    let marginal_laplace_nll = -log_marginal;
    let mut map_index = 0;
    let mut map_posterior = f64::NEG_INFINITY;
    let mixture_classes: Vec<SubjectMixtureClassEvaluation> = classes
        .into_iter()
        .zip(ln_terms)
        .enumerate()
        .map(|(index, ((class, weight, evaluation), ln_term))| {
            let posterior_probability = math::exp(ln_term - log_marginal);
            if posterior_probability > map_posterior {
                map_posterior = posterior_probability;
                map_index = index;
            }
            let mixture_marginalization_nll = Some(marginal_laplace_nll - evaluation.laplace_nll);
            SubjectMixtureClassEvaluation {
                class,
                weight,
                posterior_probability,
                evaluation,
                mixture_marginalization_nll,
            }
        })
        .collect();
    let map = &mixture_classes[map_index];
    let mut outer = map.evaluation.clone();
    outer.laplace_nll = marginal_laplace_nll;
    // The MAP class's own terms plus its marginalization term, which the mixture's marginal adds
    // to that class's term exactly; nothing is apportioned among classes or endpoints.
    outer.objective_decomposition = map.evaluation.objective_decomposition.as_ref().map(|d| {
        let term = marginal_laplace_nll - map.evaluation.laplace_nll;
        Box::new(d.with_term(
            None,
            objective_decomposition::SharedPart::new(
                objective_decomposition::SharedTermKind::MixtureMarginalization,
                objective_decomposition::TermLevel::Subject,
                term,
                marginal_laplace_nll.abs() + map.evaluation.laplace_nll.abs(),
            ),
            marginal_laplace_nll,
        ))
    });
    // A FREM cell table's covariate density (issue #302) is the mixture's own:
    // `-ln sum_k pi_k p(z_O | cell k)` over the classes evaluated, not the MAP class's.
    outer.covariate_density_nll = mixture_classes
        .iter()
        .map(|class| {
            class
                .evaluation
                .covariate_density_nll
                .map(|density| math::ln(class.weight) - density)
        })
        .collect::<Option<Vec<f64>>>()
        .map(|terms| -mantra_types::math::log_sum_exp(&terms));
    outer.converged = mixture_classes.iter().all(|c| c.evaluation.converged);
    // The MAP class's grid byproducts describe that class's marginal, not the mixture's: they stay
    // on the class evaluations and the subject-level field is left empty.
    outer.quadrature = None;
    // The summary's `eta` is the MAP class's, whitened by that class's Omega, not the plan's: the
    // class evaluations keep their own.
    outer.eta_whitened = None;
    outer.mixture = Some(SubjectMixtureEvaluation {
        map_class: map.class.clone(),
        classes: mixture_classes,
    });
    outer
}

/// Per-subject conditional-mode ("EBE") warm-start store shared across a fit's outer
/// iterations. Holds each subject's most recently *accepted* `eta_hat`, consulted by
/// [`evaluate_subject_seeded`]/[`evaluate_population_with_cache`] and by `mantra-information`'s
/// per-subject closures to seed the damped-Newton search instead of restarting from zero.
///
/// Entries must be written only from an optimizer's accept-commit point, never from a rejected
/// line-search trial — otherwise the seed a subject receives would depend on how many trial
/// points were tried, breaking the deterministic-across-thread-counts guarantee. Reading the
/// store (`seed_for`) is always safe from inside a parallel per-subject evaluation, since writes
/// only ever happen in the single-threaded stretch between such evaluations.
/// Per-subject `d(eta_hat)/d(theta)` sensitivity (`q x theta_dim`, `[fixed_log; residual_log;
/// omega_log_cholesky]` column order) — mirrors `mantra-information`'s
/// `SubjectSensitivityMap` (this crate doesn't depend on `mantra-information`, so it's redeclared
/// here rather than shared) for issue #138's IFT predictor-corrector.
pub type SubjectSensitivityMap = std::collections::BTreeMap<SubjectId, Vec<Vec<f64>>>;

/// Issue #138's IFT predictor-corrector state: the accepted point (canonical
/// `[fixed_log; residual_log; omega_log_cholesky]` order, matching
/// `mantra-information`'s `theta_parameter_names`/`eta_theta_sensitivity` column order — *not*
/// `mantra-fit`'s `JointCoordinates::to_vec()` order, which is `[fixed; omega; residual]`; callers
/// must reorder before calling [`SubjectModeCache::predicted_seed_for`]) and each subject's
/// `d(eta_hat)/d(theta)` sensitivity at that point.
#[derive(Debug, Clone)]
struct PredictorState {
    theta_base: Vec<f64>,
    sensitivity: SubjectSensitivityMap,
}

#[derive(Debug, Clone, Default)]
pub struct SubjectModeCache {
    eta_hat: std::collections::BTreeMap<SubjectId, Vec<f64>>,
    /// What the search that found each recorded mode read there, where it converged on its
    /// gradient test (issue #434, [`warm_start_converged`]); always the recorded mode's own.
    mode_gradients: std::collections::BTreeMap<SubjectId, ModeObservationGradient>,
    predictor: Option<PredictorState>,
    /// Issue #256: conditional modes the caller vouches are converged *for the model every call in the current scope
    /// uses* (see [`Self::set_verified_modes`]); empty outside such a scope.
    verified: std::collections::BTreeMap<SubjectId, Vec<f64>>,
    /// The verified modes in the basis where Omega is the identity
    /// (`SubjectEvaluation::eta_whitened`), for the subjects whose evaluation carries one.
    verified_whitened: std::collections::BTreeMap<SubjectId, Vec<f64>>,
    scoped_memo: ScopedMemo,
}

/// Per-subject results computed once inside a verified-mode scope and shared by the later consumers of the same model point
/// (issue #256). Type-erased because the values live in crates above this one; empty after a clone, so a cloned cache never
/// shares results with its source.
#[derive(Default)]
struct ScopedMemo(
    std::sync::Mutex<
        std::collections::BTreeMap<SubjectId, std::sync::Arc<dyn std::any::Any + Send + Sync>>,
    >,
);

impl Clone for ScopedMemo {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for ScopedMemo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ScopedMemo")
    }
}

impl SubjectModeCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// This subject's last accepted `eta_hat`, if any evaluation has been recorded for it yet.
    pub fn seed_for(&self, subject: &SubjectId) -> Option<&[f64]> {
        self.eta_hat.get(subject).map(Vec::as_slice)
    }

    /// Record (or overwrite) one subject's accepted `eta_hat`. Call only from an accept-commit
    /// point in an optimizer's outer loop.
    pub fn record(&mut self, subject: SubjectId, eta: Vec<f64>) {
        self.mode_gradients.remove(&subject);
        self.eta_hat.insert(subject, eta);
    }

    /// What the search that found this subject's recorded mode read there, if it converged on
    /// its gradient test (issue #434): with [`warm_start_converged`], a search from that mode
    /// under the same parameter values is answered without a pass.
    pub fn mode_gradient_for(&self, subject: &SubjectId) -> Option<&ModeObservationGradient> {
        self.mode_gradients.get(subject)
    }

    /// Opens a verified-mode scope (issue #256): every subject of `evaluation` whose conditional-mode search ended on its
    /// gradient criterion (`converged` and not `stopped_at_noise_floor`) is recorded as a mode a later consumer may use
    /// as is, instead of re-running a search whose first solve would only find that the mode is already converged.
    ///
    /// **Scoped contract.** `evaluation` must be the evaluation of the model every cache-taking call inside the scope uses
    /// (the same parameters and policy; `rtr`'s closure rebuilds its model from chart coordinates, which can change the last bit
    /// of a parameter, so the mode is converged for a model one ulp away, far inside the search tolerance), and the scope
    /// must end with [`Self::clear_verified_modes`] before any call with a different model: the cache cannot check this. `rtr` opens one per accepted point around its closure and
    /// metric assembly, nothing else does. Starting a scope drops the previous scope's shared results.
    pub fn set_verified_modes(&mut self, evaluation: &PopulationEvaluation) {
        self.clear_verified_modes();
        for subject_eval in &evaluation.subjects {
            if subject_eval.converged
                && !subject_eval.stopped_at_noise_floor
                && subject_eval.eta.iter().all(|v| v.is_finite())
            {
                self.verified
                    .insert(subject_eval.subject.clone(), subject_eval.eta.clone());
                if let Some(z) = &subject_eval.eta_whitened {
                    self.verified_whitened
                        .insert(subject_eval.subject.clone(), z.clone());
                }
            }
        }
    }

    /// Ends the verified-mode scope and drops everything computed inside it.
    pub fn clear_verified_modes(&mut self) {
        self.verified.clear();
        self.verified_whitened.clear();
        self.scoped_memo
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// The subject's mode if a verified-mode scope is open and covers it.
    pub fn verified_mode(&self, subject: &SubjectId) -> Option<&[f64]> {
        self.verified.get(subject).map(Vec::as_slice)
    }

    /// That mode in the basis where Omega is the identity, where its evaluation carried one
    /// (`SubjectEvaluation::eta_whitened`, issue #278).
    pub fn verified_mode_whitened(&self, subject: &SubjectId) -> Option<&[f64]> {
        self.verified_whitened.get(subject).map(Vec::as_slice)
    }

    /// `compute()`'s value for `subject`, computed once per verified-mode scope and shared afterwards; outside a scope (or for a
    /// subject the scope does not cover) it just computes. Two different value types stored under one subject would collide:
    /// callers use one type per scope.
    pub fn scoped_shared<T: std::any::Any + Send + Sync>(
        &self,
        subject: &SubjectId,
        compute: impl FnOnce() -> Result<T>,
    ) -> Result<std::sync::Arc<T>> {
        if !self.verified.contains_key(subject) {
            return Ok(std::sync::Arc::new(compute()?));
        }
        {
            let memo = self.scoped_memo.0.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(shared) = memo.get(subject) {
                if let Ok(value) = std::sync::Arc::clone(shared).downcast::<T>() {
                    return Ok(value);
                }
            }
        }
        let value = std::sync::Arc::new(compute()?);
        self.scoped_memo
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(subject.clone(), value.clone());
        Ok(value)
    }

    /// Record every subject's `eta_hat` from an accepted [`PopulationEvaluation`]. Call only
    /// from an accept-commit point.
    pub fn record_from_population(&mut self, evaluation: &PopulationEvaluation) {
        for subject_eval in &evaluation.subjects {
            self.record(subject_eval.subject.clone(), subject_eval.eta.clone());
            if let Some(gradient) = subject_eval.mode_observation_gradient.get() {
                self.mode_gradients
                    .insert(subject_eval.subject.clone(), gradient.clone());
            }
        }
    }

    /// Records the accepted-point IFT mode sensitivities issue #138's predictor-corrector uses
    /// to predict a warm-start seed at a nearby `theta`. `theta_base` must already be in the
    /// canonical `[fixed_log; residual_log; omega_log_cholesky]` order documented on
    /// [`PredictorState`]. Call only from an accept-commit point, alongside
    /// [`Self::record_from_population`] — never from a rejected line-search trial (same
    /// determinism-across-thread-counts discipline the rest of this cache follows).
    pub fn record_predictor_state(
        &mut self,
        theta_base: Vec<f64>,
        sensitivity: SubjectSensitivityMap,
    ) {
        self.predictor = Some(PredictorState {
            theta_base,
            sensitivity,
        });
    }

    /// Predicts this subject's conditional mode at `target_theta` (same canonical order as
    /// `theta_base`, see [`PredictorState`]) via the first-order IFT Taylor expansion around the
    /// last accepted point: `eta_hat_accepted + S * (target_theta - theta_base)`.
    ///
    /// Returns `None` — never a panic, never a clamped/garbage value — if no predictor state or
    /// accepted `eta_hat` has been recorded yet for this subject, if `target_theta`'s dimension
    /// doesn't match the recorded `theta_base`, or if any predicted coordinate is non-finite
    /// (issue #138's "reject non-finite predicted coordinates" safeguard). Callers should fall
    /// back to [`Self::seed_for`] (and ultimately cold-start, i.e. `None` seed) in that case:
    /// `cache.predicted_seed_for(subject, theta).or_else(|| cache.seed_for(subject).map(<[f64]>::to_vec))`.
    pub fn predicted_seed_for(
        &self,
        subject: &SubjectId,
        target_theta: &[f64],
    ) -> Option<Vec<f64>> {
        match self.try_predict(subject, target_theta) {
            PredictOutcome::Used(seed) => {
                telemetry::record_predictor_seed_attempt(telemetry::PredictorSeedOutcome::Used);
                Some(seed)
            }
            PredictOutcome::Unavailable => {
                telemetry::record_predictor_seed_attempt(
                    telemetry::PredictorSeedOutcome::FallbackUnavailable,
                );
                None
            }
            PredictOutcome::NonFinite => {
                telemetry::record_predictor_seed_attempt(
                    telemetry::PredictorSeedOutcome::FallbackNonFinite,
                );
                None
            }
        }
    }

    fn try_predict(&self, subject: &SubjectId, target_theta: &[f64]) -> PredictOutcome {
        let Some(predictor) = self.predictor.as_ref() else {
            return PredictOutcome::Unavailable;
        };
        if target_theta.len() != predictor.theta_base.len() {
            return PredictOutcome::Unavailable;
        }
        let Some(eta_hat) = self.eta_hat.get(subject) else {
            return PredictOutcome::Unavailable;
        };
        let Some(sensitivity) = predictor.sensitivity.get(subject) else {
            return PredictOutcome::Unavailable;
        };
        if sensitivity.len() != eta_hat.len() {
            return PredictOutcome::Unavailable;
        }
        let delta: Vec<f64> = target_theta
            .iter()
            .zip(&predictor.theta_base)
            .map(|(t, b)| t - b)
            .collect();
        let mut predicted = eta_hat.clone();
        for (k, row) in sensitivity.iter().enumerate() {
            if row.len() != delta.len() {
                return PredictOutcome::Unavailable;
            }
            predicted[k] += row.iter().zip(&delta).map(|(s, d)| s * d).sum::<f64>();
        }
        if predicted.iter().all(|v| v.is_finite()) {
            PredictOutcome::Used(predicted)
        } else {
            PredictOutcome::NonFinite
        }
    }
}

enum PredictOutcome {
    Used(Vec<f64>),
    Unavailable,
    NonFinite,
}

/// Per-class cross-outer-iteration mode cache for `population_mixture` fitting (issue #175's
/// `eta_predictor` extension). One [`SubjectModeCache`] per mixture class, keyed by
/// `MixtureClass::id`. Each class, once bound via `bind_mixture_class`, is an ordinary non-mixture
/// plan with its own independent conditional mode and IFT sensitivity, so a plain per-class slot of
/// the existing single-subject cache is exactly the right shape — no changes to `SubjectModeCache`
/// itself are needed.
#[derive(Debug, Clone, Default)]
pub struct MixtureModeCache(std::collections::BTreeMap<SemanticId, SubjectModeCache>);

impl MixtureModeCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// This class's mode cache, if any subject has been recorded into it yet.
    pub fn class(&self, class_id: &SemanticId) -> Option<&SubjectModeCache> {
        self.0.get(class_id)
    }

    /// This class's mode cache, creating an empty one on first use. Call only from an
    /// accept-commit point (see [`SubjectModeCache`]'s own discipline, which this delegates to).
    pub fn class_mut(&mut self, class_id: &SemanticId) -> &mut SubjectModeCache {
        self.0.entry(class_id.clone()).or_default()
    }
}

pub fn evaluate_population(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<PopulationEvaluation> {
    evaluate_population_with_cache(model, population, policy, None)
}

/// Same as [`evaluate_population`], but each subject's evaluation is warm-started from `cache`
/// (when present) via [`evaluate_subject_seeded`]/[`evaluate_subject_detailed_seeded`]. Does not
/// itself update `cache` — callers own the cache's lifecycle and must record accepted results
/// back into it (see [`SubjectModeCache::record_from_population`]).
pub fn evaluate_population_with_cache(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
) -> Result<PopulationEvaluation> {
    policy.generic_ode_solver.tolerances.validate()?;
    evaluate_population_with_predicted_seed(model, population, policy, cache, None, None)
}

/// Same as [`evaluate_population_with_cache`], but each subject's seed is first attempted via
/// `cache`'s issue #138 predictor-corrector (`SubjectModeCache::predicted_seed_for`) against
/// `target_theta` — `mantra-fit`'s canonical `[fixed_log; residual_log; omega_log_cholesky]`
/// order, *not* `JointCoordinates::to_vec()`'s `[fixed; omega; residual]` order — falling back to
/// the plain last-accepted `eta_hat` ([`SubjectModeCache::seed_for`]) when the predictor has
/// nothing to offer yet or produces a non-finite coordinate, and to cold-start when neither is
/// available. `target_theta: None` reproduces [`evaluate_population_with_cache`] exactly (used by
/// it, and by every optimizer that hasn't wired issue #138's predictor — for those, `cache` never
/// has predictor state recorded into it either, so `predicted_seed_for` would return `None`
/// regardless).
///
/// `mixture_cache` (issue #175's rho-test seeding fix): for a `population_mixture`-bearing plan,
/// each class warm-starts from *its own* predicted/last-accepted seed in `mixture_cache`
/// (`MixtureModeCache::class`) rather than one blended `cache`/`target_theta` shared by every
/// class — see [`evaluate_subject_seeded_mixture`]'s own doc comment. Ignored for a non-mixture
/// plan.
pub fn evaluate_population_with_predicted_seed(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
    target_theta: Option<&[f64]>,
    mixture_cache: Option<&MixtureModeCache>,
) -> Result<PopulationEvaluation> {
    let mut evaluation = evaluate_population_with_predicted_seed_inner(
        model,
        population,
        policy,
        cache,
        target_theta,
        mixture_cache,
    )?;
    frem::declare_frem_objective(model, &mut evaluation);
    Ok(evaluation)
}

fn evaluate_population_with_predicted_seed_inner(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
    target_theta: Option<&[f64]>,
    mixture_cache: Option<&MixtureModeCache>,
) -> Result<PopulationEvaluation> {
    let mut evaluation = evaluate_population_terms(
        model,
        population,
        policy,
        cache,
        target_theta,
        mixture_cache,
    )?;
    objective_decomposition::attach_population_decomposition(
        model,
        population,
        &mut evaluation,
        policy.execution.reduction(),
    )?;
    Ok(evaluation)
}

/// The population evaluation of [`evaluate_population_with_predicted_seed_inner`] before its
/// decomposition is attached.
fn evaluate_population_terms(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
    target_theta: Option<&[f64]>,
    mixture_cache: Option<&MixtureModeCache>,
) -> Result<PopulationEvaluation> {
    eval_counts::bump_objective();
    reject_occasion_level_random_effects(model, "evaluate_population_with_predicted_seed")?;
    reject_group_level_random_effects(model, "evaluate_population_with_predicted_seed")?;
    reject_non_subject_residual_effect_bindings(model, "evaluate_population_with_predicted_seed")?;
    let resolve_seed = |subject_id: &SubjectId| -> Option<Vec<f64>> {
        if let Some(theta) = target_theta {
            if let Some(seed) = cache.and_then(|c| c.predicted_seed_for(subject_id, theta)) {
                return Some(seed);
            }
        }
        cache
            .and_then(|c| c.seed_for(subject_id))
            .map(<[f64]>::to_vec)
    };

    let mut ordered_subjects: Vec<_> = population.subjects.iter().collect();
    ordered_subjects.sort_by(|left, right| left.subject.cmp(&right.subject));
    let total_subjects = ordered_subjects.len();

    if total_subjects == 0 {
        if policy.capture_subject_failures {
            return Ok(PopulationEvaluation {
                frem: None,
                marginal_approximation: None,
                objective_name: mantra_model::population_objective_name(
                    model.eta_dimension(),
                    mantra_model::LAPLACE_CONTINUOUS_NAME,
                ),
                status: PopulationStatus::Failed,
                objective: None,
                total_subjects: 0,
                evaluated_subjects: 0,
                failed_subjects: 0,
                subjects: Vec::new(),
                failures: Vec::new(),
                population_failure: Some("population contains zero subjects".into()),
                source: None,
                objective_decomposition: None,
                latent_effects: Vec::new(),
            });
        } else {
            return Err(MantraError::Validation(
                "population contains zero subjects".into(),
            ));
        }
    }

    if !policy.capture_subject_failures {
        let evaluate_all = || -> Result<Vec<SubjectEvaluation>> {
            // Collect every outcome in `ordered_subjects` order and fold serially: rayon's own
            // `collect::<Result<_>>()` keeps whichever worker's error lands first, so the subject a
            // failed trial names (and the serialized fit trace) would depend on scheduling.
            let outcomes: Vec<Result<SubjectEvaluation>> =
                mantra_exec::map(mantra_exec::Axis::Subject, &ordered_subjects, |subject| {
                    let seed = resolve_seed(&subject.subject);
                    // Issue #175: `evaluate_subject_seeded`'s own dispatch has no `mixture_cache`/
                    // `target_theta` parameters, so a mixture plan is special-cased here directly
                    // rather than routed through it, exactly as `evaluate_subject_seeded` itself
                    // special-cases mixture before ever reaching `evaluate_subject_detailed_seeded`.
                    if let Some(mixture) = &model.population_mixture {
                        if model.binding.resolved_mixture_class.is_empty() {
                            return evaluate_subject_seeded_mixture(
                                model,
                                mixture,
                                subject,
                                policy,
                                seed.as_deref(),
                                mixture_cache,
                                target_theta,
                            );
                        }
                    }
                    evaluate_subject_seeded(model, subject, policy, seed.as_deref())
                });
            outcomes.into_iter().collect()
        };

        let subjects =
            crate::prepared::region(&population.subjects, policy.num_threads, evaluate_all)??;

        let mut objective = mantra_exec::reduce::Accumulator::scalar(policy.execution.reduction());
        let mut unconverged = 0;
        for value in &subjects {
            objective.add(&value.laplace_nll);
            if !value.converged {
                unconverged += 1;
            }
        }
        let status = if unconverged > 0 {
            PopulationStatus::Unconverged
        } else {
            PopulationStatus::Converged
        };

        return Ok(PopulationEvaluation {
            frem: None,
            marginal_approximation: None,
            objective_name: mantra_model::population_objective_name(
                model.eta_dimension(),
                mantra_model::LAPLACE_CONTINUOUS_NAME,
            ),
            status,
            objective: Some(objective.finish()),
            total_subjects,
            evaluated_subjects: subjects.len(),
            failed_subjects: unconverged,
            subjects,
            failures: Vec::new(),
            population_failure: None,
            source: None,
            objective_decomposition: None,
            latent_effects: Vec::new(),
        });
    }

    let evaluate_all = || -> Vec<std::result::Result<SubjectEvaluation, SubjectFailure>> {
        mantra_exec::map(mantra_exec::Axis::Subject, &ordered_subjects, |subject| {
            let seed = resolve_seed(&subject.subject);
            // A mixture plan is marginalized over its classes here exactly as on the fail-fast
            // branch above; evaluating the unbound plan directly would score the base model.
            if let Some(mixture) = &model.population_mixture {
                if model.binding.resolved_mixture_class.is_empty() {
                    return evaluate_subject_seeded_mixture_detailed(
                        model,
                        mixture,
                        subject,
                        policy,
                        seed.as_deref(),
                        mixture_cache,
                        target_theta,
                    );
                }
            }
            evaluate_subject_detailed_seeded(model, subject, policy, seed.as_deref())
        })
    };

    let results = crate::prepared::region(&population.subjects, policy.num_threads, evaluate_all)?;

    let mut subjects = Vec::new();
    let mut failures = Vec::new();
    let mut objective = mantra_exec::reduce::Accumulator::scalar(policy.execution.reduction());
    let mut unconverged = 0;

    for res in results {
        match res {
            Ok(eval) => {
                objective.add(&eval.laplace_nll);
                if !eval.converged {
                    unconverged += 1;
                }
                subjects.push(eval);
            }
            Err(failure) => {
                failures.push(failure);
            }
        }
    }

    let evaluated_subjects = subjects.len();
    let failed_subjects = unconverged + failures.len();

    if evaluated_subjects == 0 {
        return Ok(PopulationEvaluation {
            frem: None,
            marginal_approximation: None,
            objective_name: mantra_model::population_objective_name(
                model.eta_dimension(),
                mantra_model::LAPLACE_CONTINUOUS_NAME,
            ),
            status: PopulationStatus::Failed,
            objective: None,
            total_subjects,
            evaluated_subjects: 0,
            failed_subjects,
            subjects,
            failures,
            population_failure: Some(format!(
                "all {total_subjects} subjects in the population failed numerical evaluation"
            )),
            source: None,
            objective_decomposition: None,
            latent_effects: Vec::new(),
        });
    }

    let status = if !failures.is_empty() {
        PopulationStatus::PartialSuccess
    } else if unconverged > 0 {
        PopulationStatus::Unconverged
    } else {
        PopulationStatus::Converged
    };

    Ok(PopulationEvaluation {
        frem: None,
        marginal_approximation: None,
        objective_name: mantra_model::population_objective_name(
            model.eta_dimension(),
            mantra_model::LAPLACE_CONTINUOUS_NAME,
        ),
        status,
        objective: Some(objective.finish()),
        total_subjects,
        evaluated_subjects,
        failed_subjects,
        subjects,
        failures,
        population_failure: None,
        source: None,
        objective_decomposition: None,
        latent_effects: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, DoseAdministration, EventRecord};
    use mantra_model::{
        load_model_package, AdministrationRoute, ResidualError, StructuralComponent,
    };

    /// Issue #190: six subjects whose cold-start Hessian is indefinite (raw `Omega_CL = 0.09`
    /// model on data generated at `Omega_CL = 3.26`). Before damping relaxed on every
    /// well-predicted step, the Gershgorin floor set at `eta = 0` stayed in place, the search
    /// crept along at steepest-descent length and hit the 200-iteration cap unconverged.
    #[test]
    fn damped_newton_recovers_from_indefinite_cold_start_damping_floor() {
        let model = load_model_package(include_bytes!(
            "../../../validation/damped_newton_high_omega_spike/fixtures/sweep.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../validation/damped_newton_high_omega_spike/fixtures/ratchet_subjects.events.json"
        ))
        .unwrap()
        .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        assert_eq!(population.subjects.len(), 6);
        let policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::DampedNewton,
            ..RuntimePolicy::default()
        };
        for subject in &population.subjects {
            let evaluation = evaluate_subject_detailed(&model, subject, &policy).unwrap();
            assert!(
                evaluation.converged,
                "{} did not converge (gradient norm {:.3e} after {} iterations)",
                subject.subject.0, evaluation.gradient_norm, evaluation.iterations
            );
            assert!(
                evaluation.iterations < 40,
                "{} took {} iterations",
                subject.subject.0,
                evaluation.iterations
            );
        }
    }

    /// Issue #253: when the predicted decrease is below the objective's resolution, the line
    /// search takes the full step unevaluated instead of burning 21 solves on an Armijo test the
    /// objective cannot decide. The objective here is exactly the failure shape measured on
    /// `warfarin_ode_laplace`: every candidate looks 1e-9 *worse* than the start (solver noise)
    /// while the true predicted decrease is 1e-12.
    #[test]
    fn line_search_takes_a_noise_step_instead_of_exhausting_halvings() {
        use std::cell::Cell;
        let start = [0.0_f64];
        let calls = Cell::new(0usize);
        let objective = |x: &[f64]| -> Result<f64> {
            calls.set(calls.get() + 1);
            Ok(if x[0] == start[0] { 1.0 } else { 1.0 + 1e-9 })
        };
        // g = 1e-6, d = 1e-6 -> predicted decrease 1e-12, far below the 1e-7 floor.
        let gradient = [1e-6];
        let direction = [1e-6];

        let with_floor = backtracking_line_search(
            objective,
            |_| 1e-7,
            &start,
            &direction,
            &gradient,
            1e-4,
            SearchStep::Newton,
        )
        .unwrap()
        .expect("a noise step is always taken");
        assert!(with_floor.noise_step);
        assert_eq!(calls.get(), 1, "only the starting objective is evaluated");
        assert!((with_floor.point[0] - (-1e-6)).abs() < 1e-18, "full step");

        calls.set(0);
        let without_floor = backtracking_line_search(
            objective,
            |_| 0.0,
            &start,
            &direction,
            &gradient,
            1e-4,
            SearchStep::Newton,
        )
        .unwrap();
        assert!(without_floor.is_none(), "Armijo cannot pass at this noise");
        assert_eq!(calls.get(), 21, "the stall costs 21 whole-subject solves");
    }

    /// Control for the test above: the floor must not swallow a *resolvable* decrease. A
    /// threshold 1000x too loose takes a blind step where the properly scaled one runs Armijo.
    #[test]
    fn line_search_noise_floor_leaves_a_resolvable_decrease_to_armijo() {
        let start = [1.0_f64];
        // f = 0.5 (x - 0)^2; Newton direction from x = 1 is d = 1, predicted decrease 1.
        let objective = |x: &[f64]| -> Result<f64> { Ok(0.5 * x[0] * x[0]) };
        let gradient = [1.0];
        let direction = [1.0];

        let right = backtracking_line_search(
            objective,
            |_| 1e-7,
            &start,
            &direction,
            &gradient,
            1e-4,
            SearchStep::Newton,
        )
        .unwrap()
        .unwrap();
        assert!(!right.noise_step);
        assert_eq!(right.accepted_objective, 0.0);

        let too_loose = backtracking_line_search(
            objective,
            |_| 1e3,
            &start,
            &direction,
            &gradient,
            1e-4,
            SearchStep::Newton,
        )
        .unwrap()
        .unwrap();
        assert!(too_loose.noise_step, "a 1e3 floor hides a decrease of 1");
    }

    /// Issue #253: the per-subject search on an objective whose value carries solver-sized noise
    /// and whose curvature is too stiff to reach `eta_tolerance`. Without the
    /// noise floor the search spends its budget in failed line searches; with it the mode is
    /// accepted at the noise floor, flagged as such, and within the gradient's resolution of the
    /// true mode.
    /// Issue #278: the agreement ratio is formed where the objective resolves the predicted
    /// decrease, whatever the objective's size. With the absolute `1e-14` it was formed from one
    /// rounding quantum of a large objective (`0.13` here, a "poorly predicted" step), and
    /// withheld from a decrease an order-one objective resolves eighteen quanta of.
    #[test]
    fn the_agreement_ratio_is_formed_where_the_objective_resolves_the_prediction() {
        let large = 1.0e6_f64;
        let floor = conditional_objective_rounding_floor(large);
        let one_quantum_lower = f64::from_bits(large.to_bits() - 1);
        assert!(large - one_quantum_lower < floor);
        let predicted = 0.5 * floor;
        assert!(predicted > 1e-14);
        assert_eq!(
            agreement_ratio(large, one_quantum_lower, predicted, floor),
            1.0
        );
        assert_eq!(agreement_ratio(large, large, predicted, floor), 0.0);
        let resolved = agreement_ratio(large, large - 1e-3, 1e-3, floor);
        assert!((resolved - 1.0).abs() < 1e-6, "{resolved}");

        let small = 0.5_f64;
        let floor = conditional_objective_rounding_floor(small);
        let predicted = 4e-15;
        assert!(predicted > floor && predicted < 1e-14);
        let ratio = agreement_ratio(small, small - 1e-15, predicted, floor);
        assert!((ratio - 0.25).abs() < 0.03, "{ratio}");
    }

    #[test]
    fn damped_newton_search_stops_at_the_noise_floor_and_says_so() {
        use std::cell::Cell;
        const A: f64 = 1.0e4;
        const MODE: f64 = 0.37;
        let noise = |x: f64| 1.0e-8 * (1.0 + math::sin(x * 3.0e7).abs());
        let run = |floor: f64| {
            let evals = Cell::new(0usize);
            let objective = |x: &[f64]| -> Result<f64> {
                evals.set(evals.get() + 1);
                Ok(0.5 * A * (x[0] - MODE).powi(2) + noise(x[0]))
            };
            let gradient_curvature = |x: &[f64]| -> GradientCurvatureResult {
                // Exact gradient, but a curvature 3x too stiff (as the solver-tolerance-limited
                // second-order sensitivities are): each step closes only a third of the gap,
                // so the gradient never halves once steps stop being objective-checkable.
                let grad = A * (x[0] - MODE);
                Ok((vec![grad], vec![vec![3.0 * A]], None))
            };
            let outcome = damped_newton_eta_search(
                objective,
                |_| floor,
                gradient_curvature,
                &[0.0],
                1e-5,
                200,
                SearchNorms::EUCLIDEAN,
            )
            .ok()
            .unwrap();
            (outcome, evals.get())
        };

        let (with_floor, evals_with) = run(1e-7);
        assert!(with_floor.converged && with_floor.stopped_at_noise_floor);
        assert!(
            (with_floor.point[0] - MODE).abs() < 1e-4,
            "mode {} must stay precise, not merely stop",
            with_floor.point[0]
        );
        assert!(
            with_floor.gradient_norm.unwrap() > 1e-5,
            "above eta_tolerance by construction"
        );

        let (without_floor, evals_without) = run(0.0);
        assert!(!without_floor.stopped_at_noise_floor);
        assert!(
            !without_floor.converged,
            "Armijo cannot pass below the objective noise"
        );
        assert!(
            evals_without > 5 * evals_with,
            "without the floor the search spends {evals_without} objective solves against \
             {evals_with} with it"
        );
    }

    /// Issue #280: an objective whose own error is larger than the rounding of its final sum. Its
    /// value is `-4.24` and every point but the start reads `1e-13` high, forty times the rounding
    /// floor; the Newton step from the start predicts a decrease of `7e-14`, so no step length
    /// passes Armijo. The search has to take the step the objective cannot judge and let the
    /// gradient decide, not shorten it to nothing. An error of `1e-9`, outside the band two
    /// evaluations may differ by, is a refusal the search still believes.
    #[test]
    fn a_step_the_objective_cannot_judge_is_taken_and_one_it_can_is_not() {
        use std::cell::Cell;
        const MODE: f64 = 0.37;
        const START: f64 = MODE + 2.67e-7;
        let run = |error: f64, search: EtaOptimizerMode| {
            let evaluations = Cell::new(0usize);
            let objective = |x: &[f64]| -> Result<f64> {
                evaluations.set(evaluations.get() + 1);
                let bias = if x[0] == START { 0.0 } else { error };
                Ok(-4.24 + 0.5 * (x[0] - MODE).powi(2) + bias)
            };
            let floor = conditional_objective_rounding_floor;
            let (point, converged, at_noise_floor) = match search {
                EtaOptimizerMode::TrustRegion => {
                    let outcome = trust_region_eta_search(
                        objective,
                        floor,
                        |x: &[f64]| Ok((objective(x)?, vec![x[0] - MODE], vec![vec![1.0]])),
                        &[START],
                        1e-9,
                        50,
                        &|g: &[f64]| g[0].abs(),
                    )
                    .ok()
                    .unwrap();
                    (
                        outcome.point[0],
                        outcome.converged,
                        outcome.stopped_at_noise_floor,
                    )
                }
                _ => {
                    let outcome = damped_newton_eta_search(
                        objective,
                        floor,
                        |x: &[f64]| -> GradientCurvatureResult {
                            Ok((vec![x[0] - MODE], vec![vec![1.0]], None))
                        },
                        &[START],
                        1e-9,
                        50,
                        SearchNorms::EUCLIDEAN,
                    )
                    .ok()
                    .unwrap();
                    (
                        outcome.point[0],
                        outcome.converged,
                        outcome.stopped_at_noise_floor,
                    )
                }
            };
            (point, converged, at_noise_floor, evaluations.get())
        };
        assert!(
            7e-14 > 4.0 * conditional_objective_rounding_floor(-4.24),
            "the step's predicted decrease must be one the rounding floor leaves to the objective"
        );

        // The same refusal of a step that is not the Newton step is a failed line search: a
        // shortened step predicts a small decrease because it is short.
        let high = |x: &[f64]| -> Result<f64> {
            Ok(-4.24 + 0.5 * (x[0] - MODE).powi(2) + if x[0] == START { 0.0 } else { 1e-13 })
        };
        let line_search = |step: SearchStep| {
            backtracking_line_search(
                high,
                conditional_objective_rounding_floor,
                &[START],
                &[START - MODE],
                &[START - MODE],
                1e-4,
                step,
            )
            .unwrap()
        };
        assert!(line_search(SearchStep::Newton).is_some_and(|outcome| outcome.noise_step));
        assert!(line_search(SearchStep::Shortened).is_none());

        for search in [
            EtaOptimizerMode::DampedNewton,
            EtaOptimizerMode::TrustRegion,
        ] {
            let (point, converged, at_noise_floor, evaluations) = run(1e-13, search);
            assert!(
                converged && !at_noise_floor,
                "{search:?}: the step reaches the mode, where the gradient says so"
            );
            assert!((point - MODE).abs() < 1e-15, "{search:?}: {point}");
            assert!(
                evaluations <= 4,
                "{search:?}: {evaluations} objective evaluations for one step"
            );

            // (`DampedNewton` shortens the refused step until what is left of it is under the
            // rounding floor, and ends there flagged; `TrustRegion` ends unconverged.)
            let (point, converged, at_noise_floor, _) = run(1e-9, search);
            assert!(
                (point - START).abs() < 0.5 * (START - MODE) && (!converged || at_noise_floor),
                "{search:?}: a rise of 1e-9 is the objective refusing the step, not failing to \
                 resolve it (ended at {point}, converged {converged})"
            );
        }
    }

    /// The FeRx `warfarin_ode_laplace` case (`generic_ode`, default `bdf`) at its perturbed
    /// parameters, the point where issue #250's modes failed to converge.
    fn warfarin_ode_perturbed_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let mut template: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../validation/ferx/cases/warfarin_ode_laplace/mantra/model.template.json"
        ))
        .unwrap();
        let sm = &mut template["scientific_model"];
        for (id, value) in [
            ("TVCL", 0.26),
            ("TVV", 8.5),
            ("TVKA", 1.2),
            ("PROP_ERR", 0.05),
        ] {
            let parameter = sm["parameters"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|p| p["id"] == id)
                .unwrap();
            parameter["value"] = serde_json::json!(value);
        }
        sm["random_effects"][0]["covariance"] =
            serde_json::json!([[0.12, 0.0, 0.0], [0.0, 0.06, 0.0], [0.0, 0.0, 0.2]]);
        let model = load_model_package(&serde_json::to_vec(&template).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../validation/ferx/cases/warfarin_ode_laplace/mantra/events.json"
        ))
        .unwrap()
        .document;
        (
            model,
            mantra_data::compile_event_document(&document).unwrap(),
        )
    }

    /// Issue #250 / #253: before the noise-aware line search subjects 4 and 7 ended their
    /// conditional-mode search unconverged at gradient norms 1.5e-5 and 1.7e-5, just above
    /// `eta_tolerance = 1e-5`, because the Armijo test could not be decided below the solver's
    /// noise. Every subject must now converge, and the objective must stay where the pre-change
    /// default put it (76.458918523, from the unconverged-but-stationary modes).
    #[test]
    fn generic_ode_perturbed_point_modes_converge_at_the_noise_floor() {
        // Solver telemetry is process-global; take the guard so a test that has it enabled never
        // counts these solves.
        let (model, population) = warfarin_ode_perturbed_fixture();
        let evaluation =
            evaluate_population(&model, &population, &RuntimePolicy::default()).unwrap();
        let unconverged: Vec<_> = evaluation
            .subjects
            .iter()
            .filter(|s| !s.converged)
            .map(|s| (s.subject.0.clone(), s.gradient_norm))
            .collect();
        assert!(
            unconverged.is_empty(),
            "unconverged conditional modes: {unconverged:?}"
        );
        assert_eq!(evaluation.status, PopulationStatus::Converged);
        let objective = evaluation.objective.unwrap();
        assert!(
            (objective - 76.458_918_523).abs() < 1e-6,
            "objective {objective} moved from the pre-change value"
        );
    }

    fn policy_with_rtol(rtol: f64) -> RuntimePolicy {
        let mut policy = RuntimePolicy::default();
        // The integrator's tolerance: warfarin_ode is affine in its state, so its own backend
        // would ignore it (issue #139).
        policy.generic_ode_solver.backend = mantra_model::GenericOdeBackendChoice::Integrator;
        policy.generic_ode_solver.tolerances.rtol = rtol;
        policy.generic_ode_solver.tolerances.atol = 1e-2 * rtol;
        policy
    }

    /// Issues #251/#253: the tolerance policy reaches the integrator, and the mode search stays
    /// well-posed when it is loosened. At rtol 1e-4 the objective must differ from the default's
    /// (a knob that only changed the policy struct would leave it bitwise equal), by an amount
    /// the solver error explains (measured 3e-3 nats; asserted < 1e-2), and every subject's mode
    /// must still converge; an explicit default must reproduce the implicit default bit for bit.
    #[test]
    fn generic_ode_tolerance_reaches_the_solver_and_modes_still_converge() {
        // Solver telemetry is process-global; take the guard so a test that has it enabled never
        // counts these solves.
        let (model, population) = warfarin_ode_perturbed_fixture();
        let mut integrated = RuntimePolicy::default();
        integrated.generic_ode_solver.backend = mantra_model::GenericOdeBackendChoice::Integrator;
        let default = evaluate_population(&model, &population, &integrated).unwrap();
        let explicit = evaluate_population(&model, &population, &policy_with_rtol(1e-8)).unwrap();
        assert_eq!(
            default.objective, explicit.objective,
            "an explicit rtol 1e-8 / atol 1e-10 is the default, bit for bit"
        );

        for rtol in [1e-6, 1e-4] {
            let loose = evaluate_population(&model, &population, &policy_with_rtol(rtol)).unwrap();
            let unconverged: Vec<_> = loose
                .subjects
                .iter()
                .filter(|s| !s.converged)
                .map(|s| s.subject.0.clone())
                .collect();
            assert!(unconverged.is_empty(), "rtol {rtol}: {unconverged:?}");
            let shift = (loose.objective.unwrap() - default.objective.unwrap()).abs();
            assert!(
                shift > 1e-9,
                "rtol {rtol} left the objective unchanged: {shift:e}"
            );
            assert!(
                shift < 1e-2,
                "rtol {rtol} shifted the objective by {shift:e}"
            );
        }
    }

    /// Issue #435's sweep found it: a `generic_ode` tape that reads no leaf at all (the
    /// hidden-Markov fixtures' clock, `A' = 1`) gave the walk no leaf to take the carriers'
    /// dimension from, so on the integrator its constants carried no derivative slot and the
    /// value solve's Jacobian read past the end of one. It evaluates on the integrator as it does
    /// on the backend compilation chose.
    #[test]
    fn a_tape_that_reads_no_leaf_runs_on_the_integrator() {
        for stem in [
            "hidden_markov_fev1_emission_treatment",
            "hidden_markov_shared_chain_bivariate",
        ] {
            let root = format!("{}/../../fixtures", env!("CARGO_MANIFEST_DIR"));
            let model = mantra_model::load_model_package(
                &std::fs::read(format!("{root}/{stem}.model.json")).unwrap(),
            )
            .unwrap()
            .package
            .compile()
            .unwrap();
            let population = mantra_data::compile_event_document(
                &mantra_data::load_event_document(
                    &std::fs::read(format!("{root}/{stem}.events.json")).unwrap(),
                )
                .unwrap()
                .document,
            )
            .unwrap();
            let chosen = evaluate_population(&model, &population, &RuntimePolicy::default())
                .unwrap()
                .objective
                .unwrap();
            let mut integrated = RuntimePolicy::default();
            integrated.generic_ode_solver.backend =
                mantra_model::GenericOdeBackendChoice::Integrator;
            let on_integrator = evaluate_population(&model, &population, &integrated)
                .unwrap()
                .objective
                .unwrap();
            assert!(
                (on_integrator - chosen).abs() <= 1e-6 * chosen.abs().max(1.0),
                "{stem}: {on_integrator} on the integrator, {chosen} as compiled"
            );
        }
    }

    /// Issue #433: a `generic_ode` whose derivative is Michaelis-Menten elimination written as a
    /// 2x2 `linear_algebra` solve (with `Km_i` a `det`) solves to the independent Lambert-W oracle
    /// (`mantra_reference::nonlinear_ode`) with its joint `[log Vmax, log Km, eta]` gradient and
    /// Hessian, within ten times the errors the same oracle measures on the plain-arithmetic
    /// fixture (`validation/ode/reports/one_compartment_michaelis_menten_second_order.json`).
    #[test]
    fn a_linear_algebra_right_hand_side_solves_to_the_michaelis_menten_oracle() {
        let root = format!("{}/../../fixtures", env!("CARGO_MANIFEST_DIR"));
        let model = mantra_model::load_model_package(
            &std::fs::read(format!(
                "{root}/generic_ode_michaelis_menten_linear_algebra.model.json"
            ))
            .unwrap(),
        )
        .unwrap()
        .package
        .compile()
        .unwrap();
        let population = mantra_data::compile_event_document(
            &mantra_data::load_event_document(
                &std::fs::read(format!(
                    "{root}/one_compartment_iv_bolus_michaelis_menten.events.json"
                ))
                .unwrap(),
            )
            .unwrap()
            .document,
        )
        .unwrap();
        let eta = [0.15];
        let (vmax, km, dose) = (40.0 * mantra_types::math::exp(eta[0]), 80.0, 100.0);
        let mut solver = RuntimePolicy::default().generic_ode_solver;
        solver.backend = mantra_model::GenericOdeBackendChoice::Integrator;
        let records = simulate_subject_with_joint_second_order_sensitivities(
            &model,
            &population.subjects[0],
            &eta,
            solver,
        )
        .unwrap();
        assert!(records.len() >= 6);
        // `log Vmax` and `eta` both act on `Vmax_i` as `d/dc = Vmax_i`; `log Km` on `Km_i`.
        let cluster = [0usize, 1, 0];
        let values = [vmax, km];
        for record in &records {
            let time = record.prediction.time;
            let (state, gradient, hessian) =
                mantra_reference::nonlinear_ode::michaelis_menten_state_and_second_order_sensitivity(
                    vmax, km, dose, time,
                );
            assert!(
                (record.prediction.prediction - state).abs() < 1e-6,
                "t = {time}: {} against {state}",
                record.prediction.prediction
            );
            for a in 0..3 {
                let expected = values[cluster[a]] * gradient[cluster[a]];
                assert!(
                    (record.gradient[a] - expected).abs() < 3.4e-7,
                    "t = {time}, gradient {a}: {} against {expected}",
                    record.gradient[a]
                );
                for b in 0..3 {
                    let (ca, cb) = (cluster[a], cluster[b]);
                    let expected = if ca == cb {
                        values[ca] * values[ca] * hessian[ca][ca] + values[ca] * gradient[ca]
                    } else {
                        values[ca] * values[cb] * hessian[ca][cb]
                    };
                    assert!(
                        (record.hessian[a][b] - expected).abs() < 1.8e-6,
                        "t = {time}, hessian ({a}, {b}): {} against {expected}",
                        record.hessian[a][b]
                    );
                }
            }
        }
    }

    /// The oral fixture with its Omega rebuilt from a perturbed Cholesky factor: `scale`
    /// multiplies the whole factor, `log_l00_shift` is added to the log of its first diagonal
    /// entry and `l10_shift` to its `(1, 0)` entry.
    #[allow(clippy::needless_range_loop)]
    fn oral_fixture_with_perturbed_omega(
        scale: f64,
        log_l00_shift: f64,
        l10_shift: f64,
    ) -> (ExecutableModelPlan, SegmentedPopulation) {
        let model = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let q = model.omega.len();
        let mut lower = cholesky(&model.omega).unwrap();
        lower[0][0] = math::exp(math::ln(lower[0][0]) + log_l00_shift);
        lower[1][0] += l10_shift;
        let mut omega = vec![vec![0.0; q]; q];
        for i in 0..q {
            for j in 0..q {
                omega[i][j] = scale * (0..q).map(|k| lower[i][k] * lower[j][k]).sum::<f64>();
            }
        }
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap()
        .document;
        (
            model.with_omega(&omega).unwrap(),
            mantra_data::compile_events(&document.records).unwrap(),
        )
    }

    /// Issue #278: a tight prior is a small variance, not an indefinite matrix. As the prior on
    /// the first eta tightens its mode goes to zero and its Laplace factor to one, so a subject's
    /// Laplace term stops moving. `mantra_model::cholesky` used to refuse any variance at or below
    /// an absolute `1e-14`, so a standard deviation of `1e-7` did not compile.
    #[test]
    fn a_tight_prior_is_a_small_variance_at_any_scale() {
        let base = load_model_package(include_bytes!(
            "../../../validation/explore/fixtures/simple.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../validation/explore/fixtures/simple.events.json"
        ))
        .unwrap()
        .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        let policy = RuntimePolicy::default();
        let at = |standard_deviation: f64| {
            let mut omega = base.omega.clone();
            for cell in omega[0].iter_mut() {
                *cell = 0.0;
            }
            for row in omega.iter_mut() {
                row[0] = 0.0;
            }
            omega[0][0] = standard_deviation * standard_deviation;
            let model = base.with_omega(&omega).unwrap_or_else(|error| {
                panic!("a standard deviation of {standard_deviation:e}: {error}")
            });
            evaluate_population(&model, &population, &policy).unwrap_or_else(|error| {
                panic!("a standard deviation of {standard_deviation:e}: {error}")
            })
        };
        let reference = at(1e-5);
        for standard_deviation in [1e-7, 1e-10, 1e-20, 1e-100] {
            let evaluation = at(standard_deviation);
            for (subject, at_reference) in evaluation.subjects.iter().zip(&reference.subjects) {
                assert!(
                    subject.converged,
                    "{} at {standard_deviation:e}",
                    subject.subject.0
                );
                assert!(
                    subject.eta[0].abs() <= 1e3 * standard_deviation,
                    "{} at {standard_deviation:e}: eta {:?}",
                    subject.subject.0,
                    subject.eta
                );
                assert!(
                    (subject.laplace_nll - at_reference.laplace_nll).abs()
                        < 1e-6 * at_reference.laplace_nll.abs().max(1.0),
                    "{} at {standard_deviation:e}: {} against {} at 1e-5",
                    subject.subject.0,
                    subject.laplace_nll,
                    at_reference.laplace_nll
                );
            }
        }
    }

    /// Issue #278: a conditional mode seeded from far outside a tight prior is the mode, in the
    /// prior's own units. A fit that takes a variance down by many orders of magnitude in one step
    /// seeds each subject's search at the new point with its mode at the old one, which is then
    /// `1e20` and more prior standard deviations out; the search's objective was right there, but
    /// the eta it reported was the rounding left from cancelling the seed (`1e-18` where the mode
    /// is `1e-50`), and the closures, which read the mode back in whitened coordinates, returned
    /// an Omega gradient of `1e26`.
    #[test]
    fn a_mode_seeded_from_outside_a_tight_prior_is_the_mode_in_the_prior_s_units() {
        let base = load_model_package(include_bytes!(
            "../../../validation/explore/fixtures/simple.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../validation/explore/fixtures/simple.events.json"
        ))
        .unwrap()
        .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        let policy = RuntimePolicy::default();
        let seeds = evaluate_population(&base, &population, &policy).unwrap();
        for standard_deviation in [1e-3, 1e-12, 1e-25, 1e-60] {
            let mut omega = base.omega.clone();
            for cell in omega[0].iter_mut() {
                *cell = 0.0;
            }
            for row in omega.iter_mut() {
                row[0] = 0.0;
            }
            omega[0][0] = standard_deviation * standard_deviation;
            let model = base.with_omega(&omega).unwrap();
            for (subject, seed) in population.subjects.iter().zip(&seeds.subjects) {
                assert!(
                    seed.eta[0].abs() > 1e-4,
                    "control: the seed is far outside the tight prior"
                );
                let cold = evaluate_subject(&model, subject, &policy).unwrap();
                let warm =
                    evaluate_subject_seeded(&model, subject, &policy, Some(&seed.eta)).unwrap();
                assert!(cold.converged && warm.converged);
                assert!(
                    (warm.eta[0] - cold.eta[0]).abs() <= 1e-6 * standard_deviation,
                    "{} at {standard_deviation:e}: seeded mode {:e} against {:e} from the prior                      mean, {:e} prior standard deviations apart",
                    seed.subject.0,
                    warm.eta[0],
                    cold.eta[0],
                    (warm.eta[0] - cold.eta[0]).abs() / standard_deviation
                );
                // Two searches at the default tolerance agree to about `1e-7` in the objective.
                assert!(
                    (warm.laplace_nll - cold.laplace_nll).abs()
                        <= 1e-6 * cold.laplace_nll.abs().max(1.0),
                    "{} at {standard_deviation:e}: {} against {}",
                    seed.subject.0,
                    warm.laplace_nll,
                    cold.laplace_nll
                );
            }
        }
    }

    /// Issue #280: the search whitens a tight prior and leaves a loose one at the latent vector's
    /// own scale. In the whitened coordinates alone a unit step along a loose direction is a prior
    /// standard deviation long, the curvature there grows as its square, and the damping a
    /// non-convex start falls back to grows with it: on this fixture one subject's search took 10
    /// iterations at a standard deviation of `1e3` and 17 at `1e10` where it takes 6, and from
    /// about `2e11` the damping passed its ceiling and the evaluation failed. As the prior on the
    /// first eta vanishes the mode and the conditional Hessian stop moving, so a subject's Laplace
    /// term grows by the logarithm of the standard deviation and nothing else.
    #[test]
    fn a_loose_prior_is_searched_at_the_latent_vector_s_own_scale() {
        let base = load_model_package(include_bytes!(
            "../../../validation/explore/fixtures/simple.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../validation/explore/fixtures/simple.events.json"
        ))
        .unwrap()
        .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        for optimizer in [
            EtaOptimizerMode::DampedNewton,
            EtaOptimizerMode::TrustRegion,
            EtaOptimizerMode::FisherScoring,
        ] {
            let policy = RuntimePolicy {
                eta_optimizer: optimizer,
                ..RuntimePolicy::default()
            };
            let at = |standard_deviation: f64| {
                let mut omega = base.omega.clone();
                omega[0][0] = standard_deviation * standard_deviation;
                evaluate_population(&base.with_omega(&omega).unwrap(), &population, &policy)
                    .unwrap_or_else(|error| {
                        panic!("{optimizer:?} at a standard deviation of {standard_deviation:e}: {error}")
                    })
            };
            let reference = at(1e3);
            for standard_deviation in [1e6, 1e9, 1e12, 1e15] {
                let evaluation = at(standard_deviation);
                for (subject, at_reference) in evaluation.subjects.iter().zip(&reference.subjects) {
                    assert!(
                        subject.converged && subject.iterations <= at_reference.iterations + 1,
                        "{optimizer:?}, {} at {standard_deviation:e}: converged {} in {} iterations \
                         against {} at 1e3",
                        subject.subject.0,
                        subject.converged,
                        subject.iterations,
                        at_reference.iterations
                    );
                    let expected = at_reference.laplace_nll + math::ln(standard_deviation / 1e3);
                    assert!(
                        (subject.laplace_nll - expected).abs() < 1e-5,
                        "{optimizer:?}, {} at {standard_deviation:e}: Laplace term {} against {expected}",
                        subject.subject.0,
                        subject.laplace_nll
                    );
                }
            }
        }
    }

    fn euclidean_norm(vector: &[f64]) -> f64 {
        vector.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    /// Issue #278: with Omega given by its factor, two effects can be correlated to within any
    /// gap, and every mode search must still reach the gradient tolerance it is held to. The
    /// trust-region search did not from a gap of `1e-17`: its subproblem's inner tolerance was
    /// measured in the searched coordinates, where the collapsed direction's share of the
    /// residual is negligible, while the search stops on the gradient with respect to the latent
    /// vector, in which that share is everything. It ended on a step the objective cannot
    /// resolve with a gradient of `0.095` standing.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn every_mode_search_resolves_a_prior_direction_whose_pivot_has_collapsed() {
        let (base, population) = oral_fixture_with_perturbed_omega(1.0, 0.0, 0.0);
        let q = base.omega.len();
        let (a, b) = (base.omega[0][0], base.omega[1][1]);
        for gap in [1e-4, 1e-10, 1e-17, 1e-20, 1e-24] {
            let mut lower = vec![vec![0.0; q]; q];
            lower[0][0] = a.sqrt();
            lower[1][0] = (1.0 - gap) * b.sqrt();
            lower[1][1] = b.sqrt() * (gap * (2.0 - gap)).sqrt();
            for k in 2..q {
                lower[k][k] = base.omega[k][k].sqrt();
            }
            let model = base.with_omega_factor(&lower).unwrap();
            for eta_optimizer in [
                EtaOptimizerMode::DampedNewton,
                EtaOptimizerMode::TrustRegion,
                EtaOptimizerMode::FisherScoring,
            ] {
                let policy = RuntimePolicy {
                    eta_optimizer,
                    ..RuntimePolicy::default()
                };
                for subject in &population.subjects {
                    let evaluation = evaluate_subject(&model, subject, &policy).unwrap();
                    assert!(
                        evaluation.converged
                            && !evaluation.stopped_at_noise_floor
                            && evaluation.gradient_norm <= policy.eta_tolerance,
                        "gap {gap:e}, {eta_optimizer:?}, {}: converged {}, at resolution {}, \
                         gradient norm {:e}",
                        subject.subject.0,
                        evaluation.converged,
                        evaluation.stopped_at_noise_floor,
                        evaluation.gradient_norm
                    );
                }
            }
        }
    }

    /// Issue #280: the Laplace posterior of eta is applied as `L W^-1 L^T`, never by factoring
    /// `H = A + Omega^-1`. Where Omega is well conditioned the covariance is `H`'s inverse. As
    /// Omega goes singular along a direction off the axes, the mode's sensitivity to a fixed
    /// coordinate, `-H^-1 Q_eta_theta`, agrees with a central difference of the mode itself.
    ///
    /// This holds the formula, not a repair: measured on this fixture, a solve through a factor
    /// of `H` agrees with the same differences to `6e-8` of the largest entry at every pivot here
    /// (`4e-8` through `W`), because what `H`'s ill-conditioning loses lies along the direction
    /// in which the solution is small. The posterior moved to `W` so that one factor serves
    /// every consumer, as the closures did.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn the_eta_posterior_holds_as_omega_goes_singular_off_the_axes() {
        let (base, population) = oral_fixture_with_perturbed_omega(1.0, 0.0, 0.0);
        let q = base.omega.len();
        let solver = GenericOdeSolverPolicy::default();
        let policy = RuntimePolicy {
            eta_tolerance: 1e-11,
            ..RuntimePolicy::default()
        };
        let with_last_pivot = |pivot: f64| {
            let mut lower = cholesky(&base.omega).unwrap();
            for j in 0..q - 1 {
                lower[q - 1][j] = 0.03 / (1.0 + j as f64);
            }
            lower[q - 1][q - 1] = pivot;
            let mut omega = vec![vec![0.0; q]; q];
            for i in 0..q {
                for j in 0..q {
                    omega[i][j] = (0..q).map(|k| lower[i][k] * lower[j][k]).sum();
                }
            }
            base.with_omega(&omega).unwrap()
        };

        // Well conditioned: the covariance is the inverse of the conditional Hessian.
        let model = with_last_pivot(0.2);
        for subject in &population.subjects {
            let eta = evaluate_subject(&model, subject, &policy).unwrap().eta;
            let covariance = eta_posterior_covariance(&model, subject, &eta, solver).unwrap();
            let (_, _, hessian) =
                conditional_nll_gradient_hessian(&model, subject, &eta, solver).unwrap();
            for i in 0..q {
                for j in 0..q {
                    let product: f64 = (0..q).map(|k| hessian[i][k] * covariance[k][j]).sum();
                    let identity = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (product - identity).abs() < 1e-9,
                        "H Sigma [{i}][{j}] = {product}"
                    );
                }
            }
        }

        let p = base.fixed_parameter_ids.len();
        let step = 1e-4;
        // (The plan takes Omega as a matrix here, and below a pivot of `1e-6` the factor recovered
        // from `L L^T` has lost that pivot to rounding: `validation/positive_definiteness`, issue
        // #278.)
        for pivot in [1e-3, 1e-5, 1e-6] {
            let model = with_last_pivot(pivot);
            let coordinates = model.fixed_coordinates();
            for subject in &population.subjects {
                let at_mode = evaluate_subject(&model, subject, &policy).unwrap();
                assert!(at_mode.converged, "pivot {pivot:e}");
                for c in 0..p {
                    let mode_at = |sign: f64| {
                        let mut moved = coordinates.clone();
                        moved[c] += sign * step;
                        let evaluation = evaluate_subject_seeded(
                            &model.with_fixed_coordinates(&moved).unwrap(),
                            subject,
                            &policy,
                            Some(&at_mode.eta),
                        )
                        .unwrap();
                        assert!(evaluation.converged, "pivot {pivot:e}, coordinate {c}");
                        evaluation.eta
                    };
                    let (plus, minus) = (mode_at(1.0), mode_at(-1.0));
                    // `d eta_hat / d theta = -H^-1 Q_eta_theta`, the cross term from a difference
                    // of the observation term's eta gradient at the mode held fixed (the prior
                    // does not depend on a fixed coordinate).
                    let gradient_at = |sign: f64| {
                        let mut moved = coordinates.clone();
                        moved[c] += sign * step;
                        observation_nll_gradient_hessian_internal(
                            &model.with_fixed_coordinates(&moved).unwrap(),
                            subject,
                            &at_mode.eta,
                            solver,
                        )
                        .unwrap()
                        .gradient
                    };
                    let minus_cross: Vec<f64> = gradient_at(1.0)
                        .iter()
                        .zip(&gradient_at(-1.0))
                        .map(|(up, down)| -(up - down) / (2.0 * step))
                        .collect();
                    let sensitivity = EtaPosterior::at(&model, subject, &at_mode.eta, solver)
                        .unwrap()
                        .solve(&minus_cross)
                        .unwrap();
                    let scale = sensitivity
                        .iter()
                        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
                    for k in 0..q {
                        let difference = (plus[k] - minus[k]) / (2.0 * step);
                        assert!(
                            (sensitivity[k] - difference).abs() <= 1e-5 * scale,
                            "pivot {pivot:e}, {}, d eta[{k}] / d theta[{c}]: {} against a \
                             difference of {difference} (largest entry {scale:e})",
                            subject.subject.0,
                            sensitivity[k]
                        );
                    }
                }
            }
        }
    }

    /// Issue #273: an analytical kernel's objective is deterministic to rounding, not exact. With
    /// a zero resolution the searches accepted a step only on an observed decrease, so asked for
    /// a tight `eta_tolerance` they gave up unconverged at some population points. Over the 922
    /// subject evaluations below (Omega's scale, then the first two entries of its Cholesky
    /// factor), a zero resolution leaves 44 modes short of `1e-12` under `DampedNewton` (worst
    /// gradient norm `3.6e-7`), 436 under `TrustRegion` (`5.0e-7`) and 544 under `FisherScoring`
    /// (`9.8e-8`). Every subject must reach the requested tolerance under all three.
    #[test]
    fn analytical_modes_reach_a_tight_tolerance_through_the_rounding_floor() {
        let mut points: Vec<(f64, f64, f64)> = (0..61)
            .map(|step| (1.0 + 1e-4 * step as f64, 0.0, 0.0))
            .collect();
        points.extend((0..400).map(|step| {
            (
                1.0,
                1e-5 * (step as f64 - 200.0),
                1e-5 * ((step * 7 % 13) as f64 - 6.0),
            )
        }));
        assert_eq!(2 * points.len(), 922);
        for optimizer in [
            EtaOptimizerMode::DampedNewton,
            EtaOptimizerMode::TrustRegion,
            EtaOptimizerMode::FisherScoring,
        ] {
            let policy = RuntimePolicy {
                eta_tolerance: 1e-12,
                eta_optimizer: optimizer,
                ..RuntimePolicy::default()
            };
            let mut stalled = Vec::new();
            for &(scale, log_l00_shift, l10_shift) in &points {
                let (model, population) =
                    oral_fixture_with_perturbed_omega(scale, log_l00_shift, l10_shift);
                for subject in &population.subjects {
                    let evaluation = evaluate_subject(&model, subject, &policy).unwrap();
                    if !evaluation.converged || evaluation.gradient_norm > 1e-12 {
                        stalled.push((
                            (scale, log_l00_shift, l10_shift),
                            subject.subject.0.clone(),
                            evaluation.gradient_norm,
                        ));
                    }
                    assert!(
                        !evaluation.stopped_at_noise_floor,
                        "1e-12 is above the gradient's own resolution on this fixture"
                    );
                }
            }
            assert!(
                stalled.is_empty(),
                "{optimizer:?}: modes short of eta_tolerance 1e-12: {stalled:?}"
            );
        }
    }

    /// The other side of the test above: a tolerance below what the gradient itself resolves is
    /// not reachable, and the search must say so (converged at the objective's resolution,
    /// flagged) rather than burn its iteration budget or report an unconverged mode that is in
    /// fact as precise as the arithmetic allows.
    #[test]
    fn an_unreachable_tolerance_ends_at_the_rounding_floor_and_says_so() {
        let (model, population) = oral_fixture_with_perturbed_omega(1.0, 0.0, 0.0);
        let policy = RuntimePolicy {
            eta_tolerance: 1e-18,
            ..RuntimePolicy::default()
        };
        for subject in &population.subjects {
            let evaluation = evaluate_subject(&model, subject, &policy).unwrap();
            assert!(evaluation.converged && evaluation.stopped_at_noise_floor);
            assert!(
                evaluation.gradient_norm < 1e-11,
                "the mode must be at the gradient's resolution, got {:e}",
                evaluation.gradient_norm
            );
            assert!(
                evaluation.iterations < 20,
                "{} iterations",
                evaluation.iterations
            );
        }
    }

    /// The rounding floor is a few ulps of the objective and never displaces the solver floor.
    #[test]
    fn conditional_objective_resolution_is_rounding_sized_off_generic_ode() {
        let (analytical, _) = oral_fixture_with_perturbed_omega(1.0, 0.0, 0.0);
        let policy = RuntimePolicy::default();
        let small = conditional_objective_resolution(&analytical, &policy, 0.25);
        let large = conditional_objective_resolution(&analytical, &policy, -1234.5);
        assert_eq!(small, CONDITIONAL_OBJECTIVE_ROUNDING_SAFETY * f64::EPSILON);
        assert_eq!(small, conditional_objective_rounding_floor(0.25));
        assert_eq!(
            large,
            CONDITIONAL_OBJECTIVE_ROUNDING_SAFETY * f64::EPSILON * 1234.5
        );
        assert!(
            large < 1e-11,
            "a rounding floor, not a tolerance: {large:e}"
        );

        // warfarin_ode is affine in its state, so on its own backend it has no solver floor; the
        // integrator's is the one compared here (issue #139).
        let (ode_model, _) = warfarin_ode_perturbed_fixture();
        let policy = RuntimePolicy {
            generic_ode_solver: mantra_model::GenericOdeSolverPolicy {
                backend: mantra_model::GenericOdeBackendChoice::Integrator,
                ..Default::default()
            },
            ..policy
        };
        assert_eq!(
            conditional_objective_resolution(&ode_model, &policy, 76.0),
            ode::objective_noise_floor(&ode_model, policy.generic_ode_solver, 76.0),
            "the solver floor is far above rounding and must win"
        );
    }

    /// The objective noise floor follows the solver tolerance (issue #253): a floor pinned at the
    /// default would stall again as soon as `rtol` was loosened, and one pinned too tight would
    /// never engage.
    #[test]
    fn objective_noise_floor_scales_with_the_solver_rtol() {
        use mantra_model::GenericOdeTolerances;
        let (model, _) = warfarin_ode_perturbed_fixture();
        let at = |rtol: f64| {
            ode::objective_noise_floor(
                &model,
                mantra_model::GenericOdeSolverPolicy {
                    tolerances: GenericOdeTolerances {
                        rtol,
                        atol: 1e-10,
                        ..GenericOdeTolerances::default()
                    },
                    backend: mantra_model::GenericOdeBackendChoice::Integrator,
                    ..Default::default()
                },
                76.0,
            )
        };
        assert!((at(1e-8) - 10.0 * 1e-8 * 76.0).abs() < 1e-18);
        assert!((at(1e-4) / at(1e-8) - 1e4).abs() < 1e-6);
    }

    /// A `generic_ode` executed by the matrix exponential (issue #139) is exact to rounding like
    /// every closed-form kernel: no solver floor, whatever the tolerance says.
    #[test]
    fn objective_noise_floor_is_zero_for_a_generic_ode_on_the_matrix_exponential() {
        let (model, _) = warfarin_ode_perturbed_fixture();
        assert_eq!(
            model.generic_ode_backend(mantra_model::GenericOdeBackendChoice::Auto),
            Some(mantra_model::CompiledGenericOdeBackend::MatrixExponential)
        );
        assert_eq!(
            ode::objective_noise_floor(&model, Default::default(), 76.0),
            0.0
        );
    }

    /// The floor is engaged only for `generic_ode`: an analytical kernel's objective is exact to
    /// rounding, so its noise floor is exactly zero (and every noise-aware shortcut is off).
    #[test]
    fn objective_noise_floor_is_zero_off_generic_ode() {
        let analytical = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        assert_eq!(
            ode::objective_noise_floor(&analytical, Default::default(), -1234.5),
            0.0
        );
    }

    fn iov_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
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
        (model, population)
    }

    /// A group-level-block model (issue #81 axis 1 phase 2): splices a synthetic `SITE` group
    /// block into `one_compartment_oral.model.json` (mirroring `mantra-model`'s own
    /// `with_synthetic_group_chain` convention) plus a matching `SITE` covariate declaration and
    /// value spliced into `one_compartment_oral.events.json`'s existing two-subject population, so
    /// `eta_only_entry_points_reject_group_level_random_effects` can exercise every entry point
    /// without depending on `mantra-model`'s own private test helpers.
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

    /// Issue #183: a small `iov_lumped`-declared model (one eta per occasion group for `CL_i`,
    /// three occasion groups) plus a matching one-subject population, built the same way
    /// `iov_lumped::tests::test_model`/`subject_three_occasions` are, so
    /// `eta_only_entry_points_reject_iov_lumped` can exercise every entry point without depending
    /// on that module's private test helpers.
    fn iov_lumped_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        iov_lumped_fixture_with_observations([0.0, 0.0, 0.0])
    }

    /// [`iov_lumped_fixture`] with a caller-chosen observed value in each of the three occasions,
    /// so a test can put the conditional mode away from eta = 0 with a distinct residual per group.
    fn iov_lumped_fixture_with_observations(
        observations: [f64; 3],
    ) -> (ExecutableModelPlan, SegmentedPopulation) {
        use mantra_data::DoseAdministration;
        use mantra_model::{
            AdministrationRoute, Endpoint, Expression, IndividualParameter, IovLumpedDeclaration,
            ObservationLikelihood, OccasionRule, OccasionSharing, OccasionTrigger, ParameterDomain,
            ParameterRole, PopulationParameter, PreBoundaryPolicy, PredictionSource,
            RandomEffectBlock, ScientificModel, SemanticId,
        };
        use mantra_types::Unit;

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
            id: SemanticId("iov_lumped_reject_test".into()),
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
                    id: SemanticId("sigma_add".into()),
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
                structure: None,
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
                    sigma_add: SemanticId("sigma_add".into()),
                },
            }],
            interface: None,
        }
        .compile()
        .unwrap();

        let subject = SubjectId("s1".into());
        let records = vec![
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: 0.0,
                order: None,
                source_row: 0,
                event: mantra_data::EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: 5.0,
                order: None,
                source_row: 1,
                event: mantra_data::EventKind::Observation {
                    value: observations[0],
                },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: 10.0,
                order: None,
                source_row: 2,
                event: mantra_data::EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: 15.0,
                order: None,
                source_row: 3,
                event: mantra_data::EventKind::Observation {
                    value: observations[1],
                },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: 20.0,
                order: None,
                source_row: 4,
                event: mantra_data::EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: 25.0,
                order: None,
                source_row: 5,
                event: mantra_data::EventKind::Observation {
                    value: observations[2],
                },
            },
        ];
        let population = compile_events(&records).unwrap();
        (model, population)
    }

    fn assert_iov_lumped_rejection<T: std::fmt::Debug>(result: Result<T>, entry_point: &str) {
        match result {
            Err(MantraError::Unsupported(message)) => {
                assert!(message.starts_with(entry_point), "{message}");
                assert!(message.contains("issue #183"), "{message}");
            }
            other => panic!("{entry_point} must reject an iov_lumped model, got {other:?}"),
        }
    }

    fn assert_occasion_rejection<T: std::fmt::Debug>(result: Result<T>, entry_point: &str) {
        match result {
            Err(MantraError::Unsupported(message)) => {
                assert!(message.starts_with(entry_point), "{message}");
                assert!(message.contains("issue #52"), "{message}");
            }
            other => panic!("{entry_point} must reject an occasion-level block, got {other:?}"),
        }
    }

    /// Issue #52: eta-only entry points reject an occasion-level block explicitly, rather than
    /// failing later on an unresolved kappa. Each wrong implementation this targets (a missing
    /// guard) surfaces as a `Validation` error or a silent result instead of `Unsupported`.
    #[test]
    fn eta_only_entry_points_reject_occasion_level_random_effects() {
        let (model, population) = iov_fixture();
        assert!(model.occasion_block.is_some());
        let subject = &population.subjects[0];
        let eta = vec![0.0; model.eta_dimension()];
        let solver = GenericOdeSolverPolicy::default();
        let policy = RuntimePolicy::default();

        assert_occasion_rejection(
            simulate_subject(&model, subject, &eta, solver),
            "simulate_subject",
        );
        assert_occasion_rejection(
            conditional_nll(&model, subject, &eta, solver),
            "conditional_nll",
        );
        assert_occasion_rejection(
            conditional_nll_joint_gradient_hessian(&model, subject, &eta, solver),
            "conditional_nll_joint_gradient_hessian",
        );
        assert_occasion_rejection(
            subject_data_fisher_information(&model, subject, &eta, solver),
            "subject_data_fisher_information",
        );
        assert_occasion_rejection(
            evaluate_subject(&model, subject, &policy),
            "evaluate_subject_seeded",
        );
        let failure = evaluate_subject_detailed(&model, subject, &policy).unwrap_err();
        assert_eq!(failure.error_kind, SubjectErrorKind::Unsupported);
        assert_occasion_rejection(
            evaluate_population(&model, &population, &policy),
            "evaluate_population_with_predicted_seed",
        );
        // Capturing subject failures must not turn a model-level rejection into per-subject
        // failures that a report could average over.
        let capturing = RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        };
        assert_occasion_rejection(
            evaluate_population(&model, &population, &capturing),
            "evaluate_population_with_predicted_seed",
        );
        let config = simulate::SimulationConfig::default();
        assert_occasion_rejection(
            simulate::simulate_subject_stochastic(&model, subject, 0, &config),
            "simulate_subject_stochastic",
        );
        assert_occasion_rejection(
            simulate::simulate_population_stochastic(&model, &population, &config, &policy, "h"),
            "simulate_population_stochastic",
        );
    }

    fn assert_group_rejection<T: std::fmt::Debug>(result: Result<T>, entry_point: &str) {
        match result {
            Err(MantraError::Unsupported(message)) => {
                assert!(message.starts_with(entry_point), "{message}");
                assert!(message.contains("issue #81"), "{message}");
            }
            other => panic!("{entry_point} must reject a group-level block, got {other:?}"),
        }
    }

    /// Issue #81 axis 1 phase 2: eta-only entry points reject a group-level block explicitly,
    /// mirroring `eta_only_entry_points_reject_occasion_level_random_effects` exactly — a group
    /// draw is subject-constant (unlike occasion/period), so nothing here would fail on an
    /// unresolved kappa the way an occasion model would; the risk this guards against is silently
    /// evaluating as if the group-level effect did not exist at all.
    #[test]
    fn eta_only_entry_points_reject_group_level_random_effects() {
        let (model, population) = group_fixture();
        assert!(!model.group_chain.is_empty());
        let subject = &population.subjects[0];
        let eta = vec![0.0; model.eta_dimension()];
        let solver = GenericOdeSolverPolicy::default();
        let policy = RuntimePolicy::default();

        assert_group_rejection(
            simulate_subject(&model, subject, &eta, solver),
            "simulate_subject",
        );
        assert_group_rejection(
            conditional_nll(&model, subject, &eta, solver),
            "conditional_nll",
        );
        assert_group_rejection(
            conditional_nll_joint_gradient_hessian(&model, subject, &eta, solver),
            "conditional_nll_joint_gradient_hessian",
        );
        assert_group_rejection(
            subject_data_fisher_information(&model, subject, &eta, solver),
            "subject_data_fisher_information",
        );
        assert_group_rejection(
            evaluate_subject(&model, subject, &policy),
            "evaluate_subject_seeded",
        );
        let failure = evaluate_subject_detailed(&model, subject, &policy).unwrap_err();
        assert_eq!(failure.error_kind, SubjectErrorKind::Unsupported);
        assert_group_rejection(
            evaluate_population(&model, &population, &policy),
            "evaluate_population_with_predicted_seed",
        );
        let capturing = RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        };
        assert_group_rejection(
            evaluate_population(&model, &population, &capturing),
            "evaluate_population_with_predicted_seed",
        );
        let config = simulate::SimulationConfig::default();
        assert_group_rejection(
            simulate::simulate_subject_stochastic(&model, subject, 0, &config),
            "simulate_subject_stochastic",
        );
        // Issue #81 axis 1, phase 4b-i: unlike every other entry point above,
        // `simulate_population_stochastic` no longer rejects a group-bearing plan outright — it
        // resolves membership, draws each group's value once, and dispatches through
        // `simulate_subject_with_group` instead. See `simulate::tests::group_aware` for the
        // dedicated positive coverage (determinism, shared-draw correctness, combined-block
        // rejection).
        simulate::simulate_population_stochastic(&model, &population, &config, &policy, "h")
            .expect("a group-bearing plan is now supported by simulate_population_stochastic");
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

    /// Issue #81 axis 3 phase 8d: `reject_group_residual_effect_bindings` permits Subject/
    /// Occasion/Period but still rejects a `Group`-level binding by name (phase 9, not yet built).
    #[test]
    fn reject_group_residual_effect_bindings_permits_subject_but_rejects_group() {
        let (subject_model, _) = residual_fixture();
        assert_eq!(
            subject_model.residual_effect_bindings[0].level,
            crate::ResidualEffectLevel::Subject
        );
        assert!(reject_group_residual_effect_bindings(&subject_model, "test").is_ok());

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
            "id": "ROG_SIGMA_PROP", "scale": "SIGMA_PROP", "effect": "KAPPA_SITE"
        }]);
        let group_model = load_model_package(&serde_json::to_vec(&model_value).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        assert_eq!(
            group_model.residual_effect_bindings[0].level,
            crate::ResidualEffectLevel::Group(0)
        );
        let error = reject_group_residual_effect_bindings(&group_model, "test").unwrap_err();
        assert!(error.to_string().contains("Group-level"), "{error}");
    }

    /// Issue #64 stage 1: `EventKind::AnalysisProbe` on `one_compartment_linear` reads out the
    /// exact same `state.central.divide(&v)` an `Observation` uses, and matches the closed-form
    /// oral (Bateman) solution independently computed here rather than by calling into any
    /// production formula. `fixtures/one_compartment_oral.model.json` has
    /// `CL=4.0, V=20.0, Ka=1.2` and a single 100 mg extravascular dose at `t=0`
    /// (`fixtures/one_compartment_oral.events.json`), so at `eta = 0` (the typical/population
    /// values) `C(t) = Dose*Ka/(V*(Ka-k)) * (exp(-k*t) - exp(-Ka*t))` with `k = CL/V`.
    #[test]
    fn analysis_probe_matches_the_closed_form_bateman_solution() {
        let model = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap()
        .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        let subject = population
            .subjects
            .iter()
            .find(|subject| subject.subject.0 == "subject-1")
            .unwrap();
        let endpoint = model.endpoints[0].id.clone();

        let probe_times = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
        let with_probes = derived_metrics::probe::lower_probes_for_execution(
            subject,
            &endpoint,
            &probe_times
                .iter()
                .map(|&time| (time, derived_metrics::probe::AnalysisProbeSide::After))
                .collect::<Vec<_>>(),
        );

        let eta = vec![0.0, 0.0, 0.0];
        let probes = evaluate_probes_one_compartment_linear(&model, &with_probes, &eta).unwrap();
        assert_eq!(probes.len(), probe_times.len());

        let dose = 100.0_f64;
        let cl = 4.0_f64;
        let v = 20.0_f64;
        let ka = 1.2_f64;
        let k = cl / v;
        for point in &probes {
            let expected = dose * ka / (v * (ka - k))
                * (math::exp(-k * point.time) - math::exp(-ka * point.time));
            assert!(
                (point.value - expected).abs() < 1e-9,
                "time {}: probe {} vs closed-form {}",
                point.time,
                point.value,
                expected
            );
            assert_eq!(point.endpoint, 0);
        }

        // A probe at an existing observation's own time reads the identical value a real
        // prediction would — same formula, not a second one.
        let predictions =
            simulate_subject_predictions(&model, subject, &eta, GenericOdeSolverPolicy::default())
                .unwrap();
        let observation_at_one = predictions
            .iter()
            .find(|prediction| prediction.time == 1.0)
            .unwrap()
            .prediction;
        let probe_at_one = probes.iter().find(|point| point.time == 1.0).unwrap().value;
        assert!((observation_at_one - probe_at_one).abs() < 1e-12);
    }

    fn compile_fixture(model: &[u8], events: &[u8]) -> (ExecutableModelPlan, SegmentedPopulation) {
        let model = load_model_package(model)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let document = mantra_data::load_event_document(events).unwrap().document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        (model, population)
    }

    fn probes_at(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        times: &[f64],
        eta: &[f64],
    ) -> Vec<derived_metrics::probe::TrajectoryPoint> {
        let with_probes = derived_metrics::probe::lower_probes_for_execution(
            subject,
            &model.endpoints[0].id,
            &times
                .iter()
                .map(|&time| (time, derived_metrics::probe::AnalysisProbeSide::After))
                .collect::<Vec<_>>(),
        );
        evaluate_probes(model, &with_probes, eta, GenericOdeSolverPolicy::default()).unwrap()
    }

    /// Issue #64 stage 1, zero-order elimination: `A(t) = max(A0 - K0*t, 0)` per segment, so with
    /// `K0 = 20`, `V = 50`, 100 mg at `t=0` and 60 mg at `t=10` (the fixture's own doses) the
    /// compartment depletes at `t=5`, stays exactly empty until the second dose revives it, and
    /// depletes again at `t=13`. A probe placed inside the empty window must read exactly zero, and
    /// an `After` probe exactly at the second dose's timestamp must see the post-dose amount.
    #[test]
    fn analysis_probe_matches_zero_order_elimination_including_revival() {
        let (model, population) = compile_fixture(
            include_bytes!(
                "../../../fixtures/one_compartment_zero_order_elimination_multi_dose.model.json"
            ),
            include_bytes!(
                "../../../fixtures/one_compartment_zero_order_elimination_multi_dose.events.json"
            ),
        );
        let times = [1.0, 4.0, 5.0, 7.5, 10.0, 12.0, 13.0, 15.0];
        let probes = probes_at(
            &model,
            &population.subjects[0],
            &times,
            &vec![0.0; model.eta_dimension()],
        );
        let expected = |t: f64| {
            let amount: f64 = if t < 10.0 {
                (100.0 - 20.0 * t).max(0.0)
            } else {
                (60.0 - 20.0 * (t - 10.0)).max(0.0)
            };
            amount / 50.0
        };
        assert_eq!(probes.len(), times.len());
        for point in &probes {
            assert!(
                (point.value - expected(point.time)).abs() < 1e-12,
                "t={}: {} vs {}",
                point.time,
                point.value,
                expected(point.time)
            );
        }
        assert_eq!(probes[3].value, 0.0);
    }

    /// Issue #64 stage 1, Michaelis-Menten: the exact Lambert-W solution
    /// `A(t) = Km * W((A0/Km) * exp((A0 - Vmax*t)/Km))`, with the Lambert function inverted here
    /// by an independent Newton iteration, chained across the fixture's second dose at `t=8`.
    #[test]
    fn analysis_probe_matches_michaelis_menten_lambert_solution() {
        let (model, population) = compile_fixture(
            include_bytes!(
                "../../../fixtures/one_compartment_michaelis_menten_multi_dose.model.json"
            ),
            include_bytes!(
                "../../../fixtures/one_compartment_michaelis_menten_multi_dose.events.json"
            ),
        );
        let (vmax, km, v) = (40.0_f64, 80.0_f64, 50.0_f64);
        let lambert = |x: f64| {
            let mut w = if x < 1.0 {
                x
            } else {
                math::ln(x) - math::ln(math::ln(x)).max(0.0)
            };
            for _ in 0..100 {
                let e = math::exp(w);
                w -= (w * e - x) / (e * (w + 1.0));
            }
            w
        };
        let decay = |a0: f64, dt: f64| km * lambert(a0 / km * math::exp((a0 - vmax * dt) / km));
        let times = [0.5, 2.0, 6.0, 8.0, 9.0, 20.0];
        let probes = probes_at(
            &model,
            &population.subjects[0],
            &times,
            &vec![0.0; model.eta_dimension()],
        );
        let a_at_8 = decay(100.0, 8.0);
        for point in &probes {
            let amount = if point.time < 8.0 {
                decay(100.0, point.time)
            } else {
                decay(a_at_8 + 60.0, point.time - 8.0)
            };
            assert!(
                (point.value - amount / v).abs() < 1e-9,
                "t={}: {} vs {}",
                point.time,
                point.value,
                amount / v
            );
        }
    }

    /// Issue #64 stage 1, mammillary: two-compartment IV bolus superposition
    /// (`CL=1, V=10, Q1=2, V2=5`; 100 mg at `t=0`, 50 mg at `t=6`) against the eigenvalue
    /// biexponential, computed independently of the kernel's own spectral decomposition.
    #[test]
    fn analysis_probe_matches_mammillary_biexponential_superposition() {
        let (model, population) = compile_fixture(
            include_bytes!("../../../fixtures/mammillary_two_compartment.model.json"),
            include_bytes!("../../../fixtures/mammillary_two_compartment.events.json"),
        );
        let (k10, k12, k21) = (1.0_f64 / 10.0, 2.0_f64 / 10.0, 2.0_f64 / 5.0);
        let sum = k10 + k12 + k21;
        let disc = (sum * sum - 4.0 * k10 * k21).sqrt();
        let (l1, l2) = ((-sum + disc) / 2.0, (-sum - disc) / 2.0);
        let central = |dose: f64, tau: f64| {
            dose / (l1 - l2) * ((l1 + k21) * math::exp(l1 * tau) - (l2 + k21) * math::exp(l2 * tau))
        };
        let times = [0.5, 2.0, 5.0, 6.5, 12.0, 23.0];
        let probes = probes_at(
            &model,
            &population.subjects[0],
            &times,
            &vec![0.0; model.eta_dimension()],
        );
        for point in &probes {
            let mut amount = central(100.0, point.time);
            if point.time >= 6.0 {
                amount += central(50.0, point.time - 6.0);
            }
            assert!(
                (point.value - amount / 10.0).abs() < 1e-8,
                "t={}: {} vs {}",
                point.time,
                point.value,
                amount / 10.0
            );
        }
    }

    /// Issue #64 stage 1, transit absorption: no independent closed form is hand-derived here, so
    /// this checks the property that matters for the probe contract — a probe at a real
    /// observation's time reads bit-for-bit the prediction the kernel emits for that observation.
    #[test]
    fn analysis_probe_matches_transit_prediction_at_observation_times() {
        let (model, population) = compile_fixture(
            include_bytes!("../../../fixtures/one_compartment_transit_fixed_n.model.json"),
            include_bytes!("../../../fixtures/transit_multi_dose.events.json"),
        );
        let subject = &population.subjects[0];
        let eta = vec![0.0; model.eta_dimension()];
        let predictions =
            simulate_subject_predictions(&model, subject, &eta, GenericOdeSolverPolicy::default())
                .unwrap();
        let dose_times: Vec<f64> = subject
            .events
            .iter()
            .filter(|record| matches!(record.event, EventKind::Dose { .. }))
            .map(|record| record.time)
            .collect();
        let times: Vec<f64> = predictions
            .iter()
            .map(|prediction| prediction.time)
            .filter(|time| !dose_times.contains(time))
            .collect();
        assert!(!times.is_empty());
        let probes = probes_at(&model, subject, &times, &eta);
        for point in &probes {
            let prediction = predictions
                .iter()
                .find(|prediction| prediction.time == point.time)
                .unwrap();
            assert_eq!(point.value, prediction.prediction, "t={}", point.time);
        }
    }

    /// Issue #64 stage 1, generic_ode: a probe batched into `drive_generic_ode_run`'s dense-output
    /// run matches the exact Lambert-W Michaelis-Menten amount (`Vmax=40, Km=80`, 100 mg IV bolus
    /// at `t=0`) to the solver's own tolerance, at times that are not observation records.
    #[test]
    fn analysis_probe_matches_generic_ode_michaelis_menten_lambert_solution() {
        let (model, population) = compile_fixture(
            include_bytes!(
                "../../../fixtures/one_compartment_iv_bolus_michaelis_menten.model.json"
            ),
            include_bytes!(
                "../../../fixtures/one_compartment_iv_bolus_michaelis_menten.events.json"
            ),
        );
        let (vmax, km) = (40.0_f64, 80.0_f64);
        let lambert = |x: f64| {
            let mut w = if x < 1.0 {
                x
            } else {
                math::ln(x) - math::ln(math::ln(x)).max(0.0)
            };
            for _ in 0..100 {
                let e = math::exp(w);
                w -= (w * e - x) / (e * (w + 1.0));
            }
            w
        };
        let times = [0.3, 0.75, 1.7, 3.1, 6.2, 9.9];
        let probes = probes_at(
            &model,
            &population.subjects[0],
            &times,
            &vec![0.0; model.eta_dimension()],
        );
        assert_eq!(probes.len(), times.len());
        for point in &probes {
            let expected = km * lambert(100.0 / km * math::exp((100.0 - vmax * point.time) / km));
            assert!(
                (point.value - expected).abs() < 1e-3 * expected.max(1.0),
                "t={}: {} vs {}",
                point.time,
                point.value,
                expected
            );
        }
    }

    fn assert_residual_effect_binding_rejection<T: std::fmt::Debug>(
        result: Result<T>,
        entry_point: &str,
    ) {
        match result {
            Err(MantraError::Unsupported(message)) => {
                assert!(message.starts_with(entry_point), "{message}");
                assert!(message.contains("issue #81"), "{message}");
            }
            other => {
                panic!("{entry_point} must reject a residual-effect binding, got {other:?}")
            }
        }
    }

    /// Issue #81 axis 3 phase 2: `simulate_subject` (the deterministic, no-noise path) still
    /// rejects a residual-effect-binding-bearing plan outright, mirroring
    /// `eta_only_entry_points_reject_group_level_random_effects`. A residual-effect binding is
    /// meaningless without noise to scale, so this stays a blanket rejection rather than gaining
    /// real support. As of phase 3, `simulate::simulate_subject_stochastic`/
    /// `simulate_population_stochastic` no longer belong in this list — they apply a `Subject`/
    /// `Group`-level binding for real now (`simulate::tests`, via
    /// `residual_effect_binding_stochastic_simulation.rs`). As of phase 4a, `conditional_nll`,
    /// `conditional_nll_gradient_hessian`, `conditional_nll_joint_gradient_hessian`,
    /// `conditional_nll_gradient`, `subject_data_fisher_information`, `evaluate_subject_seeded`,
    /// `evaluate_subject_detailed`, and `evaluate_population_with_predicted_seed` also no longer
    /// belong in this list for a `Subject`-level binding — see
    /// `conditional_nll_gradient_hessian_matches_finite_difference_oracle_with_a_subject_level_binding`
    /// and its siblings below for their own positive coverage instead.
    #[test]
    fn eta_only_entry_points_reject_residual_effect_bindings() {
        let (model, population) = residual_fixture();
        assert!(!model.residual_effect_bindings.is_empty());
        let subject = &population.subjects[0];
        let eta = vec![0.0; model.eta_dimension()];
        let solver = GenericOdeSolverPolicy::default();

        assert_residual_effect_binding_rejection(
            simulate_subject(&model, subject, &eta, solver),
            "simulate_subject",
        );
    }

    /// Issue #81 axis 3 phase 4a: `conditional_nll`/`conditional_nll_gradient_hessian` now support
    /// a `Subject`-level residual-effect binding for real, chaining through
    /// `ResidualError::scaled_by_effect`'s `exp()` composition — checked against a full
    /// finite-difference oracle (not just "doesn't panic") at a nonzero eta, on
    /// `residual_fixture()`'s dual-purpose binding (`SIGMA_PROP` bound to the *structural*
    /// `ETA_CL`), which exercises both the through-`pred` chain and the new direct-effect term at
    /// once.
    #[test]
    fn conditional_nll_gradient_hessian_matches_finite_difference_oracle_with_a_subject_level_binding(
    ) {
        let (model, population) = residual_fixture();
        let subject = &population.subjects[0];
        let eta = vec![0.15, -0.1, 0.05];
        let solver = GenericOdeSolverPolicy::default();
        let (_, gradient, hessian) =
            conditional_nll_gradient_hessian(&model, subject, &eta, solver).unwrap();
        let objective = |value: &[f64]| {
            conditional_nll(&model, subject, value, solver).map_err(|e| e.to_string())
        };
        let (fd_gradient, fd_hessian) =
            mantra_reference::finite_difference_gradient_hessian(&eta, 1e-4, &objective).unwrap();
        for (a, b) in gradient.iter().zip(&fd_gradient) {
            assert!(
                (a - b).abs() < 1e-4 * a.abs().max(1.0),
                "gradient mismatch: {a} vs {b}"
            );
        }
        for (row_a, row_b) in hessian.iter().zip(&fd_hessian) {
            for (a, b) in row_a.iter().zip(row_b) {
                assert!(
                    (a - b).abs() < 1e-3 * a.abs().max(1.0),
                    "hessian mismatch: {a} vs {b}"
                );
            }
        }
        // A wrong implementation that forgets the direct-effect term entirely would reduce to
        // the *pre-4a* (through-`pred`-only) gradient — assert that value actually disagrees with
        // the correct one here, so this oracle discriminates.
        let (_, stale_gradient) = eta_first_order_sensitivities(&model, subject, &eta, solver)
            .map(|sensitivities| {
                let mut g = vec![0.0; eta.len()];
                for sensitivity in &sensitivities {
                    let residual = model.endpoint_residual(sensitivity.prediction.endpoint);
                    if let Some((_, d1, _, scale)) =
                        record_nll_derivatives(&sensitivity.prediction, residual).unwrap()
                    {
                        for (out, d) in g.iter_mut().zip(&sensitivity.eta_derivatives) {
                            *out += d1 / scale * d;
                        }
                    }
                }
                (0.0, g)
            })
            .unwrap();
        assert!(
            (gradient[0] - stale_gradient[0]).abs() > 1e-3,
            "oracle didn't discriminate from the pre-4a (through-pred-only) gradient"
        );
    }

    /// Issue #81 axis 3 phase 4a: `conditional_nll_joint_gradient_hessian` now supports a
    /// `Subject`-level binding, including the residual-coordinate/eta-effect Hessian cross
    /// entries a naive implementation could plausibly omit (see this function's own doc comment
    /// for the exact terms). FD-checked over the full `[fixed_log; residual_log; eta]` coordinate.
    #[test]
    fn conditional_nll_joint_gradient_hessian_matches_finite_difference_oracle_with_a_subject_level_binding(
    ) {
        let (model, population) = residual_fixture();
        let subject = &population.subjects[0];
        let eta = vec![0.15, -0.1, 0.05];
        let solver = GenericOdeSolverPolicy::default();
        let (_, gradient, hessian) =
            conditional_nll_joint_gradient_hessian(&model, subject, &eta, solver).unwrap();
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_count();
        let q = eta.len();
        let n = p + r + q;
        assert_eq!(gradient.len(), n);
        let fixed_log = model.fixed_log_coordinates();
        let residual_log = model.residual_log_coordinates();
        let pack = |fixed: &[f64], residual: &[f64], eta: &[f64]| -> Vec<f64> {
            let mut v = fixed.to_vec();
            v.extend_from_slice(residual);
            v.extend_from_slice(eta);
            v
        };
        let objective = |joint: &[f64]| {
            let fixed = &joint[..p];
            let residual = &joint[p..p + r];
            let eta = &joint[p + r..];
            let perturbed = model
                .with_fixed_log_coordinates(fixed)
                .and_then(|m| m.with_residual_log_coordinates(residual))
                .map_err(|e| e.to_string())?;
            conditional_nll(&perturbed, subject, eta, solver).map_err(|e| e.to_string())
        };
        let x0 = pack(&fixed_log, &residual_log, &eta);
        let (fd_gradient, fd_hessian) =
            mantra_reference::finite_difference_gradient_hessian(&x0, 1e-4, &objective).unwrap();
        for (a, b) in gradient.iter().zip(&fd_gradient) {
            assert!(
                (a - b).abs() < 1e-3 * a.abs().max(1.0),
                "gradient mismatch: {a} vs {b}"
            );
        }
        for (row_a, row_b) in hessian.iter().zip(&fd_hessian) {
            for (a, b) in row_a.iter().zip(row_b) {
                assert!(
                    (a - b).abs() < 1e-2 * a.abs().max(1.0),
                    "hessian mismatch: {a} vs {b}"
                );
            }
        }
        // The residual-row/eta-effect Hessian cross entry (`hessian[p+a][p+r+effect_index]`) must
        // actually be nonzero here, and must match the FD oracle — a wrong implementation that
        // forgets this cross term entirely would leave it at zero.
        let binding = &model.residual_effect_bindings[0];
        let a = model.endpoints[binding.endpoint].residual_range.start + binding.scale_index;
        let target = p + r + binding.effect_index;
        assert!(
            hessian[p + a][target].abs() > 1e-2,
            "cross entry is unexpectedly near zero: {}",
            hessian[p + a][target]
        );
        assert!(
            (hessian[p + a][target] - fd_hessian[p + a][target]).abs()
                < 1e-2 * hessian[p + a][target].abs().max(1.0),
            "cross entry mismatch: {} vs {}",
            hessian[p + a][target],
            fd_hessian[p + a][target]
        );
    }

    /// Issue #81 axis 3 phase 4a: `subject_data_fisher_information` now adds a nonzero
    /// pure-variance Fisher term for a `Subject`-level binding's own effect coordinate, and the
    /// resulting matrix stays symmetric.
    #[test]
    fn subject_data_fisher_information_is_symmetric_and_nonzero_with_a_subject_level_binding() {
        let (model, population) = residual_fixture();
        let subject = &population.subjects[0];
        let eta = vec![0.15, -0.1, 0.05];
        let solver = GenericOdeSolverPolicy::default();
        let information = subject_data_fisher_information(&model, subject, &eta, solver).unwrap();
        let binding = &model.residual_effect_bindings[0];
        let k = binding.effect_index;
        assert!(
            information[k][k] > 0.0,
            "expected a positive pure-variance Fisher term at [k][k], got {}",
            information[k][k]
        );
        for (i, row) in information.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                assert!(
                    (value - information[j][i]).abs() < 1e-10,
                    "not symmetric at [{i}][{j}]"
                );
            }
        }
    }

    /// Issue #81 axis 3 phase 4a: `evaluate_subject_detailed`/`evaluate_subject_seeded` converge
    /// to the correct conditional mode (not merely "converges") on a `Subject`-level-binding
    /// fixture — the mode-search gradient must be ≈0, which a wrong direct-effect term would miss.
    #[test]
    fn evaluate_subject_detailed_converges_to_the_correct_mode_with_a_subject_level_binding() {
        let (model, population) = residual_fixture();
        let subject = &population.subjects[0];
        let policy = RuntimePolicy::default();
        let evaluation = evaluate_subject_detailed(&model, subject, &policy).unwrap();
        let solver = GenericOdeSolverPolicy::default();
        let (_, gradient, _) =
            conditional_nll_gradient_hessian(&model, subject, &evaluation.eta, solver).unwrap();
        for g in &gradient {
            assert!(g.abs() < 1e-4, "mode-search gradient not ~0: {g}");
        }
    }

    /// Issue #183 round 2: every entry point that would otherwise silently sum an `iov_lumped`
    /// model's raw, unmasked eta vector into its individual-parameter expression (reproducing the
    /// exact unsound pattern `reject_iov_lumped`'s own docstring flags) must reject explicitly
    /// instead. After round 2's three phases wired masked-eta sensitivities into the three shared
    /// dispatch points (`simulate_subject_with_second_order_sensitivities`,
    /// `simulate_subject_with_joint_second_order_sensitivities`,
    /// `simulate_subject_with_joint_derivatives_through_order_directed`), the only entry left
    /// here is the raw first-order `simulate_subject_with_sensitivities`, which stays guarded.
    /// Issue #192 moved `conditional_nll_gradient` and `subject_data_fisher_information` out of
    /// this list: they dispatch to the masked first-order path instead. Everything that does
    /// reach an `iov_lumped` model lives in
    /// `eta_only_entry_points_reach_iov_lumped_via_masked_eta_sensitivities` and
    /// `fisher_scoring_reaches_iov_lumped_via_masked_first_order_sensitivities`.
    #[test]
    fn eta_only_entry_points_reject_iov_lumped() {
        let (model, population) = iov_lumped_fixture();
        assert!(!model.iov_lumped.is_empty());
        assert!(model.occasion_block.is_none());
        let subject = &population.subjects[0];
        let eta = vec![0.0; model.eta_dimension()];
        let solver = GenericOdeSolverPolicy::default();

        assert_iov_lumped_rejection(
            simulate_subject_with_sensitivities(&model, subject, &eta, solver),
            "simulate_subject_with_sensitivities",
        );
    }

    /// Issue #192: `conditional_nll_gradient` and `subject_data_fisher_information` (the two
    /// calls `EtaOptimizerMode::FisherScoring` makes) reach an `iov_lumped` model through the
    /// masked first-order sensitivities. Each check fails under the unmasked summed-eta
    /// evaluation, because every group's eta is distinct and nonzero here.
    #[test]
    fn fisher_scoring_reaches_iov_lumped_via_masked_first_order_sensitivities() {
        let (model, population) = iov_lumped_fixture_with_observations([1.0, 1.9, 1.5]);
        let subject = &population.subjects[0];
        let solver = GenericOdeSolverPolicy::default();
        let q = model.eta_dimension();
        assert_eq!(q, 4);
        let eta = vec![0.10, -0.25, 0.30, 0.15];

        let (nll, gradient) = conditional_nll_gradient(&model, subject, &eta, solver).unwrap();
        assert!((nll - conditional_nll(&model, subject, &eta, solver).unwrap()).abs() < 1e-10);

        // Independent oracle: central finite differences of the masked value path.
        let h = 1e-6;
        for k in 0..q {
            let mut plus = eta.clone();
            let mut minus = eta.clone();
            plus[k] += h;
            minus[k] -= h;
            let fd = (conditional_nll(&model, subject, &plus, solver).unwrap()
                - conditional_nll(&model, subject, &minus, solver).unwrap())
                / (2.0 * h);
            assert!(
                (gradient[k] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
                "gradient[{k}] = {} vs finite difference {fd}",
                gradient[k]
            );
        }

        // Same gradient as the masked second-order path the DampedNewton search uses.
        let (_, second_order_gradient, _) =
            conditional_nll_gradient_hessian(&model, subject, &eta, solver).unwrap();
        for k in 0..q {
            assert!((gradient[k] - second_order_gradient[k]).abs() < 1e-9);
        }

        // Data-only Gauss-Newton block rebuilt from the second-order path's masked eta gradients.
        let information = subject_data_fisher_information(&model, subject, &eta, solver).unwrap();
        let mut expected = vec![vec![0.0; q]; q];
        for sensitivity in iov_lumped::simulate_subject_with_iov_lumped_second_order_sensitivities(
            &model, subject, &eta,
        )
        .unwrap()
        {
            if matches!(
                sensitivity.prediction.record_state,
                PredictionRecordState::Missing | PredictionRecordState::Excluded
            ) {
                continue;
            }
            let weight = model.primary_residual().fisher_weight(
                sensitivity.prediction.prediction,
                sensitivity.prediction.lag,
            );
            for (row, left) in expected.iter_mut().zip(&sensitivity.eta_gradient) {
                for (cell, right) in row.iter_mut().zip(&sensitivity.eta_gradient) {
                    *cell += weight * left * right;
                }
            }
        }
        for (a, row) in information.iter().enumerate() {
            for (b, &value) in row.iter().enumerate() {
                assert!((value - information[b][a]).abs() < 1e-12);
                assert!((value - expected[a][b]).abs() < 1e-9 * (1.0 + expected[a][b].abs()));
            }
        }
        assert!(information[3][3] > 0.0);
        // A group that has not yet been active contributes exactly zero derivative: the
        // occasion-1 prediction cannot depend on occasion 2's or 3's group eta.
        let first =
            &iov_lumped::simulate_subject_with_iov_lumped_sensitivities(&model, subject, &eta)
                .unwrap()[0];
        assert_eq!(first.eta_derivatives[2], 0.0);
        assert_eq!(first.eta_derivatives[3], 0.0);
        assert!(first.eta_derivatives[1] != 0.0);

        // The FisherScoring search itself, and the identifiability screen that also calls
        // `subject_data_fisher_information`, now run on the model.
        let damped = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::DampedNewton,
            ..RuntimePolicy::default()
        };
        let fisher = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let screened = RuntimePolicy {
            unidentifiable_eta_policy: UnidentifiableEtaPolicy::ShrinkToPriorMean,
            ..RuntimePolicy::default()
        };
        let damped_mode = evaluate_subject(&model, subject, &damped).unwrap();
        let fisher_mode = evaluate_subject(&model, subject, &fisher).unwrap();
        assert!(damped_mode.converged);
        assert!(fisher_mode.converged);
        for k in 0..q {
            assert!(
                (damped_mode.eta[k] - fisher_mode.eta[k]).abs() < 1e-4,
                "eta[{k}]: DampedNewton {} vs FisherScoring {}",
                damped_mode.eta[k],
                fisher_mode.eta[k]
            );
        }
        // The mode is genuinely away from zero, so a search that never moved would not pass.
        assert!(fisher_mode.eta.iter().any(|e| e.abs() > 1e-3));
        let (_, at_mode) =
            conditional_nll_gradient(&model, subject, &fisher_mode.eta, solver).unwrap();
        assert!(at_mode.iter().all(|g| g.abs() < 1e-3), "{at_mode:?}");
        assert!(evaluate_subject(&model, subject, &screened).is_ok());
    }

    /// Issue #183 round 2, Phase 1: once `simulate_subject_with_second_order_sensitivities`
    /// gained a masked-eta dispatch branch, every entry point that funnels through it — the
    /// Newton conditional-mode search (`conditional_nll_gradient_hessian` and everything built on
    /// `evaluate_subject_detailed_inner`) — reaches an `iov_lumped` model instead of rejecting it.
    /// This is the sibling `eta_only_entry_points_reject_iov_lumped`'s own doc comment promised:
    /// entries move here, rather than silently disappearing, as each phase's dispatch branch
    /// lands.
    #[test]
    fn eta_only_entry_points_reach_iov_lumped_via_masked_eta_sensitivities() {
        let (model, population) = iov_lumped_fixture();
        assert!(!model.iov_lumped.is_empty());
        let subject = &population.subjects[0];
        let eta = vec![0.0; model.eta_dimension()];
        let solver = GenericOdeSolverPolicy::default();
        let policy = RuntimePolicy::default();

        // Plain (order-0) value evaluation: simulate_subject dispatches to
        // iov_lumped::simulate_subject_with_iov_lumped, and conditional_nll (which the Newton
        // search's own line-search objective calls directly) builds on it.
        let predictions = simulate_subject(&model, subject, &eta, solver).unwrap();
        assert!(!predictions.is_empty());
        assert!(conditional_nll(&model, subject, &eta, solver)
            .unwrap()
            .is_finite());

        let (nll, gradient, hessian) =
            conditional_nll_gradient_hessian(&model, subject, &eta, solver).unwrap();
        assert!(nll.is_finite());
        assert!(gradient.iter().all(|g| g.is_finite()));
        assert!(hessian.iter().flatten().all(|h| h.is_finite()));

        // Phase 2: the joint [fixed_log; residual_log; eta] gradient/Hessian also reaches an
        // iov_lumped model, and its eta-eta block must be algebraically identical to the plain
        // second-order result above (same identity `joint_hessian_eta_eta_block_matches_conditional_nll_gradient_hessian`
        // checks for the non-iov_lumped path).
        let (joint_nll, joint_gradient, joint_hessian) =
            conditional_nll_joint_gradient_hessian(&model, subject, &eta, solver).unwrap();
        assert!((joint_nll - nll).abs() < 1e-9);
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_count();
        let q = model.eta_dimension();
        for i in 0..q {
            assert!((joint_gradient[p + r + i] - gradient[i]).abs() < 1e-9);
            for j in 0..q {
                assert!((joint_hessian[p + r + i][p + r + j] - hessian[i][j]).abs() < 1e-9);
            }
        }

        // Phase 3: joint higher-order/third-order derivatives and the Hessian-vector-product jet
        // also reach an iov_lumped model (the rigorous data-term cross-order identity check lives
        // in iov_lumped.rs's own dedicated Phase 3 tests, mirroring
        // `conditional_nll_joint_higher_order_derivatives_data_term_matches_joint_gradient_hessian_after_removing_eta_prior`'s
        // precedent).
        let higher = conditional_nll_joint_higher_order_derivatives(
            &model,
            subject,
            &eta,
            GradingPolicy::Dense,
            solver,
        )
        .unwrap();
        assert!(higher.value.is_finite());
        assert!(higher.d1.iter().all(|v| v.is_finite()));

        let third = conditional_nll_joint_third_order_derivatives(
            &model,
            subject,
            &eta,
            GradingPolicy::Dense,
            solver,
        )
        .unwrap();
        assert!(third.value.is_finite());

        let direction = vec![0.1; p + r];
        let hvp =
            conditional_nll_joint_hessian_vector_jet(&model, subject, &eta, &direction, solver)
                .unwrap();
        assert!(hvp.value.is_finite());

        let evaluation = evaluate_subject(&model, subject, &policy).unwrap();
        assert!(evaluation.eta.iter().all(|e| e.is_finite()));

        let population_evaluation = evaluate_population(&model, &population, &policy).unwrap();
        assert_eq!(
            population_evaluation.subjects.len(),
            population.subjects.len()
        );

        // Stochastic simulation reaches an iov_lumped model too, transitively via simulate_subject.
        let config = simulate::SimulationConfig::default();
        let records = simulate::simulate_subject_stochastic(&model, subject, 0, &config).unwrap();
        assert!(!records.is_empty());
        let report =
            simulate::simulate_population_stochastic(&model, &population, &config, &policy, "h")
                .unwrap();
        assert!(!report.records.is_empty());
    }

    /// Issue #199: a model declaring `ETA_CL`'s population variance held at exactly zero (the
    /// deterministic boundary case) reaches every eta-only entry point without a `cholesky`
    /// crash, the held-zero coordinate's gradient/Hessian row/column are exactly zero (both the
    /// data term, via the masking machinery reused from `iov_lumped`, and the Omega-prior term,
    /// via `omega_inverse_and_logdet`'s reduced-submatrix inversion), and the surviving free
    /// coordinate's own gradient/Hessian are bitwise unaffected — checked against a genuine
    /// independent oracle, central finite differences of the *plain, unmasked* `conditional_nll`
    /// value path perturbed only in the free coordinate (never touching the held-zero index, so
    /// masking is provably irrelevant to that comparison).
    #[test]
    fn eta_only_entry_points_reach_held_zero_omega_via_masked_eta_sensitivities() {
        let held_plan = held_zero_clearance_plan(AdministrationRoute::IvBolus);

        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 2.0, None, EventKind::Observation { value: 3.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let subject = &population.subjects[0];
        let solver = GenericOdeSolverPolicy::default();
        let policy = RuntimePolicy::default();
        let eta = [0.0, 0.3];

        // Plain value evaluation and the joint conditional-mode search entry points all reach a
        // held-zero model without a `cholesky` crash.
        let predictions = simulate_subject(&held_plan, subject, &eta, solver).unwrap();
        assert!(!predictions.is_empty());
        assert!(conditional_nll(&held_plan, subject, &eta, solver)
            .unwrap()
            .is_finite());

        let (nll, gradient, hessian) =
            conditional_nll_gradient_hessian(&held_plan, subject, &eta, solver).unwrap();
        assert!(nll.is_finite());
        assert_eq!(gradient[0], 0.0, "held-zero coordinate's gradient");
        assert_eq!(hessian[0][0], 0.0, "held-zero coordinate's own curvature");
        assert_eq!(hessian[0][1], 0.0, "held-zero cross curvature");
        assert_eq!(hessian[1][0], 0.0, "held-zero cross curvature");

        let (grad_only_nll, grad_only) =
            conditional_nll_gradient(&held_plan, subject, &eta, solver).unwrap();
        assert!((grad_only_nll - nll).abs() < 1e-12);
        assert_eq!(grad_only[0], 0.0);
        assert!((grad_only[1] - gradient[1]).abs() < 1e-10);

        let fisher = subject_data_fisher_information(&held_plan, subject, &eta, solver).unwrap();
        assert!(fisher.iter().flatten().all(|v| v.is_finite()));

        let evaluation = evaluate_subject(&held_plan, subject, &policy).unwrap();
        assert!(evaluation.eta.iter().all(|e| e.is_finite()));
        let population_evaluation = evaluate_population(&held_plan, &population, &policy).unwrap();
        assert_eq!(population_evaluation.subjects.len(), 1);

        // Independent oracle for the surviving free coordinate (index 1, ETA_V): central finite
        // differences of the *plain, unmasked* value path, perturbed only in that coordinate —
        // masking is never exercised by this comparison, since eta[0] stays exactly 0.0
        // throughout, so any drift here would indict the held-zero Omega-prior machinery, not the
        // masking machinery (already covered by iov_lumped's own extensive test suite, reused
        // verbatim).
        let h = 1e-6;
        let mut plus = eta;
        plus[1] += h;
        let mut minus = eta;
        minus[1] -= h;
        let fd = (conditional_nll(&held_plan, subject, &plus, solver).unwrap()
            - conditional_nll(&held_plan, subject, &minus, solver).unwrap())
            / (2.0 * h);
        assert!(
            (gradient[1] - fd).abs() < 1e-4 * fd.abs().max(1.0),
            "analytic={}, fd={fd}",
            gradient[1]
        );
    }

    /// The one-compartment fixture with `ETA_CL`'s population variance held at exactly zero.
    fn held_zero_clearance_plan(route: AdministrationRoute) -> ExecutableModelPlan {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};

        let base = model(route);
        assert_eq!(
            base.eta_dimension(),
            base.model.random_effects[0].effects.len()
        );
        let block_id = base.model.random_effects[0].id.clone();
        let eta_cl_id = base.model.random_effects[0].effects[0].clone();

        let mut held_model = base.model.clone();
        // Zero ETA_CL's own variance and its cross-covariances (all required for a valid
        // held-zero declaration: resolve_held_parameters rejects a nonzero cross term).
        for other in 0..base.eta_dimension() {
            held_model.random_effects[0].covariance[0][other] = 0.0;
            held_model.random_effects[0].covariance[other][0] = 0.0;
        }
        let held_plan = held_model.compile().unwrap();

        let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
            block: block_id,
            effects: vec![eta_cl_id],
        }]);
        let held = resolve_held_parameters(&held_model, &request).unwrap();
        assert!(held.omega[0].zero);
        let held_plan = held_plan.with_held_parameters(&held).unwrap();
        assert_eq!(
            held_plan.held_zero_omega_indices(),
            [0].into_iter().collect()
        );
        held_plan
    }

    /// Issue #17: the held-zero pass is the shared one-compartment second-order pass under the
    /// masked seeding, so it runs over the fixed-width carrier and gives the dynamic carrier's
    /// bits; and the masking survives the carrier (the held coordinate's row and column stay
    /// exactly zero in both).
    #[test]
    fn held_zero_second_order_pass_agrees_across_carriers() {
        use crate::carrier::{CarrierChoice, SECOND_ORDER_FIXED_MAX};

        for route in [
            AdministrationRoute::IvBolus,
            AdministrationRoute::ExtravascularFirstOrder,
        ] {
            let plan = held_zero_clearance_plan(route);
            let p = plan.fixed_parameter_ids.len();
            let dose = match route {
                AdministrationRoute::IvBolus => EventKind::BolusDose { amount: 100.0 },
                _ => EventKind::ExtravascularDose { amount: 100.0 },
            };
            let records = vec![
                record(0, 0.0, None, dose.clone()),
                record(1, 1.0, None, EventKind::Observation { value: 3.0 }),
                record(2, 4.0, None, EventKind::Observation { value: 2.0 }),
                record(3, 12.0, None, dose),
                record(4, 13.0, None, EventKind::Observation { value: 4.0 }),
            ];
            let population = compile_events(&records).unwrap();
            let subject = &population.subjects[0];
            let eta: Vec<f64> = (0..plan.eta_dimension())
                .map(|i| if i == 0 { 0.0 } else { 0.2 * i as f64 })
                .collect();
            let run = |carrier| {
                held_zero_eta::held_zero_joint_second_order_pass(&plan, subject, &eta, carrier)
                    .unwrap()
            };
            let (fixed, dynamic) = (run(CarrierChoice::ByWidth), run(CarrierChoice::Dynamic));
            assert_eq!(dynamic.len(), 3, "{route:?}");
            let width = dynamic[0].gradient.len();
            assert!(
                width <= SECOND_ORDER_FIXED_MAX,
                "{route:?}: width {width} has no fixed-width carrier, nothing would be compared"
            );
            for (fixed, dynamic) in fixed.iter().zip(&dynamic) {
                let bits = |pass: &PredictionJointSecondOrderSensitivity| -> Vec<u64> {
                    std::iter::once(&pass.prediction.prediction)
                        .chain(&pass.gradient)
                        .chain(pass.hessian.iter().flatten())
                        .map(|value| value.to_bits())
                        .collect()
                };
                assert_eq!(bits(fixed), bits(dynamic), "{route:?}");
                assert_eq!(fixed.gradient[p], 0.0, "{route:?}: held coordinate");
                for other in 0..width {
                    assert_eq!(fixed.hessian[p][other], 0.0, "{route:?}");
                    assert_eq!(fixed.hessian[other][p], 0.0, "{route:?}");
                }
            }
            // Control: the free coordinates carry curvature, so the equality compares something.
            assert!(dynamic
                .iter()
                .any(|pass| pass.hessian[p + 1][p + 1] != 0.0 && pass.hessian[0][0] != 0.0));
        }
    }

    use crate::step_test_support::{pass_bits, StepEntries};
    use mantra_model::SecondOrderDual;

    /// Issue #17: the one-compartment step forms its two rates once per parameter set, adds a
    /// term it knows to be `+0.0` in every entry as that instead of computing it, and computes
    /// the absorption decay once. Every pass over every carrier gives the bits of the step that
    /// formed every rate and computed every term on every step (`reference_step`). The cases
    /// reach each branch of the step: no infusion, an infusion running, one that has stopped, a
    /// depot, the equal-rate series, a declared initial state, a dose resolved at execution and a
    /// covariate that changes the rates mid-stream.
    #[test]
    fn the_step_gives_the_bits_of_the_step_that_computed_every_term() {
        let infusion = |rate| EventKind::InfusionStart {
            rate,
            administration: DoseAdministration::Iv,
        };
        let stop = |rate| EventKind::InfusionStop {
            rate,
            administration: DoseAdministration::Iv,
        };
        let observe = |row, time| record(row, time, Some(0), EventKind::Observation { value: 1.0 });
        let mut equal_rates = model(AdministrationRoute::ExtravascularFirstOrder);
        equal_rates
            .model
            .parameters
            .iter_mut()
            .find(|parameter| parameter.id.0 == "Ka")
            .unwrap()
            .value = 0.2;
        let equal_rates = equal_rates.model.compile().unwrap();
        let equal_rates_daily = equal_rates.clone();
        let oral = vec![
            record(0, 0.0, None, EventKind::ExtravascularDose { amount: 100.0 }),
            observe(1, 0.5),
            observe(2, 3.0),
            record(3, 12.0, None, EventKind::ExtravascularDose { amount: 80.0 }),
            observe(4, 13.0),
        ];
        let mut cases: Vec<(String, ExecutableModelPlan, SubjectEvents, Vec<f64>)> = Vec::new();
        let mut push =
            |name: &str, plan: ExecutableModelPlan, records: &[EventRecord], eta: &[f64]| {
                let subject = compile_events(records).unwrap().subjects[0].clone();
                assert_eq!(eta.len(), plan.eta_dimension(), "{name}");
                cases.push((name.to_string(), plan, subject, eta.to_vec()));
            };
        push(
            "bolus",
            model(AdministrationRoute::IvBolus),
            &[
                record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
                observe(1, 1.0),
                observe(2, 4.0),
                record(3, 12.0, None, EventKind::BolusDose { amount: 50.0 }),
                observe(4, 13.0),
            ],
            &[0.1, -0.2],
        );
        push(
            "infusion, running, stopped and started again",
            model(AdministrationRoute::Infusion),
            &[
                record(0, 0.0, None, infusion(10.0)),
                observe(1, 1.0),
                observe(2, 2.0),
                record(3, 2.0, Some(1), stop(10.0)),
                observe(4, 3.0),
                observe(5, 5.0),
                record(6, 6.0, None, infusion(4.0)),
                observe(7, 7.0),
                record(8, 8.0, Some(1), stop(4.0)),
                observe(9, 9.0),
            ],
            &[0.1, -0.2],
        );
        push(
            "depot",
            model(AdministrationRoute::ExtravascularFirstOrder),
            &oral,
            &[0.1, -0.2, 0.15],
        );
        push(
            "depot, equal rates",
            equal_rates.clone(),
            &oral,
            &[0.0, 0.0, 0.0],
        );
        push(
            "depot, nearly equal rates",
            equal_rates,
            &oral,
            &[0.02, -0.01, 0.03],
        );
        // Issue #362: regimens whose intervals recur, so a step reads its factors from an earlier
        // step's (`GapMemo`): every arm of the step, the equal-rate series included, and more
        // distinct intervals than the memo keeps.
        let daily = |dose: &dyn Fn(usize, f64) -> EventRecord| {
            let mut records = Vec::new();
            for day in 0..6 {
                let start = 24.0 * day as f64;
                records.push(dose(records.len(), start));
                for offset in [1.0, 2.0, 3.0] {
                    records.push(observe(records.len(), start + offset));
                }
                if day % 2 == 1 {
                    records.push(observe(records.len(), start + 7.5 + day as f64));
                }
            }
            records
        };
        let oral_daily = daily(&|row, time| {
            record(
                row,
                time,
                None,
                EventKind::ExtravascularDose { amount: 100.0 },
            )
        });
        push(
            "bolus, daily",
            model(AdministrationRoute::IvBolus),
            &daily(&|row, time| record(row, time, None, EventKind::BolusDose { amount: 100.0 })),
            &[0.1, -0.2],
        );
        push(
            "depot, daily",
            model(AdministrationRoute::ExtravascularFirstOrder),
            &oral_daily,
            &[0.1, -0.2, 0.15],
        );
        push(
            "depot, equal rates, daily",
            equal_rates_daily.clone(),
            &oral_daily,
            &[0.0, 0.0, 0.0],
        );
        push(
            "infusion, daily",
            model(AdministrationRoute::Infusion),
            &{
                let mut records = Vec::new();
                for day in 0..4 {
                    let start = 24.0 * day as f64;
                    records.push(record(records.len(), start, None, infusion(10.0)));
                    records.push(observe(records.len(), start + 1.0));
                    records.push(observe(records.len(), start + 2.0));
                    records.push(record(records.len(), start + 2.0, Some(1), stop(10.0)));
                    records.push(observe(records.len(), start + 3.0));
                }
                records
            },
            &[0.1, -0.2],
        );
        macro_rules! fixture {
            ($model:literal, $events:literal) => {{
                let plan = load_model_package(include_bytes!(concat!("../../../", $model)))
                    .unwrap()
                    .package
                    .compile()
                    .unwrap();
                let population = mantra_data::compile_event_document(
                    &mantra_data::load_event_document(include_bytes!(concat!(
                        "../../../",
                        $events
                    )))
                    .unwrap()
                    .document,
                )
                .unwrap();
                let plan =
                    covariates::bind_series_backed_covariates(plan, &population.declarations)
                        .unwrap();
                let subject = population.subjects[0].clone();
                let plan = covariates::bind_subject_covariates(&plan, &subject)
                    .unwrap()
                    .unwrap_or(plan);
                let eta: Vec<f64> = (0..plan.eta_dimension())
                    .map(|i| 0.07 * (i as f64 + 1.0) * if i % 2 == 0 { 1.0 } else { -1.0 })
                    .collect();
                cases.push(($model.to_string(), plan, subject, eta));
            }};
        }
        fixture!(
            "fixtures/one_compartment_iv_initial_state.model.json",
            "fixtures/one_compartment_iv_initial_state.events.json"
        );
        fixture!(
            "fixtures/one_compartment_multi_route.model.json",
            "fixtures/one_compartment_multi_route.events.json"
        );
        fixture!(
            "validation/state_dependent_dosing/fixtures/iv_state_dependent_dose.model.json",
            "validation/state_dependent_dosing/fixtures/iv_state_dependent_dose.events.json"
        );
        fixture!(
            "validation/covariates_time_varying/fixtures/oracle_one_compartment_linear.model.json",
            "validation/covariates_time_varying/fixtures/oracle_series.events.json"
        );

        let mut compared = 0usize;
        let reads_before = kernel_steps::one_compartment::gap_memo_reads();
        for (name, plan, subject, eta) in &cases {
            let production = pass_bits(plan, subject, eta);
            let reference = reference_step::with(|| pass_bits(plan, subject, eta));
            assert_eq!(production.len(), reference.len(), "{name}");
            for (row, (production, reference)) in production.iter().zip(&reference).enumerate() {
                assert_eq!(
                    production, reference,
                    "{name}, row {row} ({})",
                    production.0
                );
            }
            // Control: no pass is all zeros, which would agree whatever the step did.
            let mut with_derivatives = std::collections::BTreeMap::new();
            for (label, entries) in &production {
                *with_derivatives.entry(label.as_str()).or_insert(false) |=
                    entries[1..].iter().any(|entry| *entry != 0);
            }
            assert!(
                with_derivatives.values().all(|any| *any),
                "{name}: a pass with no nonzero entry holds the step to nothing: {with_derivatives:?}"
            );
            compared += production.len();
        }
        assert!(compared > 400, "only {compared} rows compared");
        // Control: the production passes read recurring intervals' factors from the memo.
        let reads = kernel_steps::one_compartment::gap_memo_reads() - reads_before;
        assert!(reads > 1000, "only {reads} steps read the gap memo");
    }

    /// Issue #17: the sign of a zero. With no infusion running the step does not compute the
    /// infusion term, and without a depot it does not build the zero absorption term; the step
    /// that did added them, and adding `+0.0` turns a `-0.0` entry into `+0.0`. The passes of the
    /// test above never hold a negative zero at that point, so a step that simply left the terms
    /// out agrees with them. These states do: a coordinate no rate depends on, with a `-0.0`
    /// derivative of the central amount, decays to `-0.0`.
    #[test]
    fn a_step_from_a_negative_zero_derivative_gives_the_reference_steps_positive_zero() {
        fn check<T: StepEntries>(name: &str, product_keeps_negative_zero: bool) {
            let negative_zero = (-0.0_f64).to_bits();
            let mut left_out_would_differ = 0;
            // Coordinates 0 and 2 move no rate and coordinate 1 moves all of them. Every choice
            // of sign for the zero derivatives of the three parameters and the two amounts.
            for signs in 0..32u32 {
                let zero = |bit: u32| if signs >> bit & 1 == 1 { -0.0 } else { 0.0 };
                let jet = |value: f64, slope: f64, bit: u32| {
                    T::with_first_derivatives(value, &[zero(bit), slope, zero(bit)])
                };
                for depot in [false, true] {
                    let rates = OneCompartmentRates::new((
                        jet(2.0, 0.4, 0),
                        jet(10.0, -0.7, 1),
                        depot.then(|| jet(1.3, 0.2, 2)),
                    ));
                    let state = State {
                        gut: jet(40.0, 3.0, 3),
                        central: jet(5.0, 1.5, 4),
                        infusion_rate: T::constant(0.0, 3),
                        time: 0.0,
                        dual_time: None,
                    };
                    let step = |state: &State<T>| {
                        let mut state = state.clone();
                        propagate(&mut state, 1.5, &rates).unwrap();
                        (state.central.entry_bits(), state.gut.entry_bits())
                    };
                    let production = step(&state);
                    let reference = reference_step::with(|| step(&state));
                    assert_eq!(
                        production, reference,
                        "{name}, depot {depot}, signs {signs:05b}"
                    );
                    // What the step adds its terms to, and whether leaving the zero terms out
                    // would have shown: without a depot the result is that amount plus zeros.
                    let decayed = state
                        .central
                        .multiply(&dose_events::Elapsed::<T>::Fixed(1.5).decay(&rates.k));
                    if !depot && decayed.entry_bits() != production.0 {
                        assert!(decayed.entry_bits().contains(&negative_zero));
                        assert!(!production.0.contains(&negative_zero));
                        left_out_would_differ += 1;
                    }
                }
            }
            // Control: on a carrier whose product sums its terms from the first one, some of
            // these states decay to a negative zero, and there a step that left the zero terms
            // out would not give the reference's bits. The higher-order carrier's sums start
            // from `+0.0`, so its product never returns a negative zero and the two coincide.
            assert_eq!(
                left_out_would_differ > 0,
                product_keeps_negative_zero,
                "{name}"
            );
        }
        check::<ForwardValue>("ForwardValue", true);
        check::<SecondOrderDual>("SecondOrderDual", true);
        check::<mantra_model::SecondOrderFixed<3>>("SecondOrderFixed", true);
        check::<HigherOrderDual>("HigherOrderDual", false);
    }

    /// Issue #17: the zero infusion term is known to be zero only where the rate and its decay are
    /// finite. With an infinite derivative entry in a parameter the term holds a NaN (a zero
    /// times an infinity), and the amount it is added to holds an infinity there, so the step
    /// that computed it returns a NaN where one that added zero would return an infinity. The
    /// step computes the term then, and gives the reference's bits.
    #[test]
    fn a_step_with_a_rate_entry_that_is_not_finite_computes_the_infusion_term() {
        fn check<T: StepEntries>(name: &str) {
            for (case, slope) in [("infinite", f64::INFINITY), ("NaN", f64::NAN)] {
                let rates = OneCompartmentRates::new((
                    T::with_first_derivatives(2.0, &[0.0, 0.4, slope]),
                    T::with_first_derivatives(10.0, &[0.0, -0.7, 0.0]),
                    None,
                ));
                let state = State {
                    gut: T::constant(0.0, 3),
                    central: T::with_first_derivatives(5.0, &[0.0, 1.5, 0.0]),
                    infusion_rate: T::constant(0.0, 3),
                    time: 0.0,
                    dual_time: None,
                };
                // Control: here the term is not a zero, and leaving it out would show.
                let exp_k = dose_events::Elapsed::<T>::Fixed(1.5).decay(&rates.k);
                let term = state
                    .infusion_rate
                    .divide(&rates.k)
                    .multiply_owned(&T::constant(1.0, 3).subtract(&exp_k));
                assert!(!term.is_positive_zero(), "{name}, {case}");
                let decayed = state.central.multiply(&exp_k);
                // Every NaN reads as one: which sign and payload a NaN carries out of an operation
                // on two NaNs is not something the language holds fixed between two compilations
                // of the same expression, and the stack carrier's two steps do differ in it.
                let one_nan = |bits: Vec<u64>| -> Vec<u64> {
                    bits.into_iter()
                        .map(|entry| {
                            if f64::from_bits(entry).is_nan() {
                                f64::NAN.to_bits()
                            } else {
                                entry
                            }
                        })
                        .collect()
                };
                let step = |state: &State<T>| {
                    let mut state = state.clone();
                    propagate(&mut state, 1.5, &rates).unwrap();
                    one_nan(state.central.entry_bits())
                };
                let production = step(&state);
                assert_eq!(
                    production,
                    reference_step::with(|| step(&state)),
                    "{name}, {case}"
                );
                if case == "infinite" {
                    assert_ne!(
                        production,
                        one_nan(decayed.add_positive_zero_owned().entry_bits()),
                        "{name}: adding zero would have given the same bits, so this state does \
                         not show that the term is computed"
                    );
                }
            }
        }
        check::<ForwardValue>("ForwardValue");
        check::<SecondOrderDual>("SecondOrderDual");
        check::<mantra_model::SecondOrderFixed<3>>("SecondOrderFixed");
        check::<HigherOrderDual>("HigherOrderDual");
    }

    /// The switch the tests above rely on: in force inside `with`, not after it, and not after a
    /// body that panicked (a failing assertion must not leave the reference in force for the
    /// next test this thread runs).
    #[test]
    fn the_reference_step_is_switched_in_and_out() {
        assert!(!reference_step::in_force());
        reference_step::with(|| assert!(reference_step::in_force()));
        assert!(!reference_step::in_force());
        let unwound = std::panic::catch_unwind(|| reference_step::with(|| panic!("inside")));
        assert!(unwound.is_err());
        assert!(!reference_step::in_force());
    }

    #[test]
    fn widen_structural_matches_a_reference_forward_loop_implementation() {
        let plan = model(AdministrationRoute::IvBolus);
        let p = plan.fixed_parameter_ids.len();
        let r = plan.residual_parameter_count();
        let q = 2;
        let m = p + q;
        let n = p + r + q;

        let mut dual = HigherOrderDual::constant(0.0, m);
        dual.value = 1.23;
        for i in 0..m {
            dual.d1[i] = 10.0 + i as f64;
            for j in i..m {
                let v2 = 100.0 + (i * m + j) as f64;
                dual.d2[i][j] = v2;
                dual.d2[j][i] = v2;
                for k in j..m {
                    dual.d3[[i, j, k]] = 1000.0 + (i * m * m + j * m + k) as f64;
                    for l in k..m {
                        dual.d4[[i, j, k, l]] = 10000.0 + (((i * m + j) * m + k) * m + l) as f64;
                    }
                }
            }
        }

        let actual = widen_structural(&dual, p, r, q);

        let struct_index = |k: usize| if k < p { k } else { p + r + (k - p) };
        let mut expected = HigherOrderDual::constant(dual.value, n);
        for i in 0..m {
            let si = struct_index(i);
            expected.d1[si] = dual.d1[i];
            for j in i..m {
                let sj = struct_index(j);
                expected.d2[si][sj] = dual.d2[i][j];
                expected.d2[sj][si] = dual.d2[j][i];
                for k in j..m {
                    let sk = struct_index(k);
                    expected.d3[[si, sj, sk]] = dual.d3[[i, j, k]];
                    for l in k..m {
                        let sl = struct_index(l);
                        expected.d4[[si, sj, sk, sl]] = dual.d4[[i, j, k, l]];
                    }
                }
            }
        }

        assert_eq!(actual.value, expected.value);
        for i in 0..n {
            assert_eq!(actual.d1[i], expected.d1[i], "d1[{i}]");
            for j in 0..n {
                assert_eq!(actual.d2[i][j], expected.d2[i][j], "d2[{i}][{j}]");
                for k in 0..n {
                    assert_eq!(
                        actual.d3[[i, j, k]],
                        expected.d3[[i, j, k]],
                        "d3[{i}][{j}][{k}]"
                    );
                    for l in 0..n {
                        assert_eq!(
                            actual.d4[[i, j, k, l]],
                            expected.d4[[i, j, k, l]],
                            "d4[{i}][{j}][{k}][{l}]"
                        );
                    }
                }
            }
        }
    }

    /// Issue #17: the lane form of the one-compartment second-order pass returns, for every
    /// subject, the rows the scalar pass returns, bit for bit, at every lane count and in both
    /// coordinates. The subjects share a record count and nothing else: at one step one lane
    /// doses a depot, another starts or stops an infusion, another reads out, another has not
    /// moved in time. One subject's stream is an error in the scalar loop and one holds a record
    /// a lane cannot execute; both must come back as the scalar pass returns them.
    #[test]
    fn a_lane_pass_returns_the_scalar_passes_rows_for_every_subject() {
        use crate::carrier::{CarrierChoice, SecondOrderPrediction};
        use crate::lane_seats::LaneSeat;
        use crate::one_compartment_lanes::one_compartment_lane_eligible;
        use crate::prepared::{PreparedPopulation, RecordKind};
        use crate::second_order_pass::lanes::one_compartment_in_lanes;
        use crate::second_order_pass::{one_compartment, SecondOrderSeeding};

        let plan = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_multi_route.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let iv = DoseAdministration::Iv;
        let start = |rate| EventKind::InfusionStart {
            rate,
            administration: iv,
        };
        let stop = |rate| EventKind::InfusionStop {
            rate,
            administration: iv,
        };
        let observation = |value| EventKind::Observation { value };
        let oral = |amount| EventKind::ExtravascularDose { amount };
        let bolus = |amount| EventKind::BolusDose { amount };
        // (time, order, event) per record; eight lowered records per subject.
        type Rows = Vec<(f64, Option<i32>, EventKind)>;
        let subjects: Vec<(&str, Rows)> = vec![
            (
                "1 oral",
                vec![
                    (0.0, None, oral(100.0)),
                    (0.5, None, observation(1.0)),
                    (3.0, None, observation(2.0)),
                    (12.0, None, oral(80.0)),
                    (13.0, None, observation(3.0)),
                    (
                        14.0,
                        None,
                        EventKind::CensoredObservation {
                            direction: mantra_data::CensoringDirection::Left,
                            lloq: Some(0.1),
                            uloq: None,
                        },
                    ),
                    (15.0, None, EventKind::MissingObservation),
                    (24.0, None, observation(4.0)),
                ],
            ),
            (
                "2 bolus then infusion",
                vec![
                    (0.0, None, bolus(50.0)),
                    (1.0, None, observation(1.0)),
                    (2.0, None, start(10.0)),
                    (3.0, None, observation(2.0)),
                    (4.0, Some(0), stop(10.0)),
                    (4.0, Some(1), observation(3.0)),
                    (6.0, None, observation(4.0)),
                    (
                        7.0,
                        None,
                        EventKind::ExcludedObservation {
                            value: Some(2.0),
                            reason: "protocol deviation".into(),
                        },
                    ),
                ],
            ),
            (
                "3 infusion from the start",
                vec![
                    (0.0, Some(0), start(4.0)),
                    (0.0, Some(1), observation(1.0)),
                    (1.0, None, observation(2.0)),
                    (2.0, Some(0), stop(4.0)),
                    (2.0, Some(1), bolus(20.0)),
                    (2.5, None, observation(3.0)),
                    (5.0, None, observation(4.0)),
                    (9.0, None, observation(5.0)),
                ],
            ),
            (
                "4 a read-out before the dose and one an instant after",
                vec![
                    (0.0, Some(0), observation(1.0)),
                    (0.0, Some(1), oral(60.0)),
                    (1.0e-7, None, observation(2.0)),
                    (2.0, None, observation(3.0)),
                    (3.0, None, bolus(30.0)),
                    (3.5, None, observation(4.0)),
                    (5.0, None, observation(5.0)),
                    (8.0, None, observation(6.0)),
                ],
            ),
            (
                "5 an infusion stopped at more than its rate",
                vec![
                    (0.0, None, start(5.0)),
                    (1.0, None, observation(1.0)),
                    (2.0, None, stop(9.0)),
                    (3.0, None, observation(2.0)),
                    (4.0, None, observation(3.0)),
                    (5.0, None, observation(4.0)),
                    (6.0, None, observation(5.0)),
                    (7.0, None, observation(6.0)),
                ],
            ),
            (
                "6 a reset",
                vec![
                    (0.0, None, bolus(40.0)),
                    (1.0, None, observation(1.0)),
                    (
                        2.0,
                        None,
                        EventKind::Reset {
                            compartments: Vec::new(),
                            assignment: None,
                        },
                    ),
                    (3.0, None, oral(40.0)),
                    (4.0, None, observation(2.0)),
                    (5.0, None, observation(3.0)),
                    (6.0, None, observation(4.0)),
                    (7.0, None, observation(5.0)),
                ],
            ),
            (
                "7 a unified dose given over two hours",
                vec![
                    (
                        0.0,
                        None,
                        EventKind::Dose {
                            administration: iv,
                            amount: Some(100.0),
                            rate: None,
                            duration: Some(2.0),
                            lag: None,
                            bioavailability: None,
                            tags: Default::default(),
                        },
                    ),
                    (0.5, None, observation(1.0)),
                    (1.0, None, observation(2.0)),
                    (3.0, None, observation(3.0)),
                    (4.0, None, observation(4.0)),
                    (6.0, None, observation(5.0)),
                    (9.0, None, observation(6.0)),
                ],
            ),
        ];
        let mut records = Vec::new();
        for (name, rows) in &subjects {
            for (time, order, event) in rows {
                records.push(record_for_subject(
                    name,
                    records.len(),
                    *time,
                    *order,
                    event.clone(),
                ));
            }
        }
        let population = compile_events(&records).unwrap();
        // The names sort in the order the cases are listed, so the population keeps it.
        for (subject, (name, _)) in population.subjects.iter().zip(&subjects) {
            assert_eq!(subject.subject.0, *name);
        }
        let etas: Vec<Vec<f64>> = (0..population.subjects.len())
            .map(|i| {
                let i = i as f64;
                vec![0.1 - 0.05 * i, -0.2 + 0.07 * i, 0.15 - 0.03 * i]
            })
            .collect();
        let prepared = PreparedPopulation::new(&population.subjects);
        let columns = prepared.lowered_columns().unwrap();
        for (subject, (name, _)) in subjects.iter().enumerate() {
            assert_eq!(columns.rows(subject).len(), 8, "{name}");
        }
        // Control: the lanes do not share control flow. At some step the subjects hold more than
        // two kinds of record between them, and at some step one has not moved in time while
        // another has.
        let at = |subject: usize, step: usize| {
            let first = columns.rows(subject).start;
            first + columns.step_order[first + step] as usize
        };
        assert!((0..8).any(|step| {
            let kinds: BTreeSet<RecordKind> = (0..columns.subjects())
                .map(|subject| columns.kind[at(subject, step)])
                .collect();
            kinds.len() > 2
        }));
        assert!((1..8).any(|step| {
            let still: BTreeSet<bool> = (0..columns.subjects())
                .map(|s| columns.time[at(s, step)] == columns.time[at(s, step - 1)])
                .collect();
            still.len() == 2
        }));

        let seats: Vec<LaneSeat<'_>> = population
            .subjects
            .iter()
            .zip(&etas)
            .enumerate()
            .map(|(column, (subject, eta))| LaneSeat {
                model: &plan,
                subject,
                eta,
                column,
            })
            .collect();
        let eligible: Vec<bool> = seats
            .iter()
            .map(|seat| one_compartment_lane_eligible(seat.model, seat.subject))
            .collect();
        assert_eq!(
            eligible,
            [true, true, true, true, true, false, true],
            "only the reset keeps a subject out of a lane"
        );

        // A NaN is one value: its sign and payload are not a property of the computation.
        let bits = |value: f64| {
            if value.is_nan() {
                f64::NAN.to_bits()
            } else {
                value.to_bits()
            }
        };
        let shown = |result: &Result<Vec<SecondOrderPrediction>>| match result {
            Err(error) => vec![format!("error: {error}")],
            Ok(rows) => rows
                .iter()
                .map(|row| {
                    let entries: Vec<u64> = std::iter::once(row.prediction.prediction)
                        .chain(row.gradient.iter().copied())
                        .chain(row.hessian.iter().flatten().copied())
                        .map(bits)
                        .collect();
                    format!("{:?} {entries:?}", row.prediction)
                })
                .collect(),
        };
        for seeding in [SecondOrderSeeding::Eta, SecondOrderSeeding::Joint] {
            let scalar: Vec<Vec<String>> = seats
                .iter()
                .map(|seat| {
                    shown(&one_compartment(
                        seat.model,
                        seat.subject,
                        seat.eta,
                        seeding,
                        None,
                        CarrierChoice::ByWidth,
                    ))
                })
                .collect();
            // Controls on the reference: the error and the rows are what the cases were built
            // for, and no two subjects have the same rows.
            assert!(scalar[4][0].contains("infusion stop exceeds active rate"));
            for (rows, (name, _)) in scalar.iter().zip(&subjects) {
                assert!(rows.len() > 1 || rows[0].starts_with("error"), "{name}");
            }
            let distinct: BTreeSet<&Vec<String>> = scalar.iter().collect();
            assert_eq!(distinct.len(), scalar.len());

            macro_rules! at_lanes {
                ($($lanes:literal),*) => {$(
                    let laned: Vec<_> = seats
                        .chunks($lanes)
                        .flat_map(|group| one_compartment_in_lanes::<$lanes>(&columns, group, seeding))
                        .collect();
                    // Control: a lane pass computed every subject it could. The stream that is
                    // an error and the one with a reset are the scalar pass's.
                    assert_eq!(
                        laned.iter().map(|pass| pass.in_lane).collect::<Vec<_>>(),
                        [true, true, true, true, false, false, true],
                        "{seeding:?}, {} lanes",
                        $lanes
                    );
                    for ((laned, scalar), (name, _)) in laned.iter().zip(&scalar).zip(&subjects) {
                        assert_eq!(
                            &shown(&laned.rows),
                            scalar,
                            "{name}: {seeding:?}, {} lanes",
                            $lanes
                        );
                    }
                )*};
            }
            at_lanes!(1, 2, 4, 8);
        }

        // The same subjects through the first-order pass (issue #362), in lanes of the
        // fixed-width first-order carrier.
        {
            use crate::first_order_lanes::{self, FirstOrderRow};
            let shown_first = |result: &Result<Vec<FirstOrderRow>>| match result {
                Err(error) => vec![format!("error: {error}")],
                Ok(rows) => rows
                    .iter()
                    .map(|(prediction, gradient)| {
                        let entries: Vec<u64> = std::iter::once(prediction.prediction)
                            .chain(gradient.iter().copied())
                            .map(bits)
                            .collect();
                        format!("{prediction:?} {entries:?}")
                    })
                    .collect(),
            };
            let per_subject = |seat: &LaneSeat<'_>| {
                first_order_lanes::per_subject(seat, GenericOdeSolverPolicy::default())
            };
            let scalar: Vec<Vec<String>> = seats
                .iter()
                .map(|seat| shown_first(&per_subject(seat)))
                .collect();
            assert!(scalar[4][0].contains("infusion stop exceeds active rate"));
            let distinct: BTreeSet<&Vec<String>> = scalar.iter().collect();
            assert_eq!(distinct.len(), scalar.len());
            macro_rules! at_lanes {
                ($($lanes:literal),*) => {$(
                    let laned: Vec<_> = seats
                        .chunks($lanes)
                        .flat_map(|group| {
                            first_order_lanes::one_compartment_in_lanes::<$lanes>(
                                &columns,
                                group,
                                &per_subject,
                            )
                        })
                        .collect();
                    assert_eq!(
                        laned.iter().map(|pass| pass.in_lane).collect::<Vec<_>>(),
                        [true, true, true, true, false, false, true],
                        "first order, {} lanes",
                        $lanes
                    );
                    for ((laned, scalar), (name, _)) in laned.iter().zip(&scalar).zip(&subjects) {
                        assert_eq!(
                            &shown_first(&laned.rows),
                            scalar,
                            "{name}: first order, {} lanes",
                            $lanes
                        );
                    }
                )*};
            }
            at_lanes!(1, 2, 4, 8);
        }

        // The same subjects through the fourth-order pass, in the three ways the closures ask
        // for it: to fourth order, to third order, and with a fixed-effect direction column.
        let shown_higher =
            |result: &Result<Vec<PredictionJointHigherOrderSensitivity>>| match result {
                Err(error) => vec![format!("error: {error}")],
                Ok(rows) => rows
                    .iter()
                    .map(|row| {
                        let dual = &row.dual;
                        let entries: Vec<u64> = std::iter::once(dual.value)
                            .chain(dual.d1.iter().copied())
                            .chain(dual.d2.as_flat_slice().iter().copied())
                            .chain(dual.d3.as_packed_slice().iter().copied())
                            .chain(dual.d4.as_packed_slice().iter().copied())
                            .map(bits)
                            .collect();
                        format!(
                            "{:?} order {} {:?} {:?} {entries:?}",
                            row.prediction,
                            dual.max_order,
                            dual.d3.grading(),
                            dual.d4.grading()
                        )
                    })
                    .collect(),
            };
        let direction: Vec<f64> = (0..plan.fixed_parameter_ids.len())
            .map(|i| 0.3 - 0.2 * i as f64)
            .collect();
        for (max_order, policy, direction) in [
            (4, GradingPolicy::Hessian, None),
            (4, GradingPolicy::Dense, None),
            (3, GradingPolicy::Gradient, None),
            (4, GradingPolicy::HessianVector, Some(direction.as_slice())),
        ] {
            let per_subject = |seat: &LaneSeat<'_>| {
                simulate_subject_with_joint_derivatives_through_order_directed(
                    seat.model,
                    seat.subject,
                    seat.eta,
                    max_order,
                    policy,
                    direction,
                    GenericOdeSolverPolicy::default(),
                )
            };
            let scalar: Vec<Vec<String>> = seats
                .iter()
                .map(|seat| shown_higher(&per_subject(seat)))
                .collect();
            assert!(scalar[4][0].contains("infusion stop exceeds active rate"));
            let distinct: BTreeSet<&Vec<String>> = scalar.iter().collect();
            assert_eq!(distinct.len(), scalar.len());
            macro_rules! at_lanes {
                ($($lanes:literal),*) => {$(
                    let laned: Vec<_> = seats
                        .chunks($lanes)
                        .flat_map(|group| {
                            crate::one_compartment_lanes::higher_order::<$lanes>(
                                &columns,
                                group,
                                max_order,
                                policy,
                                direction,
                                &per_subject,
                            )
                        })
                        .collect();
                    assert_eq!(
                        laned.iter().map(|pass| pass.in_lane).collect::<Vec<_>>(),
                        [true, true, true, true, false, false, true],
                        "order {max_order}, {policy:?}, {} lanes",
                        $lanes
                    );
                    for ((laned, scalar), (name, _)) in laned.iter().zip(&scalar).zip(&subjects) {
                        assert_eq!(
                            &shown_higher(&laned.rows),
                            scalar,
                            "{name}: order {max_order}, {policy:?}, {} lanes",
                            $lanes
                        );
                    }
                )*};
            }
            at_lanes!(1, 2, 4, 8);
        }
    }

    fn model(route: AdministrationRoute) -> ExecutableModelPlan {
        model_package(route).compile().unwrap()
    }

    fn model_package(route: AdministrationRoute) -> mantra_model::ModelPackage {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.v1alpha1.json");
        let mut package = load_model_package(bytes).unwrap().package;
        if route != AdministrationRoute::ExtravascularFirstOrder {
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
        }
        let StructuralComponent::OneCompartmentLinear {
            administration,
            absorption_rate,
            ..
        } = &mut package.scientific_model.components[0]
        else {
            unreachable!()
        };
        *administration = Some(route);
        if route != AdministrationRoute::ExtravascularFirstOrder {
            *absorption_rate = None;
        }
        package
    }

    fn record(row: usize, time: f64, order: Option<i32>, event: EventKind) -> EventRecord {
        record_for_subject("s1", row, time, order, event)
    }

    fn record_for_subject(
        subject: &str,
        row: usize,
        time: f64,
        order: Option<i32>,
        event: EventKind,
    ) -> EventRecord {
        EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(subject.into()),
            time,
            order,
            source_row: row,
            event,
        }
    }

    #[test]
    fn iv_bolus_matches_closed_form() {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 2.0, None, EventKind::Observation { value: 0.0 }),
        ];
        let pop = compile_events(&records).unwrap();
        let prediction = simulate_subject(
            &model(AdministrationRoute::IvBolus),
            &pop.subjects[0],
            &[0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()[0]
            .prediction;
        let expected = 5.0_f64 * math::exp(-0.4_f64);
        assert!((prediction - expected).abs() < 1e-12);
    }

    #[test]
    fn iv_bolus_sensitivities_match_closed_form_in_both_coordinate_blocks() {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 2.0, None, EventKind::Observation { value: 0.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let eta = [0.1, -0.2];
        let sensitivity = simulate_subject_with_sensitivities(
            &model(AdministrationRoute::IvBolus),
            &population.subjects[0],
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
        .remove(0);
        let clearance = 4.0 * math::exp(eta[0]);
        let volume = 20.0 * math::exp(eta[1]);
        let prediction = 100.0 / volume * math::exp(-clearance / volume * 2.0);
        let kt = clearance / volume * 2.0;
        let expected = [prediction * -kt, prediction * (-1.0 + kt)];
        assert!((sensitivity.prediction.prediction - prediction).abs() < 1e-12);
        for (actual, expected) in sensitivity.fixed_log_derivatives.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-11);
        }
        for (actual, expected) in sensitivity.eta_derivatives.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-11);
        }
    }

    #[test]
    fn infusion_sensitivities_match_closed_form_at_the_stop_boundary() {
        let records = vec![
            record(
                0,
                0.0,
                None,
                EventKind::InfusionStart {
                    rate: 10.0,
                    administration: DoseAdministration::Iv,
                },
            ),
            record(1, 2.0, Some(0), EventKind::Observation { value: 0.0 }),
            record(
                2,
                2.0,
                Some(1),
                EventKind::InfusionStop {
                    rate: 10.0,
                    administration: DoseAdministration::Iv,
                },
            ),
        ];
        let population = compile_events(&records).unwrap();
        let sensitivity = simulate_subject_with_sensitivities(
            &model(AdministrationRoute::Infusion),
            &population.subjects[0],
            &[0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
        .remove(0);
        let kt = 0.4_f64;
        let decay = math::exp(-kt);
        let prediction = 10.0 / 4.0 * (1.0 - decay);
        let transient_ratio = kt * decay / (1.0 - decay);
        let expected = [
            prediction * (-1.0 + transient_ratio),
            prediction * -transient_ratio,
        ];
        assert!((sensitivity.prediction.prediction - prediction).abs() < 1e-12);
        for (actual, expected) in sensitivity.fixed_log_derivatives.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-11);
        }
    }

    #[test]
    fn extravascular_equal_rate_limit_has_coordinate_correct_sensitivities() {
        let mut plan = model(AdministrationRoute::ExtravascularFirstOrder);
        let ka = plan
            .model
            .parameters
            .iter_mut()
            .find(|parameter| parameter.id.0 == "Ka")
            .unwrap();
        ka.value = 0.2;
        plan = plan.model.compile().unwrap();
        let records = vec![
            record(0, 0.0, None, EventKind::ExtravascularDose { amount: 100.0 }),
            record(1, 2.0, None, EventKind::Observation { value: 0.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let sensitivity = simulate_subject_with_sensitivities(
            &plan,
            &population.subjects[0],
            &[0.0, 0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
        .remove(0);
        let kt = 0.4_f64;
        let prediction = 100.0 / 20.0 * 0.2 * 2.0 * math::exp(-kt);
        let expected = [
            prediction * -kt / 2.0,
            prediction * (-1.0 + kt / 2.0),
            prediction * (1.0 - kt / 2.0),
        ];
        assert!((sensitivity.prediction.prediction - prediction).abs() < 1e-12);
        for (actual, expected) in sensitivity.fixed_log_derivatives.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-11);
        }
        for (actual, expected) in sensitivity.eta_derivatives.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-11);
        }
    }

    #[test]
    fn extravascular_mass_is_nonnegative_and_decays() {
        let records = vec![
            record(0, 0.0, None, EventKind::ExtravascularDose { amount: 100.0 }),
            record(1, 1.0, None, EventKind::Observation { value: 0.0 }),
            record(2, 24.0, None, EventKind::Observation { value: 0.0 }),
        ];
        let pop = compile_events(&records).unwrap();
        let pred = simulate_subject(
            &model(AdministrationRoute::ExtravascularFirstOrder),
            &pop.subjects[0],
            &[0.0, 0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert!(pred[0].prediction > pred[1].prediction && pred[1].prediction >= 0.0);
    }

    #[test]
    fn predose_and_postdose_ties_have_distinct_predictions() {
        let records = vec![
            record(0, 0.0, Some(0), EventKind::Observation { value: 0.0 }),
            record(1, 0.0, Some(1), EventKind::BolusDose { amount: 100.0 }),
            record(2, 0.0, Some(2), EventKind::Observation { value: 5.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let predictions = simulate_subject(
            &model(AdministrationRoute::IvBolus),
            &population.subjects[0],
            &[0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(predictions[0].source_row, 0);
        assert_eq!(predictions[0].prediction, 0.0);
        assert_eq!(predictions[1].source_row, 2);
        assert_eq!(predictions[1].prediction, 5.0);
    }

    #[test]
    fn repeated_simultaneous_doses_are_additive() {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.0, None, EventKind::BolusDose { amount: 50.0 }),
            record(2, 1.0, None, EventKind::Observation { value: 0.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let prediction = simulate_subject(
            &model(AdministrationRoute::IvBolus),
            &population.subjects[0],
            &[0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()[0]
            .prediction;
        let expected = 7.5 * math::exp(-0.2_f64);
        assert!((prediction - expected).abs() < 1e-12);
    }

    #[test]
    fn infusion_ties_follow_the_declared_piecewise_trajectory() {
        let records = vec![
            record(0, 0.0, Some(0), EventKind::Observation { value: 0.0 }),
            record(
                1,
                0.0,
                Some(1),
                EventKind::InfusionStart {
                    rate: 10.0,
                    administration: DoseAdministration::Iv,
                },
            ),
            record(2, 1.0, Some(0), EventKind::Observation { value: 0.0 }),
            record(
                3,
                1.0,
                Some(1),
                EventKind::InfusionStop {
                    rate: 10.0,
                    administration: DoseAdministration::Iv,
                },
            ),
            record(4, 2.0, None, EventKind::Observation { value: 0.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let predictions = simulate_subject(
            &model(AdministrationRoute::Infusion),
            &population.subjects[0],
            &[0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let at_stop = 10.0 / 4.0 * (1.0 - math::exp(-0.2_f64));
        let after_stop = at_stop * math::exp(-0.2_f64);
        assert_eq!(predictions[0].prediction, 0.0);
        assert!((predictions[1].prediction - at_stop).abs() < 1e-12);
        assert!((predictions[2].prediction - after_stop).abs() < 1e-12);
    }

    #[test]
    fn infusion_stop_cannot_exceed_the_active_rate() {
        let records = vec![
            record(
                0,
                0.0,
                None,
                EventKind::InfusionStart {
                    rate: 10.0,
                    administration: DoseAdministration::Iv,
                },
            ),
            record(
                1,
                1.0,
                None,
                EventKind::InfusionStop {
                    rate: 10.1,
                    administration: DoseAdministration::Iv,
                },
            ),
        ];
        let population = compile_events(&records).unwrap();
        let error = simulate_subject(
            &model(AdministrationRoute::Infusion),
            &population.subjects[0],
            &[0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("infusion stop exceeds active rate"));
    }

    #[test]
    fn extravascular_infusion_is_explicitly_rejected_for_one_compartment_linear() {
        let records = vec![
            record(
                0,
                0.0,
                None,
                EventKind::InfusionStart {
                    rate: 10.0,
                    administration: DoseAdministration::Extravascular,
                },
            ),
            record(
                1,
                2.0,
                None,
                EventKind::InfusionStop {
                    rate: 10.0,
                    administration: DoseAdministration::Extravascular,
                },
            ),
        ];
        let population = compile_events(&records).unwrap();
        let error = simulate_subject(
            &model(AdministrationRoute::Infusion),
            &population.subjects[0],
            &[0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains(
                "extravascular finite-duration dose event used with a one_compartment_linear model"
            ) && error.contains("accepts: intravenous bolus, intravenous finite-duration"),
            "{error}"
        );

        let error = simulate_subject(
            &model(AdministrationRoute::ExtravascularFirstOrder),
            &population.subjects[0],
            &[0.0, 0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains(
                "extravascular finite-duration dose event used with a one_compartment_linear model"
            ) && error.contains("accepts: extravascular instantaneous"),
            "{error}"
        );
    }

    #[test]
    fn iv_infusion_against_a_non_infusion_model_is_rejected() {
        let records = vec![
            record(
                0,
                0.0,
                None,
                EventKind::InfusionStart {
                    rate: 10.0,
                    administration: DoseAdministration::Iv,
                },
            ),
            record(
                1,
                2.0,
                None,
                EventKind::InfusionStop {
                    rate: 10.0,
                    administration: DoseAdministration::Iv,
                },
            ),
        ];
        let population = compile_events(&records).unwrap();
        let error = simulate_subject(
            &model(AdministrationRoute::ExtravascularFirstOrder),
            &population.subjects[0],
            &[0.0, 0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains(
                "intravenous finite-duration dose event used with a one_compartment_linear model"
            ) && error.contains("accepts: extravascular instantaneous"),
            "{error}"
        );
    }

    #[test]
    fn iv_tagged_infusion_against_a_depot_only_mammillary_model_is_rejected() {
        let bytes = include_bytes!("../../../fixtures/mammillary_dual_absorption.model.json");
        let plan = load_model_package(bytes)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let records = vec![
            record(
                0,
                0.0,
                None,
                EventKind::InfusionStart {
                    rate: 5.0,
                    administration: DoseAdministration::Iv,
                },
            ),
            record(
                1,
                4.0,
                None,
                EventKind::InfusionStop {
                    rate: 5.0,
                    administration: DoseAdministration::Iv,
                },
            ),
        ];
        let population = compile_events(&records).unwrap();
        let error = simulate_subject(
            &plan,
            &population.subjects[0],
            &[0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains(
                "intravenous finite-duration dose event used with a mammillary_linear model"
            ) && error.contains("accepts: extravascular finite-duration"),
            "{error}"
        );
    }

    #[test]
    fn extravascular_tagged_infusion_against_a_direct_infusion_mammillary_model_is_rejected() {
        let bytes = include_bytes!("../../../fixtures/mammillary_three_compartment.model.json");
        let plan = load_model_package(bytes)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let records = vec![
            record(
                0,
                0.0,
                None,
                EventKind::InfusionStart {
                    rate: 5.0,
                    administration: DoseAdministration::Extravascular,
                },
            ),
            record(
                1,
                4.0,
                None,
                EventKind::InfusionStop {
                    rate: 5.0,
                    administration: DoseAdministration::Extravascular,
                },
            ),
        ];
        let population = compile_events(&records).unwrap();
        let error = simulate_subject(
            &plan,
            &population.subjects[0],
            &[0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains(
                "extravascular finite-duration dose event used with a mammillary_linear model"
            ) && error.contains("accepts: intravenous finite-duration"),
            "{error}"
        );
    }

    #[test]
    fn missing_observations_contribute_exactly_zero_likelihood() {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 1.0, None, EventKind::Observation { value: 4.0 }),
            record(2, 2.0, None, EventKind::MissingObservation),
        ];
        let population = compile_events(&records).unwrap();
        let predictions = simulate_subject(
            &model(AdministrationRoute::IvBolus),
            &population.subjects[0],
            &[0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(predictions[1].source_row, 2);
        assert_eq!(predictions[1].observation, None);
        assert_eq!(predictions[1].lloq, None);
        let residual = ResidualError::Additive { sigma_add: 0.5 };
        let without_missing = observation_nll(&predictions[..1], &residual).unwrap();
        let with_missing = observation_nll(&predictions, &residual).unwrap();
        assert_eq!(with_missing.to_bits(), without_missing.to_bits());
    }

    #[test]
    fn excluded_observations_remain_distinct_and_contribute_zero_likelihood() {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 1.0, None, EventKind::Observation { value: 4.0 }),
            record(
                2,
                2.0,
                None,
                EventKind::ExcludedObservation {
                    value: Some(99.0),
                    reason: "protocol deviation".into(),
                },
            ),
        ];
        let population = compile_events(&records).unwrap();
        let predictions = simulate_subject(
            &model(AdministrationRoute::IvBolus),
            &population.subjects[0],
            &[0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(predictions[1].record_state, PredictionRecordState::Excluded);
        assert_eq!(predictions[1].observation, Some(99.0));
        assert_eq!(
            predictions[1].exclusion_reason.as_deref(),
            Some("protocol deviation")
        );
        let residual = ResidualError::Additive { sigma_add: 0.5 };
        assert_eq!(
            observation_nll(&predictions, &residual).unwrap().to_bits(),
            observation_nll(&predictions[..1], &residual)
                .unwrap()
                .to_bits()
        );
    }

    #[test]
    fn blq_likelihood_uses_the_lower_tail_for_additive_and_lognormal_errors() {
        const LOWER_AT_ONE: f64 = 0.158_655_253_931_457_07;
        const UPPER_AT_ONE: f64 = 0.841_344_746_068_542_9;

        for (residual, low_prediction, high_prediction) in [
            (ResidualError::Additive { sigma_add: 1.0 }, 0.0, 2.0),
            (
                ResidualError::LogNormal { sigma_log: 1.0 },
                math::exp(-1.0_f64),
                math::exp(1.0_f64),
            ),
        ] {
            let prediction = |value| Prediction {
                record_values: Default::default(),
                state: None,
                clocks: None,
                subject: SubjectId("s1".into()),
                time: 1.0,
                source_row: 0,
                endpoint: 0,
                prediction: value,
                record_state: PredictionRecordState::Censored,
                observation: None,
                lloq: Some(1.0),
                uloq: None,
                exclusion_reason: None,
                lag: None,
                summary: None,
            };
            let below_lloq = observation_nll(&[prediction(low_prediction)], &residual).unwrap();
            let above_lloq = observation_nll(&[prediction(high_prediction)], &residual).unwrap();
            assert!((below_lloq + math::ln(UPPER_AT_ONE)).abs() < 1e-12);
            assert!((above_lloq + math::ln(LOWER_AT_ONE)).abs() < 1e-12);
            assert!(above_lloq > below_lloq);
        }
    }

    #[test]
    fn blq_likelihood_is_accurate_in_the_far_lower_tail() {
        // lloq = 0, sigma = 1: z = -prediction. `-ln Phi(z)` from 60-digit mpmath (issue #249);
        // the earlier Abramowitz-Stegun CDF gave 15.0 (z = -5) and saturated at 690.8 below -38.
        let residual = ResidualError::Additive { sigma_add: 1.0 };
        for (z, want) in [
            (-5.0, 15.064_998_393_988_726),
            (-12.0, 75.410_673_001_568_8),
            (-37.0, 689.030_585_576_890_6),
            (-40.0, 804.608_442_013_753_8),
            (-100.0, 5_005.524_208_694_205),
        ] {
            let row = Prediction {
                record_values: Default::default(),
                state: None,
                clocks: None,
                subject: SubjectId("s1".into()),
                time: 1.0,
                source_row: 0,
                endpoint: 0,
                prediction: -z,
                record_state: PredictionRecordState::Censored,
                observation: None,
                lloq: Some(0.0),
                uloq: None,
                exclusion_reason: None,
                lag: None,
                summary: None,
            };
            let got = observation_nll(&[row], &residual).unwrap();
            assert!(
                (got - want).abs() <= 1e-12 * want,
                "z={z}: got {got}, oracle {want}"
            );
        }
    }

    #[test]
    fn population_reduction_is_invariant_to_subject_order() {
        let mut records = Vec::new();
        for (index, subject) in ["s3", "s1", "s2"].iter().enumerate() {
            records.push(record_for_subject(
                subject,
                index * 3,
                0.0,
                None,
                EventKind::BolusDose {
                    amount: 80.0 + index as f64 * 10.0,
                },
            ));
            records.push(record_for_subject(
                subject,
                index * 3 + 1,
                1.0,
                None,
                EventKind::Observation {
                    value: 3.0 + index as f64 * 0.25,
                },
            ));
            records.push(record_for_subject(
                subject,
                index * 3 + 2,
                4.0,
                None,
                EventKind::Observation {
                    value: 2.0 + index as f64 * 0.25,
                },
            ));
        }
        let population = compile_events(&records).unwrap();
        let mut reversed = population.clone();
        reversed.subjects.reverse();
        let policy = RuntimePolicy::default();
        let forward =
            evaluate_population(&model(AdministrationRoute::IvBolus), &population, &policy)
                .unwrap();
        let backward =
            evaluate_population(&model(AdministrationRoute::IvBolus), &reversed, &policy).unwrap();
        assert_eq!(forward.objective, backward.objective);
        assert_eq!(forward.failed_subjects, backward.failed_subjects);
        assert_eq!(forward.subjects, backward.subjects);
        let ids: Vec<_> = backward
            .subjects
            .iter()
            .map(|subject| subject.subject.0.as_str())
            .collect();
        assert_eq!(ids, vec!["s1", "s2", "s3"]);
    }

    #[test]
    fn fisher_scoring_and_damped_newton_reach_the_same_conditional_mode() {
        // Observations deliberately offset from the eta=0 trajectory so the conditional mode is
        // pulled away from zero for both etas (CL and V) — a test at eta=0 could not distinguish
        // "found the right mode" from "never moved".
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.5, None, EventKind::Observation { value: 6.5 }),
            record(2, 1.0, None, EventKind::Observation { value: 5.0 }),
            record(3, 2.0, None, EventKind::Observation { value: 3.2 }),
            record(4, 4.0, None, EventKind::Observation { value: 1.6 }),
            record(5, 8.0, None, EventKind::Observation { value: 0.5 }),
        ];
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);

        let damped_policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::DampedNewton,
            ..RuntimePolicy::default()
        };
        let fisher_policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };
        let trust_region_policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::TrustRegion,
            ..RuntimePolicy::default()
        };

        let damped = evaluate_subject(&plan, &population.subjects[0], &damped_policy).unwrap();
        let fisher = evaluate_subject(&plan, &population.subjects[0], &fisher_policy).unwrap();
        let trust_region =
            evaluate_subject(&plan, &population.subjects[0], &trust_region_policy).unwrap();

        assert!(
            damped.converged,
            "damped Newton should converge on informative data"
        );
        assert!(
            fisher.converged,
            "Fisher scoring should converge on informative data"
        );
        assert!(
            trust_region.converged,
            "trust region should converge on informative data"
        );
        for (a, b) in damped.eta.iter().zip(&fisher.eta) {
            assert!(
                (a - b).abs() < 1e-4,
                "eta mismatch between optimizer modes: damped {a}, fisher {b}"
            );
        }
        for (a, b) in damped.eta.iter().zip(&trust_region.eta) {
            assert!(
                (a - b).abs() < 1e-4,
                "eta mismatch between optimizer modes: damped {a}, trust region {b}"
            );
        }
        assert!(
            (damped.laplace_nll - fisher.laplace_nll).abs() < 1e-6,
            "both modes should find the same conditional mode of the same objective: damped {}, fisher {}",
            damped.laplace_nll,
            fisher.laplace_nll
        );
        assert!(
            (damped.laplace_nll - trust_region.laplace_nll).abs() < 1e-6,
            "both modes should find the same conditional mode of the same objective: damped {}, trust region {}",
            damped.laplace_nll,
            trust_region.laplace_nll
        );
    }

    #[test]
    fn eta_steihaug_toint_reaches_exact_boundary_under_negative_curvature() {
        // Indefinite matrix (negative eigenvalue direction), mirroring
        // mantra-reference::optimizers::steihaug_toint_reaches_exact_boundary_under_negative_curvature
        // but with no metric (g_metric = I), since the per-subject eta subproblem is flat.
        let hessian = vec![
            vec![-2.0, 0.5, 0.0],
            vec![0.5, 3.0, 0.2],
            vec![0.0, 0.2, 1.5],
        ];
        let gradient = vec![1.0, -0.5, 0.8];
        let delta = 0.75;

        let (step, hit_boundary) =
            eta_steihaug_toint_tcg(&gradient, &hessian, delta, 1e-10, &euclidean_norm);

        assert!(hit_boundary, "must terminate on trust-region boundary");

        let norm: f64 = step.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            (norm - delta).abs() < 1e-14,
            "norm was {norm}, expected delta {delta}"
        );

        let d = step.len();
        let g_step: f64 = (0..d).map(|i| gradient[i] * step[i]).sum();
        let step_h_step: f64 = (0..d)
            .map(|i| step[i] * (0..d).map(|j| hessian[i][j] * step[j]).sum::<f64>())
            .sum();
        let pred_reduction = -g_step - 0.5 * step_h_step;
        assert!(
            pred_reduction > 0.0,
            "predicted reduction must be positive, got {pred_reduction}"
        );
    }

    #[test]
    fn eta_steihaug_toint_recovers_unconstrained_newton_step_when_radius_is_large() {
        let hessian = vec![
            vec![4.0, 1.0, 0.5],
            vec![1.0, 3.0, 0.2],
            vec![0.5, 0.2, 2.0],
        ];
        let gradient = vec![2.0, -1.0, 3.0];
        let delta = 100.0;

        let (step, hit_boundary) =
            eta_steihaug_toint_tcg(&gradient, &hessian, delta, 1e-12, &euclidean_norm);

        assert!(
            !hit_boundary,
            "unconstrained solution should not hit boundary"
        );

        // Exact unconstrained Newton step is -H^{-1} g, so H * step + g == 0
        let d = step.len();
        for i in 0..d {
            let h_step_i: f64 = (0..d).map(|j| hessian[i][j] * step[j]).sum();
            let res = h_step_i + gradient[i];
            assert!(
                res.abs() < 1e-11,
                "residual at coordinate {i} was {res}, expected < 1e-11"
            );
        }
    }

    #[test]
    fn eta_steihaug_toint_reaches_exact_boundary_when_step_exceeds_radius() {
        let hessian = vec![
            vec![4.0, 1.0, 0.5],
            vec![1.0, 3.0, 0.2],
            vec![0.5, 0.2, 2.0],
        ];
        let gradient = vec![10.0, -5.0, 8.0];
        let delta = 0.5;

        let (step, hit_boundary) =
            eta_steihaug_toint_tcg(&gradient, &hessian, delta, 1e-12, &euclidean_norm);

        assert!(hit_boundary, "small radius must hit boundary");

        let norm: f64 = step.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            (norm - delta).abs() < 1e-14,
            "norm was {norm}, expected delta {delta}"
        );
    }

    #[test]
    fn conditional_nll_gradient_hessian_value_matches_conditional_nll() {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.5, None, EventKind::Observation { value: 6.5 }),
            record(2, 1.0, None, EventKind::left_censored(3.8)),
            record(3, 2.0, None, EventKind::Observation { value: 3.2 }),
        ];
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);
        let eta = [0.08, -0.05];
        let (value, _, _) = conditional_nll_gradient_hessian(
            &plan,
            &population.subjects[0],
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let expected = conditional_nll(
            &plan,
            &population.subjects[0],
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(value.to_bits(), expected.to_bits());
    }

    #[test]
    fn conditional_nll_gradient_hessian_matches_finite_difference_oracle() {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.5, None, EventKind::Observation { value: 6.5 }),
            record(2, 1.0, None, EventKind::left_censored(3.8)),
            record(3, 2.0, None, EventKind::Observation { value: 3.2 }),
            record(4, 4.0, None, EventKind::Observation { value: 1.6 }),
        ];
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);
        let eta = [0.08, -0.05];
        let (_, gradient, hessian) = conditional_nll_gradient_hessian(
            &plan,
            &population.subjects[0],
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let objective = |value: &[f64]| {
            conditional_nll(
                &plan,
                &population.subjects[0],
                value,
                GenericOdeSolverPolicy::default(),
            )
            .map_err(|e| e.to_string())
        };
        let (fd_gradient, fd_hessian) =
            mantra_reference::finite_difference_gradient_hessian(&eta, 1e-4, &objective).unwrap();
        // FD truncation error at step=1e-4 scales with the objective's third-derivative
        // magnitude and the value's own scale, not a fixed absolute constant; a relative-plus-
        // absolute tolerance avoids being tighter than the oracle's own accuracy at this step.
        for (a, b) in gradient.iter().zip(&fd_gradient) {
            assert!(
                (a - b).abs() < 1e-4 * a.abs().max(1.0),
                "gradient mismatch: {a} vs {b}"
            );
        }
        for (row_a, row_b) in hessian.iter().zip(&fd_hessian) {
            for (a, b) in row_a.iter().zip(row_b) {
                assert!(
                    (a - b).abs() < 1e-3 * a.abs().max(1.0),
                    "hessian mismatch: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn conditional_nll_gradient_hessian_matches_finite_difference_oracle_near_ka_equals_k() {
        // Ka is set exactly equal to CL/V (the analytic cancellation boundary the closed-form
        // kernel handles with a separate series branch, `one_minus_exp_neg_over`); eta then
        // perturbs around that boundary in both directions, exercising second-order sensitivity
        // continuity through the branch switch the same way the first-order sensitivity test
        // (`extravascular_equal_rate_limit_has_coordinate_correct_sensitivities`) exercises it for first
        // derivatives.
        let mut plan = model(AdministrationRoute::ExtravascularFirstOrder);
        let ka = plan
            .model
            .parameters
            .iter_mut()
            .find(|parameter| parameter.id.0 == "Ka")
            .unwrap();
        ka.value = 0.2;
        let plan = plan.model.compile().unwrap();
        let records = vec![
            record(0, 0.0, None, EventKind::ExtravascularDose { amount: 100.0 }),
            record(1, 1.0, None, EventKind::Observation { value: 2.0 }),
            record(2, 3.0, None, EventKind::Observation { value: 1.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let eta = [0.02, -0.01, 0.03];
        let (_, gradient, hessian) = conditional_nll_gradient_hessian(
            &plan,
            &population.subjects[0],
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let objective = |value: &[f64]| {
            conditional_nll(
                &plan,
                &population.subjects[0],
                value,
                GenericOdeSolverPolicy::default(),
            )
            .map_err(|e| e.to_string())
        };
        let (fd_gradient, fd_hessian) =
            mantra_reference::finite_difference_gradient_hessian(&eta, 1e-4, &objective).unwrap();
        for (a, b) in gradient.iter().zip(&fd_gradient) {
            assert!(
                (a - b).abs() < 1e-5,
                "gradient mismatch near Ka=k: {a} vs {b}"
            );
        }
        for (row_a, row_b) in hessian.iter().zip(&fd_hessian) {
            for (a, b) in row_a.iter().zip(row_b) {
                assert!(
                    (a - b).abs() < 1e-3,
                    "hessian mismatch near Ka=k: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn conditional_mode_hessian_decomposes_exactly_for_additive_residual() {
        // For Additive residual, `ResidualError::variance` doesn't depend on `pred`, so the
        // observed per-record curvature equals `fisher_weight` *pointwise*, not just in
        // expectation — the curvature-mismatch term (see the general decomposition test below)
        // is identically zero and `H_i = GN_i + NL_i` is an exact two-term identity. `GN_i` here
        // comes from `eta_fisher_information`, an algorithm entirely independent of
        // `conditional_nll_gradient_hessian` (built from `fisher_weight` and first-order
        // sensitivities, not `likelihood_derivatives`'s `d2` and second-order sensitivities) —
        // this is the strongest test in the suite: it validates the new machinery's mathematical
        // structure against an already-independently-exact production quantity via an honest
        // algebraic identity, not an FD tolerance.
        let mut plan = model(AdministrationRoute::IvBolus);
        plan.endpoints[0].residual = ResidualError::Additive { sigma_add: 0.5 };
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.5, None, EventKind::Observation { value: 6.5 }),
            record(2, 1.0, None, EventKind::Observation { value: 5.0 }),
            record(3, 2.0, None, EventKind::Observation { value: 3.2 }),
        ];
        let population = compile_events(&records).unwrap();
        let eta = [0.08, -0.05];
        let (_, _, hessian) = conditional_nll_gradient_hessian(
            &plan,
            &population.subjects[0],
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let gauss_newton = eta_fisher_information(
            &plan,
            &population.subjects[0],
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let sensitivities = simulate_subject_with_second_order_sensitivities(
            &plan,
            &population.subjects[0],
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let q = eta.len();
        let mut nonlinearity = vec![vec![0.0; q]; q];
        for sensitivity in &sensitivities {
            let Some((_, d1, _, scale)) =
                record_nll_derivatives(&sensitivity.prediction, plan.primary_residual()).unwrap()
            else {
                continue;
            };
            let d1 = d1 / scale;
            for i in 0..q {
                for j in 0..q {
                    nonlinearity[i][j] += d1 * sensitivity.eta_hessian[i][j];
                }
            }
        }
        for i in 0..q {
            for j in 0..q {
                let expected = gauss_newton[i][j] + nonlinearity[i][j];
                assert!(
                    (hessian[i][j] - expected).abs() < 1e-9 * expected.abs().max(1.0),
                    "H[{i}][{j}]={}, GN+NL={}",
                    hessian[i][j],
                    expected
                );
            }
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn conditional_mode_hessian_decomposes_into_gauss_newton_plus_mismatch_plus_nonlinearity() {
        // General residual (the default fixture is `Combined`): `fisher_weight` is only the
        // *expectation* of the observed curvature under the residual distribution, so the honest
        // decomposition needs a third "curvature-mismatch" term alongside the Gauss-Newton and
        // nonlinearity terms. This documents and checks that three-term algebraic identity holds
        // exactly (see `conditional_nll_gradient_hessian`'s doc comment).
        let plan = model(AdministrationRoute::IvBolus);
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.5, None, EventKind::Observation { value: 6.5 }),
            record(2, 1.0, None, EventKind::Observation { value: 5.0 }),
            record(3, 2.0, None, EventKind::Observation { value: 3.2 }),
        ];
        let population = compile_events(&records).unwrap();
        let eta = [0.08, -0.05];
        let (_, _, hessian) = conditional_nll_gradient_hessian(
            &plan,
            &population.subjects[0],
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let gauss_newton = eta_fisher_information(
            &plan,
            &population.subjects[0],
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let sensitivities = simulate_subject_with_second_order_sensitivities(
            &plan,
            &population.subjects[0],
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let q = eta.len();
        let mut mismatch = vec![vec![0.0; q]; q];
        let mut nonlinearity = vec![vec![0.0; q]; q];
        for sensitivity in &sensitivities {
            let Some((_, d1, d2, scale)) =
                record_nll_derivatives(&sensitivity.prediction, plan.primary_residual()).unwrap()
            else {
                continue;
            };
            let (d1, d2) = (d1 / scale, d2 / (scale * scale));
            let fisher_weight = plan.primary_residual().fisher_weight(
                sensitivity.prediction.prediction,
                sensitivity.prediction.lag,
            );
            for i in 0..q {
                for j in 0..q {
                    mismatch[i][j] += (d2 - fisher_weight)
                        * sensitivity.eta_gradient[i]
                        * sensitivity.eta_gradient[j];
                    nonlinearity[i][j] += d1 * sensitivity.eta_hessian[i][j];
                }
            }
        }
        for i in 0..q {
            for j in 0..q {
                let expected = gauss_newton[i][j] + mismatch[i][j] + nonlinearity[i][j];
                assert!(
                    (hessian[i][j] - expected).abs() < 1e-9 * expected.abs().max(1.0),
                    "H[{i}][{j}]={}, GN+mismatch+NL={}",
                    hessian[i][j],
                    expected
                );
            }
        }
    }

    #[test]
    fn evaluate_population_is_bitwise_identical_across_thread_counts() {
        let mut records = Vec::new();
        for id in 1..=8 {
            let s = format!("ID{id:03}");
            records.push(record_for_subject(
                &s,
                (id - 1) * 3,
                0.0,
                None,
                EventKind::BolusDose { amount: 100.0 },
            ));
            records.push(record_for_subject(
                &s,
                (id - 1) * 3 + 1,
                1.0,
                None,
                EventKind::Observation {
                    value: 4.5 + id as f64 * 0.1,
                },
            ));
            records.push(record_for_subject(
                &s,
                (id - 1) * 3 + 2,
                4.0,
                None,
                EventKind::Observation {
                    value: 1.5 + id as f64 * 0.05,
                },
            ));
        }
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);

        let policy_1 = RuntimePolicy {
            num_threads: Some(1),
            ..RuntimePolicy::default()
        };
        let policy_4 = RuntimePolicy {
            num_threads: Some(4),
            ..RuntimePolicy::default()
        };

        let eval_1 = evaluate_population(&plan, &population, &policy_1).unwrap();
        let eval_4 = evaluate_population(&plan, &population, &policy_4).unwrap();

        assert_eq!(eval_1.objective, eval_4.objective);
        assert_eq!(eval_1.subjects, eval_4.subjects);
        assert_eq!(eval_1.failed_subjects, eval_4.failed_subjects);
    }

    /// Issue #118's correctness gates for `SubjectModeCache`-driven warm-starting: a non-trivial
    /// seed (deliberately perturbed away from the true conditional mode, as an accepted outer
    /// iterate's `eta_hat` would be mid-fit) must (a) still converge to the same per-thread-count
    /// bitwise-identical result as any other coordinate, and (b) land within `eta_tolerance` of
    /// the cold-start (`eta = 0`) conditional mode — cold and warm starts are two different
    /// damped-Newton paths to the same stationary point, so solver-tolerance agreement is the
    /// right bar (the same distinction #117 established), not bitwise agreement with cold start.
    #[test]
    fn evaluate_population_with_warm_start_is_bitwise_identical_across_thread_counts_and_matches_cold_start(
    ) {
        let mut records = Vec::new();
        for id in 1..=8 {
            let s = format!("ID{id:03}");
            records.push(record_for_subject(
                &s,
                (id - 1) * 3,
                0.0,
                None,
                EventKind::BolusDose { amount: 100.0 },
            ));
            records.push(record_for_subject(
                &s,
                (id - 1) * 3 + 1,
                1.0,
                None,
                EventKind::Observation {
                    value: 4.5 + id as f64 * 0.1,
                },
            ));
            records.push(record_for_subject(
                &s,
                (id - 1) * 3 + 2,
                4.0,
                None,
                EventKind::Observation {
                    value: 1.5 + id as f64 * 0.05,
                },
            ));
        }
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);

        let policy_1 = RuntimePolicy {
            num_threads: Some(1),
            ..RuntimePolicy::default()
        };
        let policy_4 = RuntimePolicy {
            num_threads: Some(4),
            ..RuntimePolicy::default()
        };

        let cold = evaluate_population(&plan, &population, &policy_1).unwrap();

        let mut cache = SubjectModeCache::new();
        for subject_eval in &cold.subjects {
            let perturbed_seed: Vec<f64> =
                subject_eval.eta.iter().map(|value| value + 0.05).collect();
            cache.record(subject_eval.subject.clone(), perturbed_seed);
        }

        let warm_1 =
            evaluate_population_with_cache(&plan, &population, &policy_1, Some(&cache)).unwrap();
        let warm_4 =
            evaluate_population_with_cache(&plan, &population, &policy_4, Some(&cache)).unwrap();

        assert_eq!(warm_1.objective, warm_4.objective);
        assert_eq!(warm_1.subjects, warm_4.subjects);
        assert_eq!(warm_1.failed_subjects, warm_4.failed_subjects);

        assert_eq!(cold.subjects.len(), warm_1.subjects.len());
        for (cold_subject, warm_subject) in cold.subjects.iter().zip(&warm_1.subjects) {
            assert_eq!(cold_subject.subject, warm_subject.subject);
            for (c, w) in cold_subject.eta.iter().zip(&warm_subject.eta) {
                assert!(
                    (c - w).abs() <= policy_1.eta_tolerance,
                    "subject {}: cold eta {c} vs warm-started eta {w} disagree by more than eta_tolerance {}",
                    cold_subject.subject.0,
                    policy_1.eta_tolerance
                );
            }
        }
    }

    /// Issue #256: a verified-mode scope covers exactly the subjects whose search ended on its gradient criterion, shares a value
    /// computed inside it once, and forgets everything when it ends (a stale mode or shared value outliving its model would be a
    /// silent wrong answer).
    #[test]
    fn verified_mode_scope_covers_converged_subjects_shares_once_and_clears() {
        let mut records = Vec::new();
        for id in 1..=3 {
            let s = format!("ID{id:03}");
            records.push(record_for_subject(
                &s,
                (id - 1) * 3,
                0.0,
                None,
                EventKind::BolusDose { amount: 100.0 },
            ));
            for (k, (time, value)) in [(1.0, 4.5), (4.0, 1.5)].into_iter().enumerate() {
                records.push(record_for_subject(
                    &s,
                    (id - 1) * 3 + 1 + k,
                    time,
                    None,
                    EventKind::Observation {
                        value: value + id as f64 * 0.1,
                    },
                ));
            }
        }
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);
        let policy = RuntimePolicy::default();
        let mut evaluation = evaluate_population(&plan, &population, &policy).unwrap();
        assert!(evaluation.subjects.iter().all(|s| s.converged));
        // One subject ended at the noise floor, one did not converge: neither may be vouched for.
        evaluation.subjects[1].stopped_at_noise_floor = true;
        evaluation.subjects[2].converged = false;

        let mut cache = SubjectModeCache::new();
        let ids: Vec<SubjectId> = evaluation
            .subjects
            .iter()
            .map(|s| s.subject.clone())
            .collect();
        assert!(ids.iter().all(|id| cache.verified_mode(id).is_none()));
        cache.set_verified_modes(&evaluation);
        assert_eq!(
            cache.verified_mode(&ids[0]),
            Some(evaluation.subjects[0].eta.as_slice())
        );
        assert!(
            cache.verified_mode(&ids[1]).is_none(),
            "noise-floor stop is not vouched for"
        );
        assert!(
            cache.verified_mode(&ids[2]).is_none(),
            "an unconverged mode is not vouched for"
        );

        let calls = std::cell::Cell::new(0);
        let compute = || -> Result<u32> {
            calls.set(calls.get() + 1);
            Ok(7)
        };
        assert_eq!(*cache.scoped_shared(&ids[0], compute).unwrap(), 7);
        assert_eq!(*cache.scoped_shared(&ids[0], compute).unwrap(), 7);
        assert_eq!(
            calls.get(),
            1,
            "a covered subject's value is computed once per scope"
        );
        assert_eq!(*cache.scoped_shared(&ids[1], compute).unwrap(), 7);
        assert_eq!(*cache.scoped_shared(&ids[1], compute).unwrap(), 7);
        assert_eq!(
            calls.get(),
            3,
            "an uncovered subject's value is never shared"
        );

        cache.clear_verified_modes();
        assert!(cache.verified_mode(&ids[0]).is_none());
        assert_eq!(*cache.scoped_shared(&ids[0], compute).unwrap(), 7);
        assert_eq!(calls.get(), 4, "a cleared scope shares nothing");

        // A new scope drops the previous scope's shared values, and a cloned cache starts empty.
        cache.set_verified_modes(&evaluation);
        assert_eq!(*cache.scoped_shared(&ids[0], compute).unwrap(), 7);
        let after_first = calls.get();
        cache.set_verified_modes(&evaluation);
        assert_eq!(*cache.scoped_shared(&ids[0], compute).unwrap(), 7);
        assert_eq!(calls.get(), after_first + 1, "a new scope recomputes");
        let cloned = cache.clone();
        assert_eq!(*cloned.scoped_shared(&ids[0], compute).unwrap(), 7);
        assert_eq!(
            calls.get(),
            after_first + 2,
            "a clone does not share the source's values"
        );
    }

    /// Issue #138's IFT predictor-corrector: unit-level algebra check on
    /// `SubjectModeCache::predicted_seed_for`, independent of any solver call. At `target_theta ==
    /// theta_base` the prediction must be exactly `eta_hat_accepted` (zero displacement, so the
    /// sensitivity term vanishes regardless of its values); at a displaced `target_theta`, the
    /// prediction must match the hand-computed `eta_hat + S * delta` exactly (this is linear
    /// algebra, not a numerical solve, so the bar is exact equality, not a tolerance).
    #[test]
    fn predicted_seed_for_matches_hand_computed_linear_taylor_prediction() {
        let subject = SubjectId("ID001".into());
        let mut cache = SubjectModeCache::new();
        cache.record(subject.clone(), vec![0.10, -0.20]);

        let theta_base = vec![1.0, 2.0, 3.0];
        // S: 2x3, rows = eta components, columns = [fixed_log; residual_log; omega_log_cholesky].
        let sensitivity = vec![vec![0.5, -1.0, 0.25], vec![-0.5, 0.0, 2.0]];
        let mut sensitivities = std::collections::BTreeMap::new();
        sensitivities.insert(subject.clone(), sensitivity.clone());
        cache.record_predictor_state(theta_base.clone(), sensitivities);

        // Zero displacement: prediction must equal the recorded eta_hat exactly.
        let at_base = cache.predicted_seed_for(&subject, &theta_base).unwrap();
        assert_eq!(at_base, vec![0.10, -0.20]);

        // Displaced target: hand-computed S * delta.
        let target_theta = vec![1.2, 1.5, 3.0]; // delta = [0.2, -0.5, 0.0]
        let predicted = cache.predicted_seed_for(&subject, &target_theta).unwrap();
        let expected = vec![
            0.10 + (0.5 * 0.2 + -1.0 * -0.5 + 0.25 * 0.0),
            -0.20 + (-0.5 * 0.2 + 0.0 * -0.5 + 2.0 * 0.0),
        ];
        for (p, e) in predicted.iter().zip(&expected) {
            assert!(
                (p - e).abs() < 1e-12,
                "predicted {predicted:?} vs expected {expected:?}"
            );
        }

        // A subject with no recorded eta_hat, dimension mismatch, or no predictor state at all
        // must fall back to `None`, never panic or fabricate a value.
        let unknown_subject = SubjectId("ID999".into());
        assert!(cache
            .predicted_seed_for(&unknown_subject, &target_theta)
            .is_none());
        assert!(cache
            .predicted_seed_for(&subject, &[1.0, 2.0]) // dimension mismatch vs theta_base
            .is_none());
        let empty_cache = SubjectModeCache::new();
        assert!(empty_cache
            .predicted_seed_for(&subject, &target_theta)
            .is_none());
    }

    /// Issue #138's "reject non-finite predicted coordinates" safeguard: a sensitivity that
    /// produces a NaN/Inf prediction must fall back to `None`, never propagate the non-finite
    /// value into a seed a Newton search would then be started from.
    #[test]
    fn predicted_seed_for_rejects_non_finite_predictions() {
        let subject = SubjectId("ID001".into());
        let mut cache = SubjectModeCache::new();
        cache.record(subject.clone(), vec![0.0]);

        let theta_base = vec![0.0];
        let mut sensitivities = std::collections::BTreeMap::new();
        sensitivities.insert(subject.clone(), vec![vec![f64::INFINITY]]);
        cache.record_predictor_state(theta_base, sensitivities);

        assert!(cache.predicted_seed_for(&subject, &[1.0]).is_none());
    }

    /// Issue #138 end-to-end: `evaluate_population_with_predicted_seed` with a predictor state
    /// recorded at the cold-start point (`theta_base` arbitrary since `target_theta` is set equal
    /// to it, i.e. zero displacement) must reproduce the same bitwise-across-thread-counts and
    /// within-`eta_tolerance`-of-cold-start guarantees the plain warm-start cache already gives
    /// (see the sibling `evaluate_population_with_warm_start_...` test above) — the predictor path
    /// must never be a *worse* guarantee than the plain cache path it extends.
    #[test]
    fn evaluate_population_with_predicted_seed_is_bitwise_identical_across_thread_counts_and_matches_cold_start(
    ) {
        let mut records = Vec::new();
        for id in 1..=8 {
            let s = format!("ID{id:03}");
            records.push(record_for_subject(
                &s,
                (id - 1) * 3,
                0.0,
                None,
                EventKind::BolusDose { amount: 100.0 },
            ));
            records.push(record_for_subject(
                &s,
                (id - 1) * 3 + 1,
                1.0,
                None,
                EventKind::Observation {
                    value: 4.5 + id as f64 * 0.1,
                },
            ));
            records.push(record_for_subject(
                &s,
                (id - 1) * 3 + 2,
                4.0,
                None,
                EventKind::Observation {
                    value: 1.5 + id as f64 * 0.05,
                },
            ));
        }
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);

        let policy_1 = RuntimePolicy {
            num_threads: Some(1),
            ..RuntimePolicy::default()
        };
        let policy_4 = RuntimePolicy {
            num_threads: Some(4),
            ..RuntimePolicy::default()
        };

        let cold = evaluate_population(&plan, &population, &policy_1).unwrap();

        let theta_base = vec![0.0];
        let mut cache = SubjectModeCache::new();
        let mut sensitivities = std::collections::BTreeMap::new();
        for subject_eval in &cold.subjects {
            let perturbed_seed: Vec<f64> =
                subject_eval.eta.iter().map(|value| value + 0.05).collect();
            cache.record(subject_eval.subject.clone(), perturbed_seed);
            let q = subject_eval.eta.len();
            sensitivities.insert(subject_eval.subject.clone(), vec![vec![0.0]; q]);
        }
        cache.record_predictor_state(theta_base.clone(), sensitivities);

        let predicted_1 = evaluate_population_with_predicted_seed(
            &plan,
            &population,
            &policy_1,
            Some(&cache),
            Some(&theta_base),
            None,
        )
        .unwrap();
        let predicted_4 = evaluate_population_with_predicted_seed(
            &plan,
            &population,
            &policy_4,
            Some(&cache),
            Some(&theta_base),
            None,
        )
        .unwrap();

        assert_eq!(predicted_1.objective, predicted_4.objective);
        assert_eq!(predicted_1.subjects, predicted_4.subjects);
        assert_eq!(predicted_1.failed_subjects, predicted_4.failed_subjects);

        assert_eq!(cold.subjects.len(), predicted_1.subjects.len());
        for (cold_subject, predicted_subject) in cold.subjects.iter().zip(&predicted_1.subjects) {
            assert_eq!(cold_subject.subject, predicted_subject.subject);
            for (c, p) in cold_subject.eta.iter().zip(&predicted_subject.eta) {
                assert!(
                    (c - p).abs() <= policy_1.eta_tolerance,
                    "subject {}: cold eta {c} vs predicted-seeded eta {p} disagree by more than eta_tolerance {}",
                    cold_subject.subject.0,
                    policy_1.eta_tolerance
                );
            }
        }
    }

    #[test]
    fn joint_hessian_eta_eta_block_matches_conditional_nll_gradient_hessian() {
        // The strongest regression guard for the joint [fixed_log; residual_log; eta] extension:
        // restricted to the eta-eta block, it must be an exact algebraic identity with the
        // already-validated eta-only `conditional_nll_gradient_hessian` (#2), not merely close by
        // an FD tolerance — same formula, same inputs, so any divergence is a real bug in the
        // joint assembly, not truncation error.
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.5, None, EventKind::Observation { value: 6.5 }),
            record(2, 1.0, None, EventKind::left_censored(3.8)),
            record(3, 2.0, None, EventKind::Observation { value: 3.2 }),
        ];
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);
        let eta = [0.08, -0.05];
        let p = plan.fixed_parameter_ids.len();
        let r = plan.residual_parameter_count();

        let (nll, gradient, hessian) = conditional_nll_joint_gradient_hessian(
            &plan,
            &population.subjects[0],
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let (expected_nll, expected_gradient, expected_hessian) = conditional_nll_gradient_hessian(
            &plan,
            &population.subjects[0],
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        assert_eq!(nll.to_bits(), expected_nll.to_bits());
        for k in 0..eta.len() {
            assert!(
                (gradient[p + r + k] - expected_gradient[k]).abs() < 1e-9,
                "eta gradient[{k}] mismatch: {} vs {}",
                gradient[p + r + k],
                expected_gradient[k]
            );
            for l in 0..eta.len() {
                assert!(
                    (hessian[p + r + k][p + r + l] - expected_hessian[k][l]).abs() < 1e-9,
                    "eta-eta hessian[{k}][{l}] mismatch: {} vs {}",
                    hessian[p + r + k][p + r + l],
                    expected_hessian[k][l]
                );
            }
        }
    }

    #[test]
    fn joint_gradient_hessian_matches_finite_difference_oracle() {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.5, None, EventKind::Observation { value: 6.5 }),
            record(2, 1.0, None, EventKind::left_censored(3.8)),
            record(3, 2.0, None, EventKind::Observation { value: 3.2 }),
            record(4, 4.0, None, EventKind::Observation { value: 1.6 }),
        ];
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);
        let eta = [0.08, -0.05];
        let p = plan.fixed_parameter_ids.len();
        let r = plan.residual_parameter_count();
        let q = eta.len();

        let (_, gradient, hessian) = conditional_nll_joint_gradient_hessian(
            &plan,
            &population.subjects[0],
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        let mut x0 = plan.fixed_log_coordinates();
        x0.extend_from_slice(&plan.residual_log_coordinates());
        x0.extend_from_slice(&eta);

        let objective = |x: &[f64]| -> std::result::Result<f64, String> {
            let (fixed_log, rest) = x.split_at(p);
            let (residual_log, eta) = rest.split_at(r);
            let perturbed = plan
                .with_fixed_log_coordinates(fixed_log)
                .and_then(|updated| updated.with_residual_log_coordinates(residual_log))
                .map_err(|e| e.to_string())?;
            conditional_nll(
                &perturbed,
                &population.subjects[0],
                eta,
                GenericOdeSolverPolicy::default(),
            )
            .map_err(|e| e.to_string())
        };
        let (fd_gradient, fd_hessian) =
            mantra_reference::finite_difference_gradient_hessian(&x0, 1e-4, &objective).unwrap();

        for (a, b) in gradient.iter().zip(&fd_gradient) {
            assert!(
                (a - b).abs() < 1e-4 * a.abs().max(1.0),
                "gradient mismatch: {a} vs {b}"
            );
        }
        for i in 0..(p + r + q) {
            for j in 0..(p + r + q) {
                assert!(
                    (hessian[i][j] - fd_hessian[i][j]).abs() < 3e-2 * hessian[i][j].abs().max(1.0),
                    "hessian[{i}][{j}] mismatch: {} vs {}",
                    hessian[i][j],
                    fd_hessian[i][j]
                );
            }
        }
    }

    /// The IV-bolus fixture with its endpoint likelihood replaced, simulated at one prediction
    /// `many` times (one subject, `many` same-time observation rows), returning that prediction and
    /// the simulated observations.
    fn simulated_at_one_prediction(
        likelihood: mantra_model::ObservationLikelihood,
        dose: f64,
        many: usize,
    ) -> (f64, Vec<f64>) {
        let mut package = model_package(AdministrationRoute::IvBolus);
        package.scientific_model.endpoints[0].likelihood = likelihood;
        let plan = package.compile().unwrap();
        let mut records = vec![record(0, 0.0, None, EventKind::BolusDose { amount: dose })];
        for row in 1..=many {
            records.push(record(
                row,
                0.5,
                None,
                EventKind::Observation { value: 1.0 },
            ));
        }
        let population = compile_events(&records).unwrap();
        let config = SimulationConfig {
            grid_rows: Default::default(),
            seed: 7,
            replicates: 1,
            with_random_effects: false,
            with_residual_noise: true,
            run_id: None,
            capture_failures: false,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
        };
        let simulated =
            simulate_subject_stochastic(&plan, &population.subjects[0], 0, &config).unwrap();
        let prediction = simulated[0].prediction;
        (
            prediction,
            simulated
                .iter()
                .filter_map(|r| r.simulated_observation)
                .collect(),
        )
    }

    #[test]
    fn simulation_dispatches_on_the_likelihood_family_with_exact_moments() {
        use mantra_model::ObservationLikelihood;
        let stats = |draws: &[f64]| {
            let n = draws.len() as f64;
            let mean = draws.iter().sum::<f64>() / n;
            let variance = draws.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
            (mean, variance)
        };
        // Skewness separates the exact samplers from the rounded-Gaussian ones they replaced,
        // which match the mean and variance but have skewness ~0. Standard error ~ sqrt(6/n).
        let skewness = |draws: &[f64]| {
            let n = draws.len() as f64;
            let (mean, variance) = stats(draws);
            draws.iter().map(|x| (x - mean).powi(3)).sum::<f64>() / n / math::powf(variance, 1.5)
        };
        // Poisson above the old rounded-Gaussian cutoff (30): variance equals the mean and every
        // draw is a nonnegative integer.
        let (lambda, draws) =
            simulated_at_one_prediction(ObservationLikelihood::Poisson, 2000.0, 60_000);
        assert!(
            lambda > 30.0,
            "test needs the large-mean branch, got {lambda}"
        );
        assert!(draws.iter().all(|d| *d >= 0.0 && d.fract() == 0.0));
        let (mean, variance) = stats(&draws);
        let se_mean = (lambda / draws.len() as f64).sqrt();
        assert!(
            (mean - lambda).abs() < 5.0 * se_mean,
            "mean {mean} vs {lambda}"
        );
        assert!(
            (variance / lambda - 1.0).abs() < 0.03,
            "variance {variance} vs {lambda}"
        );
        let se_skew = (6.0 / draws.len() as f64).sqrt();
        assert!(
            (skewness(&draws) - 1.0 / lambda.sqrt()).abs() < 5.0 * se_skew,
            "Poisson skewness {} vs {}",
            skewness(&draws),
            1.0 / lambda.sqrt()
        );

        // Negative binomial: variance mu + alpha mu^2 (the fixture's residual parameter is alpha).
        let alpha_id = model(AdministrationRoute::IvBolus).residual_parameter_ids()[0].clone();
        let alpha = model(AdministrationRoute::IvBolus).residual_parameter_values()[0].1;
        let (mu, draws) = simulated_at_one_prediction(
            ObservationLikelihood::NegativeBinomial { alpha: alpha_id },
            2000.0,
            60_000,
        );
        assert!(draws.iter().all(|d| *d >= 0.0 && d.fract() == 0.0));
        let (mean, variance) = stats(&draws);
        let expected_variance = mu + alpha * mu * mu;
        assert!((mean - mu).abs() < 5.0 * (expected_variance / draws.len() as f64).sqrt());
        assert!(
            (variance / expected_variance - 1.0).abs() < 0.06,
            "NB variance {variance} vs {expected_variance}"
        );
        let expected_skew = (1.0 + 2.0 * alpha * mu) / (mu * (1.0 + alpha * mu)).sqrt();
        assert!(
            (skewness(&draws) - expected_skew).abs() < 5.0 * se_skew,
            "NB skewness {} vs {expected_skew}",
            skewness(&draws)
        );
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn conditional_nll_joint_higher_order_derivatives_data_term_matches_joint_gradient_hessian_after_removing_eta_prior(
    ) {
        // The eta-prior term is exactly quadratic in eta (Omega^-1 coefficients), so it
        // contributes nothing beyond order 2 — `conditional_nll_joint_higher_order_derivatives`
        // therefore omits it entirely (see that function's own doc comment) and its value/d1/d2
        // must equal `conditional_nll_joint_gradient_hessian`'s result *minus* the eta-prior's own
        // value/gradient/Hessian, added back in here from first principles (not reusing any of
        // this crate's own eta-prior helpers beyond `eta_prior_nll` for the value) as an
        // independent check.
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.5, None, EventKind::Observation { value: 6.5 }),
            record(2, 1.0, None, EventKind::left_censored(3.8)),
            record(3, 2.0, None, EventKind::Observation { value: 3.2 }),
        ];
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);
        let eta = [0.08, -0.05];
        let p = plan.fixed_parameter_ids.len();
        let r = plan.residual_parameter_count();
        let q = eta.len();
        let n = p + r + q;

        let (nll, gradient, hessian) = conditional_nll_joint_gradient_hessian(
            &plan,
            &population.subjects[0],
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let higher = conditional_nll_joint_higher_order_derivatives(
            &plan,
            &population.subjects[0],
            &eta,
            GradingPolicy::Dense,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        let eta_prior_value = eta_prior_nll_held(&eta, &plan.omega, &BTreeSet::new()).unwrap();
        let omega_lower = cholesky(&plan.omega).unwrap();
        let omega_inv_eta = solve_cholesky(&omega_lower, &eta).unwrap();
        let mut omega_inverse_matrix = vec![vec![0.0; q]; q];
        for a in 0..q {
            let mut basis = vec![0.0; q];
            basis[a] = 1.0;
            let column = solve_cholesky(&omega_lower, &basis).unwrap();
            for (b, value) in column.into_iter().enumerate() {
                omega_inverse_matrix[b][a] = value;
            }
        }

        assert!(
            (higher.value - (nll - eta_prior_value)).abs() < 1e-9,
            "value mismatch: higher={}, data-only expected={}",
            higher.value,
            nll - eta_prior_value
        );
        for i in 0..n {
            let mut expected = gradient[i];
            if i >= p + r {
                expected -= omega_inv_eta[i - p - r];
            }
            assert!(
                (higher.d1[i] - expected).abs() < 1e-9,
                "d1[{i}]={}, expected={expected}",
                higher.d1[i]
            );
            for j in 0..n {
                let mut expected = hessian[i][j];
                if i >= p + r && j >= p + r {
                    expected -= omega_inverse_matrix[i - p - r][j - p - r];
                }
                assert!(
                    (higher.d2[i][j] - expected).abs() < 1e-8,
                    "d2[{i}][{j}]={}, expected={expected}",
                    higher.d2[i][j]
                );
            }
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn conditional_nll_joint_higher_order_derivatives_third_derivative_matches_finite_differences()
    {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.5, None, EventKind::Observation { value: 6.5 }),
            record(2, 1.0, None, EventKind::left_censored(3.8)),
            record(3, 2.0, None, EventKind::Observation { value: 3.2 }),
        ];
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);
        let eta = [0.08, -0.05];
        let p = plan.fixed_parameter_ids.len();
        let r = plan.residual_parameter_count();
        let q = eta.len();
        let n = p + r + q;

        let mut x0 = plan.fixed_log_coordinates();
        x0.extend_from_slice(&plan.residual_log_coordinates());
        x0.extend_from_slice(&eta);

        // Data-term-only objective (`conditional_nll` minus the eta-prior), matching what
        // `conditional_nll_joint_higher_order_derivatives` actually differentiates.
        let value_at = |x: &[f64]| -> f64 {
            let (fixed_log, rest) = x.split_at(p);
            let (residual_log, eta) = rest.split_at(r);
            let perturbed = plan
                .with_fixed_log_coordinates(fixed_log)
                .unwrap()
                .with_residual_log_coordinates(residual_log)
                .unwrap();
            let nll = conditional_nll(
                &perturbed,
                &population.subjects[0],
                eta,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
            let eta_prior = eta_prior_nll_held(eta, &perturbed.omega, &BTreeSet::new()).unwrap();
            nll - eta_prior
        };

        let higher = conditional_nll_joint_higher_order_derivatives(
            &plan,
            &population.subjects[0],
            &eta,
            GradingPolicy::Dense,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        let h = 3e-3;
        let third_fd = |i: usize, j: usize, k: usize| -> f64 {
            let mut total = 0.0;
            for si in [-1.0, 1.0] {
                for sj in [-1.0, 1.0] {
                    for sk in [-1.0, 1.0] {
                        let mut x = x0.clone();
                        x[i] += si * h;
                        x[j] += sj * h;
                        x[k] += sk * h;
                        total += si * sj * sk * value_at(&x);
                    }
                }
            }
            total / (8.0 * h * h * h)
        };
        for &(i, j, k) in &[
            (0, 0, 0),
            (p + r, p + r, p + r),
            (0, p + r, p + r),
            (p, p, p),
            (0, p, p + r),
        ] {
            if i >= n || j >= n || k >= n {
                continue;
            }
            let fd = third_fd(i, j, k);
            assert!(
                (higher.d3[[i, j, k]] - fd).abs() < 5e-2 * fd.abs().max(1.0),
                "d3[{i}][{j}][{k}]={}, fd={fd}",
                higher.d3[[i, j, k]]
            );
        }
    }

    /// Issue #81 axis 3 phase 4b: `conditional_nll_joint_higher_order_derivatives`'s third-order
    /// tensor now reflects a Subject-level residual-effect binding's `sigma_eff = sigma_base *
    /// exp(effect)` composition — checked directly against finite differences at every mixed
    /// partial touching the bound `eta`/residual positions on `residual_fixture()`'s dual-purpose
    /// binding (`SIGMA_PROP` bound to the *structural* `ETA_CL`), which exercises the cross term
    /// between the through-`pred` chain and the direct-effect chain at third order. A wrong
    /// implementation that omits the phase-4b insertion entirely would reduce every one of these
    /// entries to the pre-4b (zero-cross-derivative) value, which is wrong whenever `effect != 0`.
    #[test]
    fn conditional_nll_joint_higher_order_derivatives_matches_finite_differences_with_a_subject_level_binding(
    ) {
        let (model, population) = residual_fixture();
        let subject = &population.subjects[0];
        let eta = [0.15, -0.1, 0.05];
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_count();
        let q = eta.len();
        let n = p + r + q;

        let mut x0 = model.fixed_log_coordinates();
        x0.extend_from_slice(&model.residual_log_coordinates());
        x0.extend_from_slice(&eta);

        let value_at = |x: &[f64]| -> f64 {
            let (fixed_log, rest) = x.split_at(p);
            let (residual_log, eta) = rest.split_at(r);
            let perturbed = model
                .with_fixed_log_coordinates(fixed_log)
                .unwrap()
                .with_residual_log_coordinates(residual_log)
                .unwrap();
            let nll = conditional_nll(&perturbed, subject, eta, GenericOdeSolverPolicy::default())
                .unwrap();
            let eta_prior = eta_prior_nll_held(eta, &perturbed.omega, &BTreeSet::new()).unwrap();
            nll - eta_prior
        };

        let higher = conditional_nll_joint_higher_order_derivatives(
            &model,
            subject,
            &eta,
            GradingPolicy::Dense,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        let h = 3e-3;
        let third_fd = |i: usize, j: usize, k: usize| -> f64 {
            let mut total = 0.0;
            for si in [-1.0, 1.0] {
                for sj in [-1.0, 1.0] {
                    for sk in [-1.0, 1.0] {
                        let mut x = x0.clone();
                        x[i] += si * h;
                        x[j] += sj * h;
                        x[k] += sk * h;
                        total += si * sj * sk * value_at(&x);
                    }
                }
            }
            total / (8.0 * h * h * h)
        };

        let binding = &model.residual_effect_bindings[0];
        let a = model.endpoints[binding.endpoint].residual_range.start + binding.scale_index;
        let effect_pos = p + r + binding.effect_index;
        let residual_pos = p + a;

        for &(i, j, k) in &[
            (effect_pos, effect_pos, effect_pos),
            (effect_pos, effect_pos, residual_pos),
            (effect_pos, residual_pos, residual_pos),
            (0, effect_pos, residual_pos),
            (p, effect_pos, effect_pos),
        ] {
            if i >= n || j >= n || k >= n {
                continue;
            }
            let fd = third_fd(i, j, k);
            assert!(
                (higher.d3[[i, j, k]] - fd).abs() < 5e-2 * fd.abs().max(1.0),
                "d3[{i}][{j}][{k}]={}, fd={fd}",
                higher.d3[[i, j, k]]
            );
        }
        // The direct effect-effect-effect self term must actually be nonzero here, so this test
        // discriminates from a wrong implementation that silently drops it.
        assert!(
            higher.d3[[effect_pos, effect_pos, effect_pos]].abs() > 1e-3,
            "d3[effect][effect][effect] is unexpectedly near zero: {}",
            higher.d3[[effect_pos, effect_pos, effect_pos]]
        );
    }

    #[test]
    fn conditional_nll_joint_hessian_vector_jet_direction_column_matches_dense_jet_contraction() {
        // Issue #129 research question 3: every mixed partial along the trailing direction
        // column `t` must equal the contraction of the *same* mixed partial of the ordinary
        // (undirected, `GradingPolicy::Dense`) joint jet against `fixed_residual_direction` — the
        // single-scalar chain rule `conditional_nll_joint_hessian_vector_jet`'s own doc comment
        // states. Checked against `conditional_nll_joint_higher_order_derivatives` directly
        // (exact vs. exact), on the analytical `OneCompartmentLinear` kernel this fixture compiles
        // to (`p = 2`, `r = 1`, `q = 1`).
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.5, None, EventKind::Observation { value: 6.5 }),
            record(2, 1.0, None, EventKind::left_censored(3.8)),
            record(3, 2.0, None, EventKind::Observation { value: 3.2 }),
        ];
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);
        let eta = [0.08, -0.05];
        let p = plan.fixed_parameter_ids.len();
        let r = plan.residual_parameter_count();
        let q = eta.len();
        let n = p + r + q;
        let direction: Vec<f64> = (0..(p + r)).map(|i| 0.4 - 0.35 * i as f64).collect();

        let dense = conditional_nll_joint_higher_order_derivatives(
            &plan,
            &population.subjects[0],
            &eta,
            GradingPolicy::Dense,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let hvp_jet = conditional_nll_joint_hessian_vector_jet(
            &plan,
            &population.subjects[0],
            &eta,
            &direction,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(hvp_jet.dimension(), n + 1);
        let t = n;

        let d1_dt: f64 = (0..(p + r)).map(|j| direction[j] * dense.d1[j]).sum();
        assert!(
            (hvp_jet.d1[t] - d1_dt).abs() < 1e-9 * d1_dt.abs().max(1.0),
            "d1[t]={} vs contraction {d1_dt}",
            hvp_jet.d1[t]
        );
        for i in 0..n {
            let d2_dt: f64 = (0..(p + r)).map(|j| direction[j] * dense.d2[i][j]).sum();
            assert!(
                (hvp_jet.d2[i][t] - d2_dt).abs() < 1e-9 * d2_dt.abs().max(1.0),
                "d2[{i}][t]={} vs contraction {d2_dt}",
                hvp_jet.d2[i][t]
            );
        }
        // `d3[[i, j, t]]` is retained under `HessianVector` grading only when `(i, j)` itself has
        // at most 1 theta-typed (fixed/residual) index — `t` is eta-typed and never raises the
        // count. Restricted to the (eta, eta) and (theta, eta) slots this jet actually keeps.
        for i in p + r..n {
            for j in p + r..n {
                let d3_dt: f64 = (0..(p + r))
                    .map(|k| direction[k] * dense.d3[[i, j, k]])
                    .sum();
                assert!(
                    (hvp_jet.d3[[i, j, t]] - d3_dt).abs() < 1e-9 * d3_dt.abs().max(1.0),
                    "d3[{i}][{j}][t]={} vs contraction {d3_dt}",
                    hvp_jet.d3[[i, j, t]]
                );
            }
        }
        for i in 0..(p + r) {
            for j in p + r..n {
                let d3_dt: f64 = (0..(p + r))
                    .map(|k| direction[k] * dense.d3[[i, j, k]])
                    .sum();
                assert!(
                    (hvp_jet.d3[[i, j, t]] - d3_dt).abs() < 1e-9 * d3_dt.abs().max(1.0),
                    "d3[{i}][{j}][t]={} vs contraction {d3_dt}",
                    hvp_jet.d3[[i, j, t]]
                );
            }
        }
        // `d4[[eta, eta, theta_c, t]]` — exactly the slot the HVP operator's log-determinant
        // trace-derivative term reads.
        for i in p + r..n {
            for j in p + r..n {
                for k in 0..(p + r) {
                    let d4_dt: f64 = (0..(p + r))
                        .map(|l| direction[l] * dense.d4[[i, j, k, l]])
                        .sum();
                    assert!(
                        (hvp_jet.d4[[i, j, k, t]] - d4_dt).abs() < 1e-9 * d4_dt.abs().max(1.0),
                        "d4[{i}][{j}][{k}][t]={} vs contraction {d4_dt}",
                        hvp_jet.d4[[i, j, k, t]]
                    );
                }
            }
        }
    }

    /// Issue #81 axis 3 phase 4b: `conditional_nll_joint_hessian_vector_jet`'s own binding patch
    /// stays self-consistent with the dense jet's (already FD-verified, see
    /// `conditional_nll_joint_higher_order_derivatives_matches_finite_differences_with_a_subject_
    /// level_binding`) contraction property, on `residual_fixture()`'s Subject-level binding — the
    /// same check `conditional_nll_joint_hessian_vector_jet_direction_column_matches_dense_jet_
    /// contraction` runs for the no-binding case, restricted to the `d1`/`d2` slots this jet
    /// retains under `GradingPolicy::HessianVector` (a single Subject-level binding never raises a
    /// slot's theta-degree above 1, so `d1`/`d2` are unaffected by that cap either way).
    #[test]
    fn conditional_nll_joint_hessian_vector_jet_direction_column_matches_dense_jet_contraction_with_a_subject_level_binding(
    ) {
        let (model, population) = residual_fixture();
        let subject = &population.subjects[0];
        let eta = [0.15, -0.1, 0.05];
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_count();
        let q = eta.len();
        let n = p + r + q;
        let direction: Vec<f64> = (0..(p + r)).map(|i| 0.4 - 0.35 * i as f64).collect();

        let dense = conditional_nll_joint_higher_order_derivatives(
            &model,
            subject,
            &eta,
            GradingPolicy::Dense,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let hvp_jet = conditional_nll_joint_hessian_vector_jet(
            &model,
            subject,
            &eta,
            &direction,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(hvp_jet.dimension(), n + 1);
        let t = n;

        let d1_dt: f64 = (0..(p + r)).map(|j| direction[j] * dense.d1[j]).sum();
        assert!(
            (hvp_jet.d1[t] - d1_dt).abs() < 1e-8 * d1_dt.abs().max(1.0),
            "d1[t]={} vs contraction {d1_dt}",
            hvp_jet.d1[t]
        );
        for i in 0..n {
            let d2_dt: f64 = (0..(p + r)).map(|j| direction[j] * dense.d2[i][j]).sum();
            assert!(
                (hvp_jet.d2[i][t] - d2_dt).abs() < 1e-8 * d2_dt.abs().max(1.0),
                "d2[{i}][t]={} vs contraction {d2_dt}",
                hvp_jet.d2[i][t]
            );
        }
        // The binding's own residual coordinate crossed with its bound eta must actually be
        // nonzero here, so this test discriminates from a wrong (or missing) implementation.
        let binding = &model.residual_effect_bindings[0];
        let effect_pos = p + r + binding.effect_index;
        assert!(
            dense.d2[p][effect_pos].abs() > 1e-2,
            "dense d2[residual][effect] is unexpectedly near zero: {}",
            dense.d2[p][effect_pos]
        );
    }

    #[test]
    fn eta_prior_omega_natural_derivatives_matches_finite_differences() {
        let omega = vec![vec![0.09, 0.02], vec![0.02, 0.16]];
        let eta = [0.15_f64, -0.08];
        let (gradient, cross) = eta_prior_omega_natural_derivatives(&eta, &omega).unwrap();

        let mut rows = Vec::new();
        for a in 0..eta.len() {
            for b in 0..=a {
                rows.push((a, b));
            }
        }
        assert_eq!(rows.len(), gradient.len());

        let perturb = |a: usize, b: usize, delta: f64| -> Vec<Vec<f64>> {
            let mut m = omega.clone();
            m[a][b] += delta;
            if a != b {
                m[b][a] += delta;
            }
            m
        };
        let h = 1e-5;
        for (row, &(a, b)) in rows.iter().enumerate() {
            let plus = eta_prior_nll_held(&eta, &perturb(a, b, h), &BTreeSet::new()).unwrap();
            let minus = eta_prior_nll_held(&eta, &perturb(a, b, -h), &BTreeSet::new()).unwrap();
            let fd = (plus - minus) / (2.0 * h);
            assert!(
                (gradient[row] - fd).abs() < 1e-4 * fd.abs().max(1.0),
                "row {row} ({a},{b}): analytic={}, fd={fd}",
                gradient[row]
            );
            for k in 0..eta.len() {
                let f = |eta_k: f64, delta: f64| -> f64 {
                    let mut perturbed_eta = eta;
                    perturbed_eta[k] = eta_k;
                    eta_prior_nll_held(&perturbed_eta, &perturb(a, b, delta), &BTreeSet::new())
                        .unwrap()
                };
                let mixed = (f(eta[k] + h, h) - f(eta[k] + h, -h) - f(eta[k] - h, h)
                    + f(eta[k] - h, -h))
                    / (4.0 * h * h);
                assert!(
                    (cross[row][k] - mixed).abs() < 5e-2 * mixed.abs().max(1.0),
                    "row {row} ({a},{b}) k={k}: analytic={}, fd={mixed}",
                    cross[row][k]
                );
            }
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn eta_prior_omega_natural_hessian_is_symmetric_and_matches_finite_differences() {
        // 3x3 (not 2x2) so the FD oracle exercises a genuine off-diagonal/off-diagonal pair
        // (rows (1,0) and (2,1)), not just diagonal/off-diagonal combinations.
        let omega = vec![
            vec![0.09, 0.015, -0.01],
            vec![0.015, 0.16, 0.02],
            vec![-0.01, 0.02, 0.25],
        ];
        let eta = [0.15_f64, -0.08, 0.05];
        let hessian = eta_prior_omega_natural_hessian(&eta, &omega).unwrap();

        let mut rows = Vec::new();
        for a in 0..eta.len() {
            for b in 0..=a {
                rows.push((a, b));
            }
        }
        let n = rows.len();
        assert_eq!(hessian.len(), n);

        for c in 0..n {
            for e in 0..n {
                assert!(
                    (hessian[c][e] - hessian[e][c]).abs() < 1e-9,
                    "hessian[{c}][{e}]={} != hessian[{e}][{c}]={}",
                    hessian[c][e],
                    hessian[e][c]
                );
            }
        }

        let perturb = |a: usize, b: usize, delta: f64| -> Vec<Vec<f64>> {
            let mut m = omega.clone();
            m[a][b] += delta;
            if a != b {
                m[b][a] += delta;
            }
            m
        };
        let h = 1e-4;
        for (row_c, &(a, b)) in rows.iter().enumerate() {
            for (row_e, &(c, d)) in rows.iter().enumerate() {
                let f = |delta_ab: f64, delta_cd: f64| -> f64 {
                    let mut m = perturb(a, b, delta_ab);
                    m[c][d] += delta_cd;
                    if c != d {
                        m[d][c] += delta_cd;
                    }
                    eta_prior_nll_held(&eta, &m, &BTreeSet::new()).unwrap()
                };
                let fd = if row_c == row_e {
                    (f(h, 0.0) - 2.0 * f(0.0, 0.0) + f(-h, 0.0)) / (h * h)
                } else {
                    (f(h, h) - f(h, -h) - f(-h, h) + f(-h, -h)) / (4.0 * h * h)
                };
                assert!(
                    (hessian[row_c][row_e] - fd).abs() < 5e-2 * fd.abs().max(1.0),
                    "({a},{b}) x ({c},{d}): analytic={}, fd={fd}",
                    hessian[row_c][row_e]
                );
            }
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn omega_inverse_natural_derivatives_matches_finite_differences() {
        let omega = vec![
            vec![0.09, 0.015, -0.01],
            vec![0.015, 0.16, 0.02],
            vec![-0.01, 0.02, 0.25],
        ];
        let d = omega.len();
        let derivatives = omega_inverse_natural_derivatives(&omega).unwrap();

        let mut rows = Vec::new();
        for a in 0..d {
            for b in 0..=a {
                rows.push((a, b));
            }
        }
        assert_eq!(rows.len(), derivatives.len());

        let perturb = |a: usize, b: usize, delta: f64| -> Vec<Vec<f64>> {
            let mut m = omega.clone();
            m[a][b] += delta;
            if a != b {
                m[b][a] += delta;
            }
            m
        };
        let h = 1e-5;
        for (row, &(a, b)) in rows.iter().enumerate() {
            let plus = omega_inverse(&perturb(a, b, h)).unwrap();
            let minus = omega_inverse(&perturb(a, b, -h)).unwrap();
            for k in 0..d {
                for l in 0..d {
                    let fd = (plus[k][l] - minus[k][l]) / (2.0 * h);
                    assert!(
                        (derivatives[row][k][l] - fd).abs() < 1e-4 * fd.abs().max(1.0),
                        "row {row} ({a},{b}) entry ({k},{l}): analytic={}, fd={fd}",
                        derivatives[row][k][l]
                    );
                }
            }
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn omega_inverse_natural_second_derivatives_is_symmetric_and_matches_finite_differences() {
        let omega = vec![
            vec![0.09, 0.015, -0.01],
            vec![0.015, 0.16, 0.02],
            vec![-0.01, 0.02, 0.25],
        ];
        let d = omega.len();
        let second = omega_inverse_natural_second_derivatives(&omega).unwrap();

        let mut rows = Vec::new();
        for a in 0..d {
            for b in 0..=a {
                rows.push((a, b));
            }
        }
        let n_rows = rows.len();
        assert_eq!(second.len(), n_rows);

        // Clairaut symmetry: swapping the two natural-scale directions must not change the
        // result (a strong independent check on the derivation itself).
        for row_c in 0..n_rows {
            for row_e in 0..n_rows {
                for k in 0..d {
                    for l in 0..d {
                        assert!(
                            (second[row_c][row_e][k][l] - second[row_e][row_c][k][l]).abs() < 1e-9,
                            "({row_c},{row_e}) entry ({k},{l}) asymmetric"
                        );
                    }
                }
            }
        }

        let perturb = |a: usize, b: usize, delta: f64| -> Vec<Vec<f64>> {
            let mut m = omega.clone();
            m[a][b] += delta;
            if a != b {
                m[b][a] += delta;
            }
            m
        };
        let h = 1e-4;
        for (row_c, &(a, b)) in rows.iter().enumerate() {
            for (row_e, &(c, e)) in rows.iter().enumerate() {
                let f = |delta_ab: f64, delta_ce: f64| -> Vec<Vec<f64>> {
                    let mut m = perturb(a, b, delta_ab);
                    m[c][e] += delta_ce;
                    if c != e {
                        m[e][c] += delta_ce;
                    }
                    omega_inverse(&m).unwrap()
                };
                for k in 0..d {
                    for l in 0..d {
                        let fd = if row_c == row_e {
                            let plus = f(h, 0.0)[k][l];
                            let zero = f(0.0, 0.0)[k][l];
                            let minus = f(-h, 0.0)[k][l];
                            (plus - 2.0 * zero + minus) / (h * h)
                        } else {
                            let pp = f(h, h)[k][l];
                            let pm = f(h, -h)[k][l];
                            let mp = f(-h, h)[k][l];
                            let mm = f(-h, -h)[k][l];
                            (pp - pm - mp + mm) / (4.0 * h * h)
                        };
                        assert!(
                            (second[row_c][row_e][k][l] - fd).abs() < 5e-2 * fd.abs().max(1.0),
                            "({a},{b}) x ({c},{e}) entry ({k},{l}): analytic={}, fd={fd}",
                            second[row_c][row_e][k][l]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn evaluate_population_short_circuits_by_default_on_adversarial_subject() {
        let mut plan = model(AdministrationRoute::ExtravascularFirstOrder);
        plan.endpoints[0].residual = ResidualError::LogNormal { sigma_log: 0.1 };

        let records = vec![
            record_for_subject(
                "s1",
                0,
                0.0,
                None,
                EventKind::ExtravascularDose { amount: 100.0 },
            ),
            record_for_subject("s1", 1, 1.0, None, EventKind::Observation { value: 2.0 }),
            record_for_subject(
                "s2",
                2,
                0.0,
                Some(1),
                EventKind::ExtravascularDose { amount: 100.0 },
            ),
            record_for_subject("s2", 3, 0.0, Some(2), EventKind::Observation { value: 2.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let policy = RuntimePolicy::default(); // capture_subject_failures is false by default

        let err = evaluate_population(&plan, &population, &policy).unwrap_err();
        match err {
            MantraError::Numerical(msg) => {
                assert!(msg.contains("subject s2 failed"));
                assert!(msg.contains("capture_subject_failures"));
                assert!(msg.contains("--capture-failures"));
                assert!(msg
                    .contains("note: opting in does not fix the error, it accepts and reports it"));
            }
            other => panic!("expected MantraError::Numerical, got {other:?}"),
        }
    }

    #[test]
    fn evaluate_population_captures_subject_failures_when_opted_in() {
        let mut plan = model(AdministrationRoute::ExtravascularFirstOrder);
        plan.endpoints[0].residual = ResidualError::LogNormal { sigma_log: 0.1 };

        let records = vec![
            // Subject 1: valid
            record_for_subject(
                "s1",
                0,
                0.0,
                None,
                EventKind::ExtravascularDose { amount: 100.0 },
            ),
            record_for_subject("s1", 1, 1.0, None, EventKind::Observation { value: 2.0 }),
            // Subject 2: adversarial (observation at t=0 has oral prediction 0.0)
            record_for_subject(
                "s2",
                2,
                0.0,
                Some(1),
                EventKind::ExtravascularDose { amount: 100.0 },
            ),
            record_for_subject("s2", 3, 0.0, Some(2), EventKind::Observation { value: 2.0 }),
            // Subject 3: valid
            record_for_subject(
                "s3",
                4,
                0.0,
                None,
                EventKind::ExtravascularDose { amount: 100.0 },
            ),
            record_for_subject("s3", 5, 1.0, None, EventKind::Observation { value: 2.5 }),
        ];
        let population = compile_events(&records).unwrap();
        let policy = RuntimePolicy {
            capture_subject_failures: true,
            ..Default::default()
        };

        let eval = evaluate_population(&plan, &population, &policy).unwrap();
        assert_eq!(eval.status, PopulationStatus::PartialSuccess);
        assert!(eval.objective.is_some());
        assert!(eval.objective_value().is_ok());
        assert_eq!(eval.total_subjects, 3);
        assert_eq!(eval.evaluated_subjects, 2);
        assert_eq!(eval.failed_subjects, 1);
        assert_eq!(eval.subjects.len(), 2);
        assert_eq!(eval.failures.len(), 1);
        assert_eq!(eval.failures[0].subject.0, "s2");
        assert_eq!(
            eval.failures[0].stage,
            EvaluationStage::ConditionalModeSearch
        );
        assert_eq!(
            eval.failures[0].error_kind,
            SubjectErrorKind::PredictionFailed
        );
        assert!(eval.failures[0].message.contains("lognormal"));
        assert!(eval.population_failure.is_none());
        assert!(eval.is_success());
        assert!(!eval.is_failed());
    }

    /// Issue #264: without `capture_subject_failures`, a trial that fails in several subjects must
    /// name the same subject whatever the thread count or scheduling — the first failing subject in
    /// the engine's canonical (sorted-by-id) order, not whichever worker reported first.
    #[test]
    fn evaluate_population_failure_names_first_failing_subject_regardless_of_threads() {
        let mut plan = model(AdministrationRoute::ExtravascularFirstOrder);
        plan.endpoints[0].residual = ResidualError::LogNormal { sigma_log: 0.1 };

        // "s03".."s14" fail (an observation at the dose time under a log-normal error); the
        // interleaved healthy subjects keep workers busy so the failures finish out of order.
        let failing = [3, 4, 6, 8, 9, 11, 12, 14];
        let mut records = Vec::new();
        let mut row = 0;
        for id in 1..=16 {
            let s = format!("s{id:02}");
            let (obs_time, obs_order) = if failing.contains(&id) {
                (0.0, Some(2))
            } else {
                (4.0, None)
            };
            records.push(record_for_subject(
                &s,
                row,
                0.0,
                Some(1),
                EventKind::ExtravascularDose { amount: 100.0 },
            ));
            records.push(record_for_subject(
                &s,
                row + 1,
                obs_time,
                obs_order,
                EventKind::Observation { value: 2.0 },
            ));
            row += 2;
        }
        let population = compile_events(&records).unwrap();

        let mut messages = std::collections::BTreeSet::new();
        for threads in [1, 2, 4, 8] {
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            };
            for _ in 0..10 {
                let error = evaluate_population(&plan, &population, &policy).unwrap_err();
                messages.insert(error.to_string());
            }
        }
        assert_eq!(
            messages.len(),
            1,
            "the named failing subject varied across threads/runs: {messages:#?}"
        );
        let message = messages.into_iter().next().unwrap();
        assert!(
            message.contains("subject s03 failed during"),
            "expected the first failing subject in sorted order, got: {message}"
        );
    }

    #[test]
    fn evaluate_population_documents_total_failure_when_all_subjects_fail() {
        let mut plan = model(AdministrationRoute::ExtravascularFirstOrder);
        plan.endpoints[0].residual = ResidualError::LogNormal { sigma_log: 0.1 };

        let records = vec![
            // Subject 1: adversarial
            record_for_subject(
                "s1",
                0,
                0.0,
                Some(1),
                EventKind::ExtravascularDose { amount: 100.0 },
            ),
            record_for_subject("s1", 1, 0.0, Some(2), EventKind::Observation { value: 2.0 }),
            // Subject 2: adversarial
            record_for_subject(
                "s2",
                2,
                0.0,
                Some(1),
                EventKind::ExtravascularDose { amount: 100.0 },
            ),
            record_for_subject("s2", 3, 0.0, Some(2), EventKind::Observation { value: 2.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let policy = RuntimePolicy {
            capture_subject_failures: true,
            ..Default::default()
        };

        let eval = evaluate_population(&plan, &population, &policy).unwrap();
        assert_eq!(eval.status, PopulationStatus::Failed);
        assert!(eval.objective.is_none());
        assert!(eval.objective_value().is_err());
        assert_eq!(eval.total_subjects, 2);
        assert_eq!(eval.evaluated_subjects, 0);
        assert_eq!(eval.failed_subjects, 2);
        assert!(eval.subjects.is_empty());
        assert_eq!(eval.failures.len(), 2);
        assert!(eval.population_failure.is_some());
        assert!(eval
            .population_failure
            .as_ref()
            .unwrap()
            .contains("all 2 subjects in the population failed"));
        assert!(!eval.is_success());
        assert!(eval.is_failed());
    }

    /// A bolus at `t=0`, `WT_SERIES` declared `wt1` at `t=0` and changing to `wt2` at `t_break`,
    /// and an observation at every entry of `times` (straddling `t_break`) — the analytical-kernel
    /// sibling of `ode::tests::bolus_with_series_covariate_and_observations` (issue #60, Stage 2).
    fn bolus_with_series_covariate_and_observations(
        dose: f64,
        wt1: f64,
        wt2: f64,
        t_break: f64,
        times: &[f64],
    ) -> SubjectEvents {
        use mantra_data::SeriesValue;

        let mut records = vec![
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 0.0,
                order: Some(0),
                source_row: 0,
                event: EventKind::BolusDose { amount: dose },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 0.0,
                order: Some(1),
                source_row: 1,
                event: EventKind::SeriesEvent {
                    series: "WT_SERIES".into(),
                    value: Some(SeriesValue::Number(wt1)),
                    missing: None,
                },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: t_break,
                order: None,
                source_row: 2,
                event: EventKind::SeriesEvent {
                    series: "WT_SERIES".into(),
                    value: Some(SeriesValue::Number(wt2)),
                    missing: None,
                },
            },
        ];
        for (index, &t) in times.iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: t,
                order: None,
                source_row: index + 3,
                event: EventKind::Observation { value: 0.0 },
            });
        }
        // Built directly rather than through `compile_events` (which rejects any record with
        // declared values, `SeriesEvent` included, without a full `EventDeclarations`) — the
        // records above are already in compiled (time, order, source_row) order.
        SubjectEvents {
            subject: SubjectId("s1".into()),
            events: records,
        }
    }

    /// Closed-form piecewise **concentration** (central amount divided by `v`, matching the test
    /// models' `PredictionSource::CentralConcentration` endpoint) for
    /// `bolus_with_series_covariate_and_observations`'s system: `dCentral/dt = -(CL*(WT_i/70)/V) *
    /// Central`, `WT_i` the covariate value in force at `t` (issue #60, Stage 2) — the same
    /// piecewise-decay math as `ode::tests::series_covariate_closed_form` (which returns the raw
    /// amount, since its model predicts `PredictionSource::Compartment`, not concentration).
    fn series_covariate_closed_form(
        dose: f64,
        cl: f64,
        v: f64,
        wt1: f64,
        wt2: f64,
        t_break: f64,
        t: f64,
    ) -> f64 {
        let k1 = cl * (wt1 / 70.0) / v;
        let amount = if t <= t_break {
            dose * math::exp(-k1 * t)
        } else {
            let k2 = cl * (wt2 / 70.0) / v;
            let y_break = dose * math::exp(-k1 * t_break);
            y_break * math::exp(-k2 * (t - t_break))
        };
        amount / v
    }

    /// `CL_i = CL * covariate(WT) / 70 * exp(eta_CL)`, `V_i = V`, a `one_compartment_linear`
    /// component (issue #60, Stage 2): `WT` is declared series-backed in the returned plan, so a
    /// subject whose `WT_SERIES` changes mid-timeline exercises
    /// `crate::simulate_subject_forward`'s new per-segment breakpoint handling.
    fn one_compartment_linear_series_covariate_model(cl: f64, v: f64) -> ExecutableModelPlan {
        use mantra_model::{
            Endpoint, Expression, IndividualParameter, ObservationLikelihood, ParameterDomain,
            ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
            ScientificModel,
        };
        use mantra_types::Unit;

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
            id: SemanticId("M_ocl_series_covariate".into()),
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
                    value: 5.0,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
                same: Vec::new(),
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
                            Expression::Divide {
                                numerator: Box::new(Expression::Covariate {
                                    id: SemanticId("WT".into()),
                                }),
                                denominator: Box::new(Expression::Constant { value: 70.0 }),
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
        let plan = model.compile().unwrap();
        plan.with_series_backed_covariates(&BTreeMap::from([(
            SemanticId("WT".into()),
            mantra_model::SeriesBackedCovariate {
                series: "WT_SERIES".into(),
                imputation: mantra_model::SeriesImputation::StepForward,
            },
        )]))
        .unwrap()
    }

    /// `one_compartment_linear_series_covariate_model`'s `mammillary_linear` sibling (issue #60,
    /// Stage 2): zero peripherals and direct IV-bolus dosing make it mathematically identical to
    /// the one-compartment system above, exercising `mammillary::simulate_subject_forward`'s own
    /// breakpoint handling (a materially different code path: `unpack`'s flat-vector reconstruction
    /// rather than a flat `(cl, v, ka)` tuple) against the same closed-form oracle.
    fn mammillary_linear_series_covariate_model(cl: f64, v: f64) -> ExecutableModelPlan {
        use mantra_model::{
            Endpoint, Expression, IndividualParameter, MammillaryDosing, ObservationLikelihood,
            ParameterDomain, ParameterRole, PeripheralCompartment, PopulationParameter,
            PredictionSource, RandomEffectBlock, ScientificModel,
        };
        use mantra_types::Unit;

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
            id: SemanticId("M_mam_series_covariate".into()),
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
                // `mammillary_linear` requires at least one peripheral or depot compartment (a
                // model with neither should use `one_compartment_linear` instead); an
                // astronomically small inter-compartmental clearance keeps this model
                // mathematically indistinguishable (to well under this test's tolerance) from the
                // pure one-compartment system `series_covariate_closed_form` is the oracle for,
                // while still exercising the genuinely different `mammillary::unpack`/
                // `simulate_subject_forward` code path.
                PopulationParameter {
                    id: SemanticId("CL2".into()),
                    value: 1e-9,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V2".into()),
                    value: 10.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 5.0,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
                same: Vec::new(),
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
                            Expression::Divide {
                                numerator: Box::new(Expression::Covariate {
                                    id: SemanticId("WT".into()),
                                }),
                                denominator: Box::new(Expression::Constant { value: 70.0 }),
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
                IndividualParameter {
                    id: SemanticId("CL2_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("CL2".into()),
                    },
                },
                IndividualParameter {
                    id: SemanticId("V2_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V2".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::MammillaryLinear {
                id: SemanticId("PK".into()),
                dosing: MammillaryDosing::Direct {
                    route: AdministrationRoute::IvBolus,
                },
                central_clearance: SemanticId("CL_i".into()),
                central_volume: SemanticId("V_i".into()),
                peripherals: vec![PeripheralCompartment {
                    clearance: SemanticId("CL2_i".into()),
                    volume: SemanticId("V2_i".into()),
                }],
                initial_state: Default::default(),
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
        let plan = model.compile().unwrap();
        plan.with_series_backed_covariates(&BTreeMap::from([(
            SemanticId("WT".into()),
            mantra_model::SeriesBackedCovariate {
                series: "WT_SERIES".into(),
                imputation: mantra_model::SeriesImputation::StepForward,
            },
        )]))
        .unwrap()
    }

    /// Fails under: the plausible wrong implementation that silently drops the `WT_SERIES` change
    /// (`SeriesEvent` records were dropped before execution prior to Stage 2) and so integrates the
    /// whole trajectory at `wt1`; also fails under an implementation that jumps the *state* at the
    /// breakpoint instead of leaving it continuous, or that never resolves the covariate at all
    /// (the compile-time-legal-but-runtime-unimplemented state this landing replaces).
    #[test]
    fn one_compartment_linear_series_backed_covariate_matches_closed_form_value_and_sensitivity() {
        let cl = 4.0;
        let v = 20.0;
        let dose = 100.0;
        let wt1 = 50.0;
        let wt2 = 100.0;
        let t_break = 1.3;
        let times = [0.5, 1.0, 1.3, 2.0, 4.0, 8.0];
        let plan = one_compartment_linear_series_covariate_model(cl, v);
        let subject = bolus_with_series_covariate_and_observations(dose, wt1, wt2, t_break, &times);
        let eta = vec![0.0];

        let predictions =
            simulate_subject(&plan, &subject, &eta, GenericOdeSolverPolicy::default())
                .expect("value-only simulation with a series-backed covariate should succeed");
        assert_eq!(predictions.len(), times.len());
        for (prediction, &t) in predictions.iter().zip(times.iter()) {
            let expected = series_covariate_closed_form(dose, cl, v, wt1, wt2, t_break, t);
            let relative_error = (prediction.prediction - expected).abs() / expected.abs();
            assert!(
                relative_error < 1e-9,
                "t={t}: got {}, expected {expected} (relative error {relative_error:.3e})",
                prediction.prediction
            );
        }

        // First-order sensitivities: finite-difference the closed form in `cl` and confirm the
        // engine's analytical `fixed_log_derivatives[0]` (d/d(log CL)) matches, at every time.
        let sensitivities = simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .expect("sensitivity simulation with a series-backed covariate should succeed");
        let h = 1e-6;
        for (sensitivity, &t) in sensitivities.iter().zip(times.iter()) {
            let base = series_covariate_closed_form(dose, cl, v, wt1, wt2, t_break, t);
            let bumped =
                series_covariate_closed_form(dose, cl * (1.0 + h), v, wt1, wt2, t_break, t);
            let expected_d_log_cl = (bumped - base) / h;
            let got = sensitivity.fixed_log_derivatives[0];
            let relative_error =
                (got - expected_d_log_cl).abs() / expected_d_log_cl.abs().max(1e-8);
            assert!(
                relative_error < 1e-4,
                "t={t}: d/d(log CL) got {got}, expected {expected_d_log_cl} (relative error {relative_error:.3e})"
            );
        }
    }

    /// Issue #60, Stage 3: `one_compartment_linear` has no continuously-varying-coefficient
    /// solution form, so its `Smooth` approximation resamples the piecewise-linear interpolation
    /// at every one of the subject's own event times, propagating each inter-event segment at the
    /// covariate value in force since the *previous* resample — a left-endpoint piecewise
    /// reconstruction of the smooth curve, reimplemented independently here as the test's own
    /// reference (not `SeriesInterpolator::value_at`, which the production code under test also
    /// calls). Fails under: an implementation that (wrongly) applies a resample retroactively to
    /// the segment leading up to it (a right-endpoint reconstruction instead), or that doesn't
    /// resample at every event at all (degenerating to the original `StepForward` oracle numbers).
    #[test]
    fn one_compartment_linear_smooth_series_covariate_matches_event_resampled_reference() {
        let cl = 4.0;
        let v = 20.0;
        let dose = 100.0;
        let wt1 = 50.0;
        let wt2 = 100.0;
        let t_break = 12.0;
        let plan = one_compartment_linear_series_covariate_model(cl, v)
            .with_series_backed_covariates(&BTreeMap::from([(
                SemanticId("WT".into()),
                mantra_model::SeriesBackedCovariate {
                    series: "WT_SERIES".into(),
                    imputation: mantra_model::SeriesImputation::Smooth {
                        curve: mantra_model::SmoothCurve::Linear,
                    },
                },
            )]))
            .unwrap();
        let times = [1.0, 3.0, 6.0, 9.0, 11.0];
        let subject = bolus_with_series_covariate_and_observations(dose, wt1, wt2, t_break, &times);
        let eta = vec![0.0];

        let predictions =
            simulate_subject(&plan, &subject, &eta, GenericOdeSolverPolicy::default())
                .expect("value-only simulation with a smooth-imputed covariate should succeed");
        assert_eq!(predictions.len(), times.len());

        let wt_at = |t: f64| -> f64 {
            if t <= 0.0 {
                return wt1;
            }
            if t >= t_break {
                return wt2;
            }
            wt1 + (wt2 - wt1) * t / t_break
        };
        // Left-endpoint piecewise reconstruction over the resample grid {0} ∪ `times` (the
        // subject's own event times, in order), matching what
        // `merged_series_breakpoints_with_smooth_resampling` actually builds.
        let mut grid = vec![0.0];
        grid.extend_from_slice(&times);
        let mut y = dose;
        let mut expected = Vec::new();
        for window in grid.windows(2) {
            let (t0, t1) = (window[0], window[1]);
            let k = cl * (wt_at(t0) / 70.0) / v;
            y *= math::exp(-k * (t1 - t0));
            // `y` tracks the central *amount*; the prediction is `CentralConcentration` = amount/V.
            expected.push(y / v);
        }

        for ((prediction, &t), &exp) in predictions.iter().zip(times.iter()).zip(expected.iter()) {
            let relative_error = (prediction.prediction - exp).abs() / exp.abs();
            assert!(
                relative_error < 1e-9,
                "t={t}: got {}, expected {exp} (relative error {relative_error:.3e})",
                prediction.prediction
            );
        }
    }

    /// `mammillary_linear` sibling of
    /// [`one_compartment_linear_series_backed_covariate_matches_closed_form_value_and_sensitivity`]
    /// (issue #60, Stage 2): same closed-form oracle, exercising `mammillary::simulate_subject_forward`'s
    /// independent breakpoint-handling code path instead of `crate::simulate_subject_forward`'s.
    #[test]
    fn mammillary_linear_series_backed_covariate_matches_closed_form_value() {
        let cl = 4.0;
        let v = 20.0;
        let dose = 100.0;
        let wt1 = 50.0;
        let wt2 = 100.0;
        let t_break = 1.3;
        let times = [0.5, 1.0, 1.3, 2.0, 4.0, 8.0];
        let plan = mammillary_linear_series_covariate_model(cl, v);
        let subject = bolus_with_series_covariate_and_observations(dose, wt1, wt2, t_break, &times);
        let eta = vec![0.0];

        let predictions =
            simulate_subject(&plan, &subject, &eta, GenericOdeSolverPolicy::default()).expect(
                "value-only mammillary simulation with a series-backed covariate should succeed",
            );
        assert_eq!(predictions.len(), times.len());
        for (prediction, &t) in predictions.iter().zip(times.iter()) {
            let expected = series_covariate_closed_form(dose, cl, v, wt1, wt2, t_break, t);
            let relative_error = (prediction.prediction - expected).abs() / expected.abs();
            // `1e-6`, not this file's usual `1e-9`: `CL2 = 1e-9` is a genuine, if utterly
            // negligible, second decay mode the pure one-compartment oracle doesn't model.
            assert!(
                relative_error < 1e-6,
                "t={t}: got {}, expected {expected} (relative error {relative_error:.3e})",
                prediction.prediction
            );
        }
    }

    /// `mammillary_linear` sibling of
    /// [`one_compartment_linear_smooth_series_covariate_matches_event_resampled_reference`] (issue
    /// #60, Stage 3): same event-resampled left-endpoint reference, exercising
    /// `mammillary::simulate_subject_forward`'s independent breakpoint-handling code path.
    #[test]
    fn mammillary_linear_smooth_series_covariate_matches_event_resampled_reference() {
        let cl = 4.0;
        let v = 20.0;
        let dose = 100.0;
        let wt1 = 50.0;
        let wt2 = 100.0;
        let t_break = 12.0;
        let plan = mammillary_linear_series_covariate_model(cl, v)
            .with_series_backed_covariates(&BTreeMap::from([(
                SemanticId("WT".into()),
                mantra_model::SeriesBackedCovariate {
                    series: "WT_SERIES".into(),
                    imputation: mantra_model::SeriesImputation::Smooth {
                        curve: mantra_model::SmoothCurve::Linear,
                    },
                },
            )]))
            .unwrap();
        let times = [1.0, 3.0, 6.0, 9.0, 11.0];
        let subject = bolus_with_series_covariate_and_observations(dose, wt1, wt2, t_break, &times);
        let eta = vec![0.0];

        let predictions =
            simulate_subject(&plan, &subject, &eta, GenericOdeSolverPolicy::default()).expect(
                "value-only mammillary simulation with a smooth-imputed covariate should succeed",
            );
        assert_eq!(predictions.len(), times.len());

        let wt_at = |t: f64| -> f64 {
            if t <= 0.0 {
                return wt1;
            }
            if t >= t_break {
                return wt2;
            }
            wt1 + (wt2 - wt1) * t / t_break
        };
        let mut grid = vec![0.0];
        grid.extend_from_slice(&times);
        let mut y = dose;
        let mut expected = Vec::new();
        for window in grid.windows(2) {
            let (t0, t1) = (window[0], window[1]);
            let k = cl * (wt_at(t0) / 70.0) / v;
            y *= math::exp(-k * (t1 - t0));
            expected.push(y / v);
        }

        for ((prediction, &t), &exp) in predictions.iter().zip(times.iter()).zip(expected.iter()) {
            let relative_error = (prediction.prediction - exp).abs() / exp.abs();
            // `1e-6`, not `1e-9`: `CL2 = 1e-9` is a genuine, if negligible, second decay mode the
            // one-compartment reference doesn't model (same tolerance choice as this file's
            // existing `StepForward` mammillary oracle test).
            assert!(
                relative_error < 1e-6,
                "t={t}: got {}, expected {exp} (relative error {relative_error:.3e})",
                prediction.prediction
            );
        }
    }

    // --- issue #175: population mixture reporting-path marginalization ---

    /// The standard oral one-compartment fixture, with `CL_i` rewritten to a `mixture_condition`
    /// picking a very different clearance per class (2.0 vs 8.0 L/h, `ETA_CL` still applied on
    /// top), and a 2-class `population_mixture` ("SLOW"/"FAST", fixed 50/50 weights) declared.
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
                    random_effect_covariance_overrides: BTreeMap::new(),
                    random_effect_covariance_cholesky_overrides: Default::default(),
                },
                MixtureClass {
                    id: SemanticId("FAST".into()),
                    random_effect_covariance_overrides: BTreeMap::new(),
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

    /// A bolus at `t=0` and one observation at `t=4` — enough for a non-degenerate conditional
    /// mode under either class.
    fn mixture_fixture_subject() -> SubjectEvents {
        SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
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
            ],
        }
    }

    /// A plan bound to a mixture class and then given a coordinate update is still bound to it
    /// (issue #17): the update recompiles the model, and the recompiled plan evaluates, to the
    /// bit, what the plan updated first and bound second evaluates (the order that always
    /// worked). Before the binding was carried whole the class was dropped and the evaluation
    /// failed on the class's unresolved equality leaf; `unbound` below is that state, kept as
    /// the control.
    #[test]
    fn a_class_bound_plan_stays_bound_through_a_coordinate_update() {
        let model = mixture_fixture();
        let subject = mixture_fixture_subject();
        let policy = RuntimePolicy::default();
        let class = SemanticId("FAST".into());
        let mut coordinates = model.fixed_coordinates();
        coordinates[0] += 0.05;

        let updated_then_bound = model
            .with_fixed_coordinates(&coordinates)
            .unwrap()
            .with_mixture_class(&class)
            .unwrap();
        let expected =
            evaluate_subject_detailed_seeded(&updated_then_bound, &subject, &policy, None)
                .expect("the plan bound after the update evaluates");

        let bound_then_updated = model
            .with_mixture_class(&class)
            .unwrap()
            .with_fixed_coordinates(&coordinates)
            .unwrap();
        let evaluation =
            evaluate_subject_detailed_seeded(&bound_then_updated, &subject, &policy, None)
                .expect("the plan bound before the update evaluates");
        assert_eq!(
            evaluation.laplace_nll.to_bits(),
            expected.laplace_nll.to_bits()
        );

        let mut unbound = bound_then_updated.clone();
        unbound.binding.resolved_mixture_class.clear();
        assert!(evaluate_subject_detailed_seeded(&unbound, &subject, &policy, None).is_err());
    }

    #[test]
    fn evaluate_subject_seeded_marginalizes_over_mixture_classes() {
        let model = mixture_fixture();
        let subject = mixture_fixture_subject();
        let policy = RuntimePolicy::default();

        let slow_model = model
            .with_mixture_class(&SemanticId("SLOW".into()))
            .unwrap();
        let fast_model = model
            .with_mixture_class(&SemanticId("FAST".into()))
            .unwrap();
        let slow_eval = evaluate_subject_detailed_seeded(&slow_model, &subject, &policy, None)
            .expect("slow class evaluates");
        let fast_eval = evaluate_subject_detailed_seeded(&fast_model, &subject, &policy, None)
            .expect("fast class evaluates");

        let ln_terms = [
            math::ln(0.5_f64) - slow_eval.laplace_nll,
            math::ln(0.5_f64) - fast_eval.laplace_nll,
        ];
        let expected_marginal = -mantra_types::math::log_sum_exp(&ln_terms);
        let log_marginal = -expected_marginal;
        let expected_posterior_slow = math::exp(ln_terms[0] - log_marginal);
        let expected_posterior_fast = math::exp(ln_terms[1] - log_marginal);

        let evaluation = evaluate_subject_seeded(&model, &subject, &policy, None)
            .expect("mixture subject evaluates");

        assert!(
            (evaluation.laplace_nll - expected_marginal).abs() < 1e-9,
            "got {}, expected {expected_marginal}",
            evaluation.laplace_nll
        );

        let mixture = evaluation.mixture.as_ref().expect("mixture detail present");
        assert_eq!(mixture.classes.len(), 2);
        let posterior_sum: f64 = mixture
            .classes
            .iter()
            .map(|c| c.posterior_probability)
            .sum();
        assert!(
            (posterior_sum - 1.0).abs() < 1e-9,
            "posteriors summed to {posterior_sum}"
        );
        let slow = mixture
            .classes
            .iter()
            .find(|c| c.class.0 == "SLOW")
            .unwrap();
        let fast = mixture
            .classes
            .iter()
            .find(|c| c.class.0 == "FAST")
            .unwrap();
        assert!((slow.posterior_probability - expected_posterior_slow).abs() < 1e-9);
        assert!((fast.posterior_probability - expected_posterior_fast).abs() < 1e-9);
        assert!((slow.evaluation.laplace_nll - slow_eval.laplace_nll).abs() < 1e-12);
        assert!((fast.evaluation.laplace_nll - fast_eval.laplace_nll).abs() < 1e-12);
        assert_eq!(
            evaluation.converged,
            slow_eval.converged && fast_eval.converged
        );
        let map = if expected_posterior_slow >= expected_posterior_fast {
            "SLOW"
        } else {
            "FAST"
        };
        assert_eq!(mixture.map_class.0, map);
        assert_eq!(
            evaluation.eta,
            if map == "SLOW" {
                slow_eval.eta
            } else {
                fast_eval.eta
            }
        );
    }

    /// Issue #175's rho-test seeding fix: each mixture class should warm-start from *its own*
    /// recorded conditional mode in a `MixtureModeCache`, not a seed shared/mismatched across
    /// classes. Seeding each class from its own already-converged mode (`matched`) should need
    /// strictly fewer Newton iterations than seeding it from the *other* class's converged mode
    /// (`swapped`) — a plausible wrong implementation that shares one flat seed across every
    /// class, or that indexes a class's cache entry by anything other than its own `class.id`,
    /// would not show this gap. Both scenarios must still reconverge to the same correct mode
    /// regardless of seed quality — this fix is efficiency-only, never a correctness change.
    #[test]
    fn evaluate_subject_seeded_mixture_uses_each_classs_own_cache_entry() {
        let model = mixture_fixture();
        let subject = mixture_fixture_subject();
        let policy = RuntimePolicy::default();

        let slow_id = SemanticId("SLOW".into());
        let fast_id = SemanticId("FAST".into());
        let slow_model = model.with_mixture_class(&slow_id).unwrap();
        let fast_model = model.with_mixture_class(&fast_id).unwrap();
        let slow_opt = evaluate_subject_detailed_seeded(&slow_model, &subject, &policy, None)
            .expect("slow class converges cold");
        let fast_opt = evaluate_subject_detailed_seeded(&fast_model, &subject, &policy, None)
            .expect("fast class converges cold");

        let population = SegmentedPopulation {
            total_records: subject.events.len(),
            subjects: vec![subject.clone()],
            declarations: Default::default(),
        };

        let mut matched_cache = MixtureModeCache::new();
        matched_cache
            .class_mut(&slow_id)
            .record(subject.subject.clone(), slow_opt.eta.clone());
        matched_cache
            .class_mut(&fast_id)
            .record(subject.subject.clone(), fast_opt.eta.clone());

        let mut swapped_cache = MixtureModeCache::new();
        swapped_cache
            .class_mut(&slow_id)
            .record(subject.subject.clone(), fast_opt.eta.clone());
        swapped_cache
            .class_mut(&fast_id)
            .record(subject.subject.clone(), slow_opt.eta.clone());

        let matched_eval = evaluate_population_with_predicted_seed(
            &model,
            &population,
            &policy,
            None,
            None,
            Some(&matched_cache),
        )
        .expect("matched-cache population evaluates");
        let swapped_eval = evaluate_population_with_predicted_seed(
            &model,
            &population,
            &policy,
            None,
            None,
            Some(&swapped_cache),
        )
        .expect("swapped-cache population evaluates");

        let matched_mixture = matched_eval.subjects[0]
            .mixture
            .as_ref()
            .expect("matched evaluation carries mixture detail");
        let swapped_mixture = swapped_eval.subjects[0]
            .mixture
            .as_ref()
            .expect("swapped evaluation carries mixture detail");

        let matched_total: usize = matched_mixture
            .classes
            .iter()
            .map(|c| c.evaluation.iterations)
            .sum();
        let swapped_total: usize = swapped_mixture
            .classes
            .iter()
            .map(|c| c.evaluation.iterations)
            .sum();
        assert!(
            matched_total < swapped_total,
            "each class warm-started from its own converged mode should need strictly fewer \
Newton iterations than warm-started from the other class's mode (matched={matched_total}, \
swapped={swapped_total})"
        );

        for (class_id, expected) in [(&slow_id, &slow_opt), (&fast_id, &fast_opt)] {
            let matched_class = matched_mixture
                .classes
                .iter()
                .find(|c| &c.class == class_id)
                .unwrap();
            assert!(
                matched_class
                    .evaluation
                    .eta
                    .iter()
                    .zip(&expected.eta)
                    .all(|(a, b)| (a - b).abs() < 1e-6),
                "class {} should reconverge to the same conditional mode regardless of seed \
quality: got {:?}, expected {:?}",
                class_id.0,
                matched_class.evaluation.eta,
                expected.eta
            );
        }
    }

    #[test]
    fn evaluate_population_with_predicted_seed_sums_mixture_marginal_laplace_nll() {
        let model = mixture_fixture();
        let subject = mixture_fixture_subject();
        let population = SegmentedPopulation {
            total_records: subject.events.len(),
            subjects: vec![subject],
            declarations: Default::default(),
        };
        let policy = RuntimePolicy::default();
        let evaluation =
            evaluate_population_with_predicted_seed(&model, &population, &policy, None, None, None)
                .expect("mixture population evaluates");
        assert_eq!(evaluation.status, PopulationStatus::Converged);
        let expected: f64 = evaluation.subjects.iter().map(|s| s.laplace_nll).sum();
        assert!((evaluation.objective_value().unwrap() - expected).abs() < 1e-12);
        assert!(evaluation.subjects[0].mixture.is_some());
    }

    /// Capturing subject failures must not change what a mixture plan evaluates: the capture
    /// branch once evaluated the unbound plan directly, scoring the base model (or failing on the
    /// unresolved class parameters) instead of marginalizing over the classes.
    #[test]
    fn capturing_failures_marginalizes_a_mixture_exactly_as_failing_fast_does() {
        let model = mixture_fixture();
        let subject = mixture_fixture_subject();
        let population = SegmentedPopulation {
            total_records: subject.events.len(),
            subjects: vec![subject],
            declarations: Default::default(),
        };
        let fail_fast = evaluate_population_with_predicted_seed(
            &model,
            &population,
            &RuntimePolicy::default(),
            None,
            None,
            None,
        )
        .expect("mixture population evaluates");
        let capture_policy = RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        };
        let captured = evaluate_population_with_predicted_seed(
            &model,
            &population,
            &capture_policy,
            None,
            None,
            None,
        )
        .expect("mixture population evaluates under capture");
        assert!(captured.failures.is_empty(), "{:?}", captured.failures);
        assert!(captured.subjects[0].mixture.is_some());
        assert_eq!(
            captured.objective_value().unwrap().to_bits(),
            fail_fast.objective_value().unwrap().to_bits()
        );
    }

    /// Issue #225: a mixture subject's term is any class's own term plus that class's
    /// marginalization `-ln w_k + ln P(k | y)`, exactly; the reported decomposition is the MAP
    /// class's terms plus its marginalization, and no term is apportioned among the classes.
    #[test]
    fn a_mixture_decomposition_is_a_class_term_plus_its_exact_marginalization() {
        use objective_decomposition::{DecompositionStatus, SharedTermKind};
        let model = mixture_fixture();
        let subject = mixture_fixture_subject();
        let evaluation = evaluate_subject(&model, &subject, &RuntimePolicy::default()).unwrap();
        let mixture = evaluation.mixture.as_ref().unwrap();
        assert!(mixture.classes.len() >= 2);
        for class in &mixture.classes {
            let marginalization = class.mixture_marginalization_nll.unwrap();
            let identity = -math::ln(class.weight) + math::ln(class.posterior_probability);
            assert!(
                (marginalization - identity).abs() < 1e-10 * (1.0 + identity.abs()),
                "{marginalization} vs {identity}"
            );
            assert!(
                (class.evaluation.laplace_nll + marginalization - evaluation.laplace_nll).abs()
                    < 1e-12 * (1.0 + evaluation.laplace_nll.abs())
            );
            let own = class.evaluation.objective_decomposition.as_ref().unwrap();
            assert!(own.reconciliation.as_ref().unwrap().within_tolerance);
            assert!(!own
                .shared
                .iter()
                .any(|t| t.term == SharedTermKind::MixtureMarginalization));
        }
        let outer = evaluation.objective_decomposition.as_ref().unwrap();
        assert_eq!(outer.status, DecompositionStatus::Available);
        assert_eq!(
            outer.objective_nll.to_bits(),
            evaluation.laplace_nll.to_bits()
        );
        let map = mixture
            .classes
            .iter()
            .find(|c| c.class == mixture.map_class)
            .unwrap();
        let term = outer
            .shared
            .iter()
            .find(|t| t.term == SharedTermKind::MixtureMarginalization)
            .unwrap();
        assert_eq!(term.nll, map.mixture_marginalization_nll.unwrap());
        let map_terms = map.evaluation.objective_decomposition.as_ref().unwrap();
        for (a, b) in outer.endpoints.iter().zip(&map_terms.endpoints) {
            assert_eq!(a.data_nll.to_bits(), b.data_nll.to_bits());
        }
        assert!(outer.reconciliation.as_ref().unwrap().within_tolerance);

        let population = SegmentedPopulation {
            total_records: subject.events.len(),
            subjects: vec![subject],
            declarations: Default::default(),
        };
        let population_evaluation =
            evaluate_population(&model, &population, &RuntimePolicy::default()).unwrap();
        let p = population_evaluation
            .objective_decomposition
            .as_ref()
            .unwrap();
        assert_eq!(
            p.mixture_assignment,
            Some(objective_decomposition::MixtureAssignment::MapClass)
        );
        assert!(p.reconciliation.as_ref().unwrap().within_tolerance);
    }

    #[test]
    fn reject_population_mixture_for_fitting_rejects_a_mixture_bearing_plan() {
        let model = mixture_fixture();
        let error =
            reject_population_mixture_for_fitting(&model, "some_fit_entry_point").unwrap_err();
        assert!(error.to_string().contains("does not yet support fitting"));
    }

    #[test]
    fn compute_mixture_classification_reports_posteriors_and_map_counts() {
        let model = mixture_fixture();
        let population = SegmentedPopulation {
            total_records: mixture_fixture_subject().events.len(),
            subjects: vec![mixture_fixture_subject()],
            declarations: Default::default(),
        };
        let evaluation = evaluate_population_with_predicted_seed(
            &model,
            &population,
            &RuntimePolicy::default(),
            None,
            None,
            None,
        )
        .unwrap();
        let report =
            crate::mixture_classification::compute_mixture_classification(&model, &evaluation)
                .unwrap();
        assert_eq!(report.mixture.0, "COHORT");
        assert_eq!(report.classes.len(), 2);
        assert_eq!(report.subjects.len(), 1);
        let subject = &report.subjects[0];
        let total: f64 = subject.posterior_probabilities.values().sum();
        assert!((total - 1.0).abs() < 1e-9);
        assert_eq!(report.class_counts.values().sum::<usize>(), 1);
        assert_eq!(
            report.class_counts.get(&subject.map_class).copied(),
            Some(1)
        );
    }

    #[test]
    fn compute_population_diagnostics_rejects_a_mixture_bearing_plan() {
        let model = mixture_fixture();
        let population = SegmentedPopulation {
            total_records: mixture_fixture_subject().events.len(),
            subjects: vec![mixture_fixture_subject()],
            declarations: Default::default(),
        };
        let policy = RuntimePolicy::default();
        let evaluation =
            evaluate_population_with_predicted_seed(&model, &population, &policy, None, None, None)
                .unwrap();
        let error = diagnostics::compute_population_diagnostics(
            &model,
            &population,
            "hash",
            &policy,
            &evaluation,
            &diagnostics::DiagnosticsConfig::default(),
        )
        .unwrap_err();
        assert!(error
            .to_string()
            .contains("does not support a population_mixture model"));
    }
}
