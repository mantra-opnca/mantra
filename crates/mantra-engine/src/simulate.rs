//! Stochastic population and residual simulation with keyed RNG streams and explicit provenance.

use mantra_types::math;
use std::collections::BTreeMap;

use crate::group_membership::{self, GroupMembership};
use crate::rng::KeyedRng;
use crate::time_to_event::PlacedEvents;
use crate::{simulate_subject_predictions, simulate_subject_with_group, PredictionRecordState};
use mantra_data::{SegmentedPopulation, SubjectEvents};
#[cfg(test)]
use mantra_model::cholesky;
use mantra_model::{
    ExecutableModelPlan, GenericOdeSolverPolicy, LikelihoodFamily, LikelihoodRecord, ResidualError,
    RuntimePolicy,
};
use mantra_types::{
    CensoringDirection, ExecutionProvenance, MantraError, ObservedLag, Result, SemanticId,
    SubjectId,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const SIMULATION_REPORT_SCHEMA: &str = "mantra.simulation-report/v1alpha1";

/// Simulation tasks are every subject of every replicate, flattened replicate-major.
pub(crate) const REPLICATE_SUBJECT: mantra_exec::Axes =
    mantra_exec::product(&[mantra_exec::Axis::Replicate, mantra_exec::Axis::Subject]);

fn default_replicates() -> usize {
    1
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SimulationErrorKind {
    EtaSamplingFailed,
    PredictionFailed,
    ObservationNoiseFailed,
    NumericalDivergence,
    Other,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulationFailure {
    pub replicate: usize,
    pub subject: SubjectId,
    pub error_kind: SimulationErrorKind,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulationConfig {
    pub seed: u64,
    #[serde(default = "default_replicates")]
    pub replicates: usize,
    #[serde(default = "default_true")]
    pub with_random_effects: bool,
    #[serde(default = "default_true")]
    pub with_residual_noise: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default)]
    pub capture_failures: bool,
    #[serde(default)]
    pub generic_ode_solver: GenericOdeSolverPolicy,
    /// The source rows of a declared time grid's records (issue #87, `crate::time_grid`): missing
    /// records at which residual noise is drawn as at an observation, each on a stream of its own
    /// (`residual_error/grid/<row>`), so the design's records draw what they draw without a grid.
    #[serde(default, skip_serializing_if = "std::collections::BTreeSet::is_empty")]
    pub grid_rows: std::collections::BTreeSet<usize>,
    /// The `time_to_event` endpoint whose event ends the subject's follow-up (issue #401): the
    /// design's records after a drawn event are kept as excluded, with that reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow_up_ends_at: Option<SemanticId>,
    /// How a FREM model's covariates are treated (issue #512): required of one, refused of any
    /// other model, and never defaulted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frem_experiment: Option<crate::frem::FremSimulationExperiment>,
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self {
            frem_experiment: None,
            grid_rows: Default::default(),
            follow_up_ends_at: None,
            seed: 20260901,
            replicates: 1,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: None,
            capture_failures: false,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulatedRecord {
    pub replicate: usize,
    pub subject: SubjectId,
    pub time: f64,
    pub source_row: usize,
    /// The endpoint this record was observed on. Populated only for multi-endpoint models
    /// (issue #46); a single-endpoint model's records omit it, so existing output is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<SemanticId>,
    pub prediction: f64,
    pub simulated_observation: Option<f64>,
    pub record_state: PredictionRecordState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lloq: Option<f64>,
    /// The upper censoring limit of a right- or interval-censored template record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uloq: Option<f64>,
    /// The latent state of a `hidden_markov_likelihood` endpoint that emitted this record (issue
    /// #82, stage 7); absent for every other likelihood, so existing output is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_state: Option<SemanticId>,
    /// The cause of a drawn event of a `time_to_event` endpoint with competing causes (issue
    /// #401); absent for every other record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cause: Option<SemanticId>,
    pub eta: Vec<f64>,
    /// The `population_mixture` class this subject/replicate was drawn into (issue #175); absent
    /// for every model without a `population_mixture`, so existing output is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture_class: Option<SemanticId>,
    /// A record of a declared time grid (issue #87): a simulated sample at a time the design
    /// does not observe, never one of its records.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub grid: bool,
}

impl SimulatedRecord {
    /// The censoring limits this record's template carried; their presence fixes the direction.
    pub fn censoring(&self) -> mantra_types::CensoringLimits {
        mantra_types::CensoringLimits::new(self.lloq, self.uloq)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulationProvenance {
    pub rng_algorithm: String,
    pub seed: u64,
    pub replicates: usize,
    pub with_random_effects: bool,
    pub with_residual_noise: bool,
    /// The numerical mode and reduction order the records were computed under (issue #17).
    pub execution: ExecutionProvenance,
    /// The width of the pool the simulation was scheduled on. It never changes a record.
    pub threads: usize,
    /// The declared time grid the simulation sampled beyond the design's records (issue #87).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_grid: Option<crate::time_grid::TimeGrid>,
    /// The fit whose estimates the simulated package carries (`simulate --fit`, issue #87).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_estimates: Option<FittedEstimates>,
    /// The Euler-Maruyama scheme and grid a plan with process noise was simulated on (issue #22).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_noise: Option<crate::sde_simulation::SdeSimulationProvenance>,
    /// The declarations a simulation of event processes was made under (issue #401); absent where
    /// neither was declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_processes: Option<EventProcessProvenance>,
}

/// What a simulation of `time_to_event` endpoints was declared to do (issue #401).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventProcessProvenance {
    /// Whose random effects the subjects of a delayed entry were drawn with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_law: Option<crate::time_to_event::EntryLaw>,
    /// The endpoint whose event ended a subject's follow-up.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow_up_ends_at: Option<SemanticId>,
}

/// The fit a package took its values from (a simulation's, a Laplace-adequacy report's): the
/// estimates' digest, and the run bundle they were read from where they came from one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FittedEstimates {
    /// `sha256:<hex>` of the estimates file's bytes.
    pub digest: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    /// The objective the estimates are of.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulationReport {
    pub schema_version: String,
    pub model_id: SemanticId,
    pub model_hash: String,
    pub provenance: SimulationProvenance,
    pub records: Vec<SimulatedRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<SimulationFailure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulation_failure: Option<String>,
    /// What each subject's model event rules generated and decided in each replicate of a
    /// single-level stochastic simulation (issues #326, #399), by replicate and subject.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub model_events: Vec<crate::model_events::SimulatedModelEvents>,
    /// The segmentation each subject drew in a simulation of an inferred occasion process (issue
    /// #293), by replicate and subject: the truth an analysis of the data is scored against.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub segmentations: Vec<crate::segmentation::SimulatedSegmentation>,
    /// What a simulation of a FREM model drew beside the records, and the experiment it ran
    /// (issue #512).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frem: Option<Box<crate::frem::FremSimulation>>,
}

/// Samples $\eta \sim \mathcal{N}(0, \Omega)$ using the lower Cholesky factor $L$: $\eta = L z$.
pub fn sample_eta(omega_lower: &[Vec<f64>], rng: &mut KeyedRng) -> Vec<f64> {
    let q = omega_lower.len();
    let z = rng.sample_standard_normal_vector(q);
    let mut eta = vec![0.0; q];
    for i in 0..q {
        eta[i] = (0..=i).map(|j| omega_lower[i][j] * z[j]).sum();
    }
    eta
}

/// Samples observation noise for a given prediction according to the declared error model.
pub fn sample_observation_noise(
    residual: &ResidualError,
    prediction: f64,
    rng: &mut KeyedRng,
) -> Result<f64> {
    sample_observation_noise_with_lag(residual, prediction, None, rng)
}

/// [`sample_observation_noise`] together with the pathwise derivative `dy/d prediction` of the
/// drawn value at the *same, fixed* standard-normal draws (issue #66): the reparameterisation
/// gradient that carries a decision through an observed-outcome sample. `None` when the family
/// has no such derivative (a discrete or rejection-sampled draw is not differentiable in its
/// mean); the value is then still the ordinary draw. The draws are consumed in exactly the order
/// [`sample_observation_noise_with_lag`] consumes them, and the tests pin the two to the same
/// values.
pub fn sample_observation_noise_pathwise(
    residual: &ResidualError,
    prediction: f64,
    rng: &mut KeyedRng,
) -> Result<(f64, Option<f64>)> {
    Ok(match residual {
        ResidualError::Additive { sigma_add } => {
            let z = rng.sample_standard_normal();
            (prediction + sigma_add * z, Some(1.0))
        }
        ResidualError::Proportional { sigma_prop } => {
            let z = rng.sample_standard_normal();
            (
                prediction * (1.0 + sigma_prop * z),
                Some(1.0 + sigma_prop * z),
            )
        }
        ResidualError::Combined {
            sigma_add,
            sigma_prop,
        } => {
            let z_prop = rng.sample_standard_normal();
            let z_add = rng.sample_standard_normal();
            (
                prediction * (1.0 + sigma_prop * z_prop) + sigma_add * z_add,
                Some(1.0 + sigma_prop * z_prop),
            )
        }
        ResidualError::Power { sigma_prop, power } => {
            let z = rng.sample_standard_normal();
            let sigma = sigma_prop * math::powf(prediction.abs(), *power);
            // d sigma / d prediction = sigma_prop * power * |p|^(power - 1) * sign(p); the noise
            // scale has a kink (or a singularity) at zero, where no derivative is claimed.
            let slope = (prediction != 0.0).then(|| {
                let d_sigma = sigma_prop
                    * power
                    * math::powf(prediction.abs(), power - 1.0)
                    * prediction.signum();
                1.0 + d_sigma * z
            });
            (prediction + sigma * z, slope)
        }
        ResidualError::CombinedSd {
            sigma_add,
            sigma_prop,
        } => {
            let z = rng.sample_standard_normal();
            let sigma = sigma_add + sigma_prop * prediction.abs();
            let slope = (prediction != 0.0).then(|| 1.0 + sigma_prop * prediction.signum() * z);
            (prediction + sigma * z, slope)
        }
        ResidualError::LogNormal { sigma_log } => {
            if prediction <= 0.0 {
                return Err(MantraError::Numerical(
                    "lognormal residual error requires strictly positive prediction".into(),
                ));
            }
            let z = rng.sample_standard_normal();
            let value = math::exp(math::ln(prediction) + sigma_log * z);
            (value, Some(value / prediction))
        }
        other => (sample_observation_noise(other, prediction, rng)?, None),
    })
}

/// Draws an *aggregate* record's reported summary (issue #206).
///
/// A summary is not one draw from the per-observation residual model; it is a draw from the
/// summary's own sampling distribution, whose variance the likelihood declares
/// ([`mantra_model::CompiledAggregate::summary_variance`] — `V(pred)/n` for
/// `sample_size_scaled`). The record's declared statistics are design data, carried over from the
/// template record exactly the way a censored record's limits are, not redrawn.
pub fn sample_aggregate_summary(
    residual: &ResidualError,
    prediction: f64,
    record: &LikelihoodRecord<'_>,
    rng: &mut KeyedRng,
) -> Result<f64> {
    if let Some((mean, variance)) = residual.summary_moments(prediction, record) {
        if !mean.is_finite() || !variance.is_finite() || variance < 0.0 {
            return Err(MantraError::Numerical(format!(
                "aggregate summary moments must be finite with non-negative variance, got mean {mean} and variance {variance}"
            )));
        }
        return Ok(mean + variance.sqrt() * rng.sample_standard_normal());
    }
    // An `aggregate_likelihood` draws its reported value from the term that scores it, using that
    // term's own family sampler: a gamma-distributed reported summary is not drawn as a Gaussian.
    let value_residual = residual.aggregate_value_residual().ok_or_else(|| {
        MantraError::Unsupported(
            "this aggregate likelihood has no term scoring the record's own reported value, so there is nothing to draw for it"
                .into(),
        )
    })?;
    // A user-authored term's density reads the record's declared statistics (`summary`,
    // `has_summary`), which the record-free law behind `sample_observation_noise_with_lag` does not
    // have, so its reported value keeps the Gaussian draw around the prediction with the model's
    // Fisher-weight variance (the behaviour this path has always had).
    if let ResidualError::Custom(custom) = value_residual {
        if matches!(custom.family, LikelihoodFamily::UserDefined) {
            let variance = value_residual.variance_for_record(prediction, record);
            return Ok(prediction + variance.sqrt() * rng.sample_standard_normal());
        }
    }
    sample_observation_noise_at(value_residual, prediction, record, rng)
}

/// Names the record a draw failed at (issue #390): the subject, source row, time and prediction,
/// in the words issue #312's refusals use, before the sampler's own reason. The error keeps its
/// kind.
fn at_record(error: MantraError, pred: &crate::Prediction) -> MantraError {
    let at = format!(
        "subject {} row {} (time {}, prediction {})",
        pred.subject.0, pred.source_row, pred.time, pred.prediction
    );
    match error {
        MantraError::Validation(reason) => MantraError::Validation(format!("{at}: {reason}")),
        MantraError::Unsupported(reason) => MantraError::Unsupported(format!("{at}: {reason}")),
        MantraError::Numerical(reason) => MantraError::Numerical(format!("{at}: {reason}")),
        other => other,
    }
}

/// [`sample_observation_noise`] for a record that may carry an observed lag (issue #82, stage 6):
/// an `observed_lag_likelihood` draws from the branch the lag selects.
pub fn sample_observation_noise_with_lag(
    residual: &ResidualError,
    prediction: f64,
    lag: Option<ObservedLag>,
    rng: &mut KeyedRng,
) -> Result<f64> {
    sample_observation_noise_at(
        residual,
        prediction,
        &LikelihoodRecord::new(None, mantra_types::CensoringLimits::NONE).with_lag(lag),
        rng,
    )
}

/// [`sample_observation_noise_with_lag`] at a record (issue #303): a user-authored density that
/// reads `time` or a clock is drawn at the record's own time and clocks. The record's observation
/// is never read.
pub fn sample_observation_noise_at(
    residual: &ResidualError,
    prediction: f64,
    record: &LikelihoodRecord<'_>,
    rng: &mut KeyedRng,
) -> Result<f64> {
    let lag = record.lag;
    match residual {
        ResidualError::Additive { sigma_add } => {
            let z = rng.sample_standard_normal();
            Ok(prediction + sigma_add * z)
        }
        ResidualError::Proportional { sigma_prop } => {
            let z = rng.sample_standard_normal();
            Ok(prediction * (1.0 + sigma_prop * z))
        }
        ResidualError::Combined {
            sigma_add,
            sigma_prop,
        } => {
            let z_prop = rng.sample_standard_normal();
            let z_add = rng.sample_standard_normal();
            Ok(prediction * (1.0 + sigma_prop * z_prop) + sigma_add * z_add)
        }
        ResidualError::Power { sigma_prop, power } => {
            let z = rng.sample_standard_normal();
            let sigma = sigma_prop * math::powf(prediction.abs(), *power);
            Ok(prediction + sigma * z)
        }
        ResidualError::CombinedSd {
            sigma_add,
            sigma_prop,
        } => {
            // SD-additive (issue #188): a single Gaussian with SD = sigma_add +
            // sigma_prop*|pred|, unlike `Combined`'s sum of two independent noise sources — see
            // `ResidualError::CombinedSd`'s doc comment.
            let z = rng.sample_standard_normal();
            let sigma = sigma_add + sigma_prop * prediction.abs();
            Ok(prediction + sigma * z)
        }
        ResidualError::LogNormal { sigma_log } => {
            if prediction <= 0.0 {
                return Err(MantraError::Numerical(
                    "lognormal residual error requires strictly positive prediction".into(),
                ));
            }
            let z = rng.sample_standard_normal();
            Ok(math::exp(math::ln(prediction) + sigma_log * z))
        }
        ResidualError::Custom(custom) => match custom.family {
            LikelihoodFamily::Poisson => Ok(rng.sample_poisson(prediction.max(0.0)) as f64),
            LikelihoodFamily::BernoulliLogit => {
                let p = 1.0 / (1.0 + math::exp(-prediction));
                let u = rng.sample_uniform();
                Ok(if u < p { 1.0 } else { 0.0 })
            }
            LikelihoodFamily::ExponentialTte => {
                if prediction <= 0.0 {
                    return Err(MantraError::Numerical(
                        "exponential TTE hazard must be strictly positive".into(),
                    ));
                }
                let u = rng.sample_uniform().max(1e-12);
                Ok(-math::ln(u) / prediction)
            }
            LikelihoodFamily::NegativeBinomial => {
                let alpha = custom.parameter_values.first().copied().unwrap_or(0.1);
                Ok(rng.sample_negative_binomial(prediction.max(0.0), alpha) as f64)
            }
            LikelihoodFamily::Distribution(family) => {
                let params = custom.distribution_parameters(prediction).ok_or_else(|| {
                    MantraError::Numerical(format!(
                        "distribution {} was compiled without parameter bindings",
                        family.name()
                    ))
                })?;
                crate::distribution_sampler::sample_distribution(family, &params, rng)
            }
            LikelihoodFamily::MixedLikelihood => {
                crate::distribution_sampler::sample_mixed(custom, prediction, rng)
            }
            LikelihoodFamily::ObservedLagLikelihood => {
                crate::distribution_sampler::sample_observed_lag(custom, prediction, lag, rng)
            }
            LikelihoodFamily::HiddenMarkovLikelihood | LikelihoodFamily::HiddenMarkovMember => {
                Err(MantraError::Unsupported(
                    "a hidden chain is sampled as a whole latent path per subject, not one record \
at a time"
                        .into(),
                ))
            }
            LikelihoodFamily::GeometricDistance => Err(MantraError::Unsupported(
                "a geometric_distance record is drawn from its law around the subject's whole \
predicted curve, not around one prediction (issue #501)"
                    .into(),
            )),
            // A plan with process noise draws its records from the declared measurement residual
            // at the Euler-Maruyama path (`sde_simulation`), never from the sentinel.
            LikelihoodFamily::KalmanInnovation => Err(MantraError::Unsupported(
                "an endpoint of a plan with process noise is drawn by the Euler-Maruyama simulator \
from its declared measurement residual (issue #22), not from the deterministic prediction"
                    .into(),
            )),
            // An event time is drawn by inverting the cumulative hazard along the subject's solve
            // before the subject is predicted, which places the record (`time_to_event`).
            LikelihoodFamily::TimeToEvent => Err(MantraError::Unsupported(
                "a time_to_event record is drawn as an event time along the subject's solve, not \
as a value at its template time (issue #387)"
                    .into(),
            )),
            // A user-authored likelihood declares no sampler, so it is drawn by inverse CDF from
            // the density it does declare (`observation_law`). An unnormalised or unlocatable
            // density is an explicit error, never a Gaussian stand-in.
            LikelihoodFamily::UserDefined => {
                let u = rng.sample_uniform().clamp(1e-12, 1.0 - 1e-12);
                crate::observation_law::ObservationLaw::at_record(residual, prediction, record)
                    .quantile(u)
                    .map_err(|reason| {
                        MantraError::Unsupported(format!(
                            "cannot sample a user-defined likelihood: {reason}"
                        ))
                    })
            }
        },
    }
}

/// Simulates a single subject for a single replicate under the specified simulation config.
///
/// When `model` declares a `population_mixture` (issue #175), draws which class this
/// subject/replicate belongs to on its own `"mixture_class"` keyed stream (deterministic given
/// `config.seed`/`run_id`/`replicate`/subject id, like every other stream here), binds the model
/// to that class via `bind_mixture_class` (applying its `random_effect_covariance_overrides`
/// first when declared), and simulates entirely under the drawn class from there — eta sampling
/// draws from that class's own (possibly overridden) Omega, and every record's `mixture_class`
/// field reports which class governed it.
pub fn simulate_subject_stochastic(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicate: usize,
    config: &SimulationConfig,
) -> Result<Vec<SimulatedRecord>> {
    simulate_subject_stochastic_drawn(model, subject, replicate, config, None)
}

/// The subjects' value programs under one plan, shared by the replicates of a simulation (issue
/// #425): a subject's covariates are bound and its records lowered once, not once per replicate.
struct SharedPredictions<'a> {
    model: &'a ExecutableModelPlan,
    program: crate::kernel_program::ValueProgram<'a>,
    /// By the subject's position in the simulation's order; `None` inside where it has no program.
    subjects: Vec<std::sync::OnceLock<Option<crate::kernel_program::SubjectProgram>>>,
}

impl<'a> SharedPredictions<'a> {
    fn new(
        model: &'a ExecutableModelPlan,
        subjects: usize,
        config: &SimulationConfig,
    ) -> Option<Self> {
        let program =
            crate::kernel_program::ValueProgram::new(model, config.generic_ode_solver).ok()?;
        Some(Self {
            model,
            program,
            subjects: (0..subjects).map(|_| std::sync::OnceLock::new()).collect(),
        })
    }
}

/// One subject of [`SharedPredictions`].
#[derive(Clone, Copy)]
struct SharedSubject<'a> {
    shared: &'a SharedPredictions<'a>,
    index: usize,
    subject: &'a SubjectEvents,
}

impl SharedSubject<'_> {
    /// [`simulate_subject_predictions`] at `eta`, bit for bit, where the program is one of this
    /// `model` and `subject` themselves: not of a class's plan, nor of a subject whose event times
    /// this replicate drew.
    fn predictions(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
    ) -> Option<Vec<crate::Prediction>> {
        if !std::ptr::eq(self.shared.model, model) || !std::ptr::eq(self.subject, subject) {
            return None;
        }
        let program = &self.shared.program;
        let prepared =
            self.shared.subjects[self.index].get_or_init(|| program.subject(subject).ok());
        program.predictions(prepared.as_ref()?, subject, eta)
    }

    /// [`Self::predictions`] where a batch in force holds the numbers (issue #480): the
    /// program's rows with them, or the error that stops a pass run only to here.
    fn batched(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
    ) -> Option<Result<Vec<crate::Prediction>>> {
        if !std::ptr::eq(self.shared.model, model) || !std::ptr::eq(self.subject, subject) {
            return None;
        }
        let program = &self.shared.program;
        let prepared =
            self.shared.subjects[self.index].get_or_init(|| program.subject(subject).ok());
        let rows = prepared.as_ref()?.rows();
        match crate::ode_batch::predictions(model, subject, eta)? {
            Err(stopped) => Some(Err(stopped)),
            Ok(numbers) if numbers.len() == rows.len() => {
                let mut rows = rows.to_vec();
                for (row, number) in rows.iter_mut().zip(numbers) {
                    row.prediction = number;
                }
                Some(Ok(rows))
            }
            Ok(_) => None,
        }
    }
}

/// [`simulate_subject_stochastic`] with what its guards read and the draws a caller supplies
/// (issue #326, `crate::simulation_draws`): supplied random effects replace the subject's draw,
/// supplied residuals the draws at their records, and a measured read draws every record on its
/// own stream so a guard and its record share one draw.
pub fn simulate_subject_stochastic_drawn(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicate: usize,
    config: &SimulationConfig,
    draws: Option<&crate::simulation_draws::DrawsRequest>,
) -> Result<Vec<SimulatedRecord>> {
    simulate_subject_stochastic_shared(model, subject, replicate, config, draws, None)
        .map(|(records, _)| records)
}

/// One subject's records in one replicate, and for a FREM plan what was drawn beside them.
type DrawnRecords = (Vec<SimulatedRecord>, Option<FremDrawn>);

/// The covariates and the cell a FREM experiment drew for one subject in one replicate.
struct FremDrawn {
    covariates: Vec<crate::frem::SimulatedFremCovariate>,
    cell: Option<crate::frem::SimulatedFremCell>,
}

fn simulate_subject_stochastic_shared(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicate: usize,
    config: &SimulationConfig,
    draws: Option<&crate::simulation_draws::DrawsRequest>,
    shared: Option<SharedSubject<'_>>,
) -> Result<DrawnRecords> {
    crate::reject_occasion_level_random_effects(model, "simulate_subject_stochastic")?;
    crate::reject_group_level_random_effects(model, "simulate_subject_stochastic")?;
    crate::subject_unit::refuse(model, "simulate_subject_stochastic")?;
    // A plan with process noise is simulated on its declared grid (issue #22).
    if model.process_noise().is_some() {
        return Err(MantraError::Unsupported(
            "simulate_subject_stochastic draws the deterministic prediction; a plan with process \
noise is simulated by Euler-Maruyama on a declared grid (`sde_simulation::simulate_population`, \
`mantra simulate --sde-step`, issue #22)"
                .into(),
        ));
    }
    crate::frem::experiment_for(model, config.frem_experiment)?;
    // No `reject_residual_effect_bindings` call here (issue #81 axis 3 phase 3): the two guards
    // above already rule out an occasion- or group-bearing plan, so any binding a compiled plan
    // reaching this point declares must be `Subject`-level, which `add_residual_noise` (via
    // `resolved_endpoint_residual`) now applies for real.
    crate::time_to_event::first_to_enter(subject, |draw| {
        simulate_drawn_subject(model, subject, replicate, config, draws, shared, draw)
    })
}

/// The `draw`-th subject drawn for one seat of the design: its class, random effects and event
/// times, then its records; `None` where its event came before its entry (issue #401).
fn simulate_drawn_subject(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicate: usize,
    config: &SimulationConfig,
    draws: Option<&crate::simulation_draws::DrawsRequest>,
    shared: Option<SharedSubject<'_>>,
    draw: usize,
) -> Result<Option<DrawnRecords>> {
    let stream = |name| crate::time_to_event::origin_stream(name, draw);
    // A FREM plan's effects, covariates and cell are one draw under its experiment (issue #212).
    let frem_draw = config
        .frem_experiment
        .map(|experiment| {
            crate::frem::draw_subject(
                model,
                subject,
                replicate,
                config.with_random_effects,
                experiment,
                &|name| {
                    KeyedRng::new(
                        config.seed,
                        config.run_id.as_deref(),
                        replicate,
                        &subject.subject.0,
                        &crate::time_to_event::origin_stream(name, draw),
                    )
                },
            )
        })
        .transpose()?;
    let class_bound;
    let (model, mixture_class) = match &model.population_mixture {
        _ if frem_draw.is_some() => (&frem_draw.as_ref().expect("checked").model, None),
        Some(mixture) => {
            let mut class_rng = KeyedRng::new(
                config.seed,
                config.run_id.as_deref(),
                replicate,
                &subject.subject.0,
                &stream("mixture_class"),
            );
            let chosen = inverse_cdf_index(mixture.weights.values(), class_rng.sample_uniform());
            let class = &mixture.classes[chosen];
            class_bound = crate::bind_mixture_class(model, class)?;
            (&class_bound, Some(class.id.clone()))
        }
        None => (model, None),
    };

    let supplied = draws
        .and_then(|draws| draws.supplied.as_ref())
        .and_then(|supplied| supplied.subject(&subject.subject.0));
    let measured = draws
        .is_some_and(|draws| draws.guard_reads == crate::simulation_draws::GuardReads::Measured);
    let eta = if let Some(eta) = supplied.and_then(|draws| draws.eta(model)) {
        if frem_draw.is_some() {
            return Err(MantraError::Unsupported(format!(
                "subject {}: supplied random effects are the response effects alone, and a FREM \
                 experiment draws them with the covariates or given them; supply residual draws \
                 only",
                subject.subject.0
            )));
        }
        eta
    } else if let Some(drawn) = &frem_draw {
        drawn.eta.clone()
    } else if config.with_random_effects && model.eta_dimension() > 0 {
        let mut eta_rng = KeyedRng::new(
            config.seed,
            config.run_id.as_deref(),
            replicate,
            &subject.subject.0,
            &stream("random_effects"),
        );
        sample_eta(model.omega_lower()?, &mut eta_rng)
    } else {
        vec![0.0; model.eta_dimension()]
    };

    // A time_to_event record is placed at its drawn event time before the subject is predicted
    // (issue #387): the design the subject is solved on is then the drawn one.
    let placed;
    let subject = match crate::time_to_event::place_event_times(
        model, subject, replicate, config, &eta, draw,
    )? {
        PlacedEvents::AsDesigned => subject,
        PlacedEvents::Placed(drawn) => {
            placed = drawn;
            &placed
        }
        PlacedEvents::NeverEntered => return Ok(None),
    };
    let predictions = if measured {
        crate::simulation_draws::with_measured(
            crate::simulation_draws::MeasuredReads {
                seed: config.seed,
                run_id: config.run_id.clone(),
                replicate,
                subject: subject.subject.0.clone(),
                eta: eta.clone(),
                grid_rows: config.grid_rows.clone(),
                supplied: supplied.cloned(),
            },
            || predictions_with_grid(model, subject, &eta, config),
        )?
    } else {
        let shared = shared.filter(|_| !has_grid(subject, config));
        match shared.and_then(|shared| shared.batched(model, subject, &eta)) {
            Some(batched) => batched?,
            None => {
                let found = match shared.and_then(|shared| shared.predictions(model, subject, &eta))
                {
                    Some(predictions) => predictions,
                    None => predictions_with_grid(model, subject, &eta, config)?,
                };
                crate::ode_batch::note_predictions(found.iter().map(|row| row.prediction));
                found
            }
        }
    };
    add_residual_noise(
        model,
        subject,
        replicate,
        config,
        predictions,
        &eta,
        &[],
        mixture_class.as_ref(),
        // A measured read shares a record's draw: every record draws on its own stream.
        if measured {
            ResidualStreams::PerRecord
        } else {
            ResidualStreams::PerSubject
        },
        supplied,
    )
    .map(|records| {
        let drawn = frem_draw.map(|drawn| FremDrawn {
            covariates: drawn.covariates,
            cell: drawn.cell,
        });
        Some((records, drawn))
    })
}

/// Group-aware sibling of `simulate_subject_stochastic` (issue #81 axis 1, phase 4b-i): `group` is
/// this subject's already-resolved, already-drawn flat group vector (see `draw_group_values`/
/// `group_vector_for_subject`) — drawn once per distinct group label at the population level, not
/// here, since a group draw is shared across every subject resolving to the same label. Otherwise
/// identical to `simulate_subject_stochastic`: same mixture-class draw, same eta draw. Unlike
/// `simulate_subject_stochastic`, this sibling passes its resolved `group` vector through to
/// `add_residual_noise` too, so a `Group`-level residual-effect binding (issue #81 axis 3 phase
/// 3) is honored, not just a `Subject`-level one.
pub(crate) fn simulate_subject_stochastic_with_group(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicate: usize,
    config: &SimulationConfig,
    group: &[f64],
) -> Result<Vec<SimulatedRecord>> {
    let class_bound;
    let (model, mixture_class) = match &model.population_mixture {
        Some(mixture) => {
            let mut class_rng = KeyedRng::new(
                config.seed,
                config.run_id.as_deref(),
                replicate,
                &subject.subject.0,
                "mixture_class",
            );
            let chosen = inverse_cdf_index(mixture.weights.values(), class_rng.sample_uniform());
            let class = &mixture.classes[chosen];
            class_bound = crate::bind_mixture_class(model, class)?;
            (&class_bound, Some(class.id.clone()))
        }
        None => (model, None),
    };

    let eta = if config.with_random_effects && model.eta_dimension() > 0 {
        let mut eta_rng = KeyedRng::new(
            config.seed,
            config.run_id.as_deref(),
            replicate,
            &subject.subject.0,
            "random_effects",
        );
        sample_eta(model.omega_lower()?, &mut eta_rng)
    } else {
        vec![0.0; model.eta_dimension()]
    };
    let group: Vec<f64> = if config.with_random_effects {
        group.to_vec()
    } else {
        vec![0.0; group.len()]
    };

    refuse_grid(subject, config, "a group-level simulation")?;
    crate::time_to_event::refuse(model, "a group-level simulation")?;
    let predictions =
        simulate_subject_with_group(model, subject, &eta, &group, config.generic_ode_solver)?;
    add_residual_noise(
        model,
        subject,
        replicate,
        config,
        predictions,
        &eta,
        &group,
        mixture_class.as_ref(),
        ResidualStreams::PerSubject,
        None,
    )
}

/// Draws one resolved value per distinct group label at each tier of `model.group_chain`, keyed by
/// `(seed, run_id, replicate, label, "group_random_effects")` — the group-level analogue of
/// `sample_eta`'s own per-subject stream, but keyed by the resolved group *label* rather than a
/// subject id, so every subject sharing a label deterministically shares the identical draw (issue
/// #81 axis 1, phase 4b-i). Index-aligned with `model.group_chain`. A label two tiers both use names
/// two groups, and each has its own stream ([`group_stream`]).
fn draw_group_values(
    model: &ExecutableModelPlan,
    membership: &GroupMembership,
    config: &SimulationConfig,
    replicate: usize,
) -> Result<Vec<BTreeMap<String, Vec<f64>>>> {
    model
        .group_chain
        .iter()
        .zip(&membership.tier_labels)
        .enumerate()
        .map(|(tier, (_, labels))| {
            labels
                .iter()
                .map(|label| {
                    let stream = group_stream(&membership.tier_labels, tier, label);
                    let drawn = group_effects_of(model, tier, label, &stream, replicate, config)?;
                    Ok((label.clone(), drawn))
                })
                .collect()
        })
        .collect()
}

/// The stream a plan of one group tier draws its groups on.
pub(crate) const GROUP_STREAM: &str = "group_random_effects";

/// The stream of the group `label` of one tier. Site "1" and study "1" are two groups with
/// independent effects, so a label an earlier tier has too draws on its tier's own stream.
pub(crate) fn group_stream(tier_labels: &[Vec<String>], tier: usize, label: &str) -> String {
    let repeated = tier_labels[..tier]
        .iter()
        .any(|labels| labels.iter().any(|other| other == label));
    if repeated {
        format!("{GROUP_STREAM}/{tier}")
    } else {
        GROUP_STREAM.to_string()
    }
}

/// A subject's group effects in one replicate, in `group_chain` order: those of
/// [`draw_group_values`], drawn for its own groups alone.
pub(crate) fn subject_group_effects(
    model: &ExecutableModelPlan,
    membership: &GroupMembership,
    subject: &SubjectId,
    replicate: usize,
    config: &SimulationConfig,
) -> Result<Vec<f64>> {
    let mut effects = Vec::with_capacity(model.group_dimension());
    for (tier, label) in membership.subject_group_path[subject].iter().enumerate() {
        let stream = group_stream(&membership.tier_labels, tier, label);
        effects.extend(group_effects_of(
            model, tier, label, &stream, replicate, config,
        )?);
    }
    Ok(effects)
}

/// The effects of the group `label` of one tier in one replicate, on the stream keyed by the
/// label: the same draw for every subject of the group, whoever asks for it.
pub(crate) fn group_effects_of(
    model: &ExecutableModelPlan,
    tier: usize,
    label: &str,
    stream: &str,
    replicate: usize,
    config: &SimulationConfig,
) -> Result<Vec<f64>> {
    let mut rng = KeyedRng::new(
        config.seed,
        config.run_id.as_deref(),
        replicate,
        label,
        stream,
    );
    Ok(sample_eta(model.sigma_group_lower(tier)?, &mut rng))
}

/// Concatenates a subject's own resolved group vector across every tier of `group_chain`, in
/// `group_chain` order — the flat vector `simulate_subject_with_group` expects.
fn group_vector_for_subject(
    membership: &GroupMembership,
    draws: &[BTreeMap<String, Vec<f64>>],
    subject: &SubjectId,
) -> Vec<f64> {
    let path = &membership.subject_group_path[subject];
    path.iter()
        .zip(draws)
        .flat_map(|(label, tier_draws)| tier_draws[label].iter().copied())
        .collect()
}

/// Whether a simulated value falls in the censoring region of a template record's limits.
pub(crate) fn is_censored(limits: mantra_types::CensoringLimits, value: f64) -> bool {
    match (limits.direction(), limits.lloq, limits.uloq) {
        (Some(CensoringDirection::Left), Some(lloq), _) => value < lloq,
        (Some(CensoringDirection::Right), _, Some(uloq)) => value > uloq,
        (Some(CensoringDirection::Interval), Some(lloq), Some(uloq)) => {
            lloq < value && value < uloq
        }
        _ => false,
    }
}

/// Whether `subject` holds a record of the configuration's time grid.
fn has_grid(subject: &SubjectEvents, config: &SimulationConfig) -> bool {
    !config.grid_rows.is_empty()
        && subject
            .events
            .iter()
            .any(|r| config.grid_rows.contains(&r.source_row))
}

/// A time grid is defined for the single-level simulators: the others refuse it by name.
fn refuse_grid(subject: &SubjectEvents, config: &SimulationConfig, what: &str) -> Result<()> {
    if has_grid(subject, config) {
        return Err(MantraError::Unsupported(format!(
            "a time grid on {what}: grids are defined for single-level simulation (issue #87)"
        )));
    }
    Ok(())
}

/// A subject's predictions, a time grid's records predicted apart from the design's (issue #87):
/// the design's records exactly as without a grid (a kernel stepping through extra times, or an
/// adaptive integrator choosing other steps, would move them), and the grid's from the subject's
/// doses, resets and covariates with its design records left out, at the same random effects.
/// The records keep the subject's record order.
fn predictions_with_grid(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    config: &SimulationConfig,
) -> Result<Vec<crate::Prediction>> {
    if !has_grid(subject, config) {
        return simulate_subject_predictions(model, subject, eta, config.generic_ode_solver);
    }
    let in_grid = |row: usize| config.grid_rows.contains(&row);
    let design = SubjectEvents {
        subject: subject.subject.clone(),
        events: subject
            .events
            .iter()
            .filter(|r| !in_grid(r.source_row))
            .cloned()
            .collect(),
    };
    let grid = SubjectEvents {
        subject: subject.subject.clone(),
        events: subject
            .events
            .iter()
            // An event process's records are its hazard's history (issue #401), not only outputs.
            .filter(|r| {
                in_grid(r.source_row)
                    || !r.event.is_observation()
                    || crate::time_to_event::is_history(model, r)
            })
            .cloned()
            .collect(),
    };
    let mut by_row: std::collections::BTreeMap<usize, crate::Prediction> =
        std::collections::BTreeMap::new();
    for p in simulate_subject_predictions(model, &design, eta, config.generic_ode_solver)?
        .into_iter()
        .chain(simulate_subject_predictions(
            model,
            &grid,
            eta,
            config.generic_ode_solver,
        )?)
    {
        by_row.insert(p.source_row, p);
    }
    Ok(subject
        .events
        .iter()
        .filter_map(|r| by_row.remove(&r.source_row))
        .collect())
}

/// Turns one subject's noise-free predictions into simulated records: draws residual noise on the
/// subject's `"residual_error"` stream (when enabled) and re-derives censoring against each
/// record's LLOQ. Shared by the eta-only and occasion-aware stochastic simulators so both apply
/// exactly the same record-state rules.
#[allow(clippy::too_many_arguments)]
fn add_residual_noise(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicate: usize,
    config: &SimulationConfig,
    predictions: Vec<crate::Prediction>,
    eta: &[f64],
    group: &[f64],
    mixture_class: Option<&SemanticId>,
    residual_streams: ResidualStreams,
    supplied: Option<&crate::simulation_draws::SubjectDraws>,
) -> Result<Vec<SimulatedRecord>> {
    let per_record = residual_streams == ResidualStreams::PerRecord;
    if per_record && config.with_residual_noise {
        for endpoint in 0..model.endpoint_count() {
            if crate::hidden_markov::is_hidden_markov(model.endpoint_residual(endpoint)) {
                return Err(MantraError::Unsupported(
                    "record-keyed residual draws: a hidden-Markov endpoint draws one latent path \
                     across its records, which has no per-record stream"
                        .into(),
                ));
            }
        }
    }
    let mut residual_rng = if config.with_residual_noise {
        Some(KeyedRng::new(
            config.seed,
            config.run_id.as_deref(),
            replicate,
            &subject.subject.0,
            "residual_error",
        ))
    } else {
        None
    };

    // A lagged endpoint conditions each draw on the previous *simulated* observation of its subject
    // and endpoint, by the same strict rule the data lag uses (issue #82, stage 6): only an
    // observation is a lag, so a simulated-censored, missing or excluded record restarts the chain.
    // The data lags the predictions arrive with came from the template records, not this draw.
    let uses_lag = model.uses_observed_lag();
    let mut chain: Vec<Option<(f64, f64)>> = vec![None; model.endpoint_count()];
    // A chain draws a latent path: one step per scored record of a single-endpoint chain, per
    // visit of a shared one (issue #386), an emission from the state reached (issue #82, stage 7).
    // Missing and excluded records take no step, as in scoring. `member_of[endpoint]` is the
    // endpoint's chain and its position among the chain's members.
    let mut member_of: Vec<Option<(usize, usize)>> = vec![None; model.endpoint_count()];
    let mut chains: Vec<crate::hidden_markov::ChainSampler> = Vec::new();
    let mut distances: Vec<Option<crate::geometric::Sampler>> =
        (0..model.endpoint_count()).map(|_| None).collect();
    for unit in crate::hidden_markov::units(model) {
        let members: Vec<&crate::Prediction> = unit.select(&predictions, |p| p);
        // A distance to the predicted curve is drawn record by record around the whole curve
        // (issue #501).
        if unit.geometric.is_some() {
            if config.with_residual_noise {
                distances[unit.members[0].0] = crate::geometric::Sampler::new(&unit, &members)?;
            }
            continue;
        }
        // The subject's expression logits (issue #385), from its records' state.
        let logits =
            if crate::hidden_markov::logit_states(unit.tables).is_empty() || members.is_empty() {
                Default::default()
            } else {
                crate::hidden_markov::subject_logits(unit.tables, unit.label, members)?
            };
        for (position, (endpoint, _)) in unit.members.iter().enumerate() {
            member_of[*endpoint] = Some((chains.len(), position));
        }
        chains.push(crate::hidden_markov::ChainSampler::new(&unit, logits)?);
    }
    let mut records = Vec::with_capacity(predictions.len());
    for mut pred in predictions {
        if crate::geometric::is_knot(pred.source_row) {
            continue;
        }
        let mut hidden_state = None;
        if per_record && config.with_residual_noise {
            residual_rng = Some(KeyedRng::new(
                config.seed,
                config.run_id.as_deref(),
                replicate,
                &subject.subject.0,
                &format!("residual_error/row/{}", pred.source_row),
            ));
        }
        if uses_lag {
            pred.lag = chain[pred.endpoint].map(|(value, time)| ObservedLag {
                value,
                dt: pred.time - time,
            });
        }
        let time_to_event = model.endpoints[pred.endpoint].time_to_event.is_some();
        let (simulated_observation, record_state) = match pred.record_state {
            // A time_to_event record was placed at its drawn event or censoring time before the
            // subject was predicted (issue #387): its value is that time, and nothing is drawn.
            PredictionRecordState::Observed | PredictionRecordState::Censored
                if time_to_event && config.with_residual_noise =>
            {
                (Some(pred.time), pred.record_state)
            }
            PredictionRecordState::Observed | PredictionRecordState::Censored => {
                if let (Some(rng), Some((index, member))) =
                    (residual_rng.as_mut(), member_of[pred.endpoint])
                {
                    let sampler = &mut chains[index];
                    if pred.record_state == PredictionRecordState::Censored {
                        if let Some(direction) = pred.censoring().direction() {
                            sampler.require_censoring(member, direction)?;
                        }
                    }
                    let (value, state) = sampler.draw(member, pred.prediction, pred.time, rng)?;
                    hidden_state = Some(state);
                    // A censored template record steps the chain and is re-derived against its limits
                    // like any other record: the emission was drawn from the state reached.
                    if is_censored(pred.censoring(), value) {
                        (Some(value), PredictionRecordState::Censored)
                    } else {
                        (Some(value), PredictionRecordState::Observed)
                    }
                } else if let (Some(rng), Some(sampler)) =
                    (residual_rng.as_mut(), &distances[pred.endpoint])
                {
                    let value = sampler.draw(pred.time, rng.sample_uniform())?;
                    (Some(value), PredictionRecordState::Observed)
                } else if let Some(rng) = residual_rng.as_mut() {
                    let residual = model.resolved_endpoint_residual(pred.endpoint, eta, group)?;
                    // A supplied draw at this record replaces its own (issue #326).
                    let noisy = match supplied.and_then(|draws| {
                        draws.measured(model, pred.time, pred.endpoint, pred.prediction, &residual)
                    }) {
                        Some(value) => value,
                        None => sample_observation_noise_at(
                            &residual,
                            pred.prediction,
                            &pred.likelihood_record(),
                            rng,
                        )
                        .map_err(|error| at_record(error, &pred))?,
                    };
                    if is_censored(pred.censoring(), noisy) {
                        (Some(noisy), PredictionRecordState::Censored)
                    } else {
                        (Some(noisy), PredictionRecordState::Observed)
                    }
                } else {
                    (Some(pred.prediction), pred.record_state)
                }
            }
            // An aggregate record's reported value is a summary of an underlying sample, so the
            // per-observation samplers above would draw it on the wrong scale: it is drawn from
            // the summary's own sampling distribution instead (issue #206). The record stays
            // aggregate, and its declared statistics — design data, like a sampling time — are
            // carried over rather than redrawn.
            PredictionRecordState::Aggregate => {
                match (residual_rng.as_mut(), pred.observation) {
                    // A template record with no reported summary is a censored one: its summary was
                    // not observed by design, so a replicate does not invent one, the same way a
                    // missing record stays missing.
                    (_, None) => (None, PredictionRecordState::Aggregate),
                    (Some(rng), Some(_)) => {
                        let residual =
                            model.resolved_endpoint_residual(pred.endpoint, eta, group)?;
                        let value = sample_aggregate_summary(
                            &residual,
                            pred.prediction,
                            &pred.likelihood_record(),
                            rng,
                        )
                        .map_err(|error| at_record(error, &pred))?;
                        (Some(value), PredictionRecordState::Aggregate)
                    }
                    (None, Some(_)) => (Some(pred.prediction), PredictionRecordState::Aggregate),
                }
            }
            // A grid record is missing in the design and sampled in the simulation, on its own
            // stream: it changes no draw of the design's records (issue #87).
            PredictionRecordState::Missing if config.grid_rows.contains(&pred.source_row) => {
                if member_of[pred.endpoint].is_some() {
                    return Err(MantraError::Unsupported(
                        "a time grid on a hidden-Markov endpoint: its latent path steps record by \
                         record, so grid samples would change the design's draws"
                            .into(),
                    ));
                }
                if config.with_residual_noise {
                    let mut rng = KeyedRng::new(
                        config.seed,
                        config.run_id.as_deref(),
                        replicate,
                        &subject.subject.0,
                        &format!("residual_error/grid/{}", pred.source_row),
                    );
                    let residual = model.resolved_endpoint_residual(pred.endpoint, eta, group)?;
                    let noisy = match supplied.and_then(|draws| {
                        draws.measured(model, pred.time, pred.endpoint, pred.prediction, &residual)
                    }) {
                        Some(value) => value,
                        None => sample_observation_noise_at(
                            &residual,
                            pred.prediction,
                            &pred.likelihood_record(),
                            &mut rng,
                        )
                        .map_err(|error| at_record(error, &pred))?,
                    };
                    (Some(noisy), PredictionRecordState::Observed)
                } else {
                    (Some(pred.prediction), PredictionRecordState::Observed)
                }
            }
            PredictionRecordState::Missing => (None, PredictionRecordState::Missing),
            PredictionRecordState::Excluded => (None, PredictionRecordState::Excluded),
        };
        let grid = config.grid_rows.contains(&pred.source_row);
        if uses_lag && !grid {
            chain[pred.endpoint] = match (record_state, simulated_observation) {
                (PredictionRecordState::Observed, Some(value)) => Some((value, pred.time)),
                _ => None,
            };
        }

        records.push(SimulatedRecord {
            replicate,
            subject: subject.subject.clone(),
            time: pred.time,
            source_row: pred.source_row,
            endpoint: (model.endpoint_count() > 1)
                .then(|| model.model.endpoints[pred.endpoint].id.clone()),
            prediction: pred.prediction,
            simulated_observation,
            record_state,
            lloq: pred.lloq,
            uloq: pred.uloq,
            hidden_state,
            cause: time_to_event
                .then(|| {
                    let of = subject.events.iter().find(|record| {
                        record.source_row == pred.source_row
                            && model.endpoint_index(record.endpoint.as_ref()).ok()
                                == Some(pred.endpoint)
                    })?;
                    crate::time_to_event::cause_of(model, pred.endpoint, of)
                })
                .flatten(),
            eta: eta.to_vec(),
            mixture_class: mixture_class.cloned(),
            grid,
        });
    }

    Ok(records)
}

/// How a subject's residual draws are keyed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResidualStreams {
    /// One stream per subject, consumed in record order (every simulator's default).
    PerSubject,
    /// One stream per record, keyed by its source row (issue #49): a record's draw does not depend
    /// on which other records the subject has, so two designs that share a record share its draw.
    PerRecord,
}

/// [`simulate_subject_stochastic`] with every residual draw on its own record-keyed stream
/// (issue #49): `residual_error/row/<source_row>` under the subject's id and `replicate`, so a
/// record's draw is the same whatever other records the design gives the subject, and whatever
/// time it is moved to. The random effects are drawn on the same `random_effects` stream as
/// [`simulate_subject_stochastic`]. This is what an experimental design's common random numbers
/// are built on; a hidden-Markov endpoint (one latent path across records) is refused by name.
pub fn simulate_subject_stochastic_record_keyed(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicate: usize,
    config: &SimulationConfig,
) -> Result<Vec<SimulatedRecord>> {
    crate::reject_occasion_level_random_effects(model, "simulate_subject_stochastic_record_keyed")?;
    crate::reject_group_level_random_effects(model, "simulate_subject_stochastic_record_keyed")?;
    if model.population_mixture.is_some() {
        return Err(MantraError::Unsupported(
            "simulate_subject_stochastic_record_keyed: a population mixture draws its class per \
             subject; record-keyed design draws are defined for single-class plans"
                .into(),
        ));
    }
    let (eta, placed) = crate::time_to_event::first_to_enter(subject, |draw| {
        let eta = if config.with_random_effects && model.eta_dimension() > 0 {
            let mut eta_rng = KeyedRng::new(
                config.seed,
                config.run_id.as_deref(),
                replicate,
                &subject.subject.0,
                &crate::time_to_event::origin_stream("random_effects", draw),
            );
            sample_eta(model.omega_lower()?, &mut eta_rng)
        } else {
            vec![0.0; model.eta_dimension()]
        };
        Ok(
            match crate::time_to_event::place_event_times(
                model, subject, replicate, config, &eta, draw,
            )? {
                PlacedEvents::AsDesigned => Some((eta, None)),
                PlacedEvents::Placed(drawn) => Some((eta, Some(drawn))),
                PlacedEvents::NeverEntered => None,
            },
        )
    })?;
    let subject = placed.as_ref().unwrap_or(subject);
    let predictions = predictions_with_grid(model, subject, &eta, config)?;
    add_residual_noise(
        model,
        subject,
        replicate,
        config,
        predictions,
        &eta,
        &[],
        None,
        ResidualStreams::PerRecord,
        None,
    )
}

/// One subject's occasion-aware stochastic simulation (issue #52 Stage 2): the latent vector drawn
/// for it, `[eta; kappa_group_0; ...; kappa_group_{K-1}]`, and its simulated records.
#[derive(Debug, Clone, PartialEq)]
pub struct OccasionAwareSimulatedSubject {
    pub latent: Vec<f64>,
    pub records: Vec<SimulatedRecord>,
}

/// [`simulate_subject_occasion_aware_stochastic_with_period`] with no period schedule — every
/// existing caller is unaffected by a model gaining a period-level block until it opts in,
/// mirroring `occasion_execution::simulate_subject_occasion_aware`'s own thin-wrapper contract.
pub fn simulate_subject_occasion_aware_stochastic(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &crate::occasions::SubjectOccasionSchedule,
    replicate: usize,
    config: &SimulationConfig,
) -> Result<OccasionAwareSimulatedSubject> {
    simulate_subject_occasion_aware_stochastic_with_period(
        model, subject, schedule, None, replicate, config,
    )
}

/// [`simulate_subject_occasion_aware_stochastic`], threading a period schedule (issue #81 Stage
/// 2a): draws `eta ~ N(0, Ω)` on the same `"random_effects"` stream the eta-only simulator uses,
/// then each occasion group's `kappa ~ N(0, Π)` independently on its own stream keyed by the
/// group's index and label, then — when `period_schedule` is `Some` — each *global* period
/// group's `period ~ N(0, Ρ)` independently on its own stream keyed by the period group's global
/// index and label, runs `simulate_subject_occasion_aware_with_period`, and adds residual noise
/// exactly as the eta-only simulator does. Sharing the eta and residual streams means an IOV
/// model and the same model without its occasion block draw identical eta and noise for a given
/// seed, so the two differ only through kappa/period.
pub fn simulate_subject_occasion_aware_stochastic_with_period(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &crate::occasions::SubjectOccasionSchedule,
    period_schedule: Option<&crate::occasions::SubjectPeriodSchedule>,
    replicate: usize,
    config: &SimulationConfig,
) -> Result<OccasionAwareSimulatedSubject> {
    crate::reject_occasion_or_period_residual_effect_bindings(
        model,
        "simulate_subject_occasion_aware_stochastic_with_period",
    )?;
    model.occasion_block.as_ref().ok_or_else(|| {
        MantraError::Validation(
            "simulate_subject_occasion_aware_stochastic needs an occasion-level block".into(),
        )
    })?;
    let q = model.eta_dimension();
    let latent =
        occasion_aware_latent(model, subject, schedule, period_schedule, replicate, config)?;
    refuse_grid(subject, config, "an occasion-aware simulation")?;
    crate::time_to_event::refuse(model, "an occasion-aware simulation")?;
    let predictions = crate::occasion_execution::simulate_subject_occasion_aware_with_period(
        model,
        subject,
        schedule,
        period_schedule,
        &latent,
        config.generic_ode_solver,
    )?;
    // `population_mixture` and an occasion-level random-effect block are mutually exclusive at
    // compile time (issue #175), so this occasion-aware path never sees a mixture-bearing plan.
    let records = add_residual_noise(
        model,
        subject,
        replicate,
        config,
        predictions,
        &latent[..q],
        &[],
        None,
        ResidualStreams::PerSubject,
        None,
    )?;
    Ok(OccasionAwareSimulatedSubject { latent, records })
}

/// The latent vector `[eta; kappa per occasion group; period effects per period group]` of one
/// simulated subject: drawn, or zero with the random effects off.
fn occasion_aware_latent(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &crate::occasions::SubjectOccasionSchedule,
    period_schedule: Option<&crate::occasions::SubjectPeriodSchedule>,
    replicate: usize,
    config: &SimulationConfig,
) -> Result<Vec<f64>> {
    if period_schedule.is_some() && model.period_block.is_none() {
        return Err(MantraError::Validation(
            "an occasion-aware simulation was given a period schedule but the model has no \
             period-level block"
                .into(),
        ));
    }
    let q = model.eta_dimension();
    if !config.with_random_effects {
        let periods = period_schedule.map_or(0, |periods| periods.group_count());
        let width = q
            + model.kappa_dimension() * schedule.group_count()
            + model.period_dimension() * periods;
        return Ok(vec![0.0; width]);
    }
    let stream = |purpose: &str| {
        KeyedRng::new(
            config.seed,
            config.run_id.as_deref(),
            replicate,
            &subject.subject.0,
            purpose,
        )
    };
    let mut latent = if q > 0 {
        sample_eta(model.omega_lower()?, &mut stream("random_effects"))
    } else {
        Vec::new()
    };
    let (occasion, period) = draw_occasion_levels(model, schedule, period_schedule, &stream)?;
    latent.extend(occasion.into_iter().chain(period).flatten());
    Ok(latent)
}

/// One draw of a subject's occasion and period effects: `kappa ~ N(0, Pi)` for each occasion group
/// and `N(0, Rho)` for each period group, every group on the stream `stream` gives for its index
/// and label.
#[allow(clippy::type_complexity)]
pub(crate) fn draw_occasion_levels(
    model: &ExecutableModelPlan,
    schedule: &crate::occasions::SubjectOccasionSchedule,
    period_schedule: Option<&crate::occasions::SubjectPeriodSchedule>,
    stream: &dyn Fn(&str) -> KeyedRng,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    let mut occasion = Vec::with_capacity(schedule.group_count());
    for group in &schedule.groups {
        occasion.push(if model.kappa_dimension() > 0 {
            let purpose = format!("occasion_random_effects:{}:{}", group.index, group.label);
            sample_eta(model.pi_lower()?, &mut stream(&purpose))
        } else {
            Vec::new()
        });
    }
    let mut period = Vec::new();
    let groups = period_schedule
        .iter()
        .flat_map(|periods| &periods.by_occasion)
        .flat_map(|within| &within.groups);
    for (index, group) in groups.enumerate() {
        period.push(if model.period_dimension() > 0 {
            let purpose = format!("period_random_effects:{index}:{}", group.label);
            sample_eta(model.rho_lower()?, &mut stream(&purpose))
        } else {
            Vec::new()
        });
    }
    Ok((occasion, period))
}

/// Group-aware sibling of [`simulate_subject_occasion_aware_stochastic_with_period`] (issue #81
/// axis 1 item C, phase C-xiv; period support added phase C-xv): `group` is this subject's
/// already-resolved, already-drawn flat group vector (see
/// `draw_group_values`/`group_vector_for_subject`) — drawn once per distinct group label at the
/// population level, not here, exactly mirroring `simulate_subject_stochastic_with_group`'s own
/// contract for the eta-only+group case. Otherwise identical to
/// `simulate_subject_occasion_aware_stochastic_with_period`: same eta/kappa_occasion/period draw
/// on the same streams, same residual-noise handling; only the deterministic kernel called
/// threads `group` alongside `period_schedule`.
pub fn simulate_subject_occasion_aware_stochastic_with_group(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &crate::occasions::SubjectOccasionSchedule,
    period_schedule: Option<&crate::occasions::SubjectPeriodSchedule>,
    replicate: usize,
    config: &SimulationConfig,
    group: &[f64],
) -> Result<OccasionAwareSimulatedSubject> {
    crate::reject_occasion_or_period_residual_effect_bindings(
        model,
        "simulate_subject_occasion_aware_stochastic_with_group",
    )?;
    model.occasion_block.as_ref().ok_or_else(|| {
        MantraError::Validation(
            "simulate_subject_occasion_aware_stochastic_with_group needs an occasion-level block"
                .into(),
        )
    })?;
    let q = model.eta_dimension();
    let latent =
        occasion_aware_latent(model, subject, schedule, period_schedule, replicate, config)?;
    let group: Vec<f64> = if config.with_random_effects {
        group.to_vec()
    } else {
        vec![0.0; group.len()]
    };
    crate::time_to_event::refuse(model, "an occasion-aware group simulation")?;
    let predictions =
        crate::occasion_execution::simulate_subject_occasion_aware_with_period_and_group(
            model,
            subject,
            schedule,
            period_schedule,
            &latent,
            &group,
            config.generic_ode_solver,
        )?;
    // `population_mixture` and an occasion-level random-effect block are mutually exclusive at
    // compile time (issue #175), so this occasion-aware path never sees a mixture-bearing plan.
    let records = add_residual_noise(
        model,
        subject,
        replicate,
        config,
        predictions,
        &latent[..q],
        &group,
        None,
        ResidualStreams::PerSubject,
        None,
    )?;
    Ok(OccasionAwareSimulatedSubject { latent, records })
}

pub(crate) fn classify_simulation_error(err: &MantraError) -> SimulationErrorKind {
    match err {
        MantraError::Numerical(msg) => {
            if msg.contains("residual error") || msg.contains("strictly positive prediction") {
                SimulationErrorKind::ObservationNoiseFailed
            } else if msg.contains("diverg") || msg.contains("step size") || msg.contains("NaN") {
                SimulationErrorKind::NumericalDivergence
            } else if msg.contains("prediction") {
                SimulationErrorKind::PredictionFailed
            } else if msg.contains("Cholesky") || msg.contains("positive definite") {
                SimulationErrorKind::EtaSamplingFailed
            } else {
                SimulationErrorKind::Other
            }
        }
        _ => SimulationErrorKind::Other,
    }
}

/// Executes stochastic population simulation across all replicates and subjects with
/// deterministic parallel Rayon scheduling and canonical reduction ordering, using the same
/// compiled `model` for every replicate. A thin wrapper around
/// `simulate_population_stochastic_with_replicate_models` (broadcasting `model` to every
/// replicate via `std::slice::from_ref`, at zero extra cost).
pub fn simulate_population_stochastic(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: &SimulationConfig,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<SimulationReport> {
    simulate_population_stochastic_with_replicate_models(
        std::slice::from_ref(model),
        population,
        config,
        policy,
        model_hash,
    )
}

/// Executes stochastic population simulation across all replicates and subjects, where each
/// replicate may use its own compiled model instead of one model shared by every replicate —
/// e.g. a per-replicate parameter-uncertainty draw supplied by a caller such as `mantra-fit`,
/// which sits downstream of this crate and so cannot be referenced from here. `replicate_models`
/// must have either exactly 1 entry (broadcast to every replicate) or exactly
/// `config.replicates.max(1)` entries (one model per replicate, in replicate order). Random-
/// effects/residual-noise stream keying (`(seed, run_id, replicate, subject_id, purpose)`) is
/// unaffected by which case applies: only which model's Omega/residual/fixed-effect values those
/// draws are applied against varies by replicate.
pub fn simulate_population_stochastic_with_replicate_models(
    replicate_models: &[ExecutableModelPlan],
    population: &SegmentedPopulation,
    config: &SimulationConfig,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<SimulationReport> {
    simulate_population_stochastic_replicates(
        replicate_models,
        population,
        config,
        policy,
        model_hash,
        0..config.replicates.max(1),
    )
}

/// [`simulate_population_stochastic_with_replicate_models`] over the replicates in `replicates`
/// only, a sub-range of `0..config.replicates.max(1)`. Every stream is keyed by its replicate's own
/// index, so the records of replicate `r` are the same whichever range it is simulated in: a caller
/// that consumes replicates as they come simulates them a range at a time and holds one range's
/// records, never all of them (issue #295). The report's `replicates` is the range's length.
pub fn simulate_population_stochastic_replicates(
    replicate_models: &[ExecutableModelPlan],
    population: &SegmentedPopulation,
    config: &SimulationConfig,
    policy: &RuntimePolicy,
    model_hash: &str,
    replicates: std::ops::Range<usize>,
) -> Result<SimulationReport> {
    simulate_population_stochastic_replicates_drawn(
        replicate_models,
        population,
        config,
        policy,
        model_hash,
        replicates,
        ReplicateDraws::None,
    )
}

/// [`simulate_population_stochastic`] with what its guards read and the draws a caller supplies
/// (issue #326, `crate::simulation_draws`). Supplied draws are one realization: they refuse more
/// than one replicate and a group-level plan. The report records what each subject's rules
/// generated and decided.
pub fn simulate_population_stochastic_drawn(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: &SimulationConfig,
    policy: &RuntimePolicy,
    model_hash: &str,
    draws: &crate::simulation_draws::DrawsRequest,
) -> Result<SimulationReport> {
    if let Some(supplied) = &draws.supplied {
        supplied.validate(model)?;
        if config.replicates > 1 {
            return Err(MantraError::Validation(
                "supplied draws are one realization of each subject; simulate one replicate with \
                 them (issue #326)"
                    .into(),
            ));
        }
    }
    simulate_population_stochastic_replicates_drawn(
        std::slice::from_ref(model),
        population,
        config,
        policy,
        model_hash,
        0..config.replicates.max(1),
        ReplicateDraws::Shared(draws),
    )
}

/// [`simulate_population_stochastic_with_replicate_models`] with each replicate's own supplied
/// draws (issue #304: a posterior predictive simulation of the sampled subjects, each replicate at
/// one posterior draw's effects). `replicate_draws` has one entry per replicate, each checked
/// against its replicate's model; a subject an entry does not name draws its effects as usual.
/// Every residual draw stays on its keyed stream, `(seed, run_id, replicate, subject, purpose)`.
pub fn simulate_population_stochastic_with_replicate_draws(
    replicate_models: &[ExecutableModelPlan],
    replicate_draws: &[crate::simulation_draws::DrawsRequest],
    population: &SegmentedPopulation,
    config: &SimulationConfig,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<SimulationReport> {
    let num_replicates = config.replicates.max(1);
    if replicate_draws.len() != num_replicates {
        return Err(MantraError::Validation(format!(
            "expected supplied draws for each of the {num_replicates} replicates, got {}",
            replicate_draws.len()
        )));
    }
    for (replicate, draws) in replicate_draws.iter().enumerate() {
        if let Some(supplied) = &draws.supplied {
            let model = if replicate_models.len() == 1 {
                &replicate_models[0]
            } else {
                replicate_models.get(replicate).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "expected 1 (broadcast) or {num_replicates} (one per replicate) replicate \
                         models, got {}",
                        replicate_models.len()
                    ))
                })?
            };
            supplied.validate(model)?;
        }
    }
    simulate_population_stochastic_replicates_drawn(
        replicate_models,
        population,
        config,
        policy,
        model_hash,
        0..num_replicates,
        ReplicateDraws::PerReplicate(replicate_draws),
    )
}

/// The replicate x subject tasks one batch of an installed back end holds.
const TASKS_AT_ONCE: usize = 1 << 17;

/// The draws a simulation's replicates read: none, one request for every replicate, or one each.
#[derive(Clone, Copy)]
enum ReplicateDraws<'a> {
    None,
    Shared(&'a crate::simulation_draws::DrawsRequest),
    PerReplicate(&'a [crate::simulation_draws::DrawsRequest]),
}

impl<'a> ReplicateDraws<'a> {
    fn of(self, replicate: usize) -> Option<&'a crate::simulation_draws::DrawsRequest> {
        match self {
            Self::None => None,
            Self::Shared(draws) => Some(draws),
            Self::PerReplicate(draws) => draws.get(replicate),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn simulate_population_stochastic_replicates_drawn(
    replicate_models: &[ExecutableModelPlan],
    population: &SegmentedPopulation,
    config: &SimulationConfig,
    policy: &RuntimePolicy,
    model_hash: &str,
    replicates: std::ops::Range<usize>,
    replicate_draws: ReplicateDraws<'_>,
) -> Result<SimulationReport> {
    // Issue #81 axis 1, phase 4b-i: a group-bearing replicate model is not rejected here — it is
    // resolved and drawn below instead, then dispatched through `simulate_subject_with_group`
    // rather than the ordinary eta-only path. Topology (`group_chain`'s covariate/parent
    // structure) is assumed identical across every replicate model, exactly like `Omega`'s own
    // dimension is; only the compiled `sigma_group` values may vary per replicate, the same way
    // `omega` itself may.
    //
    // Issue #81 axis 3 phase 3: a `Subject`/`Group`-level residual-effect binding is likewise not
    // rejected here regardless of `group_chain` — `simulate_subject_stochastic`/
    // `simulate_subject_stochastic_with_group` (via `add_residual_noise`) now apply it for real.
    // Only `Occasion`/`Period`-level bindings still reject explicitly.
    for model in replicate_models {
        crate::frem::experiment_for(model, config.frem_experiment)?;
        crate::reject_occasion_level_random_effects(model, "simulate_population_stochastic")?;
        crate::reject_occasion_or_period_residual_effect_bindings(
            model,
            "simulate_population_stochastic",
        )?;
        if model.group_chain.is_empty() {
            crate::reject_group_level_random_effects(model, "simulate_population_stochastic")?;
        }
    }
    let mut ordered_subjects: Vec<_> = population.subjects.iter().collect();
    ordered_subjects.sort_by(|left, right| left.subject.cmp(&right.subject));

    let num_replicates = config.replicates.max(1);
    if replicate_models.len() != 1 && replicate_models.len() != num_replicates {
        return Err(MantraError::Validation(format!(
            "expected 1 (broadcast) or {num_replicates} (one per replicate) replicate models, got {}",
            replicate_models.len()
        )));
    }
    let model_for = |replicate: usize| -> &ExecutableModelPlan {
        if replicate_models.len() == 1 {
            &replicate_models[0]
        } else {
            &replicate_models[replicate]
        }
    };
    if replicates.start > replicates.end || replicates.end > num_replicates {
        return Err(MantraError::Validation(format!(
            "replicate range {}..{} is not within the {num_replicates} replicates configured",
            replicates.start, replicates.end
        )));
    }

    let membership = group_membership::resolve_group_membership(&replicate_models[0], population)?;
    let group_draws_by_replicate: Vec<Vec<BTreeMap<String, Vec<f64>>>> =
        if membership.subject_group_path.is_empty() {
            Vec::new()
        } else {
            replicates
                .clone()
                .map(|replicate| {
                    draw_group_values(model_for(replicate), &membership, config, replicate)
                })
                .collect::<Result<_>>()?
        };
    let recorded: std::sync::Mutex<Vec<crate::model_events::SimulatedModelEvents>> =
        std::sync::Mutex::new(Vec::new());
    let frem_drawn: std::sync::Mutex<Vec<(usize, String, FremDrawn)>> =
        std::sync::Mutex::new(Vec::new());
    let keep = |replicate: usize, subject: &SubjectEvents, (records, drawn): DrawnRecords| {
        if let Some(drawn) = drawn {
            frem_drawn.lock().expect("a recording lock").push((
                replicate,
                subject.subject.0.clone(),
                drawn,
            ));
        }
        records
    };
    // One plan for every replicate is what the replicates can share a subject's program of. A FREM
    // plan is bound to each subject's covariates or cell, so it has none to share.
    let shared = match replicate_models {
        [model] if replicates.len() > 1 && model.frem().is_none() => {
            SharedPredictions::new(model, ordered_subjects.len(), config)
        }
        _ => None,
    };
    // Record what the subject's rules generated and decided in this replicate (issue #326; every
    // stochastic simulation since issue #399, where the CLI once wrote counts at the package's
    // values under this key instead).
    let with_events =
        |model: &ExecutableModelPlan,
         subject: &SubjectEvents,
         replicate: usize,
         draws: Option<&crate::simulation_draws::DrawsRequest>| {
            let (records, captured) = crate::model_events::capturing(|| {
                simulate_subject_stochastic_shared(model, subject, replicate, config, draws, None)
                    .map(|drawn| keep(replicate, subject, drawn))
            });
            if let Some((events, guards)) = captured {
                recorded.lock().expect("a recording lock").push(
                    crate::model_events::SimulatedModelEvents {
                        replicate,
                        subject: subject.subject.0.clone(),
                        events,
                        guards,
                    },
                );
            }
            records
        };
    let simulate_one =
        |replicate: usize, index: usize, subject: &SubjectEvents| -> Result<Vec<SimulatedRecord>> {
            let model = model_for(replicate);
            let draws = replicate_draws.of(replicate);
            if let Some(form) = crate::subject_unit::of(model) {
                // The subject is a group (issue #494): its records are its members'.
                crate::subject_unit::simulated_members(
                    form,
                    model,
                    subject,
                    replicate,
                    config,
                    draws,
                    |plan, member, own| with_events(plan, member, replicate, Some(own)),
                )
            } else if model.group_chain.is_empty() && !model.model_events.is_empty() {
                with_events(model, subject, replicate, draws)
            } else if model.group_chain.is_empty() {
                let shared = shared.as_ref().map(|shared| SharedSubject {
                    shared,
                    index,
                    subject,
                });
                simulate_subject_stochastic_shared(model, subject, replicate, config, draws, shared)
                    .map(|drawn| keep(replicate, subject, drawn))
            } else if draws.is_some() {
                Err(MantraError::Unsupported(
                    "measured guard reads and supplied draws are defined for single-level plans \
                     (issue #326)"
                        .into(),
                ))
            } else {
                let group = group_vector_for_subject(
                    &membership,
                    &group_draws_by_replicate[replicate - replicates.start],
                    &subject.subject,
                );
                simulate_subject_stochastic_with_group(model, subject, replicate, config, &group)
            }
        };

    let mut tasks = Vec::with_capacity(replicates.len() * ordered_subjects.len());
    for replicate in replicates.clone() {
        for (subj_idx, subject) in ordered_subjects.iter().enumerate() {
            tasks.push((replicate, subj_idx, *subject));
        }
    }
    // Issue #76: an aggregate count of the replicate x subject tasks done, never one per subject.
    let subjects_done = mantra_exec::progress::counter(
        mantra_exec::progress::Unit::SimulatedSubject,
        Some(tasks.len()),
    );

    // At an installed back end a task's solve is part of a batch over all of them. A unit of
    // subjects has a solve for each member, made one by one.
    let in_batches =
        crate::ode_batch::is_installed() && crate::subject_unit::of(model_for(0)).is_none();
    let batched = |work: &(dyn Fn(usize) -> Result<Vec<SimulatedRecord>> + Sync)| {
        let subjects: Vec<_> = tasks
            .iter()
            .map(|(replicate, _, subject)| (model_for(*replicate), *subject))
            .collect();
        let mut outcomes = Vec::with_capacity(tasks.len());
        for (part, subjects) in subjects.chunks(TASKS_AT_ONCE).enumerate() {
            let first = part * TASKS_AT_ONCE;
            let items: Vec<usize> = (0..subjects.len()).collect();
            outcomes.extend(crate::ode_batch::batched_predictions(
                REPLICATE_SUBJECT,
                &config.generic_ode_solver,
                subjects,
                &items,
                |item| work(first + item),
            )?);
            items.iter().for_each(|_| subjects_done.tick());
        }
        Ok::<_, MantraError>(outcomes)
    };

    let (all_records, failures, simulation_failure) = if policy.capture_subject_failures
        || config.capture_failures
    {
        let failed =
            |(replicate, _, subject): &(usize, usize, &SubjectEvents), err| SimulationFailure {
                replicate: *replicate,
                subject: subject.subject.clone(),
                error_kind: classify_simulation_error(&err),
                message: err.to_string(),
                eta: None,
            };
        type Outcomes = Vec<std::result::Result<Vec<SimulatedRecord>, SimulationFailure>>;
        let execute_simulation = || -> Result<Outcomes> {
            if in_batches {
                let outcomes = batched(&|at| simulate_one(tasks[at].0, tasks[at].1, tasks[at].2))?;
                return Ok(tasks
                    .iter()
                    .zip(outcomes)
                    .map(|(task, outcome)| outcome.map_err(|err| failed(task, err)))
                    .collect());
            }
            Ok(mantra_exec::map(REPLICATE_SUBJECT, &tasks, |task| {
                let outcome = simulate_one(task.0, task.1, task.2).map_err(|err| failed(task, err));
                subjects_done.tick();
                outcome
            }))
        };

        let results =
            crate::prepared::region(&population.subjects, policy.num_threads, execute_simulation)??;

        let mut records = Vec::new();
        let mut failures = Vec::new();
        for res in results {
            match res {
                Ok(rec) => records.extend(rec),
                Err(fail) => failures.push(fail),
            }
        }
        let sim_fail = if records.is_empty() && !failures.is_empty() {
            Some(format!("all {} simulation tasks failed", tasks.len()))
        } else {
            None
        };
        (records, failures, sim_fail)
    } else {
        let named = |(replicate, _, subject): &(usize, usize, &SubjectEvents), err| {
            MantraError::Numerical(format!(
                "replicate {} subject {} failed {}simulation: {} (hint: pass --capture-failures or set capture_failures/capture_subject_failures to true to accept this failure and record it in the report)",
                replicate,
                subject.subject.0,
                if config.frem_experiment.is_some() { "FREM " } else { "" },
                err
            ))
        };
        let execute_simulation = || -> Result<Vec<Vec<SimulatedRecord>>> {
            if in_batches {
                let outcomes = batched(&|at| simulate_one(tasks[at].0, tasks[at].1, tasks[at].2))?;
                return tasks
                    .iter()
                    .zip(outcomes)
                    .map(|(task, outcome)| outcome.map_err(|err| named(task, err)))
                    .collect();
            }
            mantra_exec::try_map(REPLICATE_SUBJECT, &tasks, |task| {
                let outcome = simulate_one(task.0, task.1, task.2);
                subjects_done.tick();
                outcome.map_err(|err| named(task, err))
            })
        };

        let results =
            crate::prepared::region(&population.subjects, policy.num_threads, execute_simulation)??;

        let mut records = Vec::with_capacity(results.iter().map(|r| r.len()).sum());
        for record_group in results {
            records.extend(record_group);
        }
        (records, Vec::new(), None)
    };

    let threads = policy
        .num_threads
        .unwrap_or_else(mantra_exec::current_threads);

    Ok(SimulationReport {
        schema_version: SIMULATION_REPORT_SCHEMA.into(),
        model_id: model_for(0).model.id.clone(),
        model_hash: model_hash.into(),
        provenance: SimulationProvenance {
            sample_grid: None,
            fitted_estimates: None,
            process_noise: None,
            event_processes: {
                let entry_law = crate::time_to_event::declared_entry_law(model_for(0), population);
                (entry_law.is_some() || config.follow_up_ends_at.is_some()).then(|| {
                    EventProcessProvenance {
                        entry_law,
                        follow_up_ends_at: config.follow_up_ends_at.clone(),
                    }
                })
            },
            rng_algorithm: "ChaCha8".into(),
            seed: config.seed,
            replicates: replicates.len(),
            with_random_effects: config.with_random_effects,
            with_residual_noise: config.with_residual_noise,
            execution: policy.execution.provenance(),
            threads,
        },
        records: all_records,
        failures,
        simulation_failure,
        model_events: {
            let mut recorded = recorded.into_inner().expect("a recording lock");
            recorded.sort_by(|a, b| (a.replicate, &a.subject).cmp(&(b.replicate, &b.subject)));
            recorded
        },
        segmentations: Vec::new(),
        frem: config.frem_experiment.map(|experiment| {
            let mut drawn = frem_drawn.into_inner().expect("a recording lock");
            drawn.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
            let (mut covariates, mut cells) = (Vec::new(), Vec::new());
            for (_, _, subject) in drawn {
                covariates.extend(subject.covariates);
                cells.extend(subject.cell);
            }
            Box::new(crate::frem::FremSimulation {
                experiment,
                experiment_description: experiment.description().into(),
                covariates,
                cells,
            })
        }),
    })
}

/// Occasion-aware counterpart of [`simulate_population_stochastic_with_replicate_models`] (issue
/// #184): every replicate model must declare an occasion-level random-effect block, and each
/// subject's latent draw is `[eta; kappa_group_0; ...; kappa_group_{K-1}; period_group_0; ...]`
/// via [`simulate_subject_occasion_aware_stochastic_with_period`] instead of
/// `simulate_subject_stochastic` (period groups present only when the model also declares a
/// period-level block, issue #81 Stage 2a). `replicate_models` follows the same
/// broadcast-or-one-per-replicate contract. Every subject's `SubjectOccasionSchedule` (and, when
/// applicable, `SubjectPeriodSchedule`) is built once, from `replicate_models[0]`'s occasion/
/// period rule — the rule itself never varies across an uncertainty draw's replicate models, only
/// `Pi`/`Rho`/fixed/omega/residual do (`apply_coordinates` only ever retracts those matrices,
/// never the rule).
pub fn simulate_population_occasion_aware_stochastic_with_replicate_models(
    replicate_models: &[ExecutableModelPlan],
    population: &SegmentedPopulation,
    config: &SimulationConfig,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<SimulationReport> {
    simulate_population_occasion_aware_stochastic_replicates(
        replicate_models,
        population,
        config,
        policy,
        model_hash,
        0..config.replicates.max(1),
    )
}

/// [`simulate_population_occasion_aware_stochastic_with_replicate_models`] over the replicates in
/// `replicates` only, as [`simulate_population_stochastic_replicates`] is to its own counterpart.
pub fn simulate_population_occasion_aware_stochastic_replicates(
    replicate_models: &[ExecutableModelPlan],
    population: &SegmentedPopulation,
    config: &SimulationConfig,
    policy: &RuntimePolicy,
    model_hash: &str,
    replicates: std::ops::Range<usize>,
) -> Result<SimulationReport> {
    simulate_occasion_population(
        replicate_models,
        population,
        config,
        policy,
        model_hash,
        replicates,
        None,
    )
}

/// How each replicate's subject is segmented in a simulation of an inferred occasion process
/// (issue #293): its segmentations under the request, and the prior they are drawn from.
type Segmenter<'a> =
    &'a (dyn Fn(usize, &SubjectEvents) -> Result<crate::occasions::SubjectOccasionSchedule> + Sync);

#[allow(clippy::too_many_arguments)]
fn simulate_occasion_population(
    replicate_models: &[ExecutableModelPlan],
    population: &SegmentedPopulation,
    config: &SimulationConfig,
    policy: &RuntimePolicy,
    model_hash: &str,
    replicates: std::ops::Range<usize>,
    segmenter: Option<Segmenter<'_>>,
) -> Result<SimulationReport> {
    crate::ode_batch::refuse_unbatched(
        "a simulation with occasion-level random effects has no batched form",
    )?;
    for model in replicate_models {
        if model.occasion_block.is_none() {
            return Err(MantraError::Validation(
                "simulate_population_occasion_aware_stochastic needs an occasion-level \
                 random-effect block on every replicate model; use simulate_population_stochastic \
                 for an eta-only model"
                    .into(),
            ));
        }
        // Issue #81 axis 1 item C, phase C-xiv: a group-bearing replicate model may now be
        // stochastically simulated together with an occasion block (mirrors the deterministic
        // combination, `occasion_execution::simulate_subject_occasion_aware_with_period_and_group`,
        // already in production since phase C-vii), but only within item C's existing scope — a
        // single, unparented group tier. `require_single_group_tier` is the same scope guard every
        // other item-C module uses, and a no-op when `group_chain` is empty.
        group_membership::require_single_group_tier(
            model,
            "simulate_population_occasion_aware_stochastic",
        )?;
        // Issue #81 axis 3 phase 3: `Subject`/`Group`-level residual-effect bindings are applied
        // for real by `simulate_subject_occasion_aware_stochastic_with_period`/`_with_group`
        // below; only `Occasion`/`Period`-level bindings still reject explicitly.
        crate::reject_occasion_or_period_residual_effect_bindings(
            model,
            "simulate_population_occasion_aware_stochastic",
        )?;
    }
    let mut ordered_subjects: Vec<_> = population.subjects.iter().collect();
    ordered_subjects.sort_by(|left, right| left.subject.cmp(&right.subject));

    let num_replicates = config.replicates.max(1);
    if replicate_models.len() != 1 && replicate_models.len() != num_replicates {
        return Err(MantraError::Validation(format!(
            "expected 1 (broadcast) or {num_replicates} (one per replicate) replicate models, got {}",
            replicate_models.len()
        )));
    }
    let model_for = |replicate: usize| -> &ExecutableModelPlan {
        if replicate_models.len() == 1 {
            &replicate_models[0]
        } else {
            &replicate_models[replicate]
        }
    };
    if replicates.start > replicates.end || replicates.end > num_replicates {
        return Err(MantraError::Validation(format!(
            "replicate range {}..{} is not within the {num_replicates} replicates configured",
            replicates.start, replicates.end
        )));
    }

    // Issue #81 axis 1 item C, phase C-xiv: resolved and drawn once per distinct group label,
    // exactly mirroring `simulate_population_stochastic_with_replicate_models`'s own eta-only+
    // group handling above — a group draw is shared across every subject resolving to the same
    // label, regardless of occasion/period structure.
    let membership = group_membership::resolve_group_membership(&replicate_models[0], population)?;
    let group_draws_by_replicate: Vec<Vec<BTreeMap<String, Vec<f64>>>> =
        if membership.subject_group_path.is_empty() {
            Vec::new()
        } else {
            replicates
                .clone()
                .map(|replicate| {
                    draw_group_values(model_for(replicate), &membership, config, replicate)
                })
                .collect::<Result<_>>()?
        };

    // An observed rule's schedules are the subjects' own; an inferred process's are drawn per
    // replicate by `segmenter` (issue #293).
    let mut schedules = Vec::with_capacity(ordered_subjects.len());
    if segmenter.is_none() {
        let rule = &replicate_models[0]
            .occasion_block
            .as_ref()
            .expect("checked above")
            .observed_rule("occasion-aware simulation")?;
        for subject in ordered_subjects.iter().copied() {
            schedules.push(crate::occasions::build_subject_schedule(rule, subject)?);
        }
    }

    // Issue #81 Stage 2a: built once per subject, reusing the occasion schedule just resolved
    // above, exactly mirroring `schedules`' own once-per-subject construction — only when
    // `replicate_models[0]` declares a period-level block; `None` for every other model, so a
    // model with no period block draws exactly as it did before this block existed.
    let period_schedules: Vec<Option<crate::occasions::SubjectPeriodSchedule>> =
        match &replicate_models[0].period_block {
            Some(period_block) => ordered_subjects
                .iter()
                .zip(schedules.iter())
                .map(|(subject, schedule)| {
                    crate::occasions::build_subject_period_schedule(
                        schedule,
                        &period_block.rule,
                        subject,
                    )
                    .map(Some)
                })
                .collect::<Result<_>>()?,
            None => vec![None; ordered_subjects.len()],
        };

    let simulate_one = |replicate: usize,
                        subj_idx: usize,
                        subject: &SubjectEvents|
     -> Result<Vec<SimulatedRecord>> {
        let model = model_for(replicate);
        let period_schedule = period_schedules[subj_idx].as_ref();
        if let Some(segmenter) = segmenter {
            let schedule = segmenter(replicate, subject)?;
            return simulate_subject_occasion_aware_stochastic_with_period(
                model, subject, &schedule, None, replicate, config,
            )
            .map(|occasion| occasion.records);
        }
        if model.group_chain.is_empty() {
            simulate_subject_occasion_aware_stochastic_with_period(
                model,
                subject,
                &schedules[subj_idx],
                period_schedule,
                replicate,
                config,
            )
            .map(|occasion| occasion.records)
        } else {
            let group = group_vector_for_subject(
                &membership,
                &group_draws_by_replicate[replicate - replicates.start],
                &subject.subject,
            );
            simulate_subject_occasion_aware_stochastic_with_group(
                model,
                subject,
                &schedules[subj_idx],
                period_schedule,
                replicate,
                config,
                &group,
            )
            .map(|occasion| occasion.records)
        }
    };

    let mut tasks = Vec::with_capacity(replicates.len() * ordered_subjects.len());
    for replicate in replicates.clone() {
        for (subj_idx, subject) in ordered_subjects.iter().enumerate() {
            tasks.push((replicate, subj_idx, *subject));
        }
    }
    // Issue #76: an aggregate count of the replicate x subject tasks done, never one per subject.
    let subjects_done = mantra_exec::progress::counter(
        mantra_exec::progress::Unit::SimulatedSubject,
        Some(tasks.len()),
    );

    let (all_records, failures, simulation_failure) = if policy.capture_subject_failures
        || config.capture_failures
    {
        let execute_simulation =
            || -> Vec<std::result::Result<Vec<SimulatedRecord>, SimulationFailure>> {
                mantra_exec::map(
                    REPLICATE_SUBJECT,
                    &tasks,
                    |(replicate, subj_idx, subject)| {
                        let outcome = simulate_one(*replicate, *subj_idx, subject);
                        subjects_done.tick();
                        outcome.map_err(|err| SimulationFailure {
                            replicate: *replicate,
                            subject: subject.subject.clone(),
                            error_kind: classify_simulation_error(&err),
                            message: err.to_string(),
                            eta: None,
                        })
                    },
                )
            };

        let results =
            crate::prepared::region(&population.subjects, policy.num_threads, execute_simulation)?;

        let mut records = Vec::new();
        let mut failures = Vec::new();
        for res in results {
            match res {
                Ok(rec) => records.extend(rec),
                Err(fail) => failures.push(fail),
            }
        }
        let sim_fail = if records.is_empty() && !failures.is_empty() {
            Some(format!("all {} simulation tasks failed", tasks.len()))
        } else {
            None
        };
        (records, failures, sim_fail)
    } else {
        let execute_simulation = || -> Result<Vec<Vec<SimulatedRecord>>> {
            mantra_exec::try_map(
                REPLICATE_SUBJECT,
                &tasks,
                |(replicate, subj_idx, subject)| {
                    let outcome = simulate_one(*replicate, *subj_idx, subject);
                    subjects_done.tick();
                    outcome.map_err(|err| {
                        MantraError::Numerical(format!(
                            "replicate {} subject {} failed simulation: {} (hint: pass --capture-failures or set capture_failures/capture_subject_failures to true to accept this failure and record it in the report)",
                            replicate, subject.subject.0, err
                        ))
                    })
                },
            )
        };

        let results =
            crate::prepared::region(&population.subjects, policy.num_threads, execute_simulation)??;

        let mut records = Vec::with_capacity(results.iter().map(|r| r.len()).sum());
        for record_group in results {
            records.extend(record_group);
        }
        (records, Vec::new(), None)
    };

    let threads = policy
        .num_threads
        .unwrap_or_else(mantra_exec::current_threads);

    Ok(SimulationReport {
        frem: None,
        schema_version: SIMULATION_REPORT_SCHEMA.into(),
        model_id: model_for(0).model.id.clone(),
        model_hash: model_hash.into(),
        provenance: SimulationProvenance {
            sample_grid: None,
            fitted_estimates: None,
            process_noise: None,
            event_processes: None,
            rng_algorithm: "ChaCha8".into(),
            seed: config.seed,
            replicates: replicates.len(),
            with_random_effects: config.with_random_effects,
            with_residual_noise: config.with_residual_noise,
            execution: policy.execution.provenance(),
            threads,
        },
        records: all_records,
        failures,
        simulation_failure,
        model_events: Vec::new(),
        segmentations: Vec::new(),
    })
}

/// A simulation of a plan with an inferred occasion process (issue #293,
/// `docs/segmented-iov.md`): each replicate's subject draws its segmentation from its own prior
/// over the segmentations `support` admits on its design (a count, then a cut set uniformly among
/// those with that count, by inverse CDF on the subject's `segmentation` stream), then its effects
/// and residuals exactly as an observed-rule simulation does under that segmentation's schedule.
/// The drawn segmentations are the report's `segmentations`, in replicate then subject order.
pub fn simulate_population_segmented_stochastic(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    support: &crate::segmentation::SegmentationSupport,
    config: &SimulationConfig,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<SimulationReport> {
    let process = model
        .occasion_block
        .as_ref()
        .and_then(|block| block.inferred())
        .ok_or_else(|| {
            MantraError::Validation(
                "a segmented simulation needs a plan with an inferred_occasion block (issue #293)"
                    .into(),
            )
        })?;
    let probabilities = process.count_law.probabilities().to_vec();
    let mut by_subject = BTreeMap::new();
    for subject in &population.subjects {
        let found = crate::segmentation::enumerate_segmentations(subject, process, support)?;
        let prior = crate::segmentation::SegmentationPrior::new(
            &subject.subject.0,
            &probabilities,
            &found.admissible_by_count,
            process.inadmissible_count,
        )?;
        by_subject.insert(subject.subject.clone(), (found, prior));
    }
    let draw = |replicate: usize, subject: &SubjectEvents| {
        let (found, prior) = &by_subject[&subject.subject];
        let mut rng = KeyedRng::new(
            config.seed,
            config.run_id.as_deref(),
            replicate,
            &subject.subject.0,
            "segmentation",
        );
        crate::segmentation::draw_segmentation(found, prior, rng.sample_uniform())
    };
    let segmenter = |replicate: usize, subject: &SubjectEvents| {
        crate::occasions::SubjectOccasionSchedule::from_cuts(
            subject,
            &draw(replicate, subject).cuts,
        )
    };
    let mut report = simulate_occasion_population(
        std::slice::from_ref(model),
        population,
        config,
        policy,
        model_hash,
        0..config.replicates.max(1),
        Some(&segmenter),
    )?;
    let mut ordered: Vec<_> = population.subjects.iter().collect();
    ordered.sort_by(|left, right| left.subject.cmp(&right.subject));
    let mut drawn = Vec::new();
    for replicate in 0..config.replicates.max(1) {
        for subject in &ordered {
            let segmentation = draw(replicate, subject);
            drawn.push(crate::segmentation::SimulatedSegmentation {
                replicate,
                subject: subject.subject.0.clone(),
                count: segmentation.count(),
                cuts: segmentation.source_rows.clone(),
            });
        }
    }
    report.segmentations = drawn;
    Ok(report)
}

/// Occasion-aware counterpart of [`simulate_population_stochastic`]: broadcasts `model` (which
/// must declare an occasion-level random-effect block) to every replicate via
/// [`simulate_population_occasion_aware_stochastic_with_replicate_models`].
pub fn simulate_population_occasion_aware_stochastic(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: &SimulationConfig,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<SimulationReport> {
    simulate_population_occasion_aware_stochastic_with_replicate_models(
        std::slice::from_ref(model),
        population,
        config,
        policy,
        model_hash,
    )
}

/// The index a uniform `u` in `[0, 1)` selects from `weights` by inverse CDF: the first index whose
/// cumulative weight exceeds `u`, the last where rounding leaves the sum below it. A mixture's class
/// (issue #175) and a support distribution's point (issue #304) are drawn by it.
pub fn inverse_cdf_index(weights: &[f64], u: f64) -> usize {
    let mut cumulative = 0.0;
    for (index, &weight) in weights.iter().enumerate() {
        cumulative += weight;
        if u < cumulative {
            return index;
        }
    }
    weights.len().saturating_sub(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Site "A" and study "A" are two groups. On one stream their standard normal draws would be
    /// the same number, and the two effects perfectly correlated.
    #[test]
    fn a_label_two_tiers_share_names_two_independent_draws() {
        let labels = [
            vec!["A".to_string(), "B".to_string()],
            vec!["A".to_string(), "C".to_string()],
        ];
        assert_eq!(group_stream(&labels, 0, "A"), GROUP_STREAM);
        assert_eq!(group_stream(&labels, 1, "C"), GROUP_STREAM);
        assert_ne!(group_stream(&labels, 1, "A"), GROUP_STREAM);
    }
    use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord};
    use mantra_model::{
        AdministrationRoute, Endpoint, IndividualParameter, ObservationLikelihood, ParameterDomain,
        ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock, ScientificModel,
        StructuralComponent,
    };
    use mantra_types::Unit;
    use std::collections::BTreeMap;

    /// Fails for a shared program that differs from the per-subject prediction in any field of any
    /// record, for one a replicate changed for the next, and for a sweep that shares nothing.
    #[test]
    fn a_subject_s_shared_program_predicts_what_the_subject_s_own_pass_does() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut directories: Vec<_> = std::fs::read_dir(root.join("validation"))
            .unwrap()
            .map(|entry| entry.unwrap().path().join("fixtures"))
            .chain(std::iter::once(root.join("fixtures")))
            .filter(|directory| directory.is_dir())
            .collect();
        directories.sort();
        let files = |directory: &std::path::Path, suffix: &str| -> Vec<std::path::PathBuf> {
            let mut paths: Vec<_> = std::fs::read_dir(directory)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .filter(|path| path.to_string_lossy().ends_with(suffix))
                .collect();
            paths.sort();
            paths
        };
        let config = SimulationConfig {
            replicates: 3,
            ..Default::default()
        };
        let policy = RuntimePolicy::default();
        let (mut shared_passes, mut own_passes, mut reports) = (0, 0, 0);
        for directory in directories {
            let populations: Vec<_> = files(&directory, ".events.json")
                .iter()
                .filter_map(|path| {
                    let document =
                        mantra_data::load_event_document(&std::fs::read(path).unwrap()).ok()?;
                    let mut found = mantra_data::compile_event_document(&document.document).ok()?;
                    found.subjects.truncate(2);
                    Some(found)
                })
                .collect();
            for path in files(&directory, ".model.json") {
                let Some(plan) = mantra_model::load_model_package(&std::fs::read(&path).unwrap())
                    .ok()
                    .and_then(|loaded| loaded.package.compile().ok())
                else {
                    continue;
                };
                let Some(shared) = SharedPredictions::new(&plan, 1, &config) else {
                    continue;
                };
                for population in &populations {
                    for subject in &population.subjects {
                        let shared = SharedPredictions {
                            model: shared.model,
                            program: crate::kernel_program::ValueProgram::new(
                                &plan,
                                config.generic_ode_solver,
                            )
                            .unwrap(),
                            subjects: vec![std::sync::OnceLock::new()],
                        };
                        let at = SharedSubject {
                            shared: &shared,
                            index: 0,
                            subject,
                        };
                        for scale in [0.0, 0.31, -0.7, 0.0] {
                            let eta = vec![scale; plan.eta_dimension()];
                            match at.predictions(&plan, subject, &eta) {
                                Some(found) => {
                                    let expected = simulate_subject_predictions(
                                        &plan,
                                        subject,
                                        &eta,
                                        config.generic_ode_solver,
                                    )
                                    .unwrap();
                                    assert_eq!(
                                        format!("{found:?}"),
                                        format!("{expected:?}"),
                                        "{} at {scale}",
                                        path.display()
                                    );
                                    shared_passes += 1;
                                }
                                None => own_passes += 1,
                            }
                        }
                    }
                    let Ok(report) =
                        simulate_population_stochastic(&plan, population, &config, &policy, "hash")
                    else {
                        continue;
                    };
                    if !plan.group_chain.is_empty() {
                        continue;
                    }
                    let mut subjects: Vec<_> = population.subjects.iter().collect();
                    subjects.sort_by(|a, b| a.subject.cmp(&b.subject));
                    let expected: Vec<_> = (0..config.replicates)
                        .flat_map(|replicate| {
                            subjects.iter().map(move |subject| (replicate, subject))
                        })
                        .flat_map(|(replicate, subject)| {
                            simulate_subject_stochastic(&plan, subject, replicate, &config).unwrap()
                        })
                        .collect();
                    assert_eq!(
                        format!("{:?}", report.records),
                        format!("{expected:?}"),
                        "{}",
                        path.display()
                    );
                    reports += 1;
                }
            }
        }
        println!("{shared_passes} shared, {own_passes} own, {reports} reports");
        assert!(
            shared_passes > 1_000 && reports > 100,
            "{shared_passes} shared passes, {reports} reports"
        );
    }

    fn test_model() -> ExecutableModelPlan {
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
            id: SemanticId("one_cpt".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 10.0,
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
                level: Default::default(),
                id: SemanticId("omega".into()),
                effects: vec![SemanticId("eta_CL".into()), SemanticId("eta_V".into())],
                covariance: vec![vec![0.09, 0.0], vec![0.0, 0.16]],
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_ind".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: mantra_model::Expression::Multiply {
                        args: vec![
                            mantra_model::Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            mantra_model::Expression::Exp {
                                arg: Box::new(mantra_model::Expression::RandomEffect {
                                    id: SemanticId("eta_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_ind".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: mantra_model::Expression::Multiply {
                        args: vec![
                            mantra_model::Expression::Fixed {
                                id: SemanticId("V".into()),
                            },
                            mantra_model::Expression::Exp {
                                arg: Box::new(mantra_model::Expression::RandomEffect {
                                    id: SemanticId("eta_V".into()),
                                }),
                            },
                        ],
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                initial_state: Default::default(),
                id: SemanticId("central".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_ind".into()),
                volume: SemanticId("V_ind".into()),
                absorption_rate: None,
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("cp".into()),
                component: SemanticId("central".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("sigma_add".into()),
                },
            }],
            interface: None,
        };
        let package = mantra_model::ModelPackage {
            schema_version: mantra_model::MODEL_PACKAGE_SCHEMA.into(),
            capability_requirements: vec![],
            scientific_model: model,
            data_bindings: vec![],
            extensions: std::collections::BTreeMap::new(),
        };
        package.compile().unwrap()
    }

    fn test_population() -> SegmentedPopulation {
        let records = vec![
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("ID001".into()),
                time: 0.0,
                order: None,
                source_row: 0,
                event: EventKind::BolusDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("ID001".into()),
                time: 1.0,
                order: None,
                source_row: 1,
                event: EventKind::Observation { value: 1.5 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("ID001".into()),
                time: 2.0,
                order: None,
                source_row: 2,
                event: EventKind::Observation { value: 1.2 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("ID002".into()),
                time: 0.0,
                order: None,
                source_row: 3,
                event: EventKind::BolusDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("ID002".into()),
                time: 1.0,
                order: None,
                source_row: 4,
                event: EventKind::Observation { value: 1.6 },
            },
        ];
        compile_events(&records).unwrap()
    }

    /// `test_model`, with `CL_ind` rewritten to pick a class-specific typical value via
    /// `mixture_condition` (2.0 vs 50.0 L/h — deliberately far apart so a class mix-up is
    /// unmistakable in a predicted concentration) and a 2-class `population_mixture` declared
    /// (issue #175).
    fn mixture_test_model() -> ExecutableModelPlan {
        use mantra_model::{
            Expression, MixtureClass, MixtureConditionTarget, MixtureWeights, PopulationMixture,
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
            population_mixture: Some(PopulationMixture {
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
            }),
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("one_cpt_mixture".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 50.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("sigma_add".into()),
                    value: 0.01,
                    unit: Unit::new("mg/L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("omega".into()),
                effects: vec![SemanticId("eta_CL".into()), SemanticId("eta_V".into())],
                covariance: vec![vec![0.01, 0.0], vec![0.0, 0.01]],
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_ind".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::MixtureCondition {
                                target: Box::new(MixtureConditionTarget {
                                    mixture: SemanticId("COHORT".into()),
                                    equal_to: Some(SemanticId("SLOW".into())),
                                    not_equal_to: None,
                                }),
                                then: Box::new(Expression::Constant { value: 2.0 }),
                                otherwise: Box::new(Expression::Constant { value: 50.0 }),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("eta_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_ind".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("V".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("eta_V".into()),
                                }),
                            },
                        ],
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                initial_state: Default::default(),
                id: SemanticId("central".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_ind".into()),
                volume: SemanticId("V_ind".into()),
                absorption_rate: None,
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("cp".into()),
                component: SemanticId("central".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("sigma_add".into()),
                },
            }],
            interface: None,
        };
        let package = mantra_model::ModelPackage {
            schema_version: mantra_model::MODEL_PACKAGE_SCHEMA.into(),
            capability_requirements: vec![],
            scientific_model: model,
            data_bindings: vec![],
            extensions: std::collections::BTreeMap::new(),
        };
        package.compile().unwrap()
    }

    fn mixture_test_subject() -> SubjectEvents {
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
                    event: EventKind::BolusDose { amount: 100.0 },
                },
                EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: 4.0,
                    order: None,
                    source_row: 1,
                    event: EventKind::Observation { value: 0.0 },
                },
            ],
        }
    }

    #[test]
    fn simulate_subject_stochastic_draws_and_reports_a_mixture_class() {
        let plan = mixture_test_model();
        let subject = mixture_test_subject();
        let config = SimulationConfig {
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
            seed: 7,
            replicates: 1,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: None,
            capture_failures: false,
            generic_ode_solver: Default::default(),
        };
        let records = simulate_subject_stochastic(&plan, &subject, 0, &config).unwrap();
        assert!(!records.is_empty());
        let class = records[0]
            .mixture_class
            .clone()
            .expect("mixture_class reported");
        assert!(class.0 == "SLOW" || class.0 == "FAST");
        // Every record from one subject/replicate belongs to the same drawn class.
        for record in &records {
            assert_eq!(record.mixture_class.as_ref(), Some(&class));
        }
    }

    /// Two replicates for the same subject with the same seed/run_id but different replicate
    /// indices draw independent classes (via the `"mixture_class"` stream's own
    /// `replicate`-keyed derivation) — over enough replicates, both classes should appear, given
    /// 50/50 weights.
    #[test]
    fn simulate_subject_stochastic_mixture_class_draw_is_deterministic_and_varies_by_replicate() {
        let plan = mixture_test_model();
        let subject = mixture_test_subject();
        let config = SimulationConfig {
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
            seed: 123,
            replicates: 1,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: None,
            capture_failures: false,
            generic_ode_solver: Default::default(),
        };
        let mut classes = std::collections::BTreeSet::new();
        for replicate in 0..20 {
            let records = simulate_subject_stochastic(&plan, &subject, replicate, &config).unwrap();
            let class = records[0].mixture_class.clone().unwrap();
            classes.insert(class.0);
            // Determinism: re-running the same replicate draws the same class.
            let again = simulate_subject_stochastic(&plan, &subject, replicate, &config).unwrap();
            assert_eq!(records[0].mixture_class, again[0].mixture_class);
        }
        assert_eq!(
            classes,
            ["FAST".to_string(), "SLOW".to_string()]
                .into_iter()
                .collect()
        );
    }

    #[test]
    fn stochastic_simulation_recovers_moments() {
        let omega = vec![vec![0.09, 0.03], vec![0.03, 0.16]];
        let lower = cholesky(&omega).unwrap();
        let mut rng = KeyedRng::new(42, None, 0, "test", "eta");
        let n = 30_000;
        let mut sum = [0.0, 0.0];
        let mut cov = [[0.0, 0.0], [0.0, 0.0]];
        for _ in 0..n {
            let eta = sample_eta(&lower, &mut rng);
            sum[0] += eta[0];
            sum[1] += eta[1];
            cov[0][0] += eta[0] * eta[0];
            cov[0][1] += eta[0] * eta[1];
            cov[1][0] += eta[1] * eta[0];
            cov[1][1] += eta[1] * eta[1];
        }
        let mean = [sum[0] / n as f64, sum[1] / n as f64];
        let s00 = cov[0][0] / n as f64 - mean[0] * mean[0];
        let s01 = cov[0][1] / n as f64 - mean[0] * mean[1];
        let s11 = cov[1][1] / n as f64 - mean[1] * mean[1];

        assert!(mean[0].abs() < 0.015);
        assert!(mean[1].abs() < 0.015);
        assert!((s00 - 0.09).abs() < 0.015);
        assert!((s01 - 0.03).abs() < 0.015);
        assert!((s11 - 0.16).abs() < 0.015);
    }

    #[test]
    fn subject_stream_isolation_holds() {
        let plan = test_model();
        let pop = test_population();
        let config = SimulationConfig {
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
            seed: 999,
            replicates: 2,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: None,
            capture_failures: false,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
        };
        let policy = RuntimePolicy::default();

        let report_full =
            simulate_population_stochastic(&plan, &pop, &config, &policy, "test_hash").unwrap();

        // Simulate only subject ID002 directly
        let id002_subj = pop
            .subjects
            .iter()
            .find(|s| s.subject.0 == "ID002")
            .unwrap();
        let direct_rep0 = simulate_subject_stochastic(&plan, id002_subj, 0, &config).unwrap();
        let direct_rep1 = simulate_subject_stochastic(&plan, id002_subj, 1, &config).unwrap();

        let full_id002_rep0: Vec<_> = report_full
            .records
            .iter()
            .filter(|r| r.subject.0 == "ID002" && r.replicate == 0)
            .cloned()
            .collect();
        let full_id002_rep1: Vec<_> = report_full
            .records
            .iter()
            .filter(|r| r.subject.0 == "ID002" && r.replicate == 1)
            .cloned()
            .collect();

        assert_eq!(direct_rep0, full_id002_rep0);
        assert_eq!(direct_rep1, full_id002_rep1);
    }

    #[test]
    fn parallel_simulation_is_bitwise_identical_across_thread_counts() {
        let plan = test_model();
        let pop = test_population();
        let config = SimulationConfig {
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
            seed: 777,
            replicates: 5,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: None,
            capture_failures: false,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
        };

        let policy_1 = RuntimePolicy {
            num_threads: Some(1),
            ..RuntimePolicy::default()
        };
        let policy_4 = RuntimePolicy {
            num_threads: Some(4),
            ..RuntimePolicy::default()
        };

        let report_1 =
            simulate_population_stochastic(&plan, &pop, &config, &policy_1, "hash").unwrap();
        let report_4 =
            simulate_population_stochastic(&plan, &pop, &config, &policy_4, "hash").unwrap();

        assert_eq!(report_1.records, report_4.records);
    }

    #[test]
    fn replicate_models_broadcast_matches_shared_model_call() {
        let plan = test_model();
        let pop = test_population();
        let config = SimulationConfig {
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
            seed: 555,
            replicates: 3,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: None,
            capture_failures: false,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
        };
        let policy = RuntimePolicy::default();

        let via_shared =
            simulate_population_stochastic(&plan, &pop, &config, &policy, "hash").unwrap();
        let via_broadcast = simulate_population_stochastic_with_replicate_models(
            std::slice::from_ref(&plan),
            &pop,
            &config,
            &policy,
            "hash",
        )
        .unwrap();

        assert_eq!(via_shared, via_broadcast);
    }

    #[test]
    fn distinct_replicate_models_produce_distinct_predictions() {
        let plan = test_model();
        let pop = test_population();

        let named = plan.fixed_parameter_values();
        let cl_index = named
            .iter()
            .position(|(name, _)| name == "CL")
            .expect("CL is a fixed parameter of test_model");
        let mut doubled_cl_coordinates = plan.fixed_log_coordinates();
        doubled_cl_coordinates[cl_index] += math::ln(2.0_f64);
        let plan_high_cl = plan
            .with_fixed_log_coordinates(&doubled_cl_coordinates)
            .unwrap();

        let config = SimulationConfig {
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
            seed: 111,
            replicates: 2,
            with_random_effects: false,
            with_residual_noise: false,
            run_id: None,
            capture_failures: false,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
        };
        let policy = RuntimePolicy::default();

        let report = simulate_population_stochastic_with_replicate_models(
            &[plan.clone(), plan_high_cl.clone()],
            &pop,
            &config,
            &policy,
            "hash",
        )
        .unwrap();

        let rep0: Vec<_> = report
            .records
            .iter()
            .filter(|r| r.replicate == 0 && r.subject.0 == "ID001")
            .cloned()
            .collect();
        let rep1: Vec<_> = report
            .records
            .iter()
            .filter(|r| r.replicate == 1 && r.subject.0 == "ID001")
            .cloned()
            .collect();
        assert_eq!(rep0.len(), rep1.len());
        assert!(rep0
            .iter()
            .zip(&rep1)
            .any(|(a, b)| (a.prediction - b.prediction).abs() > 1e-9));

        // Doubling CL for an IV bolus one-compartment model strictly lowers concentration at
        // every post-dose observation time, independent of the exact kinetics.
        for (a, b) in rep0.iter().zip(&rep1) {
            if a.time > 0.0 {
                assert!(b.prediction < a.prediction);
            }
        }

        let direct_rep1 = simulate_subject_stochastic(
            &plan_high_cl,
            pop.subjects
                .iter()
                .find(|s| s.subject.0 == "ID001")
                .unwrap(),
            1,
            &config,
        )
        .unwrap();
        assert_eq!(direct_rep1, rep1);
    }

    #[test]
    fn replicate_models_length_mismatch_is_a_validation_error() {
        let plan = test_model();
        let pop = test_population();
        let config = SimulationConfig {
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
            seed: 1,
            replicates: 3,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: None,
            capture_failures: false,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
        };
        let policy = RuntimePolicy::default();

        let error = simulate_population_stochastic_with_replicate_models(
            &[plan.clone(), plan.clone()],
            &pop,
            &config,
            &policy,
            "hash",
        )
        .unwrap_err();
        assert!(matches!(error, MantraError::Validation(_)));
    }

    /// Each replicate reads its own supplied effects (issue #304); a subject or replicate given
    /// none draws exactly what it draws without them, and the residual streams do not move.
    #[test]
    fn each_replicate_reads_its_own_supplied_effects() {
        use crate::simulation_draws::{DrawsRequest, SimulationDraws, SubjectDraws};
        let plan = test_model();
        let pop = test_population();
        let config = SimulationConfig {
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
            seed: 304,
            replicates: 2,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: None,
            capture_failures: false,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
        };
        let supplied_eta: Vec<f64> = (0..plan.eta_dimension())
            .map(|k| 0.1 * (k as f64 + 1.0))
            .collect();
        let named = plan
            .eta_ids
            .iter()
            .zip(&supplied_eta)
            .map(|(id, &value)| (id.0.clone(), value))
            .collect();
        let draws = vec![
            DrawsRequest {
                guard_reads: Default::default(),
                supplied: Some(SimulationDraws {
                    schema: crate::simulation_draws::SIMULATION_DRAWS_SCHEMA.into(),
                    subjects: vec![SubjectDraws {
                        subject: "ID001".into(),
                        random_effects: named,
                        residuals: Vec::new(),
                    }],
                }),
            },
            DrawsRequest::default(),
        ];
        let plain =
            simulate_population_stochastic(&plan, &pop, &config, &RuntimePolicy::default(), "hash")
                .unwrap();
        let run = |threads| {
            simulate_population_stochastic_with_replicate_draws(
                std::slice::from_ref(&plan),
                &draws,
                &pop,
                &config,
                &RuntimePolicy {
                    num_threads: Some(threads),
                    ..RuntimePolicy::default()
                },
                "hash",
            )
            .unwrap()
        };
        let supplied = run(1);
        assert_eq!(supplied.records, run(4).records);
        let (moved, kept): (Vec<_>, Vec<_>) = supplied
            .records
            .iter()
            .zip(&plain.records)
            .partition(|(record, _)| record.replicate == 0 && record.subject.0 == "ID001");
        assert!(!moved.is_empty() && !kept.is_empty());
        for (record, _) in &moved {
            assert_eq!(record.eta, supplied_eta);
        }
        for (record, reference) in kept {
            assert_eq!(record, reference);
        }
        // The supplied subject's residual draws are the ones it draws without them.
        let without_noise = SimulationConfig {
            with_residual_noise: false,
            ..config.clone()
        };
        let predictions = simulate_population_stochastic_with_replicate_draws(
            std::slice::from_ref(&plan),
            &draws,
            &pop,
            &without_noise,
            &RuntimePolicy::default(),
            "hash",
        )
        .unwrap();
        let plain_noise: Vec<f64> = plain
            .records
            .iter()
            .filter(|r| r.replicate == 0 && r.subject.0 == "ID001")
            .map(|r| r.simulated_observation.unwrap() - r.prediction)
            .collect();
        let supplied_noise: Vec<f64> = moved
            .iter()
            .zip(
                predictions
                    .records
                    .iter()
                    .filter(|r| r.replicate == 0 && r.subject.0 == "ID001"),
            )
            .map(|((record, _), bare)| {
                assert_eq!(record.prediction, bare.prediction);
                record.simulated_observation.unwrap() - record.prediction
            })
            .collect();
        // An additive error: the same standard normal times the same sigma.
        assert_eq!(plain_noise.len(), supplied_noise.len());
        for (a, b) in plain_noise.iter().zip(&supplied_noise) {
            assert!((a - b).abs() <= 1e-9 * (1.0 + a.abs()), "{a} vs {b}");
        }
        let wrong = simulate_population_stochastic_with_replicate_draws(
            std::slice::from_ref(&plan),
            &draws[..1],
            &pop,
            &config,
            &RuntimePolicy::default(),
            "hash",
        )
        .unwrap_err();
        assert!(wrong.to_string().contains("each of the 2 replicates"));
    }

    fn test_oral_lognormal_model() -> ExecutableModelPlan {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.v1alpha1.json");
        let package = mantra_model::load_model_package(bytes).unwrap().package;
        let mut plan = package.compile().unwrap();
        plan.endpoints[0].residual = mantra_model::ResidualError::LogNormal { sigma_log: 0.1 };
        plan
    }

    #[test]
    fn simulate_population_stochastic_short_circuits_by_default_on_failure() {
        let plan = test_oral_lognormal_model();
        let records = vec![
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 0.0,
                order: None,
                source_row: 0,
                event: EventKind::ExtravascularDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 1.0,
                order: None,
                source_row: 1,
                event: EventKind::Observation { value: 2.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s2".into()),
                time: 0.0,
                order: Some(1),
                source_row: 2,
                event: EventKind::ExtravascularDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s2".into()),
                time: 0.0,
                order: Some(2),
                source_row: 3,
                event: EventKind::Observation { value: 2.0 },
            },
        ];
        let pop = compile_events(&records).unwrap();
        let config = SimulationConfig {
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
            seed: 42,
            replicates: 1,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: None,
            capture_failures: false,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
        };
        let policy = RuntimePolicy::default();

        let err =
            simulate_population_stochastic(&plan, &pop, &config, &policy, "hash").unwrap_err();
        match err {
            MantraError::Numerical(msg) => {
                assert!(msg.contains("replicate 0 subject s2 failed simulation"));
                assert!(msg.contains("pass --capture-failures"));
            }
            other => panic!("expected MantraError::Numerical, got {other:?}"),
        }
    }

    #[test]
    fn simulate_population_stochastic_captures_failures_when_opted_in() {
        let plan = test_oral_lognormal_model();
        let records = vec![
            // Subject 1: valid
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 0.0,
                order: None,
                source_row: 0,
                event: EventKind::ExtravascularDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 1.0,
                order: None,
                source_row: 1,
                event: EventKind::Observation { value: 2.0 },
            },
            // Subject 2: adversarial (oral prediction is 0.0 at t=0, failing lognormal noise)
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s2".into()),
                time: 0.0,
                order: Some(1),
                source_row: 2,
                event: EventKind::ExtravascularDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s2".into()),
                time: 0.0,
                order: Some(2),
                source_row: 3,
                event: EventKind::Observation { value: 2.0 },
            },
            // Subject 3: valid
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s3".into()),
                time: 0.0,
                order: None,
                source_row: 4,
                event: EventKind::ExtravascularDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s3".into()),
                time: 1.0,
                order: None,
                source_row: 5,
                event: EventKind::Observation { value: 2.5 },
            },
        ];
        let pop = compile_events(&records).unwrap();
        let config = SimulationConfig {
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
            seed: 42,
            replicates: 1,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: None,
            capture_failures: true,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
        };
        let policy = RuntimePolicy::default();

        let report = simulate_population_stochastic(&plan, &pop, &config, &policy, "hash").unwrap();
        assert_eq!(report.failures.len(), 1);
        assert_eq!(report.failures[0].replicate, 0);
        assert_eq!(report.failures[0].subject.0, "s2");
        assert_eq!(
            report.failures[0].error_kind,
            SimulationErrorKind::ObservationNoiseFailed
        );
        assert!(report.simulation_failure.is_none());
        assert!(!report.records.is_empty());
        assert!(report.records.iter().all(|r| r.subject.0 != "s2"));
    }

    #[test]
    fn simulate_population_stochastic_reports_failure_when_all_fail() {
        let plan = test_oral_lognormal_model();
        let records = vec![
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 0.0,
                order: Some(1),
                source_row: 0,
                event: EventKind::ExtravascularDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 0.0,
                order: Some(2),
                source_row: 1,
                event: EventKind::Observation { value: 2.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s2".into()),
                time: 0.0,
                order: Some(1),
                source_row: 2,
                event: EventKind::ExtravascularDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s2".into()),
                time: 0.0,
                order: Some(2),
                source_row: 3,
                event: EventKind::Observation { value: 2.0 },
            },
        ];
        let pop = compile_events(&records).unwrap();
        let config = SimulationConfig {
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
            seed: 42,
            replicates: 1,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: None,
            capture_failures: true,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
        };
        let policy = RuntimePolicy::default();

        let report = simulate_population_stochastic(&plan, &pop, &config, &policy, "hash").unwrap();
        assert!(report.records.is_empty());
        assert_eq!(report.failures.len(), 2);
        assert!(report.simulation_failure.is_some());
        assert!(report
            .simulation_failure
            .as_ref()
            .unwrap()
            .contains("all 2 simulation tasks failed"));
    }

    mod occasion_aware {
        use super::*;
        use crate::iov_test_support::{every_dose_rule, oral_ka_iov_plan, oral_qd_subject};
        use crate::occasion_execution::simulate_subject_occasion_aware;
        use crate::occasions::build_subject_schedule;

        const PI: f64 = 0.3;

        fn design() -> (
            ExecutableModelPlan,
            SubjectEvents,
            crate::occasions::SubjectOccasionSchedule,
        ) {
            let plan = oral_ka_iov_plan(PI);
            let subject = oral_qd_subject(4, &[(0, 2.0), (1, 4.0), (2, 1.0), (3, 6.0)], 1.0);
            let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
            assert_eq!(schedule.group_count(), 4);
            (plan, subject, schedule)
        }

        fn covariance(samples: &[Vec<f64>], i: usize, j: usize) -> f64 {
            let n = samples.len() as f64;
            let mean = |k: usize| samples.iter().map(|s| s[k]).sum::<f64>() / n;
            let (mi, mj) = (mean(i), mean(j));
            samples
                .iter()
                .map(|s| (s[i] - mi) * (s[j] - mj))
                .sum::<f64>()
                / (n - 1.0)
        }

        /// The drawn latent follows `Ω ⊕ (I_K ⊗ Π)`: eta's covariance matches Ω, each group's
        /// kappa variance matches π², and groups are uncorrelated with each other and with eta.
        /// Wrong implementations this targets: one kappa reused for every group (correlation 1),
        /// kappa drawn on the eta stream (correlated with eta), or Π's variance used as a scale.
        #[test]
        fn latent_draws_match_omega_and_independent_pi_blocks() {
            let (plan, subject, schedule) = design();
            let config = SimulationConfig {
                with_residual_noise: false,
                ..SimulationConfig::default()
            };
            let n = 4000;
            let samples: Vec<Vec<f64>> = (0..n)
                .map(|replicate| {
                    simulate_subject_occasion_aware_stochastic(
                        &plan, &subject, &schedule, replicate, &config,
                    )
                    .unwrap()
                    .latent
                })
                .collect();
            assert_eq!(samples[0].len(), 3 + 4);
            // Variance estimates have relative sd sqrt(2/n) ≈ 0.022; 0.12 is over 5 sd.
            for (i, j) in [(0, 0), (1, 1), (2, 2)] {
                let relative = covariance(&samples, i, j) / plan.omega[i][j] - 1.0;
                assert!(relative.abs() < 0.12, "omega[{i}][{j}] off by {relative}");
            }
            let correlation_01 = covariance(&samples, 0, 1) / (0.09_f64 * 0.04).sqrt();
            assert!((correlation_01 - 0.3).abs() < 0.1, "{correlation_01}");
            // Correlations have sd ≈ 1/sqrt(n) ≈ 0.016; 0.08 is 5 sd.
            for g in 0..4 {
                let slot = 3 + g;
                let relative = covariance(&samples, slot, slot) / (PI * PI) - 1.0;
                assert!(
                    relative.abs() < 0.12,
                    "group {g} variance off by {relative}"
                );
                for other in 0..slot {
                    let correlation = covariance(&samples, slot, other)
                        / (covariance(&samples, slot, slot) * covariance(&samples, other, other))
                            .sqrt();
                    assert!(
                        correlation.abs() < 0.08,
                        "slot {slot} vs {other}: {correlation}"
                    );
                }
            }
        }

        /// Records are the occasion-aware kernel's predictions at the drawn latent, noise comes
        /// from the same residual stream as the eta-only simulator, and switching random effects
        /// off yields the typical-value predictions exactly.
        #[test]
        fn records_are_the_occasion_aware_predictions_at_the_drawn_latent() {
            let (plan, subject, schedule) = design();
            let solver = GenericOdeSolverPolicy::default();
            let noiseless = SimulationConfig {
                with_residual_noise: false,
                ..SimulationConfig::default()
            };
            let drawn = simulate_subject_occasion_aware_stochastic(
                &plan, &subject, &schedule, 7, &noiseless,
            )
            .unwrap();
            let expected =
                simulate_subject_occasion_aware(&plan, &subject, &schedule, &drawn.latent, solver)
                    .unwrap();
            assert_eq!(drawn.records.len(), expected.len());
            for (record, prediction) in drawn.records.iter().zip(&expected) {
                assert_eq!(record.prediction, prediction.prediction);
                assert_eq!(record.simulated_observation, Some(prediction.prediction));
                assert_eq!(record.eta, drawn.latent[..3].to_vec());
            }
            // The latent differs from zero, so the kappa draws actually reached the predictions.
            let typical =
                simulate_subject_occasion_aware(&plan, &subject, &schedule, &[0.0; 7], solver)
                    .unwrap();
            assert!(expected
                .iter()
                .zip(&typical)
                .any(|(a, b)| (a.prediction - b.prediction).abs() > 1e-6));

            let noisy = SimulationConfig::default();
            let with_noise =
                simulate_subject_occasion_aware_stochastic(&plan, &subject, &schedule, 7, &noisy)
                    .unwrap();
            assert_eq!(
                with_noise.latent, drawn.latent,
                "noise must not move the latent draw"
            );
            let mut residual_rng =
                KeyedRng::new(noisy.seed, None, 7, &subject.subject.0, "residual_error");
            for (record, prediction) in with_noise.records.iter().zip(&expected) {
                let value = sample_observation_noise(
                    plan.primary_residual(),
                    prediction.prediction,
                    &mut residual_rng,
                )
                .unwrap();
                assert_eq!(record.simulated_observation, Some(value));
            }

            let fixed = SimulationConfig {
                with_random_effects: false,
                with_residual_noise: false,
                ..SimulationConfig::default()
            };
            let at_zero =
                simulate_subject_occasion_aware_stochastic(&plan, &subject, &schedule, 7, &fixed)
                    .unwrap();
            assert_eq!(at_zero.latent, vec![0.0; 7]);
            for (record, prediction) in at_zero.records.iter().zip(&typical) {
                assert_eq!(record.prediction, prediction.prediction);
            }
        }

        fn population_design() -> (ExecutableModelPlan, SegmentedPopulation) {
            let plan = oral_ka_iov_plan(PI);
            let mut records = Vec::new();
            for (i, scale) in [1.0, 1.4, 0.7].into_iter().enumerate() {
                let subject = oral_qd_subject(4, &[(0, 2.0), (1, 4.0), (2, 1.0), (3, 6.0)], scale);
                for (row, mut event) in subject.events.into_iter().enumerate() {
                    event.subject = SubjectId(format!("s{i}"));
                    event.source_row = i * 100 + row;
                    records.push(event);
                }
            }
            (plan, compile_events(&records).unwrap())
        }

        /// The population loop's records match calling `simulate_subject_occasion_aware_stochastic`
        /// directly per subject (issue #184) — this is what would catch a subject/schedule
        /// misalignment bug (e.g. indexing `schedules` by task order instead of by subject) that a
        /// mere "doesn't panic" check would miss — and are thread-count invariant, mirroring
        /// `parallel_simulation_is_bitwise_identical_across_thread_counts` for the eta-only loop.
        #[test]
        fn population_records_match_direct_per_subject_calls_and_are_thread_count_invariant() {
            let (plan, population) = population_design();
            let config = SimulationConfig {
                replicates: 3,
                seed: 20260924,
                ..SimulationConfig::default()
            };
            let policy_1 = RuntimePolicy {
                num_threads: Some(1),
                ..RuntimePolicy::default()
            };
            let policy_4 = RuntimePolicy {
                num_threads: Some(4),
                ..RuntimePolicy::default()
            };

            let report_1 = simulate_population_occasion_aware_stochastic(
                &plan,
                &population,
                &config,
                &policy_1,
                "hash",
            )
            .unwrap();
            let report_4 = simulate_population_occasion_aware_stochastic(
                &plan,
                &population,
                &config,
                &policy_4,
                "hash",
            )
            .unwrap();
            assert_eq!(report_1.records, report_4.records);
            assert!(!report_1.records.is_empty());

            let rule = &plan
                .occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap();
            let mut ordered_subjects: Vec<_> = population.subjects.iter().collect();
            ordered_subjects.sort_by(|left, right| left.subject.cmp(&right.subject));
            for subject in &ordered_subjects {
                let schedule = build_subject_schedule(rule, subject).unwrap();
                for replicate in 0..config.replicates {
                    let direct = simulate_subject_occasion_aware_stochastic(
                        &plan, subject, &schedule, replicate, &config,
                    )
                    .unwrap();
                    let from_report: Vec<_> = report_1
                        .records
                        .iter()
                        .filter(|r| r.replicate == replicate && r.subject == subject.subject)
                        .cloned()
                        .collect();
                    assert_eq!(direct.records, from_report);
                }
            }
        }

        /// The occasion-aware population loop requires an occasion block on every replicate model
        /// (the mirror image of `reject_occasion_level_random_effects`'s eta-only guard).
        #[test]
        fn occasion_aware_population_loop_rejects_a_model_without_an_occasion_block() {
            let plan = test_model();
            let population = test_population();
            let error = simulate_population_occasion_aware_stochastic(
                &plan,
                &population,
                &SimulationConfig::default(),
                &RuntimePolicy::default(),
                "hash",
            )
            .unwrap_err();
            assert!(matches!(error, MantraError::Validation(_)));
        }

        /// One eta, one occasion kappa, one group kappa on a declared `SITE` covariate — the
        /// smallest model exercising issue #81 axis 1 item C's own combination.
        fn group_occasion_plan() -> ExecutableModelPlan {
            let package = serde_json::json!({
                "schema_version": "mantra.model-package/v1alpha5",
                "scientific_model": {
                    "id": "simulate-group-occasion-guard-test",
                    "parameters": [
                        {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                        {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                        {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                    ],
                    "random_effects": [
                        {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                        {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
                         "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                                   "before_first_boundary": "join_first"}}},
                        {"id": "IOG", "effects": ["KAPPA_GROUP"], "covariance": [[0.06]],
                         "level": {"group": {"covariate": "SITE"}}}
                    ],
                    "individual_parameters": [
                        {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                            {"op": "fixed", "id": "CL"},
                            {"op": "exp", "arg": {"op": "add", "args": [
                                {"op": "add", "args": [
                                    {"op": "random_effect", "id": "ETA_CL"},
                                    {"op": "random_effect", "id": "KAPPA_CL"}]},
                                {"op": "random_effect", "id": "KAPPA_GROUP"}]}}]}},
                        {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                    ],
                    "components": [{"kind": "one_compartment_linear", "id": "PK",
                        "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
                    "endpoints": [
                        {"id": "DV", "component": "PK", "prediction": "central_concentration",
                         "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
                    ]
                },
                "data_bindings": [], "capability_requirements": [], "extensions": {}
            });
            mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
                .unwrap()
                .package
                .compile()
                .unwrap()
        }

        /// Issue #81 axis 1 item C, phase C-xiv: the occasion-aware stochastic population loop now
        /// *accepts* a single, unparented group tier combined with an occasion block, dispatching
        /// through `simulate_subject_occasion_aware_stochastic_with_group` instead of rejecting the
        /// combination outright (the old phase C-xiii guard this test used to check). An empty
        /// population exercises the guard-relaxation path itself without needing a full fixture —
        /// the shared-draw/determinism behavior is covered end to end by
        /// `group_occasion_stochastic_simulation.rs`'s real-fixture tests.
        #[test]
        fn occasion_aware_population_loop_accepts_a_single_unparented_group_tier() {
            let plan = group_occasion_plan();
            let empty = SegmentedPopulation {
                subjects: Vec::new(),
                total_records: 0,
                declarations: mantra_data::EventDeclarations {
                    covariates: vec![mantra_data::CovariateDeclaration {
                        id: "SITE".into(),
                        value: mantra_data::DeclaredValueType::Categorical {
                            levels: vec!["S0".into(), "S1".into()],
                        },
                        missingness: mantra_data::MissingnessDeclaration::Forbidden,
                    }],
                    ..mantra_data::EventDeclarations::default()
                },
            };
            let report = simulate_population_occasion_aware_stochastic(
                &plan,
                &empty,
                &SimulationConfig::default(),
                &RuntimePolicy::default(),
                "hash",
            )
            .expect(
                "a single, unparented group tier combined with an occasion block is now real, \
                 supported capability (issue #81 axis 1 item C, phase C-xiv), not a rejection",
            );
            assert!(report.records.is_empty(), "empty population, no records");
        }

        /// A group tier *chained* (multi-tier or parented) combined with an occasion block stays an
        /// explicit, named rejection — item C's own scope (`require_single_group_tier`) is narrower
        /// than "any group_chain", and phase C-xiv only lifted the single-tier restriction.
        #[test]
        fn occasion_aware_population_loop_rejects_a_chained_group_tier() {
            let mut source = group_occasion_plan().model.clone();
            // Reparent the existing `IOG` tier under a new, unparented `STUDY` tier, mirroring
            // `group_chain_execution.rs`'s own `two_tier_model()` fixture construction.
            for block in &mut source.random_effects {
                if block.id.0 == "IOG" {
                    if let mantra_model::RandomEffectLevel::Group { parent, .. } = &mut block.level
                    {
                        *parent = Some(SemanticId("STUDY".into()));
                    }
                }
            }
            source.random_effects.push(RandomEffectBlock {
                id: SemanticId("IOG_STUDY".into()),
                effects: vec![SemanticId("KAPPA_STUDY".into())],
                covariance: vec![vec![0.02]],
                level: mantra_model::RandomEffectLevel::Group {
                    covariate: SemanticId("STUDY".into()),
                    parent: None,
                },
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            });
            let plan = source
                .compile()
                .expect("a 2-tier group chain combined with an occasion block compiles");
            assert_eq!(plan.group_chain.len(), 2);

            let empty = SegmentedPopulation {
                subjects: Vec::new(),
                total_records: 0,
                declarations: Default::default(),
            };
            let error = simulate_population_occasion_aware_stochastic(
                &plan,
                &empty,
                &SimulationConfig::default(),
                &RuntimePolicy::default(),
                "hash",
            )
            .unwrap_err();
            let message = error.to_string();
            assert!(
                message.contains("simulate_population_occasion_aware_stochastic"),
                "{message}"
            );
            assert!(
                message.contains("chained"),
                "must name the still-rejected multi-tier/parented case: {message}"
            );
        }
    }

    /// Issue #81 Stage 2a: stochastic simulation now draws a period-level random effect, closing
    /// the gap `simulate_population_occasion_aware_stochastic_with_replicate_models` used to
    /// reject explicitly.
    mod period_aware {
        use super::*;
        use crate::occasions::build_subject_period_schedule;

        const OMEGA: f64 = 0.09;
        const PI_VAR: f64 = 0.04;
        const RHO_VAR: f64 = 0.05;

        /// `CL_i = CL * exp(ETA_CL + KAPPA_CL + KAPPA_PERIOD)`, one-compartment IV bolus: `every_nth:
        /// 2` occasion boundaries (doses 0/2 start occasions 0/1) nested with a plain `dose`-trigger
        /// period boundary inside each occasion instance, so each occasion instance has 2 period
        /// groups (4 doses -> 2 occasions x 2 periods each), mirroring
        /// `occasion_execution::tests::period_iov_plan`'s own nesting shape.
        fn period_iov_plan() -> ExecutableModelPlan {
            let package = serde_json::json!({
                "schema_version": "mantra.model-package/v1alpha5",
                "scientific_model": {
                    "id": "simulate-period-iov",
                    "parameters": [
                        {"id": "CL", "value": 1.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                        {"id": "V", "value": 10.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                        {"id": "SIGMA", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                    ],
                    "random_effects": [
                        {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[OMEGA]]},
                        {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[PI_VAR]],
                         "level": {"occasion": {
                             "trigger": {"kind": "dose", "every_nth": 2},
                             "sharing": {"mode": "independent"},
                             "before_first_boundary": "own_occasion"}}},
                        {"id": "IOP", "effects": ["KAPPA_PERIOD"], "covariance": [[RHO_VAR]],
                         "level": {"period": {
                             "trigger": {"kind": "dose"},
                             "sharing": {"mode": "independent"},
                             "before_first_boundary": "own_occasion"}}}
                    ],
                    "individual_parameters": [
                        {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                            {"op": "fixed", "id": "CL"},
                            {"op": "exp", "arg": {"op": "add", "args": [
                                {"op": "add", "args": [
                                    {"op": "random_effect", "id": "ETA_CL"},
                                    {"op": "random_effect", "id": "KAPPA_CL"}]},
                                {"op": "random_effect", "id": "KAPPA_PERIOD"}]}}]}},
                        {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                    ],
                    "components": [
                        {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                         "clearance": "CL_i", "volume": "V_i"}
                    ],
                    "endpoints": [
                        {"id": "DV", "component": "PK", "prediction": "central_concentration",
                         "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA"}}
                    ]
                },
                "data_bindings": [], "capability_requirements": [], "extensions": {}
            });
            mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
                .unwrap()
                .package
                .compile()
                .unwrap()
        }

        /// 4 IV bolus doses at 0, 12, 24, 36 with a trailing sample per dose, one subject.
        fn period_iov_subject(subject_id: &str) -> SubjectEvents {
            let mut events = Vec::new();
            for (row, dose_time) in [0.0, 12.0, 24.0, 36.0].into_iter().enumerate() {
                events.push(EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId(subject_id.into()),
                    time: dose_time,
                    order: None,
                    source_row: events.len(),
                    event: EventKind::Dose {
                        administration: DoseAdministration::Iv,
                        amount: Some(100.0),
                        rate: None,
                        duration: None,
                        lag: None,
                        bioavailability: None,
                        tags: BTreeMap::new(),
                    },
                });
                let _ = row;
                events.push(EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId(subject_id.into()),
                    time: dose_time + 6.0,
                    order: None,
                    source_row: events.len(),
                    event: EventKind::Observation { value: 1.0 },
                });
            }
            SubjectEvents {
                subject: SubjectId(subject_id.into()),
                events,
            }
        }

        fn design() -> (
            ExecutableModelPlan,
            SubjectEvents,
            crate::occasions::SubjectOccasionSchedule,
            crate::occasions::SubjectPeriodSchedule,
        ) {
            let plan = period_iov_plan();
            let subject = period_iov_subject("s1");
            let rule = &plan
                .occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap();
            let occasion_schedule =
                crate::occasions::build_subject_schedule(rule, &subject).unwrap();
            assert_eq!(occasion_schedule.group_count(), 2);
            let period_rule = &plan.period_block.as_ref().unwrap().rule;
            let period_schedule =
                build_subject_period_schedule(&occasion_schedule, period_rule, &subject).unwrap();
            assert_eq!(period_schedule.group_count(), 4);
            (plan, subject, occasion_schedule, period_schedule)
        }

        fn covariance(samples: &[Vec<f64>], i: usize, j: usize) -> f64 {
            let n = samples.len() as f64;
            let mean = |k: usize| samples.iter().map(|s| s[k]).sum::<f64>() / n;
            let (mi, mj) = (mean(i), mean(j));
            samples
                .iter()
                .map(|s| (s[i] - mi) * (s[j] - mj))
                .sum::<f64>()
                / (n - 1.0)
        }

        /// Same seed draws the same period latent twice; a different seed draws a different one.
        /// Targets a period draw accidentally reusing another stream's RNG state (always producing
        /// the same value regardless of seed) or not being seeded at all.
        #[test]
        fn period_draw_is_seeded_and_deterministic() {
            let (plan, subject, schedule, period_schedule) = design();
            let config = SimulationConfig {
                seed: 11,
                with_residual_noise: false,
                ..SimulationConfig::default()
            };
            let first = simulate_subject_occasion_aware_stochastic_with_period(
                &plan,
                &subject,
                &schedule,
                Some(&period_schedule),
                0,
                &config,
            )
            .unwrap();
            let again = simulate_subject_occasion_aware_stochastic_with_period(
                &plan,
                &subject,
                &schedule,
                Some(&period_schedule),
                0,
                &config,
            )
            .unwrap();
            assert_eq!(first.latent, again.latent);

            let other_seed = SimulationConfig { seed: 12, ..config };
            let different = simulate_subject_occasion_aware_stochastic_with_period(
                &plan,
                &subject,
                &schedule,
                Some(&period_schedule),
                0,
                &other_seed,
            )
            .unwrap();
            assert_ne!(first.latent, different.latent);
        }

        /// The drawn latent follows `Ω ⊕ (I_K ⊗ Π) ⊕ (I_M ⊗ Ρ)`: each period group's variance
        /// matches `Ρ`, and period draws are uncorrelated with eta, kappa, and each other. Wrong
        /// implementations this targets: period never drawn (all zeros / no contribution), one
        /// period draw reused across groups (correlation 1), or period drawn on the kappa/eta
        /// stream (correlated with them).
        #[test]
        fn period_draws_match_rho_and_are_independent_of_eta_and_kappa() {
            let (plan, subject, schedule, period_schedule) = design();
            let config = SimulationConfig {
                with_residual_noise: false,
                ..SimulationConfig::default()
            };
            let n = 4000;
            let samples: Vec<Vec<f64>> = (0..n)
                .map(|replicate| {
                    simulate_subject_occasion_aware_stochastic_with_period(
                        &plan,
                        &subject,
                        &schedule,
                        Some(&period_schedule),
                        replicate,
                        &config,
                    )
                    .unwrap()
                    .latent
                })
                .collect();
            // [eta(1); kappa_occasion(2); kappa_period(4)]
            assert_eq!(samples[0].len(), 1 + 2 + 4);
            let relative = covariance(&samples, 0, 0) / OMEGA - 1.0;
            assert!(relative.abs() < 0.12, "omega off by {relative}");
            for occasion_slot in 1..3 {
                let relative = covariance(&samples, occasion_slot, occasion_slot) / PI_VAR - 1.0;
                assert!(
                    relative.abs() < 0.12,
                    "occasion slot {occasion_slot} off by {relative}"
                );
            }
            for period_slot in 3..7 {
                let relative = covariance(&samples, period_slot, period_slot) / RHO_VAR - 1.0;
                assert!(
                    relative.abs() < 0.15,
                    "period slot {period_slot} off by {relative}"
                );
                for other in 0..period_slot {
                    let correlation = covariance(&samples, period_slot, other)
                        / (covariance(&samples, period_slot, period_slot)
                            * covariance(&samples, other, other))
                        .sqrt();
                    assert!(
                        correlation.abs() < 0.08,
                        "slot {period_slot} vs {other}: {correlation}"
                    );
                }
            }
        }

        /// The group-aware stochastic draw function threads period exactly the same way as its
        /// non-group sibling when `group` is empty (no group block on this plan).
        #[test]
        fn group_aware_entry_point_also_draws_period() {
            let (plan, subject, schedule, period_schedule) = design();
            let config = SimulationConfig {
                seed: 5,
                with_residual_noise: false,
                ..SimulationConfig::default()
            };
            let without_group = simulate_subject_occasion_aware_stochastic_with_period(
                &plan,
                &subject,
                &schedule,
                Some(&period_schedule),
                0,
                &config,
            )
            .unwrap();
            let with_group = simulate_subject_occasion_aware_stochastic_with_group(
                &plan,
                &subject,
                &schedule,
                Some(&period_schedule),
                0,
                &config,
                &[],
            )
            .unwrap();
            assert_eq!(without_group.latent, with_group.latent);
            assert_eq!(without_group.records, with_group.records);
        }

        /// The population entry point no longer rejects a period-block model (issue #81 Stage 2a):
        /// it used to return `MantraError::Unsupported` here unconditionally.
        #[test]
        fn population_entry_point_no_longer_rejects_a_period_block() {
            let plan = period_iov_plan();
            let subjects: Vec<SubjectEvents> =
                ["s1", "s2"].into_iter().map(period_iov_subject).collect();
            let pop = SegmentedPopulation {
                subjects,
                total_records: 0,
                declarations: Default::default(),
            };
            let config = SimulationConfig {
                seed: 3,
                ..SimulationConfig::default()
            };
            let report = simulate_population_occasion_aware_stochastic(
                &plan,
                &pop,
                &config,
                &RuntimePolicy::default(),
                "hash",
            )
            .unwrap();
            assert!(!report.records.is_empty());
            assert!(report.failures.is_empty());

            let other_seed = SimulationConfig { seed: 4, ..config };
            let other_report = simulate_population_occasion_aware_stochastic(
                &plan,
                &pop,
                &other_seed,
                &RuntimePolicy::default(),
                "hash",
            )
            .unwrap();
            assert_ne!(
                report
                    .records
                    .iter()
                    .map(|r| r.prediction)
                    .collect::<Vec<_>>(),
                other_report
                    .records
                    .iter()
                    .map(|r| r.prediction)
                    .collect::<Vec<_>>(),
                "a different seed must draw a different period latent, changing predictions"
            );
        }
    }

    /// The pathwise sampler (issue #66) draws exactly what the ordinary sampler draws, and its
    /// derivative is the derivative of the drawn value in the prediction at fixed draws.
    #[test]
    fn pathwise_noise_matches_the_sampler_and_its_own_finite_difference() {
        let families = [
            ResidualError::Additive { sigma_add: 0.4 },
            ResidualError::Proportional { sigma_prop: 0.3 },
            ResidualError::Combined {
                sigma_add: 0.2,
                sigma_prop: 0.25,
            },
            ResidualError::Power {
                sigma_prop: 0.3,
                power: 0.7,
            },
            ResidualError::CombinedSd {
                sigma_add: 0.2,
                sigma_prop: 0.25,
            },
            ResidualError::LogNormal { sigma_log: 0.3 },
        ];
        let stream = || crate::rng::KeyedRng::new(11, None, 0, "s1", "pathwise-test");
        for family in &families {
            for prediction in [0.8_f64, 3.5, 12.0] {
                let (value, slope) =
                    sample_observation_noise_pathwise(family, prediction, &mut stream()).unwrap();
                let plain = sample_observation_noise(family, prediction, &mut stream()).unwrap();
                assert_eq!(value, plain, "{family:?} at {prediction}: draws diverged");
                let h = 1e-6 * prediction;
                let up = sample_observation_noise(family, prediction + h, &mut stream()).unwrap();
                let down = sample_observation_noise(family, prediction - h, &mut stream()).unwrap();
                let expected = (up - down) / (2.0 * h);
                let slope = slope.expect("a Gaussian-family draw has a pathwise derivative");
                assert!(
                    (slope - expected).abs() <= 1e-6 * (1.0 + expected.abs()),
                    "{family:?} at {prediction}: {slope} vs finite difference {expected}"
                );
            }
        }
    }
}
