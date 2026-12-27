//! Declared lower limits of quantification in a parameter uncertainty request (issue #51).
//!
//! A fit's expected-information metric weights a record below its limit as if its value had been
//! reported (`censored_records_counted_as_reported`). Where the request declares the limits the
//! records were reported under, the metric is instead the expected information of the *reported*
//! records ([`mantra_information::declared_limits`]): each record of a limited endpoint is a slot
//! that may be reported as a value or as an event below the limit, simulated and scored as the
//! joint history of its block. One path serves every latent structure, and a fit's own metric, a
//! preconditioner, is not touched.

use std::sync::Mutex;

use mantra_data::SegmentedPopulation;
use mantra_information::declared_limits::{
    monte_carlo_information_under_limits, resolve_limits, with_declared_limits,
    BatchedScoreInformation, ObservationLimit, ScoreShift, LIMIT_INFORMATION_BATCHES,
    SCORE_SHIFT_LIMIT,
};
use mantra_information::MonteCarloScoreInformation;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{Diagnostic, MantraError, Result, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::uncertainty::{DrawConstruction, UncertaintyDrawRequest};

/// The limits a data set's records were reported under, and how the expectation is estimated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObservationLimitsRequest {
    /// One limit per limited endpoint. Every censored record must be left-censored at its
    /// endpoint's limit and no reported value may lie below it; nothing is inferred from the rows.
    pub limits: Vec<ObservationLimit>,
    /// Simulated replicates of the population, a multiple of eight (the independent batches the
    /// Monte Carlo error is read from).
    #[serde(default = "default_samples")]
    pub samples: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// The report is qualified only while the Monte Carlo relative error of every coordinate's
    /// standard error is at most this.
    #[serde(default = "default_maximum_error")]
    pub maximum_relative_monte_carlo_error: f64,
}

fn default_samples() -> usize {
    128
}
fn default_seed() -> u64 {
    crate::MONTE_CARLO_METRIC_SEED
}
fn default_maximum_error() -> f64 {
    0.05
}

impl ObservationLimitsRequest {
    pub fn validate(&self, draws: Option<&UncertaintyDrawRequest>) -> Result<()> {
        if self.limits.is_empty() {
            return Err(MantraError::Validation(
                "observation_limits declares no limit".into(),
            ));
        }
        if self.samples == 0 || !self.samples.is_multiple_of(LIMIT_INFORMATION_BATCHES) {
            return Err(MantraError::Validation(format!(
                "observation_limits.samples must be a positive multiple of \
                 {LIMIT_INFORMATION_BATCHES}, not {}",
                self.samples
            )));
        }
        if !(self.maximum_relative_monte_carlo_error.is_finite()
            && self.maximum_relative_monte_carlo_error > 0.0)
        {
            return Err(MantraError::Validation(
                "observation_limits.maximum_relative_monte_carlo_error must be positive and finite"
                    .into(),
            ));
        }
        if draws.is_some_and(|d| d.construction == DrawConstruction::ConnectionAware) {
            return Err(MantraError::Validation(
                "connection-aware draws differentiate the metric along the chart; the information \
                 under declared limits is a Monte Carlo estimate in which a record moves from one \
                 side of its limit to the other, with no derivative to take (issue #51)"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// What the expected information of a report under declared limits was estimated from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObservationLimitsReport {
    /// Simulated and scored blocks (subjects, groups or group trees), and how many had no score.
    pub scored_blocks: usize,
    pub failed_blocks: usize,
    /// Independent batches behind the Monte Carlo errors.
    pub batches: usize,
    /// The largest Monte Carlo relative error of a coordinate's standard error, and whose it is.
    /// Absent where the information has no inverse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub largest_relative_monte_carlo_error: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub largest_error_coordinate: Option<String>,
    /// How far the mean of the simulated `LaplaceContinuous` scores moves the estimate it moves
    /// most. The scores of the law the records are simulated from have mean zero; where these have
    /// not, their outer product is not the information. Absent where it has no inverse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub largest_score_shift: Option<ScoreShift>,
}

/// The population's records as slots under the declared limits, and the last information read.
pub(crate) struct LimitMetric {
    template: SegmentedPopulation,
    request: ObservationLimitsRequest,
    /// The ridge escalation reads the same point's metric again; it is estimated once.
    last: Mutex<Option<(Vec<u64>, BatchedScoreInformation)>>,
}

impl LimitMetric {
    /// `None` where the request declares no limits.
    pub(crate) fn of(
        request: Option<&ObservationLimitsRequest>,
        model: &ExecutableModelPlan,
        population: &SegmentedPopulation,
    ) -> Result<Option<Self>> {
        let Some(request) = request else {
            return Ok(None);
        };
        if model.population_mixture.is_some() {
            return Err(MantraError::Unsupported(
                "observation_limits on a population mixture: the class weights have no simulated \
                 score to average, so the metric would leave them out (issue #51)"
                    .into(),
            ));
        }
        let limits = resolve_limits(model, &request.limits, None)?;
        Ok(Some(Self {
            template: with_declared_limits(model, population, &limits)?,
            request: request.clone(),
            last: Mutex::new(None),
        }))
    }

    /// The information at `candidate`, in its closure's own coordinate order.
    pub(crate) fn information(
        &self,
        candidate: &ExecutableModelPlan,
        policy: &RuntimePolicy,
    ) -> Result<MonteCarloScoreInformation> {
        let key: Vec<u64> = crate::read_coordinates(candidate)?
            .to_vec()
            .into_iter()
            .map(f64::to_bits)
            .collect();
        let mut last = self.last.lock().expect("no reader panics holding this");
        if let Some((cached, batched)) = last.as_ref() {
            if *cached == key {
                return Ok(batched.information.clone());
            }
        }
        let batched = monte_carlo_information_under_limits(
            candidate,
            &self.template,
            policy,
            self.request.samples,
            self.request.seed,
        )?;
        let information = batched.information.clone();
        *last = Some((key, batched));
        Ok(information)
    }

    pub(crate) fn expectation(&self) -> String {
        format!(
            "Monte Carlo expected information of the reported records under declared lower limits \
             of quantification (issue #51): the sum over blocks of E[s s^T], s the exact \
             LaplaceContinuous score of a block's joint reported history, over {} simulated \
             population replicates (seed {}); each record of a limited endpoint is reported as \
             its value at or above the limit and as the event below it otherwise",
            self.request.samples, self.request.seed
        )
    }

    /// The record of the information at `model`, and why a report on it is not qualified.
    fn report(
        &self,
        model: &ExecutableModelPlan,
        policy: &RuntimePolicy,
    ) -> Result<(ObservationLimitsReport, Vec<String>)> {
        let information = self.information(model, policy)?;
        let last = self.last.lock().expect("no reader panics holding this");
        let batched = &last.as_ref().expect("just read").1;
        let largest = batched
            .relative_standard_error_of_standard_errors()
            .ok()
            .and_then(|errors| {
                errors
                    .into_iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
            });
        let shift = batched.largest_score_shift().ok();
        let mut why = Vec::new();
        if let Some(shift) = shift.as_ref().filter(|shift| shift.is_material()) {
            why.push(format!(
                "under this censoring the LaplaceContinuous score has a mean that moves {} by \
                 {:.2} of its standard error (Monte Carlo error {:.2}), above {SCORE_SHIFT_LIMIT}: \
                 the approximation is not the records' law there, and its score outer product is \
                 not their information",
                shift.coordinate, shift.standard_errors, shift.monte_carlo_error
            ));
        }
        if information.failed_subject_draws > 0 {
            why.push(format!(
                "{} of {} simulated blocks had no score",
                information.failed_subject_draws,
                information.failed_subject_draws + information.subject_draws
            ));
        }
        if information.block_evaluations.is_some() {
            why.push("a simulated block's conditional-mode search stopped short".into());
        }
        let limit = self.request.maximum_relative_monte_carlo_error;
        match &largest {
            Some((i, error)) if *error > limit => why.push(format!(
                "the Monte Carlo relative error of {}'s standard error is {error:.3}, above the \
                 declared {limit}; raise observation_limits.samples",
                information.parameters[*i]
            )),
            // The metric's own spectrum says a metric without an inverse is not qualified.
            _ => {}
        }
        Ok((
            ObservationLimitsReport {
                scored_blocks: information.subject_draws,
                failed_blocks: information.failed_subject_draws,
                batches: LIMIT_INFORMATION_BATCHES,
                largest_error_coordinate: largest
                    .as_ref()
                    .map(|(i, _)| information.parameters[*i].clone()),
                largest_relative_monte_carlo_error: largest.map(|(_, error)| error),
                largest_score_shift: shift,
            },
            why,
        ))
    }
}

/// What an expected-information report says of the limits its records were reported under: with
/// declared limits, their record and a finding where it does not qualify; without, the finding
/// that its censored records were counted as something they are not.
pub(crate) fn expected_information_limits(
    limits: Option<&LimitMetric>,
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<(Option<ObservationLimitsReport>, Option<Diagnostic>)> {
    let Some(limits) = limits else {
        return Ok((
            None,
            crate::uncertainty_pipeline::censored_records_finding(model, population),
        ));
    };
    let (report, why) = limits.report(model, policy)?;
    let finding = (!why.is_empty()).then(|| Diagnostic {
        code: "observation_limits_information_unqualified".into(),
        status: Status::Warning,
        message: format!(
            "the expected information under the declared limits does not qualify the report: {}",
            why.join("; ")
        ),
        context: Default::default(),
    });
    Ok((Some(report), finding))
}
