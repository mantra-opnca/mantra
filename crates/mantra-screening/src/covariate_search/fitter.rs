//! The backend contract of a covariate structure search: something that fits a structure of the
//! dictionary on a named objective. A recycled bank (`mantra-postre`) fits it with no model
//! evaluation; an exact backend refits the model. The drivers and their reports read only this.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::dictionary::Dictionary;

/// A subject whose Pareto `k` at a fitted point is above the bank's threshold, with its
/// importance-weighted posterior moments there: where a redraw centres its proposal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TailSubject {
    /// Bank order.
    pub index: usize,
    pub subject: String,
    pub pareto_k: f64,
    pub effective_sample_size: f64,
    pub mean: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
}

/// Each subject's Pareto `k` at a fitted point: read once there, never on a trial point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParetoCheck {
    pub threshold: f64,
    pub largest: Option<f64>,
    pub smallest_effective_sample_size: Option<f64>,
    /// The subjects above the threshold.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub over: Vec<TailSubject>,
}

/// A nuisance coordinate's value in a structure's fit, beside the base fit's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SharedValue {
    /// The chart coordinate's label.
    pub coordinate: String,
    /// What it moves, by the id the model declares.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<mantra_model::chart_coordinate::CoordinateTarget>,
    pub value: f64,
    /// The base fit's value.
    pub base: f64,
    /// The natural value where the coordinate gives it alone, and the base fit's likewise: a
    /// parameter's through its declared domain, an Omega variance `exp(2 c)` from a diagonal
    /// log-Cholesky coordinate whose row has no other entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub natural: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub natural_base: Option<f64>,
    /// Why there is no natural value, where there is none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub natural_unavailable: Option<String>,
}

/// One structure's fit by a backend: its coefficients on the backend's objective, with no prior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StructureFit {
    pub coefficients: Vec<f64>,
    /// The backend's objective at the coefficients and nuisance coordinates.
    pub value: f64,
    /// The nuisance coordinates the backend re-estimates with the coefficients (a bank's shared
    /// axes, locations and Omega; an exact fit's every other parameter).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared: Vec<SharedValue>,
    /// The optimizer's stop, and the Newton decrement where it named another stop than
    /// convergence.
    pub stop: String,
    /// On a draw bank, each subject's Pareto `k` at the fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pareto: Option<ParetoCheck>,
    /// The Monte Carlo standard error of `value` where the backend estimates it by sampling (an
    /// importance-sampling evaluation at a SAEM estimate, issue #365).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_standard_error: Option<f64>,
    /// What the backend says of the fit short of refusing it (a SAEM stage that did not reach
    /// its stationarity test, an importance estimate its own rule does not qualify).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// One redraw round a draw-bank backend ran before a method's report: the subjects redrawn and
/// the bank it made.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RedrawRound {
    pub round: usize,
    pub subjects: Vec<String>,
    pub bank_digest: String,
}

/// Samples of every subject's individual parameters from their conditional distributions at a
/// fit, on the charts their random effects enter (`phi = location + eta`), in the dictionary's
/// subject and axis order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConditionalSamples {
    /// Each subject's location under the fitted structure, `[subject][axis]`.
    pub location: Vec<Vec<f64>>,
    /// `[subject][replicate][axis]`.
    pub samples: Vec<Vec<Vec<f64>>>,
    /// Per axis, whether its parameter has no random effect: its samples are its location and no
    /// test on them says anything. Empty where every axis has one.
    pub fixed_axes: Vec<bool>,
    /// What the chains proposed, where the backend ran any (an exact backend; a bank resamples
    /// its draws).
    pub sampler: Option<super::conditional::SamplerSummary>,
}

impl ConditionalSamples {
    /// Each subject's mean individual parameter over its replicates, on `axis`.
    pub fn mean_parameter(&self, axis: usize) -> Vec<f64> {
        self.samples
            .iter()
            .map(|replicates| {
                replicates.iter().map(|phi| phi[axis]).sum::<f64>() / replicates.len() as f64
            })
            .collect()
    }

    /// Whether `axis` has no random effect.
    pub fn is_fixed(&self, axis: usize) -> bool {
        self.fixed_axes.get(axis).copied().unwrap_or(false)
    }

    /// Each subject's mean random effect over its replicates, on `axis`.
    pub fn mean_effect(&self, axis: usize) -> Vec<f64> {
        self.mean_parameter(axis)
            .iter()
            .zip(&self.location)
            .map(|(phi, location)| phi - location[axis])
            .collect()
    }
}

/// The stream a backend draws conditional samples on: the request's seed and the search's
/// iteration, so every iteration's samples are its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleKey {
    pub seed: u64,
    pub iteration: usize,
}

/// Fits structures of one dictionary on one named objective.
pub trait StructureFitter: Sync {
    /// The objective every fit's `value` is of.
    fn objective_name(&self) -> &str;
    fn dictionary(&self) -> &Dictionary;
    /// Fits `structure`, started from `from`'s fit where one is given (its coefficients carried,
    /// a new column at zero); an error names why there is no fit.
    fn fit(
        &self,
        structure: &[usize],
        from: Option<(&[usize], &StructureFit)>,
        max_iterations: usize,
    ) -> std::result::Result<StructureFit, String>;

    /// The records the objective scores, where the backend knows them (the conventional
    /// methods' replicate rule reads it).
    fn observations(&self) -> Option<usize> {
        None
    }

    /// `replicates` samples of each subject's individual parameters at `structure`'s fit, or an
    /// error naming why the backend has none (the sample-based searches then refuse to run).
    fn conditional_samples(
        &self,
        _structure: &[usize],
        _fit: &StructureFit,
        _replicates: usize,
        _key: SampleKey,
    ) -> std::result::Result<ConditionalSamples, String> {
        Err(format!(
            "the {} backend draws no conditional samples",
            self.objective_name()
        ))
    }
}
