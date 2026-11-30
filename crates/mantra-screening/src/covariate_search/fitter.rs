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
    pub value: f64,
    /// The base fit's value.
    pub base: f64,
    /// The natural value where the chart gives it alone: `exp` of a `log` coordinate, an Omega
    /// variance `exp(2 c)` from a diagonal log-Cholesky coordinate whose row has no off-diagonal
    /// entry, and the base fit's likewise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub natural: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub natural_base: Option<f64>,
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
}
