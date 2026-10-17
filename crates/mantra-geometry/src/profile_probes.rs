//! Profile-likelihood probes along weak eigendirections (issue #47): the report and request types.
//!
//! These are *types only*. A profile re-optimizes every other chart coordinate, which needs the
//! nuisance optimizer in `mantra-explore`; that crate sits above this one (explore -> fit ->
//! geometry), so `mantra-api` composes the two (`analyze_geometry_with_profile_probes`) and
//! `analyze_geometry` itself refuses a request that asks for profile probes rather than silently
//! returning a report without them.
//!
//! What a profile probe is not: the straight probe in [`crate::WeakDirectionProbe`] moves along the
//! eigenvector with every other coordinate held; the profile moves the others to their optimum. For an
//! eigenvector `u` of the *full-chart* observed Hessian the two curvatures coincide (`u` is its own
//! Schur complement direction), so any difference between them measures coupling to coordinates the
//! information block does not contain, or non-quadratic behaviour.

use crate::{NamedValue, ProbeScaling};
use mantra_types::Status;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_points_per_side() -> usize {
    4
}
fn default_max_iterations() -> usize {
    200
}
fn default_gradient_tolerance() -> f64 {
    1e-5
}
fn default_finite_difference_step() -> f64 {
    1e-5
}

/// Opt-in profile probes of the weak eigendirections the report already selects. The chart radius of
/// each probe is the one the straight probes use (`fixed_chart_radius`, and the capped unit
/// information distance), so a profile and a straight probe are compared at the same `t`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileProbeRequest {
    /// Each probe is scanned on `2 * points_per_side + 1` points, `t = 0` and `+-radius` included.
    #[serde(default = "default_points_per_side")]
    pub points_per_side: usize,
    #[serde(default = "default_max_iterations")]
    pub max_iterations: usize,
    /// Max-norm of the nuisance chart gradient accepted as converged.
    #[serde(default = "default_gradient_tolerance")]
    pub gradient_tolerance: f64,
    #[serde(default = "default_finite_difference_step")]
    pub finite_difference_step: f64,
}

impl Default for ProfileProbeRequest {
    fn default() -> Self {
        Self {
            points_per_side: default_points_per_side(),
            max_iterations: default_max_iterations(),
            gradient_tolerance: default_gradient_tolerance(),
            finite_difference_step: default_finite_difference_step(),
        }
    }
}

impl ProfileProbeRequest {
    pub fn validate(&self) -> mantra_types::Result<()> {
        if self.points_per_side == 0 || self.max_iterations == 0 {
            return Err(mantra_types::MantraError::Validation(
                "profile_probes: points_per_side and max_iterations must be positive".into(),
            ));
        }
        for (name, value) in [
            ("gradient_tolerance", self.gradient_tolerance),
            ("finite_difference_step", self.finite_difference_step),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(mantra_types::MantraError::Validation(format!(
                    "profile_probes: {name} must be positive and finite"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProfileProbePointStatus {
    Evaluated,
    /// Evaluated, but the nuisance optimization did not meet its gradient tolerance.
    ProfileNotConverged,
    /// A nuisance coordinate sits on a declared bound.
    ProfileAtBound,
    EvaluationFailed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileProbePoint {
    /// Chart distance along the unit eigenvector from the evaluation point.
    pub t: f64,
    pub status: ProfileProbePointStatus,
    pub profiled_objective: Option<f64>,
    /// `profiled_objective(t) - profiled_objective(0)`.
    pub change_from_profile_at_zero: Option<f64>,
    /// `1/2 t^2 lambda`: the declared information metric's quadratic prediction, beside the profile.
    pub quadratic_prediction: f64,
    pub gradient_max_norm: Option<f64>,
    pub failure: Option<String>,
    /// The blocks whose conditional-mode search stopped short in the evaluation behind
    /// `profiled_objective` (issue #283). Absent where every search converged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unconverged_blocks: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileProbeDenominators {
    pub requested: usize,
    pub evaluated: usize,
    pub profile_not_converged: usize,
    pub profile_at_bound: usize,
    pub evaluation_failed: usize,
    /// Points whose value was read at a conditional-mode search that stopped short (issue #283),
    /// counted in their own status as well. Absent when zero.
    #[serde(default, skip_serializing_if = "mantra_types::omit::none")]
    pub unconverged_points: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WeakDirectionProfileProbe {
    pub direction_index: usize,
    pub eigenvalue: f64,
    pub scaling: ProbeScaling,
    pub chart_radius: f64,
    pub capped: bool,
    /// The unit eigenvector, by the information chart's own coordinate labels.
    pub unit_direction: Vec<NamedValue>,
    pub status: Status,
    /// The nuisance coordinates are every other chart coordinate of the model, including the ones
    /// this report's information block does not contain.
    pub nuisance_treatment: String,
    /// The objective scored: the same approximation the straight probes score.
    pub objective: String,
    pub anchor_objective: Option<f64>,
    pub points: Vec<ProfileProbePoint>,
    pub denominators: Option<ProfileProbeDenominators>,
    /// The symmetric mean `(p(+r) + p(-r)) / 2` over the quadratic prediction `1/2 r^2 lambda`, at
    /// the outermost `t`; the first-order term cancels in the mean, as in `QuadraticCheck`.
    pub symmetric_mean_over_prediction: Option<f64>,
    /// Set when the whole probe could not run (e.g. a label the explore chart does not have).
    pub error: Option<String>,
}
