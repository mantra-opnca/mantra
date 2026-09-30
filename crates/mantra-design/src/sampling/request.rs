//! The `mantra.experimental-design-request/v1alpha1` contract (issue #45): D-optimal observation
//! times for one group of identical-design subjects under one compiled model.
//!
//! An experimental-design request is a detachable analysis artifact, distinct from a #66 decision
//! request: a decision picks an intervention against exposure targets, a design picks *when to
//! observe* against an information criterion. Neither is ever a model parameter, so the scientific
//! model's hash is unchanged by this request.

use mantra_information::InformationKind;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const EXPERIMENTAL_DESIGN_REQUEST_SCHEMA: &str = "mantra.experimental-design-request/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExperimentalDesignRequest {
    pub schema_version: String,
    /// The fully declared expected-information object the criterion reads.
    pub information: InformationSpec,
    /// Which observations move, and the horizon they move inside.
    pub observation_times: ObservationTimeSpec,
    #[serde(default)]
    pub criterion: DesignCriterion,
    #[serde(default)]
    pub singularity: SingularityPolicy,
    #[serde(default)]
    pub optimizer: OptimizerSpec,
    /// The independent comparator search, run on the same criterion.
    #[serde(default)]
    pub comparator: ComparatorSpec,
    /// Exactly one independent reference (analytical optimum, or an external PopED/PFIM result).
    pub reference: ReferenceSpec,
    /// Simulation-estimation of the baseline, selected and reference schedules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulation_estimation: Option<SimulationEstimationSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InformationSpec {
    /// Only the individual expected FIM at `eta = 0` has a declared expected-information contract
    /// over observation times today; any other kind is an explicit error, not a fallback.
    pub kind: InformationKind,
    /// The information operator's finite-difference step for sensitivities it does not get exactly.
    pub step: f64,
    /// The local parameter point the criterion is evaluated at, declared by the request. It must
    /// equal the point the model package compiles to (chart, ordered coordinate labels and
    /// values); a disagreement is an explicit error, never a silent override of either side.
    pub local_point: LocalPoint,
}

impl InformationSpec {
    pub fn eta_zero_fim(step: f64, local_point: LocalPoint) -> Self {
        Self {
            kind: InformationKind::IndividualExpectedFimAtEtaZero,
            step,
            local_point,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LocalPoint {
    /// The information chart's name, as the information object reports it (`log-positive`).
    pub chart: String,
    /// The information coordinates in matrix order.
    pub coordinates: Vec<LocalCoordinate>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LocalCoordinate {
    /// The chart coordinate's label, e.g. `log_CL`.
    pub label: String,
    /// The parameter's natural-scale value at the local point.
    pub natural_value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObservationTimeSpec {
    /// The horizon `T_max`: movable times live in the open interval `(0, T_max)`.
    pub max_time: f64,
    /// The template's own schedule, which must equal the k-th ordinary observation of every
    /// subject. It is the baseline the optimized schedule is compared against.
    pub baseline: Vec<f64>,
    /// Stable semantic identities of the `K` movable slots, in baseline order. A slot is the same
    /// scientific observation opportunity for every subject; its identity is this id (with each
    /// subject's `source_row` lineage reported beside it), not its position in a schedule.
    /// Defaults to `slot_1 ... slot_K`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slots: Vec<String>,
    /// Restricts the movable observations to one endpoint; required for a multi-endpoint model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DesignCriterion {
    /// `Phi_D = log det G(xi, Theta)`, maximized.
    #[default]
    LogDet,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "policy")]
pub enum SingularityPolicy {
    /// A schedule whose information matrix is not positive definite, or whose reciprocal
    /// condition number `lambda_min / lambda_max` is below the floor (a rank-deficient matrix can
    /// pass a Cholesky factorization on roundoff), is *not evaluable*; it is counted and reported,
    /// never scored `-inf` or silently ridged.
    NonEvaluable {
        #[serde(default = "default_condition_floor")]
        reciprocal_condition_floor: f64,
    },
    /// `log det (G + ridge I)`: an explicit, named regularization, echoed on every value it touches.
    Ridge { ridge: f64 },
}

fn default_condition_floor() -> f64 {
    1e-12
}

impl Default for SingularityPolicy {
    fn default() -> Self {
        Self::NonEvaluable {
            reciprocal_condition_floor: default_condition_floor(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OptimizerSpec {
    /// Number of starts: the baseline, the equal-spacing schedule, then keyed random starts.
    pub starts: usize,
    pub seed: u64,
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    /// Central-difference step of the criterion gradient in *time*, as a fraction of `max_time`
    /// (shrunk where neighbouring times are closer than four steps). A named approximation.
    pub gradient_step: f64,
    /// Step of the second-difference Hessian model, same units.
    pub hessian_step: f64,
    /// Standard deviation of the additive-log-ratio coordinates of the random starts.
    pub start_spread: f64,
}

impl Default for OptimizerSpec {
    fn default() -> Self {
        Self {
            starts: 8,
            seed: 20260929,
            max_iterations: 100,
            gradient_tolerance: 1e-6,
            gradient_step: 1e-5,
            hessian_step: 1e-3,
            start_spread: 1.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparatorSpec {
    /// Exhaustive search over all `K`-subsets of this many equally spaced interior times.
    pub grid_points: usize,
}

impl Default for ComparatorSpec {
    fn default() -> Self {
        Self { grid_points: 30 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceKind {
    /// A closed-form or independently derived optimum (own derivatives, own optimizer).
    Analytical,
    Poped,
    Pfim,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReferenceSpec {
    pub kind: ReferenceKind,
    /// Where the reference came from (script path, package version, derivation note).
    pub source: String,
    /// The reference optimum's times.
    pub times: Vec<f64>,
    /// The reference's own declared criterion value, if it reports one; compared with the value
    /// mantra computes at the same times.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_det: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulationEstimationSpec {
    pub replicates: usize,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Fits start from the truth times this factor on every fixed effect and residual scale
    /// (`1.0` would start at the truth, which flatters the optimizer).
    pub start_multiplier: f64,
    pub max_iterations: usize,
    /// Confidence level of the design-predicted Wald interval whose coverage is reported.
    pub level: f64,
}
