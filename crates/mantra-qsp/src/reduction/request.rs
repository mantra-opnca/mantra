//! The reduction request (`mantra.reduction-request/v1alpha1`): the anchor's holds, the frozen
//! design and validation QoIs, the tracing budget and rules, the child's calibration and the
//! validation gates. Every number is declared; none has a default.

use mantra_model::held::HeldParameterRequest;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::request::InputDigests;

pub const REDUCTION_REQUEST_SCHEMA: &str = "mantra.reduction-request/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReductionRequest {
    pub schema_version: String,
    /// The SHA-256 of the exact model and protocol files the request was written for, checked
    /// when given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digests: Option<InputDigests>,
    /// Population parameters held at the package's values: neither traced nor calibrated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<HeldParameterRequest>,
    /// The reduction-design QoIs, each on a calibration-split experiment: the predictions the
    /// metric is built from and the child is calibrated to.
    pub qois: Vec<QoiRow>,
    /// The validation QoIs, each on a validation-split experiment, frozen before tracing; none
    /// makes every result exploratory.
    #[serde(default)]
    pub validation: Vec<ValidationRow>,
    pub trace: TraceSettings,
    pub calibration: CalibrationSettings,
    pub gates: Gates,
}

/// One prediction to preserve: an endpoint of an experiment at a time, with its fixed positive
/// scale `s` in the endpoint's unit (`r = h / s`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QoiRow {
    pub experiment: String,
    pub endpoint: String,
    pub time: f64,
    pub scale: f64,
}

/// A held-out prediction and its tolerance in the endpoint's unit. A protected row's endpoint
/// must exist in every child; an unprotected one a child cannot predict is counted as
/// unavailable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ValidationRow {
    pub experiment: String,
    pub endpoint: String,
    pub time: f64,
    pub scale: f64,
    pub tolerance: f64,
    #[serde(default)]
    pub protected: bool,
}

/// The weakest direction's resolution, the geodesic's integration and the boundary rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TraceSettings {
    /// A point whose smallest singular value is below this fraction of its largest is not
    /// numerically resolved: a rank-deficient anchor, or the end of an interior solve.
    pub rank_tolerance: f64,
    /// The weakest direction is resolved only where the smallest singular value is at most this
    /// fraction of the second smallest.
    pub eigengap: f64,
    /// The geodesic's affine-time budget (unit metric speed: prediction-space arc length).
    pub max_time: f64,
    pub initial_step: f64,
    pub relative_tolerance: f64,
    pub absolute_tolerance: f64,
    pub max_steps: usize,
    pub min_step: f64,
    /// Each coordinate may move this many chart units from the anchor.
    pub box_radius: f64,
    pub boundary: BoundaryRule,
    /// The branch is traced again with its tolerances and smallest step divided by this (> 1).
    pub refinement_factor: f64,
    /// The two traces agree where their boundary loadings' cosine is at least this.
    pub loading_agreement: f64,
}

/// The numerical evidence of an approached boundary; every clause must hold at one point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BoundaryRule {
    /// The smallest singular value at most this fraction of its anchor value.
    pub singular_value_decline: f64,
    /// With two coordinates or more, the smallest at most this fraction of the second smallest.
    pub separation: f64,
    /// The window, in accepted points, over which the plateau and the loading trend are read.
    pub window: usize,
    /// The scaled predictions move at most this far (Euclidean, scaled units) over the window.
    pub plateau_tolerance: f64,
    /// The weakest right singular vectors at the window's two ends have at least this cosine.
    pub loading_stability: f64,
}

/// The child's calibration to the parent's anchor predictions on the design QoIs, by the
/// existing `WeightedResidualCost` fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalibrationSettings {
    pub optimizer: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_decrease_tolerance: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Gates {
    /// Every validation row's `|child - full| / scale` at most this.
    pub max_scaled_error: f64,
    /// The approach sequence's last root-mean-square scaled distance at most this.
    pub approach_tolerance: f64,
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

impl TraceSettings {
    pub fn validate(&self) -> Result<()> {
        let t = self;
        let fraction = |value: f64| value.is_finite() && value > 0.0 && value < 1.0;
        if !fraction(t.rank_tolerance)
            || !fraction(t.eigengap)
            || !fraction(t.boundary.singular_value_decline)
            || !fraction(t.boundary.separation)
            || !fraction(t.boundary.loading_stability)
            || !fraction(t.loading_agreement)
        {
            return Err(MantraError::Validation(
                "the rank tolerance, eigengap, singular-value decline, separation, loading \
                 stability and loading agreement are each a fraction strictly between 0 and 1"
                    .into(),
            ));
        }
        if !positive(t.box_radius)
            || !positive(t.boundary.plateau_tolerance)
            || t.boundary.window == 0
            || !(t.refinement_factor.is_finite() && t.refinement_factor > 1.0)
        {
            return Err(MantraError::Validation(
                "the box radius and plateau tolerance are positive, the window at least one point \
                 and the refinement factor above one"
                    .into(),
            ));
        }
        Ok(())
    }
}

impl ReductionRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != REDUCTION_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported reduction request schema {} (expected {REDUCTION_REQUEST_SCHEMA})",
                self.schema_version
            )));
        }
        if let Some(held) = &self.held {
            held.validate()?;
        }
        if self.qois.is_empty() {
            return Err(MantraError::Validation(
                "a reduction request declares at least one design QoI".into(),
            ));
        }
        for (index, row) in self.qois.iter().enumerate() {
            if !row.time.is_finite() || !positive(row.scale) {
                return Err(MantraError::Validation(format!(
                    "design QoI {index} needs a finite time and a positive finite scale"
                )));
            }
        }
        for (index, row) in self.validation.iter().enumerate() {
            if !row.time.is_finite() || !positive(row.scale) || !positive(row.tolerance) {
                return Err(MantraError::Validation(format!(
                    "validation QoI {index} needs a finite time and a positive finite scale and \
                     tolerance"
                )));
            }
        }
        self.trace.validate()?;
        if !positive(self.gates.max_scaled_error) || !positive(self.gates.approach_tolerance) {
            return Err(MantraError::Validation(
                "the gates' scaled error and approach tolerance are positive".into(),
            ));
        }
        Ok(())
    }
}
