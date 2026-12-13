//! `mantra.qsp-calibration-request/v1alpha1`: the analysis request of a QSP calibration (issue
//! #329, `docs/qsp.md`). The objective, what is held, the dependence and failure policy, the
//! optimizer and an optional population search are all declared here, never by the model.

use mantra_fit::deterministic_calibration::{
    DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME, WEIGHTED_RESIDUAL_COST_NAME,
};
use mantra_fit::global_search::GlobalSearchRequest;
use mantra_model::held::HeldParameterRequest;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const CALIBRATION_REQUEST_SCHEMA: &str = "mantra.qsp-calibration-request/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QspCalibrationRequest {
    pub schema_version: String,
    /// The SHA-256 of the exact input files the request was written for, checked when given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digests: Option<InputDigests>,
    pub objective: ObjectiveDeclaration,
    /// The population parameters held at the package's values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<HeldParameterRequest>,
    /// How the records depend on one another given the parameters.
    pub dependence: Dependence,
    /// What a trial point at which an experiment fails is.
    pub failure_policy: FailurePolicy,
    /// The local optimizer, by its catalog name (`mantra optimizers`).
    pub optimizer: String,
    /// The optimizer's iteration budget; absent, the fitter's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<usize>,
    /// `WeightedResidualCost` only: a declared stop test for its trust region, in units of the
    /// cost. A fit is converged where `g' G^-1 g / 2` falls below it: half the squared metric
    /// gradient norm, `G` the trust region's metric (`J'WJ` under its chart-unit ridge), which is
    /// the decrease a full step predicts under the quadratic model in that metric. Absent, the
    /// trust region's own test, a norm below `1e-8`. Declare it above the cost's evaluation noise
    /// at the solver tolerances used, or no fit can meet it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_decrease_tolerance: Option<f64>,
    /// Which step `rtr` takes (issue #413, `docs/conventional-trust-region.md`): its own Riemannian
    /// step, the default, which serializes to nothing, or the declared conventional (Coleman-Li)
    /// trust region over a box of the estimated chart coordinates. Read by `rtr` alone, for either
    /// objective and for a search's polishes; refused by name with any other optimizer.
    #[serde(
        default,
        skip_serializing_if = "mantra_fit::TrustRegionStep::is_default"
    )]
    pub trust_region_step: mantra_fit::TrustRegionStep,
    /// A population search (`gage`, `cma-es`, `multistart`; `docs/global-start.md`), whose
    /// algorithm must agree with `optimizer`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_search: Option<GlobalSearchRequest>,
}

/// SHA-256 digests (lowercase hex) of the input files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InputDigests {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measurements: Option<String>,
}

/// The declared objective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ObjectiveDeclaration {
    /// The calibration records' likelihood under each endpoint's declared residual law.
    DeterministicMechanisticLikelihood,
    /// `0.5 * sum w (T(y) - T(h))^2` over the calibration records, never a log likelihood.
    WeightedResidualCost {
        transform: ResidualTransform,
        variance_meaning: VarianceMeaning,
        /// A weight for each endpoint, optionally for one experiment; a measurement row's own
        /// `weight` takes precedence. Every scored record must get exactly one.
        weights: Vec<WeightRule>,
    },
}

impl ObjectiveDeclaration {
    /// The objective's reported name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::DeterministicMechanisticLikelihood => DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME,
            Self::WeightedResidualCost { .. } => WEIGHTED_RESIDUAL_COST_NAME,
        }
    }
}

/// The scale residuals are taken on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ResidualTransform {
    Identity,
    /// Natural logarithm of observation and prediction; an observation at or below zero is
    /// refused by name.
    Log,
}

/// What the weights mean, which decides what is reported beyond the estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VarianceMeaning {
    /// Each weight is the inverse of the record's known variance on the transformed scale:
    /// covariance `(J'WJ)^-1`, chi-square profile intervals.
    KnownInverseVariance,
    /// The weights are proportional to inverse variances with one unknown scale: covariance
    /// `s^2 (J'WJ)^-1`, `s^2 = 2C/(n-p)`; profiles carry no interval.
    Relative,
    /// The weights carry no variance meaning: estimates only.
    Uninterpreted,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WeightRule {
    pub endpoint: String,
    /// Absent, every experiment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experiment: Option<String>,
    pub weight: f64,
}

/// The records' dependence given the parameters. Only independence is provided; any other is a
/// different likelihood and is not offered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Dependence {
    /// Every record independent of every other given the parameters, replicates included.
    IndependentRecords,
}

/// What a trial point at which an experiment cannot be evaluated is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FailurePolicy {
    /// The trial is refused and the experiment named: an objective over fewer experiments than
    /// the protocol's is never formed.
    RefuseTrial,
}

impl QspCalibrationRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != CALIBRATION_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported QSP calibration request schema {} (expected \
                 {CALIBRATION_REQUEST_SCHEMA})",
                self.schema_version
            )));
        }
        if let Some(held) = &self.held {
            held.validate()?;
        }
        if let Some(tolerance) = self.predicted_decrease_tolerance {
            if !matches!(
                self.objective,
                ObjectiveDeclaration::WeightedResidualCost { .. }
            ) {
                return Err(MantraError::Unsupported(format!(
                    "predicted_decrease_tolerance is a stop test of \
                     {WEIGHTED_RESIDUAL_COST_NAME}'s trust region; \
                     {DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME} stops on its fitter's own tests"
                )));
            }
            if !tolerance.is_finite() || tolerance <= 0.0 {
                return Err(MantraError::Validation(format!(
                    "predicted_decrease_tolerance must be positive and finite, not {tolerance}"
                )));
            }
        }
        if !self.trust_region_step.is_default() {
            // Only `rtr` takes a step the conventional trust region can replace: the local
            // optimizer, or a search's polish (issue #413).
            let stepper = match &self.global_search {
                None => Some(self.optimizer.parse::<mantra_fit::OptimizerKind>()?),
                Some(search) => search.polish.as_ref().map(|polish| polish.optimizer),
            };
            if stepper != Some(mantra_fit::OptimizerKind::Rtr) {
                return Err(MantraError::Validation(format!(
                    "trust_region_step = {} has no effect under {}: only rtr takes a \
                     trust-region step it can replace (issue #413)",
                    self.trust_region_step.label(),
                    match (&self.global_search, stepper) {
                        (Some(_), None) => "a search with no polish".to_string(),
                        (_, Some(kind)) => kind.spec().name.to_string(),
                        (None, None) => self.optimizer.clone(),
                    }
                )));
            }
        }
        if let ObjectiveDeclaration::WeightedResidualCost { weights, .. } = &self.objective {
            let mut seen = BTreeSet::new();
            for rule in weights {
                if !rule.weight.is_finite() || rule.weight <= 0.0 {
                    return Err(MantraError::Validation(format!(
                        "the weight of endpoint {} must be positive and finite",
                        rule.endpoint
                    )));
                }
                if !seen.insert((rule.endpoint.as_str(), rule.experiment.as_deref())) {
                    return Err(MantraError::Validation(format!(
                        "endpoint {}{} is weighted twice",
                        rule.endpoint,
                        rule.experiment
                            .as_deref()
                            .map(|e| format!(" in experiment {e}"))
                            .unwrap_or_default()
                    )));
                }
            }
        }
        Ok(())
    }

    /// The weight of a record of `endpoint` in `experiment` under the request's rules: the
    /// experiment's own rule before the endpoint's general one.
    pub fn rule_weight(&self, experiment: &str, endpoint: &str) -> Option<f64> {
        let ObjectiveDeclaration::WeightedResidualCost { weights, .. } = &self.objective else {
            return None;
        };
        weights
            .iter()
            .find(|r| r.endpoint == endpoint && r.experiment.as_deref() == Some(experiment))
            .or_else(|| {
                weights
                    .iter()
                    .find(|r| r.endpoint == endpoint && r.experiment.is_none())
            })
            .map(|r| r.weight)
    }
}
