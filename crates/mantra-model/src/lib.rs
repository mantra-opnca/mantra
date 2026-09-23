//! Typed scientific-model grammar, migration, and executable-plan contracts.

pub mod aggregate;
pub mod distributions;
pub mod held;
mod higher_order_dual;
pub mod mbma;
mod special_functions;
mod tensor;

pub use distributions::hidden_markov::{
    HiddenEmission, HiddenGeneratorRow, HiddenGeneratorTarget, HiddenState, HiddenTarget,
    HiddenTransitionRow,
};
pub use distributions::mixed::{MixedComponent, MixedWeight, PredictionTransform};
pub use distributions::observed_lag::{LagBranch, LagTransition};
pub use distributions::{
    DistributionFamily, LagSource, LagTerm, LagTransform, ParameterBinding, ParameterLink,
    TermCoefficient,
};
pub use higher_order_dual::{GradingPolicy, HigherOrderDual};
pub use tensor::{
    canonical_tuples, retained_indices_order3, retained_indices_order4, Grading, Tensor2, Tensor3,
    Tensor4,
};

pub use mantra_types::{
    CensoringDirection, CensoringLimits, MantraError, ObservedLag, Result, SemanticId, Unit,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

pub const MODEL_PACKAGE_SCHEMA: &str = "mantra.model-package/v1alpha5";
/// Read-only migration input: v1alpha5 without occasion-level random-effect blocks.
pub const V1ALPHA4_MODEL_PACKAGE_SCHEMA: &str = "mantra.model-package/v1alpha4";
pub const PREVIOUS_MODEL_PACKAGE_SCHEMA: &str = "mantra.model-package/v1alpha3";
pub const LEGACY_MODEL_PACKAGE_SCHEMA: &str = "mantra.model-package/v1alpha1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AdministrationRoute {
    IvBolus,
    Infusion,
    /// First-order absorption from an extravascular depot (oral, subcutaneous, intramuscular,
    /// etc. — the kinetics are identical regardless of physical route, so this is not
    /// oral-specific). `oral_first_order` is accepted as a deserialization alias for documents
    /// written before this was renamed.
    #[serde(alias = "oral_first_order")]
    ExtravascularFirstOrder,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParameterDomain {
    Real,
    Nonnegative,
    Positive,
    Bounded {
        lower: f64,
        upper: f64,
    },
    /// The open half-line `(lower, ∞)`, charted by the shifted log `ln(value - lower)` (issue
    /// #190: e.g. a transform shape parameter whose admissible set is bounded below at a value
    /// other than `0`). `Positive` is the `lower = 0` case, kept as its own variant so existing
    /// packages keep their canonical form.
    GreaterThan {
        lower: f64,
    },
}

impl ParameterDomain {
    /// Validates whether a natural-scale parameter value is strictly valid within this domain.
    pub fn validate_value(&self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(MantraError::Validation(
                "parameter value must be finite".into(),
            ));
        }
        match *self {
            Self::Real => Ok(()),
            Self::Nonnegative => {
                if value >= 0.0 {
                    Ok(())
                } else {
                    Err(MantraError::Validation(format!(
                        "parameter value {value} violates nonnegative domain"
                    )))
                }
            }
            Self::Positive => {
                if value > 0.0 {
                    Ok(())
                } else {
                    Err(MantraError::Validation(format!(
                        "parameter value {value} violates positive domain"
                    )))
                }
            }
            Self::Bounded { lower, upper } => {
                if !lower.is_finite() || !upper.is_finite() || lower >= upper {
                    return Err(MantraError::Validation(format!(
                        "bounded domain bounds [{lower}, {upper}] are invalid: lower must be strictly less than upper and both must be finite"
                    )));
                }
                if value > lower && value < upper {
                    Ok(())
                } else {
                    Err(MantraError::Validation(format!(
                        "parameter value {value} is outside open bounded domain ({lower}, {upper})"
                    )))
                }
            }
            Self::GreaterThan { lower } => {
                if !lower.is_finite() {
                    return Err(MantraError::Validation(format!(
                        "greater_than domain lower bound {lower} must be finite"
                    )));
                }
                if value > lower {
                    Ok(())
                } else {
                    Err(MantraError::Validation(format!(
                        "parameter value {value} is outside open greater_than domain ({lower}, inf)"
                    )))
                }
            }
        }
    }

    /// Maps a natural-scale parameter value to its unconstrained coordinate in ℝ.
    pub fn to_coordinate(&self, value: f64) -> Result<f64> {
        self.validate_value(value)?;
        match *self {
            Self::Real => Ok(value),
            Self::Positive => Ok(value.ln()),
            Self::Bounded { lower, upper } => {
                let num = value - lower;
                let den = upper - value;
                Ok((num / den).ln())
            }
            Self::GreaterThan { lower } => Ok((value - lower).ln()),
            // Square chart `p = theta^2` (issue #190): `p = 0` is the finite coordinate `0`, so a
            // parameter whose boundary value is legitimate (e.g. `tukey_gh`'s `h = 0`) is not
            // pushed to a coordinate at infinity. The chart is two-to-one; `theta >= 0` is the
            // canonical representative (see `canonical_fixed_coordinate`).
            Self::Nonnegative => Ok(value.sqrt()),
        }
    }

    /// Name of the unconstrained chart a *fixed effect* in this domain lives in — the same
    /// vocabulary `NaturalParameterDescriptor::chart` uses. Residual scales are always on the log
    /// chart regardless of domain (`ExecutableModelPlan::residual_log_coordinates`), so residual
    /// reporting maps `Nonnegative` to `Positive` before asking (`residual_chart_domain`).
    pub fn chart_name(&self) -> &'static str {
        match self {
            Self::Real => "identity_euclidean",
            Self::Positive => "log_positive",
            Self::Nonnegative => "square_nonnegative",
            Self::Bounded { .. } => "scaled_logit_bounded",
            Self::GreaterThan { .. } => "shifted_log_greater_than",
        }
    }

    /// Coordinate label for parameter `id` in this domain's chart: `id` itself on the identity
    /// chart, `log_<id>` on the log chart, `logit_<id>` on the scaled-logit chart,
    /// `log_shifted_<id>` on the shifted-log chart, `sqrt_<id>` on the square chart (issue #190: a
    /// blanket `log_` prefix mislabeled every real-domain and bounded coordinate).
    pub fn coordinate_label(&self, id: &str) -> String {
        match self {
            Self::Real => id.to_string(),
            Self::Positive => format!("log_{id}"),
            Self::Nonnegative => format!("sqrt_{id}"),
            Self::Bounded { .. } => format!("logit_{id}"),
            Self::GreaterThan { .. } => format!("log_shifted_{id}"),
        }
    }

    /// Retracts an unconstrained coordinate in ℝ back to the natural parameter scale.
    pub fn from_coordinate(&self, coordinate: f64) -> Result<f64> {
        if !coordinate.is_finite() {
            return Err(MantraError::Validation("coordinate must be finite".into()));
        }
        match *self {
            Self::Real => Ok(coordinate),
            Self::Positive => Ok(coordinate.exp()),
            Self::Bounded { lower, upper } => {
                if !lower.is_finite() || !upper.is_finite() || lower >= upper {
                    return Err(MantraError::Validation(format!(
                        "bounded domain bounds [{lower}, {upper}] are invalid"
                    )));
                }
                let s = if coordinate >= 0.0 {
                    1.0 / (1.0 + (-coordinate).exp())
                } else {
                    let e = coordinate.exp();
                    e / (1.0 + e)
                };
                let value = lower + (upper - lower) * s;
                let eps = f64::EPSILON * (upper - lower);
                let clamped = value.clamp(lower + eps, upper - eps);
                Ok(clamped)
            }
            Self::GreaterThan { lower } => {
                if !lower.is_finite() {
                    return Err(MantraError::Validation(format!(
                        "greater_than domain lower bound {lower} must be finite"
                    )));
                }
                // `lower + exp(c)` rounds to `lower` itself once `exp(c)` falls below half an ULP
                // of `lower`; keep the value strictly inside the open domain, as `Bounded` does.
                let value = lower + coordinate.exp();
                Ok(if value > lower {
                    value
                } else {
                    // `EPSILON * |lower|` is one to two ULPs of `lower`; `MIN_POSITIVE` covers
                    // `lower == 0`.
                    lower + f64::EPSILON * lower.abs().max(f64::MIN_POSITIVE)
                })
            }
            Self::Nonnegative => Ok(coordinate * coordinate),
        }
    }

    /// The canonical representative of a fixed-effect coordinate: the identity for every chart
    /// except `Nonnegative`'s two-to-one square chart, where `theta` and `-theta` are the same
    /// point and `theta >= 0` is canonical. `coordinate_derivatives` only sees the natural value,
    /// so it reports the chart derivatives at the canonical representative; an optimizer must
    /// hold canonical coordinates for its gradient signs to match (issue #190).
    pub fn canonical_fixed_coordinate(&self, coordinate: f64) -> f64 {
        match self {
            Self::Nonnegative => coordinate.abs(),
            _ => coordinate,
        }
    }

    /// Evaluates the first through fourth order derivatives of the retraction map
    /// `p(theta)` with respect to coordinate `theta`, evaluated at the current natural value `p`.
    ///
    /// Returns `(dp/dtheta, d²p/dtheta², d³p/dtheta³, d⁴p/dtheta⁴)`.
    pub fn coordinate_derivatives(&self, value: f64) -> (f64, f64, f64, f64) {
        match *self {
            Self::Real => (1.0, 0.0, 0.0, 0.0),
            Self::Positive => (value, value, value, value),
            Self::Bounded { lower, upper } => {
                let range = upper - lower;
                let s = ((value - lower) / range).clamp(0.0, 1.0);
                let d1 = (value - lower) * (upper - value) / range;
                let one_minus_2s = 1.0 - 2.0 * s;
                let d2 = d1 * one_minus_2s;
                let d3 = d1 * (1.0 - 6.0 * s + 6.0 * s * s);
                let d4 = d1 * one_minus_2s * (1.0 - 12.0 * s + 12.0 * s * s);
                (d1, d2, d3, d4)
            }
            Self::GreaterThan { lower } => {
                let shifted = value - lower;
                (shifted, shifted, shifted, shifted)
            }
            // p = theta^2 at the canonical theta = sqrt(p) >= 0.
            Self::Nonnegative => (2.0 * value.max(0.0).sqrt(), 2.0, 0.0, 0.0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParameterRole {
    Structural,
    Residual,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationParameter {
    pub id: SemanticId,
    pub value: f64,
    pub unit: Unit,
    pub domain: ParameterDomain,
    pub role: ParameterRole,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RandomEffectBlock {
    pub id: SemanticId,
    pub effects: Vec<SemanticId>,
    pub covariance: Vec<Vec<f64>>,
    /// The hierarchical level whose units draw these effects. Omitted for subject-level (IIV)
    /// blocks, so pre-v1alpha5 packages keep their canonical form and semantic hash.
    #[serde(default, skip_serializing_if = "RandomEffectLevel::is_subject")]
    pub level: RandomEffectLevel,
    /// "same" covariance replication groups for this block (issues #98/#186). Empty for every
    /// model that doesn't use it, including every pre-existing fixture, so `covariance`-only code
    /// paths and the semantic hash are unaffected — matches `level`'s own precedent above.
    /// Restricted to subject-level blocks; `compile()` rejects a nonempty list on an occasion-level
    /// block explicitly (issue #186 scope).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub same: Vec<CovarianceReplicationGroup>,
}

/// A "same"-style covariance replication (issue #98, landed for #183 in issue #186): declares that
/// one or more diagonal sub-blocks of the owning `RandomEffectBlock`'s own `covariance` are not
/// independently fit but exactly mirror another sub-block's value, with zero covariance to
/// everything else. Restricted to whole diagonal sub-blocks — not a generic per-scalar tie, and
/// not #98's still-open "factor"/relational (`lt`/`le`/`gt`/`ge`) forms.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovarianceReplicationGroup {
    /// The free, independently-fit sub-block: an ordered list of the owning block's own `effects`
    /// ids, naming the diagonal sub-block of `covariance` that remains a real fit target.
    pub source: Vec<SemanticId>,
    /// One or more id lists, each the same length as `source`, each naming a sub-block whose
    /// within-block covariance mirrors `source` exactly (position-for-position) and whose
    /// covariance with every other effect in the block — `source`, sibling replicas, and unrelated
    /// effects alike — is exactly zero. `source` and every list here must be pairwise disjoint
    /// (across all groups in the block), which makes a replica-of-a-replica chain unrepresentable
    /// by construction.
    pub replicas: Vec<Vec<SemanticId>>,
}

/// A lighter-weight alternative to an occasion-level (kappa/Pi) block for small, known occasion
/// counts (issue #183): declares that a fixed set of `max_groups` etas already present in a
/// subject-level `RandomEffectBlock` each represent one occasion group's contribution to
/// `parameter`, with occasion boundaries determined by the same event-triggered `rule` the
/// occasion-level path uses (`crates/mantra-engine/src/occasions.rs`), reused here purely for
/// boundary detection. Execution masks every eta except the active segment's to zero and
/// re-evaluates `parameter`'s expression per occasion segment — see
/// `mantra_engine::iov_lumped`. This does not, by itself, make the tagged etas share a variance;
/// pair with `RandomEffectBlock.same` for that (issue #186), which `compile()` cross-checks when
/// both are present.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IovLumpedDeclaration {
    pub id: SemanticId,
    /// The individual parameter these etas drive (e.g. `CL`).
    pub parameter: SemanticId,
    /// Boundary detection only, reused as-is from the occasion-level grammar (issue #52).
    pub rule: OccasionRule,
    /// The declared maximum number of occasion groups any bound subject may produce for `rule`.
    /// A model-level constant, checked (never silently truncated) against each subject's actual
    /// occasion count at data-binding time.
    pub max_groups: usize,
    /// Exactly `max_groups` entries, index == occasion-group ordinal (0-based), each one of the
    /// owning subject-level `RandomEffectBlock`'s own `effects`.
    pub group_etas: Vec<SemanticId>,
}

/// The level at which a random-effect block is drawn (issue #52).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum RandomEffectLevel {
    /// One draw per subject (inter-individual variability).
    #[default]
    Subject,
    /// One draw per occasion group within a subject (inter-occasion variability), where occasions
    /// are defined by an event-triggered rule rather than a dataset occasion column.
    Occasion(OccasionRule),
}

impl RandomEffectLevel {
    pub fn is_subject(&self) -> bool {
        matches!(self, Self::Subject)
    }
}

/// How occasions are delimited and grouped for an occasion-level random-effect block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionRule {
    pub trigger: OccasionTrigger,
    pub sharing: OccasionSharing,
    /// Required: what happens to records ordered before a subject's first occasion boundary.
    pub before_first_boundary: PreBoundaryPolicy,
    /// Required when the trigger or key reads a series or dose tag whose declaration admits
    /// missing states; forbidden otherwise. Checked against event declarations at binding time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing_value: Option<OccasionMissingValue>,
}

/// The event that opens a new occasion. The trigger record, and every record ordered after it,
/// belong to the new occasion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum OccasionTrigger {
    /// Every record of a declared event series.
    SeriesOccurrence { series: String },
    /// Every record of a declared event series whose value (or declared missing state) differs
    /// from the value in force.
    SeriesChange { series: String },
    /// Dose records: every dose, every `every_nth` dose (counting from the first), a dose whose
    /// administration differs from the previous dose, or a dose whose declared tag differs from
    /// the previous dose. At most one qualifier may be given.
    Dose {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        every_nth: Option<u32>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        administration_change: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tag_change: Option<String>,
    },
}

/// Whether distinct occasions share a random-effect draw.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum OccasionSharing {
    /// Every occasion draws its own effects; any key only labels occasions.
    Independent,
    /// Occasions whose key is equal share one draw within a subject (for example, one draw per
    /// formulation). The key must be read from the trigger's own source.
    PooledByKey { key: OccasionKey },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum OccasionKey {
    SeriesValue { series: String },
    DoseTag { tag: String },
    Administration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PreBoundaryPolicy {
    /// Any record before the first boundary is an error.
    Reject,
    /// Records before the first boundary form their own (never pooled) occasion.
    OwnOccasion,
    /// Records before the first boundary belong to the first triggered occasion.
    JoinFirst,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OccasionMissingValue {
    /// A consumed series or tag record in a declared missing state is an error.
    Reject,
    /// A declared missing state is a distinct key value, never equal to any level.
    AsLevel,
}

impl OccasionRule {
    /// Validates the rule's internal consistency. Consistency with a dataset's declarations
    /// (series and tag existence, value types, missingness) is checked when occasions are bound.
    pub fn validate(&self) -> Result<()> {
        let trigger_series = match &self.trigger {
            OccasionTrigger::SeriesOccurrence { series }
            | OccasionTrigger::SeriesChange { series } => {
                if series.trim().is_empty() {
                    return Err(MantraError::Validation(
                        "occasion trigger series id cannot be empty".into(),
                    ));
                }
                Some(series.as_str())
            }
            OccasionTrigger::Dose {
                every_nth,
                administration_change,
                tag_change,
            } => {
                let qualifiers = usize::from(every_nth.is_some())
                    + usize::from(*administration_change)
                    + usize::from(tag_change.is_some());
                if qualifiers > 1 {
                    return Err(MantraError::Validation(
                        "a dose occasion trigger accepts at most one of every_nth, administration_change, and tag_change".into(),
                    ));
                }
                if every_nth.is_some_and(|n| n < 2) {
                    return Err(MantraError::Validation(
                        "dose occasion trigger every_nth must be at least 2; omit it to trigger on every dose".into(),
                    ));
                }
                if tag_change.as_ref().is_some_and(|tag| tag.trim().is_empty()) {
                    return Err(MantraError::Validation(
                        "dose occasion trigger tag_change cannot be empty".into(),
                    ));
                }
                None
            }
        };
        if let OccasionSharing::PooledByKey { key } = &self.sharing {
            let consistent = match (key, &self.trigger) {
                (OccasionKey::SeriesValue { series }, _) => trigger_series == Some(series.as_str()),
                (
                    OccasionKey::DoseTag { tag },
                    OccasionTrigger::Dose {
                        tag_change: Some(trigger_tag),
                        ..
                    },
                ) => tag == trigger_tag,
                (
                    OccasionKey::Administration,
                    OccasionTrigger::Dose {
                        administration_change: true,
                        ..
                    },
                ) => true,
                _ => false,
            };
            if !consistent {
                return Err(MantraError::Validation(
                    "pooled occasion key must be read from the trigger's own source (series_value with that series' trigger, dose_tag with tag_change on that tag, administration with administration_change); ordinal dose triggers cannot pool".into(),
                ));
            }
        }
        let reads_missing_capable_value = matches!(
            self.trigger,
            OccasionTrigger::SeriesChange { .. }
                | OccasionTrigger::Dose {
                    tag_change: Some(_),
                    ..
                }
        ) || matches!(
            self.sharing,
            OccasionSharing::PooledByKey {
                key: OccasionKey::SeriesValue { .. } | OccasionKey::DoseTag { .. }
            }
        );
        if self.missing_value.is_some() && !reads_missing_capable_value {
            return Err(MantraError::Validation(
                "occasion missing_value applies only to rules that read a series value or dose tag"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// A small estimator-independent expression grammar, never embedded executable text.
/// The comparison a [`Expression::Select`] applies to its `lhs` and `rhs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SelectComparison {
    /// `lhs == rhs` (exact floating-point equality; intended for integer-valued data).
    Eq,
    /// `lhs > rhs`.
    Gt,
    /// `lhs >= rhs`.
    Ge,
}

impl SelectComparison {
    fn holds(self, lhs: f64, rhs: f64) -> bool {
        match self {
            SelectComparison::Eq => lhs == rhs,
            SelectComparison::Gt => lhs > rhs,
            SelectComparison::Ge => lhs >= rhs,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Expression {
    Constant {
        value: f64,
    },
    Fixed {
        id: SemanticId,
    },
    RandomEffect {
        id: SemanticId,
    },
    Individual {
        id: SemanticId,
    },
    /// A generic-ODE component's own state-variable reference (see `StructuralComponent::GenericOde`).
    /// Legal only inside that component's `derivatives` expressions, resolved against an
    /// externally supplied state binding at each right-hand-side evaluation — a leaf reference,
    /// like `Fixed`/`RandomEffect`, never a definition walked by the individual-parameter cycle
    /// guard.
    State {
        id: SemanticId,
    },
    /// The structural model prediction at the observation time (legal only inside likelihood expressions).
    Prediction,
    /// The observed dependent variable value from the data record (legal only inside likelihood expressions).
    Observation,
    /// The lower limit of quantification / censoring threshold from the data record (legal only inside likelihood expressions).
    Lloq,
    /// The upper limit of a right- or interval-censored record (legal only inside likelihood expressions).
    Uloq,
    /// The previous observed value of the same subject and endpoint (issue #82, stage 6). Data, never
    /// a function of the parameters. Defined only where `has_lag` is 1: reading it on a record with
    /// no lag is an explicit error, so an initial record must take a `select` branch that does not
    /// read it. Legal only inside likelihood expressions.
    Lag,
    /// 1 when the record has a lag (its immediately preceding record of the same subject and
    /// endpoint is an observation), else 0. Always defined inside a likelihood expression.
    HasLag,
    /// Time elapsed since that previous observation (same definedness as `lag`).
    Dt,
    /// A declared summary statistic of an aggregate (MBMA) record — its sample size `n`, a
    /// reported SD or SE, a censored count, a reporting threshold (issue #206). Data, never a
    /// function of the parameters, so a record's eta derivatives stay per-record. Defined only
    /// where `has_summary` on the same `id` is 1: reading it on a record that does not report it
    /// — an ordinary observation, or an aggregate record that declared it missing — is an
    /// explicit error, so a likelihood must take a `select` branch that does not read it. Legal
    /// only inside likelihood expressions.
    Summary {
        id: SemanticId,
    },
    /// 1 when the record reports the named summary statistic as a number, else 0 (the record is
    /// not an aggregate one, or declared that statistic missing). Always defined inside a
    /// likelihood expression; the `has_lag` analogue.
    HasSummary {
        id: SemanticId,
    },
    /// A declared per-subject covariate's value (issue #60, Stage 1): data, never a function of
    /// the parameters, and — unlike `Lag`/`Summary` — subject-constant rather than record-derived,
    /// so it is legal everywhere an expression is legal (individual-parameter definitions,
    /// `generic_ode` `derivatives`, and likelihood expressions alike), not just inside likelihood
    /// expressions. `id` is resolved against the bound event document's declared covariates, never
    /// checked by `compile()` alone (model and data are separate artifacts, exactly like an
    /// `Endpoint` id) — an unbound or missing-capable covariate is a binding-time error. Reading a
    /// series-backed (time-varying) covariate through this leaf is not yet supported (issue #60,
    /// Stage 2).
    Covariate {
        id: SemanticId,
    },
    Add {
        args: Vec<Expression>,
    },
    Subtract {
        left: Box<Expression>,
        right: Box<Expression>,
    },
    Multiply {
        args: Vec<Expression>,
    },
    Divide {
        numerator: Box<Expression>,
        denominator: Box<Expression>,
    },
    Exp {
        arg: Box<Expression>,
    },
    Log {
        arg: Box<Expression>,
    },
    Sin {
        arg: Box<Expression>,
    },
    Cos {
        arg: Box<Expression>,
    },
    Tan {
        arg: Box<Expression>,
    },
    Asin {
        arg: Box<Expression>,
    },
    Acos {
        arg: Box<Expression>,
    },
    Atan {
        arg: Box<Expression>,
    },
    Sinh {
        arg: Box<Expression>,
    },
    Cosh {
        arg: Box<Expression>,
    },
    Tanh {
        arg: Box<Expression>,
    },
    Asinh {
        arg: Box<Expression>,
    },
    Acosh {
        arg: Box<Expression>,
    },
    Atanh {
        arg: Box<Expression>,
    },
    Logit {
        arg: Box<Expression>,
    },
    Expit {
        arg: Box<Expression>,
    },
    Lgamma {
        arg: Box<Expression>,
    },
    Digamma {
        arg: Box<Expression>,
    },
    /// `psi'(x)`, the derivative of `digamma` (issue #82, stage 8a: closed-form Fisher weights for
    /// the beta/gamma-family shape parameters need it). Requires `x > 0`.
    Trigamma {
        arg: Box<Expression>,
    },
    /// `ln(1 + x)`, exact near `x = 0`; requires `x > -1`.
    Log1p {
        arg: Box<Expression>,
    },
    /// `exp(x) - 1`, exact near `x = 0`.
    Expm1 {
        arg: Box<Expression>,
    },
    /// The error function.
    Erf {
        arg: Box<Expression>,
    },
    /// `ln Phi(x)` for the standard normal CDF `Phi`, stable in both tails (the lower tail does not
    /// underflow or cancel, the upper tail does not round to `0`).
    LogNdtr {
        arg: Box<Expression>,
    },
    /// `ln B(left, right) = lgamma(left) + lgamma(right) - lgamma(left + right)`; both arguments
    /// must be positive.
    Lbeta {
        left: Box<Expression>,
        right: Box<Expression>,
    },
    /// The regularized lower incomplete gamma function `P(a, x) = gamma(a, x) / Gamma(a)` (issue
    /// #82, stage 8a). Requires `a > 0`, `x >= 0`. Legal only inside likelihood expressions (it has
    /// no elementary closed-form derivative with respect to `a`; the compiler evaluates it, and
    /// propagates its exact derivative, by running its defining series/continued-fraction algorithm
    /// directly over the dual-number carrier rather than composing a hand-derived closed form — see
    /// `regularized_gamma_p_dual`).
    LgammaP {
        a: Box<Expression>,
        x: Box<Expression>,
    },
    /// The regularized upper incomplete gamma function `Q(a, x) = 1 - P(a, x)`, evaluated directly
    /// (not as `1 - lgamma_p`) so it stays accurate deep in its own tail. Same domain and
    /// derivative-propagation note as `LgammaP`.
    LgammaQ {
        a: Box<Expression>,
        x: Box<Expression>,
    },
    /// The regularized incomplete beta function `I_x(a, b)` (issue #82, stage 8a). Requires
    /// `a > 0`, `b > 0`, `0 <= x <= 1`. Same derivative-propagation note as `LgammaP`.
    LgammaIx {
        x: Box<Expression>,
        a: Box<Expression>,
        b: Box<Expression>,
    },
    /// `ln P(a, x)`, computed directly in log space rather than as `lgamma_p(a, x).ln()` (issue #82,
    /// stage 8e), so it stays finite deep in `P`'s own vanishing tail, where the linear value
    /// underflows to an exact `0.0` well before the true probability is anywhere near the smallest
    /// representable `f64` — not a rare pathology: a family's observed value looking "surprising"
    /// under a trial parameter is routine during a conditional-mode search or a genuinely mismatched
    /// fit. Same domain and derivative-propagation note as `LgammaP`; used by `Cdf` construction, not
    /// directly authored by a model.
    LnLgammaP {
        a: Box<Expression>,
        x: Box<Expression>,
    },
    /// `ln Q(a, x)`; see `LnLgammaP`.
    LnLgammaQ {
        a: Box<Expression>,
        x: Box<Expression>,
    },
    /// `ln I_x(a, b)`; see `LnLgammaP`.
    LnLgammaIx {
        x: Box<Expression>,
        a: Box<Expression>,
        b: Box<Expression>,
    },
    /// `ln(sum_i exp(args_i))`, evaluated with the maximum subtracted so it neither overflows nor
    /// underflows; its derivative is the softmax of the arguments. Requires at least one argument.
    Logsumexp {
        args: Vec<Expression>,
    },
    /// Picks `then` when `lhs <cmp> rhs` holds and `otherwise` otherwise. The comparison is decided
    /// on plain values, so it is not differentiated: only the chosen branch contributes derivatives.
    /// That is exact — not a subgradient convention — because `lhs` and `rhs` may only read data
    /// (`observation`, `lloq`) and constants, never a parameter, so the condition cannot change
    /// under a parameter perturbation. Legal only inside likelihood expressions.
    Select {
        cmp: SelectComparison,
        lhs: Box<Expression>,
        rhs: Box<Expression>,
        then: Box<Expression>,
        otherwise: Box<Expression>,
    },
    Sqrt {
        arg: Box<Expression>,
    },
    Abs {
        arg: Box<Expression>,
    },
    Negate {
        arg: Box<Expression>,
    },
    Softplus {
        arg: Box<Expression>,
    },
    Relu {
        arg: Box<Expression>,
    },
    Pow {
        base: Box<Expression>,
        exponent: Box<Expression>,
    },
    Min {
        left: Box<Expression>,
        right: Box<Expression>,
    },
    Max {
        left: Box<Expression>,
        right: Box<Expression>,
    },
    /// Marks the output boundary of one declared random-effect transform (issue #110): behaves as
    /// a pure passthrough to `transformed` in every ordinary evaluator (tree-walk, plain-f64, and
    /// `generic_ode` tape lowering, which unwraps this node entirely at lowering time rather than
    /// carrying a runtime tape op for it). The one caller that treats it specially is
    /// `ExecutableModelPlan::with_transform_masked_definitions`, used by `iov_lumped`'s masking
    /// path: when `effect` is one of the etas masked to an inactive occasion group, the *whole*
    /// node is replaced by an exact `Constant { value: 0.0 }` before evaluation, rather than
    /// merely zeroing `effect`'s own raw leaf value inside `transformed`
    /// ("transform-masked-to-zero", not "raw-input-masked-to-zero") — necessary because a
    /// transform's zero-point need not be zero itself (e.g. SHASH's `sinh(epsilon/delta)` at
    /// `z=0` is nonzero whenever `epsilon != 0`, and `epsilon` is a free fitted parameter that
    /// masking cannot assume away). Never authored directly by a model; produced only by
    /// `ScientificModel::compile()`'s desugaring of a `random_effect_transforms` declaration.
    TransformedRandomEffect {
        effect: SemanticId,
        transformed: Box<Expression>,
    },
    /// `(exp(lambda*arg) - 1) / lambda`, with the exact, numerically stable removable-singularity
    /// limit `arg` as `lambda -> 0` (issue #110's Box-Cox random-effect transform, matching
    /// Pharmpy's `transform_etas_boxcox`: `(exp(z)**lambda - 1)/lambda`). A dedicated primitive
    /// rather than composed from `Exp`/`Subtract`/`Divide`, because that naive composition
    /// suffers catastrophic 0/0 cancellation as `lambda -> 0` even though the analytic limit
    /// (Taylor series `arg + lambda*arg^2/2 + ...`) is smooth — see `eval_box_cox`'s doc comment
    /// for the stable direct-formula/Taylor-series hybrid this uses instead. Never authored
    /// directly by a model; produced only by `ScientificModel::compile()`'s desugaring of a
    /// declared `RandomEffectTransform::BoxCox`.
    BoxCox {
        lambda: Box<Expression>,
        arg: Box<Expression>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IndividualParameter {
    pub id: SemanticId,
    pub unit: Unit,
    pub expression: Expression,
}

/// One peripheral compartment of a `StructuralComponent::MammillaryLinear` component: `clearance`
/// is the inter-compartmental (distributional) clearance between it and the central compartment,
/// `volume` is its own volume of distribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PeripheralCompartment {
    pub clearance: SemanticId,
    pub volume: SemanticId,
}

/// Which administered-dose event kind(s) a `DepotCompartment` accepts: an instantaneous
/// (`ExtravascularDose`) input, a constant-rate (`InfusionStart`/`InfusionStop`) input, or either
/// over the course of a subject's event history.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DepotDosing {
    Bolus,
    ZeroOrder,
    Both,
}

/// One depot compartment of a `StructuralComponent::MammillaryLinear` component's absorption
/// graph, decaying first-order into `Central` — the generalization of the single first-order
/// "gut" absorption compartment (still expressible as one `DepotCompartment` with
/// `dosing: Bolus`) to multiple parallel depots (dual/multi-depot absorption, dose split by
/// `dose_fraction`). `rate_constant` is the first-order outflow rate into `Central`.
/// `dose_fraction` is required whenever more than one depot is eligible for the same
/// administered-dose event kind; it is not statically checked to sum to 1 across eligible
/// targets, since these are individual-parameter expressions that may vary by subject — see
/// `validation/mammillary/`. Depots never target each other (no transit chains): see
/// `StructuralComponent::MammillaryLinear`'s doc comment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DepotCompartment {
    pub rate_constant: SemanticId,
    pub dosing: DepotDosing,
    pub dose_fraction: Option<SemanticId>,
}

/// How a `StructuralComponent::MammillaryLinear` component routes and kinetically processes an
/// administered dose. Exactly one mode applies — the three used to be independently-present
/// fields (`administration`, `depots`, `absorption`), which forced `administration` to a
/// meaningless `IvBolus` placeholder whenever `depots`/`absorption` actually owned routing (issue
/// #101). A tagged union makes that placeholder state inexpressible instead of runtime-rejected.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum MammillaryDosing {
    /// No depot or absorption submodel: `Central` receives the dose directly, exactly as
    /// `StructuralComponent::OneCompartmentLinear`'s `administration` field does.
    /// `ExtravascularFirstOrder` is not legal here — express first-order absorption as a single
    /// `Depot { depots: [DepotCompartment { dosing: Bolus, .. }] }` instead.
    Direct { route: AdministrationRoute },
    /// One or more depot compartments fully own dose routing and kinetics; see `DepotCompartment`.
    Depot { depots: Vec<DepotCompartment> },
    /// A closed-form absorption submodel fully owns dose routing and kinetics; see
    /// `AbsorptionModel`.
    Absorption { model: AbsorptionModel },
}

/// A dose quantity has exactly one declared source. Event-supplied and fitted quantities use
/// identical scientific names; no `infusion_*`/`bolus_*` parameter convention is involved.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum DoseValueSource {
    Event,
    Individual { id: SemanticId },
    Literal { value: f64 },
}

/// Model-level sources for the dose quantities of every administered dose (issue #99). Each slot
/// is optional: an omitted slot behaves as `DoseValueSource::Event` (the event record supplies
/// it, or the documented default: amount as recorded, bioavailability 1, lag 0). A slot sourced
/// from `Individual` or `Literal` is the model's value for **every** dose, so an event record
/// that also carries a value for that slot is a bind error — there is no override precedence and
/// no silent merge. An `Individual` id may name an *event-scoped* parameter (an individual
/// parameter whose expression reads `State`): it is evaluated at the nominal time of each dose
/// from the pre-dose compartment amounts. Not legal together with a `mammillary_linear`
/// `absorption` dosing mode or `transit_absorption_linear`, which own these slots themselves.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DoseValueSources {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amount: Option<DoseValueSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<DoseValueSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<DoseValueSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lag: Option<DoseValueSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bioavailability: Option<DoseValueSource>,
}

impl DoseValueSources {
    /// Every declared slot with its scientific name, in a fixed order.
    pub fn declared(&self) -> Vec<(&'static str, &DoseValueSource)> {
        [
            ("amount", self.amount.as_ref()),
            ("rate", self.rate.as_ref()),
            ("duration", self.duration.as_ref()),
            ("lag", self.lag.as_ref()),
            ("bioavailability", self.bioavailability.as_ref()),
        ]
        .into_iter()
        .filter_map(|(name, source)| source.map(|source| (name, source)))
        .filter(|(_, source)| !matches!(source, DoseValueSource::Event))
        .collect()
    }

    pub fn is_empty(&self) -> bool {
        self.declared().is_empty()
    }
}

/// The declared starting amount of one compartment (issue #105). `Literal` is a constant with no
/// parameter sensitivity; `Individual` names an individual-parameter expression, so a typical
/// value, covariate effects, and IIV/IOV (and their exact derivatives) enter through the same
/// expression graph as every other individual quantity. Values are compartment **amounts** (never
/// concentrations) and must be finite and non-negative. A declared initial state is not a
/// steady-state condition: the compartment simply starts at this amount at time zero, and a
/// `reset` event returns it here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum InitialValueSource {
    Literal { value: f64 },
    Individual { id: SemanticId },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ParallelAbsorptionPathway {
    FirstOrder {
        fraction: DoseValueSource,
        rate: DoseValueSource,
        lag: DoseValueSource,
    },
    ZeroOrder {
        fraction: DoseValueSource,
        duration: DoseValueSource,
        lag: DoseValueSource,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StructuralComponent {
    OneCompartmentLinear {
        id: SemanticId,
        administration: AdministrationRoute,
        clearance: SemanticId,
        volume: SemanticId,
        absorption_rate: Option<SemanticId>,
        /// Declared starting amounts keyed by compartment name (issue #105); see
        /// `InitialValueSource`. Compartments not named start at zero.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        initial_state: BTreeMap<SemanticId, InitialValueSource>,
    },
    /// A general (possibly nonlinear) ODE component: `derivatives[i]` is the right-hand side
    /// expression for `d(compartments[i])/dt`, evaluated with `Expression::State` references
    /// bound to the current state vector. No `administration` field: a bolus adds instantaneously
    /// to `dose_compartment`'s state, an infusion adds a constant inflow term to
    /// `dose_compartment`'s derivative for the infusion window — both handled by the engine's
    /// event machinery, never as a builtin route. There is no builtin "extravascular" case; a
    /// modeler declares a depot compartment with its own transfer-rate expression instead, which is
    /// strictly more general. See `docs/model-ir.md` and issue #29.
    GenericOde {
        id: SemanticId,
        compartments: Vec<SemanticId>,
        derivatives: Vec<Expression>,
        dose_compartment: SemanticId,
        /// Declared starting amounts keyed by compartment name (issue #105); see
        /// `InitialValueSource`. Compartments not named start at zero.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        initial_state: BTreeMap<SemanticId, InitialValueSource>,
    },
    /// A central compartment plus `peripherals.len()` distributional peripheral compartments
    /// (connected only to central — no peripheral-peripheral coupling, reversible exchange) and
    /// `depots.len()` absorption compartments (each connected only to central by a
    /// *one-directional* edge — depots never target each other; there is no transit-chain support
    /// here, see below). `peripherals.len()` must be <= 3: the central+peripheral rate matrix's
    /// characteristic polynomial has degree `1 + peripherals.len()`, and by the Abel-Ruffini
    /// theorem only degree <= 4 admits a general closed-form (radical) root solution — more than
    /// that has no analytical kernel here (use `generic_ode`, solved numerically). `depots.len()`
    /// is **not** bounded by that theorem: because depot edges are one-directional, the augmented
    /// central+peripheral+depot rate matrix is block-triangular in that ordering, so its spectrum
    /// is exactly the central+peripheral block's (root-solved as above) union each depot's own
    /// rate constant (trivially an eigenvalue already, no root-finding needed) — solved via
    /// variation-of-parameters against the central+peripheral eigendecomposition without folding
    /// depots into it. See `docs/model-ir.md`.
    ///
    /// `dosing` selects exactly one of three mutually exclusive dose-routing modes — see
    /// `MammillaryDosing`: `Direct` (central's own `IvBolus`/`Infusion` dosing, no depot or
    /// absorption submodel involved), `Depot` (one or more `DepotCompartment`s fully own routing;
    /// `ExtravascularDose`/`InfusionStart`/`InfusionStop` events route to whichever depot(s)
    /// declare a matching `dosing` mode, split by `dose_fraction` when more than one is eligible),
    /// or `Absorption` (a closed-form `AbsorptionModel` fully owns routing). Combining
    /// central-direct and depot dosing, or depots and an absorption submodel, is an explicit,
    /// documented capability boundary — the tagged union makes both combinations inexpressible
    /// rather than a runtime-rejected placeholder value (issue #101). Combining a depot *and* an
    /// absorption submodel on the same dose ("complex" administration) is tracked as a future,
    /// additive extension, not yet representable.
    ///
    /// Multi-compartment transit absorption (Savic-style continuous-shape or fixed-N Erlang) is
    /// **not** representable here even by chaining depots — it isn't a compartment-graph
    /// extension at all, it's a different closed form (the regularized incomplete gamma function
    /// with a continuous shape parameter) with its own multi-dose-history handling; see issue #32
    /// follow-ups.
    MammillaryLinear {
        id: SemanticId,
        dosing: MammillaryDosing,
        central_clearance: SemanticId,
        central_volume: SemanticId,
        peripherals: Vec<PeripheralCompartment>,
        /// Declared starting amounts keyed by compartment name (issue #105); see
        /// `InitialValueSource`. Compartments not named start at zero.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        initial_state: BTreeMap<SemanticId, InitialValueSource>,
    },
    /// A single compartment eliminating by genuinely nonlinear Michaelis-Menten kinetics,
    /// `dA/dt = -Vmax*A/(Km+A)`, solved in closed form via the Lambert W function (`A(t) =
    /// Km*W0(z)`, `z = (A0/Km)*exp((A0-Vmax*t)/Km)` — see `crates/mantra-engine/src/
    /// michaelis_menten.rs`'s module doc comment for the derivation, promoted from the
    /// `mantra-reference::nonlinear_ode` oracle that validated this kinetics as a `generic_ode`
    /// fixture in issue #31). IV-bolus dosing only: unlike the linear components, there is no
    /// `administration`/absorption or infusion support here — a zero-order forcing term breaks
    /// separability and has no known general closed form (documented capability boundary,
    /// `generic_ode` covers it numerically). Arbitrary multi-dose bolus sequences are supported by
    /// reseeding `A0` at each dose boundary, since the kinetics are autonomous.
    OneCompartmentMichaelisMenten {
        id: SemanticId,
        vmax: SemanticId,
        km: SemanticId,
        volume: SemanticId,
        /// Declared starting amounts keyed by compartment name (issue #105); see
        /// `InitialValueSource`. Compartments not named start at zero.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        initial_state: BTreeMap<SemanticId, InitialValueSource>,
    },
    /// A single compartment eliminating at a constant, amount-independent rate, `dA/dt = -K0`,
    /// clamped at exactly zero once the compartment empties: `A(t) = max(A0 - K0*t, 0)` (issue
    /// #63, a follow-up to issue #32's Michaelis-Menten promotion). Unlike first-order or
    /// Michaelis-Menten elimination (which only approach zero asymptotically), zero-order
    /// elimination reaches zero in finite time and must stay there. The clamp is evaluated via
    /// `DualNumber::max` against a true zero constant (see `crates/mantra-engine/src/
    /// zero_order_elimination.rs`'s module doc comment for why this is exact, not an
    /// approximation, at every sensitivity order): past the exact elimination time, every
    /// derivative of `A` is exactly zero, not a numerical artifact of the clamp. IV-bolus dosing
    /// only, for the same reason as `OneCompartmentMichaelisMenten` — `generic_ode` covers
    /// infusion/extravascular dosing into this kinetics numerically. Arbitrary multi-dose bolus
    /// sequences — including a later dose reviving the compartment after it has hit zero — are
    /// supported by reseeding `A0` at each dose boundary, since the kinetics are autonomous.
    OneCompartmentZeroOrderElimination {
        id: SemanticId,
        k0: SemanticId,
        volume: SemanticId,
        /// Declared starting amounts keyed by compartment name (issue #105); see
        /// `InitialValueSource`. Compartments not named start at zero.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        initial_state: BTreeMap<SemanticId, InitialValueSource>,
    },
    /// A linear mammillary PK component (central compartment plus 0-3 peripheral compartments)
    /// receiving drug via transit absorption (either fixed Erlang N or continuous-shape Savic transit,
    /// issue #62). Solved in closed form by convolving the Erlang/Gamma density against the central
    /// compartment's spectral decomposition into decoupled scalar exponential modes, evaluated
    /// via guaranteed positive-term series expansions with zero catastrophic cancellation.
    TransitAbsorptionLinear {
        id: SemanticId,
        central_clearance: SemanticId,
        central_volume: SemanticId,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        peripherals: Vec<PeripheralCompartment>,
        absorption: AbsorptionModel,
        /// Declared starting amounts keyed by compartment name (issue #105); see
        /// `InitialValueSource`. Compartments not named start at zero.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        initial_state: BTreeMap<SemanticId, InitialValueSource>,
    },
    /// A linear compartmental transfer system integrated via matrix exponential (issue #37):
    /// state evolves as dx/dt = K x + u, where K is constructed from declared directional
    /// `transfers` and `eliminations` referencing individual-parameter rate expressions, and u is
    /// an exogenous constant-rate infusion vector into `dose_compartment`. The resulting rate
    /// matrix K is guaranteed to be Metzler with non-positive column sums, ensuring that the
    /// transition matrix exp(K * dt) is entrywise non-negative and sub-stochastic (strictly
    /// preserving positivity and mass conservation).
    MatrixExponential {
        id: SemanticId,
        compartments: Vec<SemanticId>,
        transfers: Vec<LinearTransfer>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        eliminations: Vec<LinearElimination>,
        dose_compartment: SemanticId,
        /// Declared starting amounts keyed by compartment name (issue #105); see
        /// `InitialValueSource`. Compartments not named start at zero.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        initial_state: BTreeMap<SemanticId, InitialValueSource>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LinearTransfer {
    pub from: SemanticId,
    pub to: SemanticId,
    pub rate: SemanticId,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LinearElimination {
    pub compartment: SemanticId,
    pub rate: SemanticId,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum TransitShape {
    /// Fixed Erlang transit compartment count declared directly as a numeric literal (e.g. 3 or 3.0).
    /// Evaluated through the same continuous-shape Gamma machinery with N treated as a constant scalar,
    /// so N does not appear as a fixed parameter in theta coordinates and has no IIV/IOV.
    Fixed(f64),
    /// Estimated continuous-shape parameter fit via MLE (Savic model), referencing an individual parameter expression.
    Parameter(SemanticId),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "model", rename_all = "snake_case", deny_unknown_fields)]
pub enum AbsorptionModel {
    Transit {
        rate: SemanticId,
        n: TransitShape,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bioavailability: Option<SemanticId>,
    },
    FirstOrder {
        amount: DoseValueSource,
        rate: DoseValueSource,
        lag: DoseValueSource,
        bioavailability: DoseValueSource,
    },
    ZeroOrder {
        amount: DoseValueSource,
        rate: Option<DoseValueSource>,
        duration: Option<DoseValueSource>,
        lag: DoseValueSource,
        bioavailability: DoseValueSource,
    },
    Parallel {
        amount: DoseValueSource,
        pathways: Vec<ParallelAbsorptionPathway>,
        bioavailability: DoseValueSource,
    },
    #[serde(rename = "k0ka")]
    SequentialZeroThenFirstOrder {
        amount: DoseValueSource,
        zero_order_fraction: DoseValueSource,
        duration: DoseValueSource,
        rate: DoseValueSource,
        lag: DoseValueSource,
        bioavailability: DoseValueSource,
    },
    #[serde(rename = "k0ka_star")]
    SequentialLinkedZeroThenFirstOrder {
        amount: DoseValueSource,
        zero_order_fraction: DoseValueSource,
        duration: DoseValueSource,
        lag: DoseValueSource,
        bioavailability: DoseValueSource,
    },
}

/// The readable transit stages of an integer-`N` chain (`transit_1..transit_N`); a continuous
/// shape has no per-stage amounts (issue #99 Part B).
fn transit_stage_names(shape: &TransitShape) -> Vec<String> {
    match shape {
        TransitShape::Fixed(n) if n.fract() == 0.0 && *n >= 1.0 && *n <= 4096.0 => (1..=(*n
            as usize))
            .map(|j| format!("transit_{j}"))
            .collect(),
        _ => Vec::new(),
    }
}

impl AbsorptionModel {
    /// The absorption-stage amounts an event-scoped parameter may read (issue #99 Part B), in a
    /// fixed order, ending with the derived aggregate `unabsorbed` (the sum of the stages). These
    /// are *readable*, never resettable or declarable as an initial amount: stages are dose
    /// history, and [`CompiledComponent::compartment_names`] does not list them. A dose still in
    /// its lag is not yet in any stage. A continuous-shape transit has only the aggregate.
    pub fn stage_names(&self) -> Vec<String> {
        let mut names: Vec<String> = match self {
            Self::FirstOrder { .. } | Self::ZeroOrder { .. } => vec!["absorption".into()],
            Self::Parallel { pathways, .. } => (1..=pathways.len())
                .map(|k| format!("absorption_{k}"))
                .collect(),
            Self::SequentialZeroThenFirstOrder { .. }
            | Self::SequentialLinkedZeroThenFirstOrder { .. } => {
                vec!["absorption_zero".into(), "absorption_first".into()]
            }
            Self::Transit { n, .. } => transit_stage_names(n),
        };
        names.push("unabsorbed".into());
        names
    }

    /// Ids of the individual parameters this model reads once per dose, at the dose's nominal
    /// time, that are event-scoped (issue #99 Part B).
    pub fn event_scoped_sources(
        &self,
        event_scoped: &BTreeSet<SemanticId>,
    ) -> BTreeSet<SemanticId> {
        let mut ids: BTreeSet<SemanticId> = self
            .dose_value_sources()
            .into_iter()
            .filter_map(|source| match source {
                DoseValueSource::Individual { id } if event_scoped.contains(id) => Some(id.clone()),
                _ => None,
            })
            .collect();
        if let Self::Transit {
            bioavailability: Some(id),
            ..
        } = self
        {
            if event_scoped.contains(id) {
                ids.insert(id.clone());
            }
        }
        ids
    }

    pub fn dose_value_sources(&self) -> Vec<&DoseValueSource> {
        match self {
            Self::Transit { .. } => Vec::new(),
            Self::FirstOrder {
                amount,
                rate,
                lag,
                bioavailability,
            } => vec![amount, rate, lag, bioavailability],
            Self::ZeroOrder {
                amount,
                rate,
                duration,
                lag,
                bioavailability,
            } => {
                let mut values = vec![amount];
                values.extend(rate.iter());
                values.extend(duration.iter());
                values.extend([lag, bioavailability]);
                values
            }
            Self::Parallel {
                amount,
                pathways,
                bioavailability,
            } => {
                let mut values = vec![amount, bioavailability];
                for pathway in pathways {
                    match pathway {
                        ParallelAbsorptionPathway::FirstOrder {
                            fraction,
                            rate,
                            lag,
                        } => values.extend([fraction, rate, lag]),
                        ParallelAbsorptionPathway::ZeroOrder {
                            fraction,
                            duration,
                            lag,
                        } => values.extend([fraction, duration, lag]),
                    }
                }
                values
            }
            Self::SequentialZeroThenFirstOrder {
                amount,
                zero_order_fraction,
                duration,
                rate,
                lag,
                bioavailability,
            } => vec![
                amount,
                zero_order_fraction,
                duration,
                rate,
                lag,
                bioavailability,
            ],
            Self::SequentialLinkedZeroThenFirstOrder {
                amount,
                zero_order_fraction,
                duration,
                lag,
                bioavailability,
            } => vec![amount, zero_order_fraction, duration, lag, bioavailability],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PredictionSource {
    CentralConcentration,
    /// A `StructuralComponent::GenericOde` compartment's raw state value at the observation
    /// time — no implicit unit conversion (e.g. no automatic division by a volume); a modeler
    /// who wants concentration = amount/volume expresses that directly in the model.
    Compartment {
        id: SemanticId,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ObservationLikelihood {
    AdditiveNormal {
        sigma_add: SemanticId,
    },
    ProportionalNormal {
        sigma_prop: SemanticId,
    },
    CombinedNormal {
        sigma_add: SemanticId,
        sigma_prop: SemanticId,
    },
    /// Power residual error (issue #188): `sigma = sigma_prop * |prediction|^power`. `power` is a
    /// `role: residual` parameter like every other shape/scale id here — pin it to a tight
    /// `bounded` domain to reproduce a fixed-exponent model, or fit it.
    PowerNormal {
        sigma_prop: SemanticId,
        power: SemanticId,
    },
    /// SD-additive combined residual error (issue #188): `sigma = sigma_add + sigma_prop *
    /// |prediction|`, the monolix/nlmixr2 alternative to `combined_normal`'s variance-additive
    /// `sigma_add^2 + (sigma_prop * prediction)^2`.
    CombinedSdNormal {
        sigma_add: SemanticId,
        sigma_prop: SemanticId,
    },
    /// Transform-both-sides (dTBS, issue #188): treats the observation as if it had already been
    /// transformed onto (approximate) normality — the residual is `g(y) - g(pred)`, not `y -
    /// pred`, and `error`'s own variance structure (additive/proportional/combined/power/
    /// combined-SD) is evaluated on `g(pred)`, not `pred`, so e.g. `proportional_normal` here
    /// means "variance scales with the *transformed* prediction". `nll = 0.5*(ln(2*pi*V(g(pred)))
    /// + (g(y)-g(pred))^2/V(g(pred))) - ln|dg/dy(y)|`. `transform` is a [`TbsTransform`] —
    /// `box_cox` (whose `lambda -> 0` limit is exactly `log_normal`'s formula, the "log by
    /// default" case the issue asks for), `tukey_gh`, `heavy_tail_t_dist` — every shape parameter
    /// of which must have `role: residual` (it is part of the likelihood, not a fitted structural
    /// coordinate), same as `error`'s own scale/shape parameters. Compiles by desugaring into an
    /// equivalent `Custom` likelihood (`desugar_transform_both_sides_likelihoods`) before any
    /// other likelihood-kind dispatch runs, so every derivative, simulation and diagnostic path
    /// this grammar already has for `Custom` applies unchanged. See
    /// `docs/likelihood-library.md`'s "Transform-both-sides (dTBS)" section.
    TransformBothSides {
        transform: TbsTransform,
        error: TbsErrorModel,
    },
    /// Sample-size-scaled residual error (MBMA, issue #188): `error`'s own variance is divided
    /// by the declared sample size `n` — `V_eff(pred) = V(pred) / n` — the standard "variance of
    /// the mean" scaling for an observation that is itself a reported mean of `n` underlying
    /// observations. `nll = 0.5*(ln(2*pi*V_eff) + (y-pred)^2/V_eff)`; the closed-form Fisher
    /// weight is `I(pred) + (n-1)/V(pred)`, not `n * I(pred)` — the naive scaling is wrong
    /// whenever `error`'s variance itself depends on `pred` (every kind but `additive_normal`),
    /// since the heteroscedastic correction term in `I` does not scale with `n`. See
    /// [`NBinding`]'s doc comment for `n`'s current scope (declared constant only). Compiles by
    /// desugaring into an equivalent `Custom` likelihood
    /// (`desugar_sample_size_scaled_likelihoods`) before any other likelihood-kind dispatch runs,
    /// exactly like `transform_both_sides`. See `docs/likelihood-library.md`'s "Sample-size-scaled
    /// likelihoods (MBMA)" section.
    SampleSizeScaled {
        n: NBinding,
        error: TbsErrorModel,
    },
    LogNormal {
        sigma_log: SemanticId,
    },
    /// A custom user-defined likelihood expression.
    Custom {
        #[serde(default)]
        parameters: Vec<SemanticId>,
        observed_nll: Expression,
        /// Contribution of a left-censored record (`y < lloq`), typically `-ln P(Y < lloq)`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        censored_nll: Option<Expression>,
        /// Contribution of a right-censored record (`y > uloq`), typically `-ln P(Y > uloq)`; may
        /// read the `uloq` leaf.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        right_censored_nll: Option<Box<Expression>>,
        /// Contribution of an interval-censored record (`lloq < y < uloq`); may read both limits.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        interval_censored_nll: Option<Box<Expression>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fisher_weight: Option<Expression>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expected_observation: Option<Expression>,
    },
    /// Convenience count likelihood: Poisson with rate parameter equal to prediction.
    Poisson,
    /// Convenience count likelihood: Negative Binomial with mean equal to prediction and dispersion parameter `alpha`.
    NegativeBinomial {
        alpha: SemanticId,
    },
    /// Convenience time-to-event likelihood: Exponential hazard equal to prediction.
    ExponentialTte,
    /// Convenience binary likelihood: Bernoulli logit with probability equal to expit(prediction).
    BernoulliLogit,
    /// A library distribution (issue #82): a Stan-named family whose parameters are each bound to
    /// the prediction (through a link), to a residual parameter or to a constant. See
    /// `docs/likelihood-library.md` for the families, their parameters and support.
    Distribution {
        family: DistributionFamily,
        parameters: BTreeMap<String, ParameterBinding>,
    },
    /// A finite mixture of library distributions and point masses (issue #82, stage 5): value
    /// inflation, hurdles and CUB-style rating models. Exactly one component omits `weight` (the
    /// reference); the rest carry a relative-logit weight. See `docs/likelihood-library.md`.
    MixedLikelihood {
        components: Vec<MixedComponent>,
    },
    /// A library distribution chosen by the previous observed value of the same subject and
    /// endpoint (issue #82, stage 6): an `initial` branch for a record with no lag, one branch per
    /// listed previous value and an optional `otherwise` branch. See `docs/likelihood-library.md`.
    ObservedLagLikelihood {
        initial: LagBranch,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        transitions: Vec<LagTransition>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        otherwise: Option<LagBranch>,
    },
    /// The MBMA truncated-normal/censored summary likelihood (issue #206): a reported mean of `n`
    /// underlying observations, `m` of which fell below a reporting threshold, scored jointly with
    /// that count. Sugar for an [`Self::AggregateLikelihood`] term list; see [`crate::mbma`] for
    /// the algebra, what is exact and what is a central-limit approximation, and why
    /// `additive_normal` is the only error model it accepts.
    MbmaTruncatedSummary {
        error: TbsErrorModel,
        /// The declared summary statistic holding the underlying sample size `n`.
        sample_size: SemanticId,
        /// Omitting this is the uncensored case, which reduces exactly to `N(pred, sigma^2/n)`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        censoring: Option<mbma::MbmaCensoring>,
    },
    /// The MBMA order-statistic summary likelihood (issue #206): a reported median and
    /// interquartile range scored as what they are — *order statistics* of the underlying sample —
    /// through their exact joint density, instead of being converted to a mean and SD by the
    /// Wan/Luo moment formulas first. Sugar for an [`Self::AggregateLikelihood`] with one `custom`
    /// term; see [`crate::mbma`] for the density, why the continuous rank convention
    /// `r = p*(n+1)` keeps it a proper Dirichlet interpolation, and why it declares
    /// `MonteCarloScore`.
    MbmaOrderStatisticSummary {
        error: TbsErrorModel,
        /// The declared summary statistic holding the underlying sample size `n`.
        sample_size: SemanticId,
        /// The reported quantiles, in strictly increasing probability. Exactly one omits
        /// `statistic` and is bound to the record's own reported value.
        quantiles: Vec<mbma::MbmaQuantile>,
    },
    /// A likelihood over the several quantities one *aggregate* record reports (issue #206): a
    /// list of terms, each an ordinary likelihood scored against one of them, summed.
    ///
    /// Summing is not an independence assumption. Every term's expressions can read every
    /// statistic the record reports, so a term list states a chain-rule factorization
    /// `P(m | n) * P(mean, sd | m, n)` — which is exactly the shape of the MBMA
    /// truncated-normal/censored likelihood. What a term list buys over one hand-written density
    /// is that each factor may be any likelihood the library already has; a single `custom` term
    /// is the general one-expression form, and is a supported idiom.
    AggregateLikelihood {
        terms: Vec<AggregateTerm>,
    },
    /// A latent Markov chain over named states, each emitting a library distribution or a mixed
    /// likelihood (issue #82, stage 7). The subject likelihood is the forward-algorithm marginal
    /// over state paths. See `docs/likelihood-library.md`.
    HiddenMarkovLikelihood {
        states: Vec<HiddenState>,
        initial: Vec<HiddenTarget>,
        /// Discrete-step relative-logit transitions (stage 7). Exactly one of `transitions`/
        /// `transition_rates` may be non-empty (issue #82, stage 8f).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        transitions: Vec<HiddenTransitionRow>,
        /// Continuous-time transitions (issue #82, stage 8f): `exp(Q dt)` from a generator matrix
        /// `Q` built from these non-negative rates (`Q`'s diagonal, `-sum` of its row, is derived,
        /// never declared), evaluated fresh at every step's own gap `dt` — the continuous-time
        /// analogue of `transitions`' gap terms, which do not apply here. See
        /// `docs/likelihood-library.md`.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        transition_rates: Vec<HiddenGeneratorRow>,
    },
}

/// One term of an [`ObservationLikelihood::AggregateLikelihood`]: an ordinary likelihood scored
/// against one of the record's reported quantities, with its `observation` leaf rebound to that
/// quantity. `id` names the term in errors and reports; it is not a parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AggregateTerm {
    pub id: SemanticId,
    pub observation: AggregateObservationSource,
    pub likelihood: Box<ObservationLikelihood>,
    /// An optional **guard**: the term contributes only to records where this expression is
    /// positive, and contributes exactly zero elsewhere (issue #206). It must read only record
    /// data — typically `has_summary` — never a parameter or a random effect, so which terms apply
    /// to a record is a property of the data and not of where the optimizer currently stands.
    ///
    /// This is what lets one endpoint score a meta-analysis whose trials **report different
    /// summaries**: a term guarded on `has_summary("sd")` scores the trials that reported a mean,
    /// a term guarded on `has_summary("q1")` scores the trials that reported quartiles, and a
    /// record takes only the terms its own reporting style supplies. Without it such a dataset
    /// would need two endpoints, which cannot share the residual parameters they both inform
    /// (issue #46).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when: Option<Expression>,
}

/// Which of an aggregate record's reported quantities a term scores. This rebinding is the whole
/// abstraction: a term is any existing likelihood, reading its own `observation` leaf, and this
/// says what that leaf *is* for it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AggregateObservationSource {
    /// The record's own reported value — its DV, usually the reported mean or median.
    Value,
    /// A declared summary statistic the record reports: a reported SD or SE, a censored count, an
    /// IQR bound. The record must report it as a number; a term scoring a statistic the record
    /// declared missing is an explicit error, not a skipped contribution.
    Summary { statistic: SemanticId },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Endpoint {
    pub id: SemanticId,
    pub component: SemanticId,
    pub prediction: PredictionSource,
    pub likelihood: ObservationLikelihood,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScientificModel {
    pub id: SemanticId,
    pub parameters: Vec<PopulationParameter>,
    pub random_effects: Vec<RandomEffectBlock>,
    pub individual_parameters: Vec<IndividualParameter>,
    pub components: Vec<StructuralComponent>,
    pub endpoints: Vec<Endpoint>,
    /// Lumped-eta IOV declarations (issue #183): empty for every model that doesn't use it,
    /// including every pre-existing fixture, so `random_effects`-only code paths and the
    /// semantic hash are unaffected — same zero-cost-when-unused precedent as
    /// `RandomEffectBlock.same`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub iov_lumped: Vec<IovLumpedDeclaration>,
    /// Declared reparametrizations of raw (still-Gaussian) random effects (issue #110): empty for
    /// every model that doesn't use it, including every pre-existing fixture, so
    /// `random_effects`-only code paths and the semantic hash are unaffected — same
    /// zero-cost-when-unused precedent as `iov_lumped`/`RandomEffectBlock.same`. `compile()`
    /// expands each declaration into ordinary `Expression` composition wrapping the declared
    /// effect's own `RandomEffect { id }` leaf, so `Omega`/`eta_ids` keep meaning exactly what
    /// they mean today: the covariance of the raw pre-transform latent.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub random_effect_transforms: Vec<RandomEffectTransformDeclaration>,
    /// Model-level dose-quantity sources (issue #99); see `DoseValueSources`. `None` for every
    /// model that doesn't use it, so every existing package keeps its canonical form and
    /// semantic hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dose_values: Option<DoseValueSources>,
}

/// A declared reparametrization of one random effect's raw (still-Gaussian) latent before it
/// enters any individual-parameter/ODE expression (issue #110). `effect` must be one of a
/// subject-level `RandomEffectBlock`'s own `effects` or of the occasion-level block's `effects`
/// (issue #191). The raw latent stays `N(0, Omega)` / `N(0, Pi)`; the transform acts on the
/// latent the occasion-level treatments marginalize or shrink, so `Pi` keeps meaning the
/// covariance of the raw pre-transform kappa. Desugars entirely into ordinary `Expression`
/// composition wrapping the existing `RandomEffect { id }` leaf.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RandomEffectTransformDeclaration {
    pub id: SemanticId,
    /// The raw random effect this declaration reparametrizes. At most one declaration per effect.
    pub effect: SemanticId,
    pub transform: RandomEffectTransform,
}

/// The transform family and its shape-hyperparameter references (issue #110). Every shape
/// hyperparameter names an existing `Fixed` `PopulationParameter` id — it is fit jointly with
/// everything else via the ordinary `[fixed_log; ...]` coordinate block, exactly like a
/// structural fixed effect. `compile()` checks that each referenced parameter's declared
/// `ParameterDomain` lies inside that shape parameter's admissible set — the values for which the
/// transform is strictly increasing in `z` (`RandomEffectTransform::shape_parameters`, issue
/// #190). A domain that merely overlaps the set is rejected, never clamped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RandomEffectTransform {
    /// Jones & Pewsey (2009) sinh-arcsinh: `eta = mu + sigma * sinh((asinh(z) + epsilon) /
    /// delta)`. `mu`/`sigma` default to `0`/`1` when omitted (the surrounding individual-parameter
    /// expression already plays the location/scale role in the ordinary case). Composes entirely
    /// from existing `Asinh`/`Add`/`Divide`/`Sinh`/`Multiply` primitives — no new grammar
    /// operator. `delta` and `sigma` (if given) must be positive; `epsilon`/`mu` are
    /// unrestricted.
    Shash {
        epsilon: SemanticId,
        delta: SemanticId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mu: Option<SemanticId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sigma: Option<SemanticId>,
    },
    /// `eta = (exp(lambda*z) - 1) / lambda`, with the removable-singularity limit `eta = z` as
    /// `lambda -> 0`. `lambda` is unrestricted.
    BoxCox { lambda: SemanticId },
    /// **Not supported: `compile()` rejects it (`HEAVY_TAIL_REMOVED`, issue #190 RQ3).** Kept
    /// in the wire format only so a package declaring it gets that explanation rather than a
    /// parse error.
    ///
    /// Petersson et al. (2009) heavy-tail transform: `eta = z * |z|^nu`. It was implemented
    /// (issue #110) with a dedicated primitive that floored `|z|` near `0`, then removed. Its
    /// slope `T'(0)` is `0` for every `nu > 0`, which makes `z = 0` a data-independent stationary
    /// point of each subject's conditional-mode search. For `0 < nu < 1` the search is unstable
    /// there; for `nu >= 1` it is accepted silently.
    HeavyTail { nu: SemanticId },
    /// An alternative heavy-tail construction, **not** from Petersson et al. (2009) — that paper
    /// (`refs/petersson2009.pdf`) describes exactly three transformations (logit, box-cox,
    /// heavy-tailed/`HeavyTail` above) and mentions no t-distribution or Cornish-Fisher
    /// construction anywhere. This is the classical Cornish-Fisher expansion of the Student's-t
    /// quantile in terms of a standard normal quantile: **Abramowitz & Stegun (1964/1975),
    /// _Handbook of Mathematical Functions_, identity 26.7.5**, truncated to the `1/df^3` term
    /// (A&S carries one further `1/df^4` term). Independently confirmed spelled out in full,
    /// citing the same A&S identity by number, in Shaw, Luu & Brickman (2009), "Quantile
    /// Mechanics II: Changes of Variables in Monte Carlo methods and GPU-Optimized Normal
    /// Quantiles" (arXiv:0901.0638), Eq. (36) — `refs/Shaw_Luu_Brickman_2009_QuantileMechanicsII.pdf`.
    /// Also matches Pharmpy's `transform_etas_tdist` bit-for-bit
    /// (`src/pharmpy/modeling/parameter_variability.py`, `EtaTransformation.tdist`), which
    /// implements the identical truncated expansion but (like this crate, until now) carries no
    /// citation of its own:
    /// ```text
    /// eta = z * (1 + (z^2+1)/(4*df) + (5*z^4+16*z^2+3)/(96*df^2)
    ///             + (3*z^6+19*z^4+17*z^2-15)/(384*df^3))
    /// ```
    /// `df`'s domain must lie in `(1/4, inf)` (`HEAVY_TAIL_T_DIST_MIN_DF`; e.g. `greater_than`
    /// with `lower = 0.25`, or `bounded` over Pharmpy's practical `[3, 100]`): the polynomial's
    /// slope at `z = 0` vanishes at `df = 1/4` and is negative below, so smaller `df` is not a
    /// monotone transform (issue #190). A plain polynomial in `z` and `1/df`,
    /// with no singularity or unbounded derivative anywhere for `df > 0`, so this composes
    /// entirely from existing arithmetic primitives exactly like `ShaSh`, and its slope at
    /// `z = 0` is positive (unlike the removed `HeavyTail`'s). `df` is the degrees-of-freedom shape parameter
    /// (larger `df` closer to Gaussian, smaller `df` heavier tails); Pharmpy's own practical
    /// fitting range is `df` roughly in `[3, 100]` (`docs/model-ir.md` documents this as a
    /// recommendation, not a structural restriction). This polynomial is itself a truncated
    /// asymptotic approximation to the true normal-to-t transform, accurate for large-ish `df`
    /// and degrading for small `df` — MANTRA's composition of it is exact (every derivative of
    /// the stated polynomial is exact), but the polynomial being composed is, by construction, an
    /// approximation.
    HeavyTailTDist { df: SemanticId },
    /// Tukey's g-and-h transform (Wang et al. 2021, used to describe over-dispersed/skewed
    /// between-subject variability for fevipiprant clearance; the family itself is due to Tukey,
    /// surveyed by Yan & Genton 2019 and Xu & Genton 2017 — both cited by Wang et al.):
    /// ```text
    /// eta = s * ((exp(g*z) - 1) / g) * exp(h*z^2 / 2)
    /// ```
    /// `g` controls skewness, `h` controls tail-heaviness, `s` is an overall scale — an
    /// alternative to `ShaSh` covering the same two shape axes (skew + kurtosis) through a
    /// different functional family. `g`/`h` are required (they are this transform's two defining
    /// shape parameters, matching `ShaSh`'s `epsilon`/`delta`); `s` defaults to `1` when omitted,
    /// exactly like `ShaSh`'s `mu`/`sigma` (the surrounding individual-parameter expression
    /// already plays the overall scale role in the ordinary case). `g` is unrestricted; `h` must
    /// lie in `[0, inf)` (declare it `nonnegative`, whose square chart can reach `h = 0`) and `s`
    /// (if given) must be positive — for `h < 0` the `exp(h*z^2/2)` factor makes the transform
    /// turn back toward zero in the tails, so it is not monotone (issue #190). The
    /// `(exp(g*z)-1)/g` factor is *exactly* `Expression::BoxCox`'s own formula with `g` in
    /// `lambda`'s role — desugaring reuses that node directly as a sub-expression rather than
    /// re-deriving the same removable-singularity-at-`g=0` handling a second time. `h*z^2/2` has
    /// no singularity for any real `h`, so the whole transform composes entirely from existing
    /// primitives plus the already-defined `BoxCox` node — no further new grammar operator.
    TukeyGH {
        g: SemanticId,
        h: SemanticId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        s: Option<SemanticId>,
    },
}

/// A transform-both-sides (dTBS, issue #188) forward map `g`, applied directly to the observation
/// and prediction so a `transform_both_sides` likelihood can fit as if `y` had already been
/// transformed to (approximate) normality — a genuinely different problem from
/// `RandomEffectTransform`'s (shaping a random effect's *own* distribution), so it is its own
/// type rather than a reuse of that one: an earlier draft of this feature reused
/// `RandomEffectTransform::BoxCox`/`TukeyGH` directly, which was wrong (those are a different,
/// exponential-family parametrization with no log-transform special case at all — see each
/// variant's own doc comment here for the correction).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TbsTransform {
    /// The classical Box & Cox (1964) power transform: `g(y) = (y^lambda - 1) / lambda` for
    /// `lambda != 0`, with the removable-singularity limit `g(y) = ln(y)` at `lambda = 0` — so a
    /// fitted `lambda` near `0` recovers `log_normal`'s own formula exactly, the "log by default"
    /// case the issue asks for. Requires `y > 0` (and `pred > 0`), like `log_normal`. `g'(y) =
    /// y^(lambda-1) > 0` for every `y > 0` and every real `lambda`, so the transform is monotone
    /// for any declared `lambda` — no admissibility restriction on it, unlike `tukey_gh`'s `h`.
    /// Desugars to `Expression::BoxCox { lambda, arg: Log { arg: y } }`: `Expression::BoxCox`'s
    /// own formula is `(exp(lambda*u) - 1) / lambda`, so substituting `u = ln(y)` gives exactly
    /// `(y^lambda - 1) / lambda` — this reuses that node's existing, already-validated
    /// near-`lambda = 0` numerical stability (`expm1_over_arg`'s Taylor-series switch) directly,
    /// rather than a new primitive with the same removable-singularity problem to re-solve.
    BoxCox { lambda: SemanticId },
    // Yeo & Johnson (2000)'s generalization (handling `y <= 0`, unlike `box_cox` above) is not
    // offered: its formula is genuinely piecewise in the sign of `y`, and the grammar's `select`
    // op may condition only on declared record data (`observation`, `lloq`, `uloq`, `lag`,
    // `has_lag`, `dt`) — never `prediction`, which depends on the fitted structural parameters
    // through the PK model, exactly the kind of parameter-dependent branch the derivative
    // contract does not cover (`docs/model-ir.md`'s `select` section). `g(pred)` therefore has no
    // way to branch on `pred`'s sign, so Yeo-Johnson cannot be built as a `transform_both_sides`
    // forward map under the current grammar.
    /// Tukey's g-and-h transform (Wang et al. 2021's parametrization — see
    /// `RandomEffectTransform::TukeyGH`'s doc comment for the formula and provenance), reused here
    /// as a flexible skew-and-kurtosis-controlling *forward* transform applied directly to `y`
    /// (not as the inverse of a generative map): `g(y) = s * ((exp(g*y)-1)/g) * exp(h*y^2/2)`.
    /// Same admissibility as the eta-transform version: `g` unrestricted, `h` in `[0, inf)`, `s`
    /// (if given) positive.
    TukeyGh {
        g: SemanticId,
        h: SemanticId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        s: Option<SemanticId>,
    },
    /// The truncated Cornish-Fisher normal-to-t transform (see
    /// `RandomEffectTransform::HeavyTailTDist`'s doc comment for the polynomial and provenance),
    /// reused here as a kurtosis-controlling forward transform applied directly to `y`. Same
    /// admissibility as the eta-transform version: `df` in `(HEAVY_TAIL_T_DIST_MIN_DF, inf)`.
    HeavyTailTDist { df: SemanticId },
}

impl TbsTransform {
    /// Every shape hyperparameter this transform references, with its admissible set — mirrors
    /// `RandomEffectTransform::shape_parameters`'s contract exactly (see that method's doc
    /// comment), but `box_cox`'s `lambda` is unrestricted (monotone for every real value for
    /// `y > 0`, unlike the eta-transform `box_cox`, which needs no restriction either but for a
    /// different reason — see this type's own variant doc comments).
    pub fn shape_parameters(&self) -> Vec<ShapeParameter<'_>> {
        const UNRESTRICTED: &str = "the transform is increasing in y for every real value";
        const POSITIVE_SCALE: &str =
            "a non-positive value reverses (or collapses) the transform's direction in y";
        let shape = |name, id, admissible_lower_bound, admissibility_reason| ShapeParameter {
            name,
            id,
            admissible_lower_bound,
            admissible_lower_inclusive: false,
            admissibility_reason,
        };
        match self {
            Self::BoxCox { lambda } => vec![shape("lambda", lambda, None, UNRESTRICTED)],
            Self::TukeyGh { g, h, s } => {
                let mut shapes = vec![
                    shape("g", g, None, UNRESTRICTED),
                    ShapeParameter {
                        name: "h",
                        id: h,
                        admissible_lower_bound: Some(0.0),
                        admissible_lower_inclusive: true,
                        admissibility_reason: "for h < 0 the exp(h*y^2/2) factor turns the \
transform back toward zero in the tails, so it is not monotone",
                    },
                ];
                if let Some(s) = s {
                    shapes.push(shape("s", s, Some(0.0), POSITIVE_SCALE));
                }
                shapes
            }
            Self::HeavyTailTDist { df } => vec![shape(
                "df",
                df,
                Some(HEAVY_TAIL_T_DIST_MIN_DF),
                "the truncated Cornish-Fisher polynomial's slope at y = 0 is 1 + 1/(4 df) + \
1/(32 df^2) - 5/(128 df^3), which is zero at df = 1/4 and negative below, so the transform is \
monotone only above it",
            )],
        }
    }
}

/// The error (residual variance) structure a `transform_both_sides` (dTBS, issue #188) likelihood
/// applies on the *transformed* scale: the residual is `g(y) - g(pred)` rather than `y - pred`,
/// and — critically — the variance is a function of `g(pred)`, not `pred` (so `proportional_normal`
/// here means "variance scales with the transformed prediction", not the raw one). Mirrors
/// `additive_normal`/`proportional_normal`/`combined_normal`/`power_normal`/`combined_sd_normal`'s
/// exact field shapes; a dedicated type (rather than reusing `ObservationLikelihood` and rejecting
/// the other variants at compile time) so the grammar itself rules out nesting
/// `transform_both_sides` or a non-normal-family kind as the inner error model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TbsErrorModel {
    AdditiveNormal {
        sigma_add: SemanticId,
    },
    ProportionalNormal {
        sigma_prop: SemanticId,
    },
    CombinedNormal {
        sigma_add: SemanticId,
        sigma_prop: SemanticId,
    },
    PowerNormal {
        sigma_prop: SemanticId,
        power: SemanticId,
    },
    CombinedSdNormal {
        sigma_add: SemanticId,
        sigma_prop: SemanticId,
    },
}

/// How a `sample_size_scaled` (MBMA, issue #188) likelihood's sample size `n` is obtained: by
/// naming a declared summary statistic that each aggregate record reports (issue #206).
///
/// The `constant` binding this started as is withdrawn. A literal `n` inside the model package is
/// dataset-bound data living in the model artifact, which breaks the model/data-binding
/// separation the project's invariants require — the same rule that forbids reading a per-subject
/// covariate out of whatever column happens to sit at an event time. The model may name a
/// statistic; the events supply its value. A tagged enum rather than a bare `SemanticId` so
/// another binding source stays an additive wire change.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum NBinding {
    /// The declared summary statistic each record reports `n` as.
    Event { statistic: SemanticId },
}

/// One shape hyperparameter of a declared `RandomEffectTransform` and its admissible set (issue
/// #190): every transform must be strictly increasing in the raw latent `z`, and
/// `admissible_lower_bound` is the exact lower bound of the shape values for which it is (`None`
/// = every real value), closed when `admissible_lower_inclusive` (only `tukey_gh`'s `h`, whose
/// `h = 0` is the ordinary Gaussian-tail case) and open otherwise. `compile()` accepts a
/// referenced parameter only if its declared `ParameterDomain` lies inside that set
/// (`domain_lies_within`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShapeParameter<'a> {
    pub name: &'static str,
    pub id: &'a SemanticId,
    pub admissible_lower_bound: Option<f64>,
    pub admissible_lower_inclusive: bool,
    /// Why the bound is what it is, quoted in `compile()`'s rejection message.
    pub admissibility_reason: &'static str,
}

/// Why `compile()` rejects `RandomEffectTransform::HeavyTail` (issue #190 RQ3; evidence in
/// `validation/random_effect_transforms/heavy_tail_inner/README.md`).
pub const HEAVY_TAIL_REMOVED: &str = "the heavy_tail transform (Petersson et al. 2009 Eq. 3, \
z*|z|^nu) is not supported: its slope vanishes at z = 0 for every nu > 0, so the prior mode is a \
stationary point of every subject's conditional-mode search whatever the data. The search is \
unstable there for 0 < nu < 1 and accepts it silently for nu >= 1 (Laplace NLL off by hundreds \
of nats, heavy_tail unable to fit data generated from its own family). Use heavy_tail_t_dist or \
shash instead";

/// `heavy_tail_t_dist`'s truncated Cornish-Fisher polynomial has
/// `T'(0) = 1 + 1/(4 df) + 1/(32 df^2) - 5/(128 df^3)`, which is exactly `0` at `df = 1/4` and
/// negative below; every other term of `T'(z)` grows with `z^2`, so `z = 0` is where `T'` is
/// smallest and `df > 1/4` is exactly the monotone range.
pub const HEAVY_TAIL_T_DIST_MIN_DF: f64 = 0.25;

impl RandomEffectTransform {
    /// Every shape hyperparameter this declaration references, with its admissible set.
    pub fn shape_parameters(&self) -> Vec<ShapeParameter<'_>> {
        const UNRESTRICTED: &str = "the transform is increasing in z for every real value";
        const POSITIVE_SCALE: &str =
            "a non-positive value reverses (or collapses) the transform's direction in z";
        let shape = |name, id, admissible_lower_bound, admissibility_reason| ShapeParameter {
            name,
            id,
            admissible_lower_bound,
            admissible_lower_inclusive: false,
            admissibility_reason,
        };
        match self {
            Self::Shash {
                epsilon,
                delta,
                mu,
                sigma,
            } => {
                let mut shapes = vec![
                    shape("epsilon", epsilon, None, UNRESTRICTED),
                    shape("delta", delta, Some(0.0), POSITIVE_SCALE),
                ];
                if let Some(mu) = mu {
                    shapes.push(shape("mu", mu, None, UNRESTRICTED));
                }
                if let Some(sigma) = sigma {
                    shapes.push(shape("sigma", sigma, Some(0.0), POSITIVE_SCALE));
                }
                shapes
            }
            Self::BoxCox { lambda } => vec![shape("lambda", lambda, None, UNRESTRICTED)],
            Self::HeavyTail { nu } => vec![shape(
                "nu",
                nu,
                Some(-1.0),
                "z*|z|^nu is singular at z = 0 for nu <= -1",
            )],
            Self::HeavyTailTDist { df } => vec![shape(
                "df",
                df,
                Some(HEAVY_TAIL_T_DIST_MIN_DF),
                "the truncated Cornish-Fisher polynomial's slope at z = 0 is \
1 + 1/(4 df) + 1/(32 df^2) - 5/(128 df^3), which is zero at df = 1/4 and negative below, so the \
transform is not monotone there",
            )],
            Self::TukeyGH { g, h, s } => {
                let mut shapes = vec![
                    shape("g", g, None, UNRESTRICTED),
                    ShapeParameter {
                        admissible_lower_inclusive: true,
                        ..shape(
                            "h",
                            h,
                            Some(0.0),
                            "for h < 0 the exp(h*z^2/2) factor eventually decays faster than the \
skew factor grows, so the transform turns back toward zero and is not monotone (h = 0 is the \
Gaussian-tail case and is admissible; declare nonnegative so the fit can reach it)",
                        )
                    },
                ];
                if let Some(s) = s {
                    shapes.push(shape("s", s, Some(0.0), POSITIVE_SCALE));
                }
                shapes
            }
        }
    }
}

/// The domain whose chart a residual scale declared with `domain` is actually carried on:
/// residual scales are always log-charted (`residual_log_coordinates`), so `Nonnegative` reports
/// as `Positive`'s log chart rather than the square chart it uses for a fixed effect.
fn residual_chart_domain(domain: ParameterDomain) -> ParameterDomain {
    match domain {
        ParameterDomain::Nonnegative => ParameterDomain::Positive,
        other => other,
    }
}

/// Whether every value a parameter declared with `domain` can take lies in `(lower, inf)`, or
/// `[lower, inf)` when `inclusive` (all of R when `lower` is `None`) — issue #190's
/// shape-parameter admissibility rule.
pub fn domain_lies_within(domain: &ParameterDomain, lower: Option<f64>, inclusive: bool) -> bool {
    let Some(bound) = lower else {
        return true;
    };
    match *domain {
        ParameterDomain::Real => false,
        // The only domain whose support contains its own lower end point (`0`).
        ParameterDomain::Nonnegative => {
            if inclusive {
                0.0 >= bound
            } else {
                0.0 > bound
            }
        }
        ParameterDomain::Positive => 0.0 >= bound,
        ParameterDomain::Bounded { lower, .. } | ParameterDomain::GreaterThan { lower } => {
            lower >= bound
        }
    }
}

/// The typed identity of a compiled non-Gaussian likelihood.
///
/// Built-in kinds desugar into expression trees (`resolve_likelihood`), so the expression alone
/// cannot say which distribution it encodes; the tag carries that, and replaces the earlier
/// name-string dispatch whose fallthrough arm silently treated any unknown name as Gaussian.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LikelihoodFamily {
    Poisson,
    NegativeBinomial,
    BernoulliLogit,
    ExponentialTte,
    /// A library distribution; its sampler, moments and reports are keyed by the family.
    Distribution(DistributionFamily),
    /// A finite mixture of library distributions and point masses.
    MixedLikelihood,
    /// A library distribution chosen by the previous observed value (issue #82, stage 6).
    ObservedLagLikelihood,
    /// A latent Markov chain over states that each emit a library distribution or mixture (issue
    /// #82, stage 7); scored at subject level by the forward algorithm.
    HiddenMarkovLikelihood,
    /// A user-authored `custom` likelihood: its distribution is whatever its expressions say.
    UserDefined,
}

impl LikelihoodFamily {
    /// The stable label reports and error messages use for this family.
    pub fn name(self) -> &'static str {
        match self {
            Self::Poisson => "poisson",
            Self::NegativeBinomial => "negative_binomial",
            Self::BernoulliLogit => "bernoulli_logit",
            Self::ExponentialTte => "exponential_tte",
            Self::Distribution(family) => family.name(),
            Self::MixedLikelihood => "mixed_likelihood",
            Self::ObservedLagLikelihood => "observed_lag_likelihood",
            Self::HiddenMarkovLikelihood => "hidden_markov_likelihood",
            Self::UserDefined => "custom",
        }
    }
}

/// Whether, and how, expected (Fisher) information exists for a likelihood. A likelihood never
/// inherits a default weight by omission: it either declares a closed form, declares the legacy
/// unit weight explicitly, or is rejected by every expected-information consumer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpectedInformationSupport {
    /// A closed-form Fisher weight `E[-d² log f / d pred²]` is available (built-in families and any
    /// `custom` likelihood that supplies a `fisher_weight` expression).
    ClosedForm,
    /// A `custom` likelihood that supplied no `fisher_weight`: consumers use weight `1.0`, the
    /// behaviour every such model has always had. Kept for plain `custom` only; it is not an
    /// estimate of the expected information.
    UnitWeightDefault,
    /// No closed-form weight, but the exact expectation `E[(d nll / d pred)^2]` is evaluated at run
    /// time by summing over a count support or by adaptive quadrature over a continuous one (a
    /// `mixed_likelihood`). Consumers see an ordinary numeric weight; it is exact up to the stated
    /// truncation and quadrature tolerance, not an estimate from data.
    Enumerated,
    /// No per-record weight exists (the likelihood is not a sum of independent records, as for a
    /// `hidden_markov_likelihood`), but the expected information exists as a Monte Carlo score
    /// outer product `E[score scoreᵀ]` over data simulated from the model. Consumers that need a
    /// per-record weight reject it; the metric of the fitters and the `monte_carlo_expected_fim`
    /// information kinds use it.
    MonteCarloScore,
    /// No closed form exists and none is evaluated. Expected-information consumers return an
    /// explicit error naming `reason`; observed-curvature and Monte Carlo paths are unaffected.
    Unsupported(&'static str),
}

/// What a compiled likelihood needs in order to score an *aggregate* record — one whose value
/// summarizes an underlying sample rather than being one observation of it (issue #206).
///
/// Its presence is the permission: [`ResidualError::scores_aggregate_records`] is exactly
/// `aggregate.is_some()`, so a per-observation family paired with an aggregate record is rejected
/// rather than silently read on the wrong scale.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledAggregate {
    /// The declared summary statistics this likelihood reads. A record that does not report all
    /// of them cannot be scored by it.
    pub statistic_ids: Vec<SemanticId>,
    /// The mean and variance of the *reported summary* at a prediction, as expressions over the
    /// prediction and the record's statistics — `(pred, V(pred)/n)` for `sample_size_scaled`, and
    /// `(mu_T, sigma_T^2/k)` for `mbma_truncated_summary`, whose reported mean is the mean of the
    /// *retained* observations rather than of the whole sample.
    ///
    /// Simulation draws the summary from these, so it draws from what it fits. Without them it
    /// would fall back to the per-observation residual model, wrong by a factor of the sample size
    /// and, under truncation, centred on the wrong value. `None` for a general
    /// `aggregate_likelihood`, whose reported value is drawn from `value_residual` instead.
    pub summary_moments: Option<(Expression, Expression)>,
    /// For an `aggregate_likelihood`: the resolved likelihood of the term that scores the record's
    /// own reported value, whose own family sampler draws it. `None` when no term scores `value`
    /// (every term reads a statistic), in which case the record's value cannot be simulated and
    /// saying so is better than inventing one.
    pub value_residual: Option<Box<ResidualError>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompiledCustomLikelihood {
    /// Which likelihood this is. Every consumer that needs family-specific behaviour (simulation,
    /// closed-form moments, the expected-information contract, reports) dispatches on this tag —
    /// never on a display string.
    pub family: LikelihoodFamily,
    /// How expected (Fisher) information is available for this likelihood; see
    /// [`ExpectedInformationSupport`].
    pub expected_information: ExpectedInformationSupport,
    pub parameter_ids: Vec<SemanticId>,
    pub parameter_values: Vec<f64>,
    pub observed_nll: Expression,
    /// Left-censored contribution (`y < lloq`).
    pub censored_nll: Option<Expression>,
    /// Right-censored contribution (`y > uloq`).
    pub right_censored_nll: Option<Expression>,
    /// Interval-censored contribution (`lloq < y < uloq`).
    pub interval_censored_nll: Option<Expression>,
    pub fisher_weight: Option<Expression>,
    pub expected_observation: Option<Expression>,
    /// For a library `distribution`: how each family parameter (canonical order) is obtained, so a
    /// sampler can evaluate the parameters numerically. `None` for every other likelihood.
    pub bindings: Option<Vec<CompiledBinding>>,
    /// For a `mixed_likelihood`: the components and weights a sampler evaluates numerically.
    pub mixed: Option<CompiledMixed>,
    /// For an `observed_lag_likelihood`: the branch each lag state selects, which a sampler draws from.
    pub observed_lag: Option<CompiledObservedLag>,
    /// For a `hidden_markov_likelihood`: the states' emissions and the logit tables the engine's
    /// subject-level forward algorithm evaluates. `observed_nll` is then a sentinel that errors,
    /// so a path that scores records independently fails loudly instead of mis-scoring.
    pub hidden_markov: Option<CompiledHiddenMarkov>,
    /// For a likelihood that scores aggregate (summary-statistic) records: see
    /// [`CompiledAggregate`]. `None` for every per-observation likelihood.
    pub aggregate: Option<CompiledAggregate>,
}

/// A compiled `hidden_markov_likelihood`. Tables are indexed by declared state order. A chain uses
/// exactly one transition model (issue #82, stage 8f): `transition`/`transition_gap` (discrete-step
/// relative logits, stage 7) when `transition_rates` is empty, or `transition_rates` (continuous-time
/// `exp(Q dt)`) when it is not — `resolve_likelihood` enforces this is exclusive at compile time.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledHiddenMarkov {
    pub states: Vec<CompiledHiddenState>,
    /// Relative logit of starting in each state (the reference state carries `Constant(0)`).
    pub initial: Vec<CompiledHmmLogit>,
    /// `transition[from][to]` is the relative logit of moving `from` -> `to`.
    pub transition: Vec<Vec<CompiledHmmLogit>>,
    /// `transition_gap[from][to]`: the gap-dependent terms added to that logit (empty for most).
    pub transition_gap: Vec<Vec<Vec<CompiledHmmGapTerm>>>,
    /// `transition_rates[from][to]` (`from != to`): the continuous-time generator matrix `Q`'s
    /// off-diagonal rate (issue #82, stage 8f), non-negative, `Constant(0.0)` where no direct
    /// transition was declared. `Q`'s diagonal is `-sum` of its row (row sums to zero) and is never
    /// stored here; it is derived fresh wherever `Q` itself is built, so it can never drift from the
    /// declared rates. Empty for a discrete-step chain.
    pub transition_rates: Vec<Vec<CompiledHmmLogit>>,
}

impl CompiledHiddenMarkov {
    /// Whether any transition depends on the time gap between scored records. A continuous-time
    /// chain's transitions always do (`exp(Q dt)` is `dt`-dependent by construction), so this is
    /// `true` whenever `transition_rates` is in use, without needing its own separate declaration.
    pub fn has_gap_terms(&self) -> bool {
        self.is_continuous_time()
            || self
                .transition_gap
                .iter()
                .flatten()
                .any(|terms| !terms.is_empty())
    }

    /// Whether this chain uses continuous-time (`exp(Q dt)`) transitions rather than discrete-step
    /// relative logits.
    pub fn is_continuous_time(&self) -> bool {
        !self.transition_rates.is_empty()
    }
}

/// A resolved gap term: `coefficient * transform(dt)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompiledHmmGapTerm {
    pub transform: LagTransform,
    pub coefficient: CompiledLagCoefficient,
}

/// One compiled state: its id and the stand-alone likelihood it emits (with that likelihood's own
/// local parameter ids and values, so its expressions and sampler are exactly the ordinary ones).
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledHiddenState {
    pub id: SemanticId,
    pub emission: Box<CompiledCustomLikelihood>,
}

/// A relative logit of a hidden-Markov initial or transition target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CompiledHmmLogit {
    /// An index into the hidden-Markov likelihood's `parameter_values`.
    Residual(usize),
    Constant(f64),
}

impl CompiledCustomLikelihood {
    /// The contribution expression for a censored record of `direction`, or an explicit error
    /// naming the direction: a likelihood that defines no such branch never silently treats the
    /// record as observed or drops it.
    pub fn censored_slot(&self, direction: CensoringDirection) -> Result<&Expression> {
        let slot = match direction {
            CensoringDirection::Left => &self.censored_nll,
            CensoringDirection::Right => &self.right_censored_nll,
            CensoringDirection::Interval => &self.interval_censored_nll,
        };
        slot.as_ref().ok_or_else(|| {
            MantraError::Unsupported(format!(
                "likelihood '{}' does not define a {}-censored branch",
                self.family.name(),
                direction.as_str()
            ))
        })
    }
}

/// One family parameter's source, resolved against the endpoint's residual parameters.
#[derive(Debug, Clone, PartialEq)]
pub enum CompiledBinding {
    Prediction(ParameterLink),
    /// The prediction plus lag terms (issue #82, stage 6), through `link`.
    Lagged {
        link: ParameterLink,
        terms: Vec<CompiledLagTerm>,
    },
    /// The prediction plus a shift, through `link` (issue #82, stage 7).
    Shifted {
        link: ParameterLink,
        shift: CompiledLagCoefficient,
    },
    /// An index into `CompiledCustomLikelihood::parameter_values`.
    Residual(usize),
    Constant(f64),
}

/// A resolved lag term: `coefficient * transform(source)`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledLagTerm {
    pub source: LagSource,
    pub transform: LagTransform,
    pub coefficient: CompiledLagCoefficient,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CompiledLagCoefficient {
    /// An index into `CompiledCustomLikelihood::parameter_values`.
    Residual(usize),
    Constant(f64),
}

/// A compiled `observed_lag_likelihood`: the library distribution each lag state selects.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledObservedLag {
    /// Used when the record has no lag.
    pub initial: CompiledLagBranch,
    /// Used when the record's lag equals `from` exactly.
    pub transitions: Vec<(f64, CompiledLagBranch)>,
    /// Used when the record has a lag that no transition names.
    pub otherwise: Option<CompiledLagBranch>,
    /// How the exact expected score-squared is evaluated when no closed form exists.
    pub expectation: Option<MixedExpectation>,
}

/// One branch of a compiled `observed_lag_likelihood`: family parameters in canonical order.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledLagBranch {
    pub family: DistributionFamily,
    pub bindings: Vec<CompiledBinding>,
}

impl CompiledObservedLag {
    /// The branch a record with `lag` is scored and simulated from: the initial branch without a
    /// lag, else the transition whose `from` equals the lag value, else `otherwise`. A lag value
    /// nothing names is an explicit error, never a silent fallback.
    pub fn branch_for(&self, lag: Option<ObservedLag>) -> Result<&CompiledLagBranch> {
        let Some(lag) = lag else {
            return Ok(&self.initial);
        };
        self.transitions
            .iter()
            .find(|(from, _)| *from == lag.value)
            .map(|(_, branch)| branch)
            .or(self.otherwise.as_ref())
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "observed_lag_likelihood has no transition for the previous value {} and no \
`otherwise` branch",
                    lag.value
                ))
            })
    }
}

/// A compiled `mixed_likelihood` likelihood, resolved against the endpoint's residual parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledMixed {
    pub components: Vec<CompiledMixedComponent>,
    /// How the exact expected score-squared is evaluated; `None` where it cannot be.
    pub expectation: Option<MixedExpectation>,
}

/// The support over which a mixture's expected information is evaluated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MixedExpectation {
    /// Integers from `start` upwards (plus any non-integer point masses).
    Enumerate { start: i64 },
    /// The open unit interval (logistic change of variable), atoms outside it.
    Unit,
    /// The positive half line (log change of variable), atoms at or below zero.
    PositiveLine,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompiledMixedComponent {
    pub source: CompiledMixedSource,
    pub weight: CompiledMixedWeight,
    /// Values removed from a discrete distribution component (a hurdle); empty otherwise.
    pub exclude: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CompiledMixedSource {
    /// Family parameters in canonical order, as for a `distribution`.
    Distribution {
        family: DistributionFamily,
        bindings: Vec<CompiledBinding>,
    },
    PointMass(f64),
}

/// A component weight's relative logit `eta`; residual indices point into `parameter_values`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CompiledMixedWeight {
    /// `eta = 0`.
    Reference,
    Constant(f64),
    Residual(usize),
    LinearInPrediction {
        intercept: usize,
        slope: usize,
        transform: PredictionTransform,
    },
}

impl CompiledCustomLikelihood {
    /// The numeric value of one binding at `prediction` for a record with `lag`. A lagged binding on
    /// a record with no lag is an error; validation keeps lagged bindings out of the initial branch.
    pub fn binding_value(
        &self,
        binding: &CompiledBinding,
        prediction: f64,
        lag: Option<ObservedLag>,
    ) -> Result<f64> {
        let link = |link: ParameterLink, x: f64| match link {
            ParameterLink::Identity => x,
            ParameterLink::Log => x.exp(),
            ParameterLink::Logit => 1.0 / (1.0 + (-x).exp()),
        };
        Ok(match binding {
            CompiledBinding::Prediction(l) => link(*l, prediction),
            CompiledBinding::Shifted { link: l, shift } => {
                let shift = match *shift {
                    CompiledLagCoefficient::Residual(index) => self.parameter_values[index],
                    CompiledLagCoefficient::Constant(value) => value,
                };
                link(*l, prediction + shift)
            }
            CompiledBinding::Lagged { link: l, terms } => {
                let lag = lag.ok_or_else(|| {
                    MantraError::Validation(
                        "a lagged parameter binding was evaluated on a record with no lag".into(),
                    )
                })?;
                let mut linear = prediction;
                for term in terms {
                    let source = match term.source {
                        LagSource::Lag => lag.value,
                        LagSource::Dt => lag.dt,
                    };
                    let x = match term.transform {
                        LagTransform::Identity => source,
                        LagTransform::Log => source.ln(),
                        LagTransform::Log1p => source.ln_1p(),
                    };
                    let coefficient = match term.coefficient {
                        CompiledLagCoefficient::Residual(index) => self.parameter_values[index],
                        CompiledLagCoefficient::Constant(value) => value,
                    };
                    linear += coefficient * x;
                }
                link(*l, linear)
            }
            CompiledBinding::Residual(index) => self.parameter_values[*index],
            CompiledBinding::Constant(value) => *value,
        })
    }

    /// The mixing weights `w_k = exp(eta_k) / sum_j exp(eta_j)` at `prediction` for a `mixed_likelihood`
    /// (component order); `None` for any other likelihood.
    pub fn mixed_weights(&self, prediction: f64) -> Option<Vec<f64>> {
        let mixture = self.mixed.as_ref()?;
        let logits: Vec<f64> = mixture
            .components
            .iter()
            .map(|component| match component.weight {
                CompiledMixedWeight::Reference => 0.0,
                CompiledMixedWeight::Constant(logit) => logit,
                CompiledMixedWeight::Residual(index) => self.parameter_values[index],
                CompiledMixedWeight::LinearInPrediction {
                    intercept,
                    slope,
                    transform,
                } => {
                    let x = match transform {
                        PredictionTransform::Identity => prediction,
                        PredictionTransform::Log => prediction.ln(),
                    };
                    self.parameter_values[intercept] + self.parameter_values[slope] * x
                }
            })
            .collect();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = logits.iter().map(|logit| (logit - max).exp()).sum();
        Some(
            logits
                .iter()
                .map(|logit| (logit - max).exp() / total)
                .collect(),
        )
    }

    /// The numeric value of each family parameter (canonical order) at `prediction`, for a library
    /// `distribution`; `None` for any other likelihood.
    pub fn distribution_parameters(&self, prediction: f64) -> Option<Vec<f64>> {
        let bindings = self.bindings.as_ref()?;
        bindings
            .iter()
            .map(|binding| self.binding_value(binding, prediction, None).ok())
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ResidualError {
    Additive { sigma_add: f64 },
    Proportional { sigma_prop: f64 },
    Combined { sigma_add: f64, sigma_prop: f64 },
    Power { sigma_prop: f64, power: f64 },
    CombinedSd { sigma_add: f64, sigma_prop: f64 },
    LogNormal { sigma_log: f64 },
    Custom(Box<CompiledCustomLikelihood>),
}

impl CompiledCustomLikelihood {
    /// Computes the expected observation value E[Y | pred, sigma, lag] for diagnostics (PRED / IPRED).
    pub fn expected_observation(&self, prediction: f64, lag: Option<ObservedLag>) -> f64 {
        if let Some(expr) = &self.expected_observation {
            let mut params = BTreeMap::new();
            for (id, val) in self.parameter_ids.iter().zip(&self.parameter_values) {
                params.insert(id.clone(), *val);
            }
            let defs = BTreeMap::new();
            evaluate_likelihood_expression_with_lag(
                expr,
                &defs,
                &params,
                prediction,
                None,
                CensoringLimits::NONE,
                lag,
            )
            .unwrap_or(prediction)
        } else {
            prediction
        }
    }

    /// Computes d(E[Y])/d(pred) via 1st-order forward AD.
    pub fn expected_observation_derivative(
        &self,
        prediction: f64,
        lag: Option<ObservedLag>,
    ) -> f64 {
        if let Some(expr) = &self.expected_observation {
            let mut params = BTreeMap::new();
            for (id, val) in self.parameter_ids.iter().zip(&self.parameter_values) {
                params.insert(id.clone(), SecondOrderDual::constant(*val, 1));
            }
            let mut pred_dual = SecondOrderDual::constant(prediction, 1);
            pred_dual.gradient[0] = 1.0;
            let defs = BTreeMap::new();
            evaluate_likelihood_expression_forward_with_lag(
                expr,
                &defs,
                &params,
                &pred_dual,
                None,
                CensoringLimits::NONE,
                lag,
            )
            .map(|d| d.gradient[0])
            .unwrap_or(1.0)
        } else {
            1.0
        }
    }
}

impl ResidualError {
    /// Computes the expected observation value E[Y | pred, sigma, lag] for diagnostics (PRED / IPRED).
    pub fn expected_observation(&self, prediction: f64, lag: Option<ObservedLag>) -> f64 {
        match self {
            Self::Additive { .. }
            | Self::Proportional { .. }
            | Self::Combined { .. }
            | Self::Power { .. }
            | Self::CombinedSd { .. }
            | Self::LogNormal { .. } => prediction,
            Self::Custom(custom) => custom.expected_observation(prediction, lag),
        }
    }

    /// Whether expected (Fisher) information exists for this error model (the Gaussian kinds
    /// always have a closed form).
    pub fn expected_information_support(&self) -> ExpectedInformationSupport {
        match self {
            Self::Additive { .. }
            | Self::Proportional { .. }
            | Self::Combined { .. }
            | Self::Power { .. }
            | Self::CombinedSd { .. }
            | Self::LogNormal { .. } => ExpectedInformationSupport::ClosedForm,
            Self::Custom(custom) => custom.expected_information,
        }
    }

    /// Whether this error model can score an aggregate (summary-statistic) record — one whose
    /// value summarizes an underlying sample rather than being one observation of it (issue
    /// #206). Only an `aggregate_likelihood` can; every per-observation family reading such a
    /// record would be wrong by a factor of the sample size, so the engine rejects the pairing
    /// explicitly rather than scoring it.
    pub fn scores_aggregate_records(&self) -> bool {
        match self {
            Self::Custom(custom) => custom.aggregate.is_some(),
            _ => false,
        }
    }

    /// The variance of an aggregate record's *reported summary* under this error model, read with
    /// the record's own statistics (issue #206), or `None` when this model does not score
    /// aggregate records at all.
    pub fn summary_moments(
        &self,
        prediction: f64,
        record: &LikelihoodRecord<'_>,
    ) -> Option<(f64, f64)> {
        let Self::Custom(custom) = self else {
            return None;
        };
        let (mean, variance) = custom.aggregate.as_ref()?.summary_moments.as_ref()?;
        let mut params = BTreeMap::new();
        for (id, value) in custom.parameter_ids.iter().zip(&custom.parameter_values) {
            params.insert(id.clone(), *value);
        }
        let evaluate = |expression: &Expression| {
            evaluate_likelihood_expression_for_record(
                expression,
                &BTreeMap::new(),
                &params,
                prediction,
                record,
            )
            .ok()
        };
        Some((evaluate(mean)?, evaluate(variance)?))
    }

    /// For an `aggregate_likelihood`: the resolved likelihood of the term scoring the record's own
    /// reported value, which simulation draws that value from.
    pub fn aggregate_value_residual(&self) -> Option<&ResidualError> {
        match self {
            Self::Custom(custom) => custom.aggregate.as_ref()?.value_residual.as_deref(),
            _ => None,
        }
    }

    /// Computes the derivative of the expected observation w.r.t. prediction: d(E[Y])/d(pred).
    pub fn expected_observation_derivative(
        &self,
        prediction: f64,
        lag: Option<ObservedLag>,
    ) -> f64 {
        match self {
            Self::Additive { .. }
            | Self::Proportional { .. }
            | Self::Combined { .. }
            | Self::Power { .. }
            | Self::CombinedSd { .. }
            | Self::LogNormal { .. } => 1.0,
            Self::Custom(custom) => custom.expected_observation_derivative(prediction, lag),
        }
    }

    pub fn variance(&self, prediction: f64, lag: Option<ObservedLag>) -> f64 {
        match self {
            Self::Additive { sigma_add } => sigma_add.powi(2),
            Self::Proportional { sigma_prop } => (sigma_prop * prediction).powi(2).max(1e-24),
            Self::Combined {
                sigma_add,
                sigma_prop,
            } => sigma_add.powi(2) + (sigma_prop * prediction).powi(2),
            Self::Power { sigma_prop, power } => (sigma_prop * prediction.abs().powf(*power))
                .powi(2)
                .max(1e-24),
            Self::CombinedSd {
                sigma_add,
                sigma_prop,
            } => (sigma_add + sigma_prop * prediction.abs()).powi(2),
            Self::LogNormal { sigma_log } => sigma_log.powi(2),
            Self::Custom(custom) => match custom.family {
                LikelihoodFamily::BernoulliLogit => {
                    let p = custom.expected_observation(prediction, lag);
                    (p * (1.0 - p)).max(1e-12)
                }
                LikelihoodFamily::ExponentialTte => (1.0 / prediction.powi(2)).max(1e-12),
                // A latent chain has no per-record variance; NaN, never the unit fallback below.
                LikelihoodFamily::HiddenMarkovLikelihood => f64::NAN,
                _ => {
                    let fw = self.fisher_weight(prediction, lag);
                    if fw > 1e-24 {
                        1.0 / fw
                    } else {
                        1.0
                    }
                }
            },
        }
    }

    /// Fisher (expected) weight of a single continuous observation at `prediction`: the
    /// curvature a Gauss-Newton/Fisher-scoring step uses in place of the observed second
    /// derivative of the negative log-likelihood. For the heteroscedastic error models
    /// (`Proportional`/`Combined`) this includes the expected second-order term from the
    /// prediction-dependent variance itself, not just the leading `1/variance` term, so it
    /// matches the true expected information rather than a Gauss-Newton approximation that
    /// drops it.
    /// [`Self::fisher_weight`] for a record whose data the weight may depend on (issue #206): an
    /// aggregate record's weight reads its own sample size, so it cannot be computed from the
    /// prediction alone the way every per-observation family's can.
    pub fn fisher_weight_for_record(&self, prediction: f64, record: &LikelihoodRecord<'_>) -> f64 {
        self.fisher_weight_inner(prediction, record)
    }

    pub fn fisher_weight(&self, prediction: f64, lag: Option<ObservedLag>) -> f64 {
        self.fisher_weight_inner(
            prediction,
            &LikelihoodRecord::new(None, CensoringLimits::NONE).with_lag(lag),
        )
    }

    fn fisher_weight_inner(&self, prediction: f64, record: &LikelihoodRecord<'_>) -> f64 {
        let lag = record.lag;
        match self {
            Self::LogNormal { sigma_log } => 1.0 / (sigma_log * prediction.max(1e-12)).powi(2),
            Self::Additive { .. } => 1.0 / self.variance(prediction, lag),
            Self::Proportional { sigma_prop } => {
                let variance = self.variance(prediction, lag).max(1e-24);
                let derivative = 2.0 * sigma_prop.powi(2) * prediction;
                1.0 / variance + 0.5 * (derivative / variance).powi(2)
            }
            Self::Combined { sigma_prop, .. } => {
                let variance = self.variance(prediction, lag).max(1e-24);
                let derivative = 2.0 * sigma_prop.powi(2) * prediction;
                1.0 / variance + 0.5 * (derivative / variance).powi(2)
            }
            Self::Power { sigma_prop, power } => {
                let variance = self.variance(prediction, lag).max(1e-24);
                let derivative = 2.0
                    * power
                    * sigma_prop.powi(2)
                    * prediction.abs().powf(2.0 * power - 1.0)
                    * prediction.signum();
                1.0 / variance + 0.5 * (derivative / variance).powi(2)
            }
            Self::CombinedSd {
                sigma_add,
                sigma_prop,
            } => {
                let variance = self.variance(prediction, lag).max(1e-24);
                let sigma = sigma_add + sigma_prop * prediction.abs();
                let derivative = 2.0 * sigma * sigma_prop * prediction.signum();
                1.0 / variance + 0.5 * (derivative / variance).powi(2)
            }
            Self::Custom(custom)
                if custom.family == LikelihoodFamily::MixedLikelihood
                    || (custom.family == LikelihoodFamily::ObservedLagLikelihood
                        && custom.fisher_weight.is_none()) =>
            {
                distributions::mixed::expected_score_squared(custom, prediction, lag)
                    .unwrap_or(f64::NAN)
            }
            // A latent chain has no per-record weight: NaN is an unmistakable signal to any path
            // that asks for one, never the legacy unit weight a plain `custom` falls back to.
            Self::Custom(custom) if custom.family == LikelihoodFamily::HiddenMarkovLikelihood => {
                f64::NAN
            }
            Self::Custom(custom) => {
                if let Some(fw_expr) = &custom.fisher_weight {
                    let mut params = BTreeMap::new();
                    for (id, val) in custom.parameter_ids.iter().zip(&custom.parameter_values) {
                        params.insert(id.clone(), *val);
                    }
                    let defs = BTreeMap::new();
                    // The weight sees the record's own data (its summary statistics and lag), but
                    // never its observation or censoring limits: it is an expectation over `Y`,
                    // not an evaluation at the realised one.
                    let weight_record = LikelihoodRecord::new(None, CensoringLimits::NONE)
                        .with_lag(lag)
                        .with_summary(record.summary);
                    evaluate_likelihood_expression_for_record(
                        fw_expr,
                        &defs,
                        &params,
                        prediction,
                        &weight_record,
                    )
                    .unwrap_or(1.0)
                    .max(0.0)
                } else {
                    1.0
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompiledOneCompartment {
    pub id: SemanticId,
    pub administration: AdministrationRoute,
    pub clearance: SemanticId,
    pub volume: SemanticId,
    pub absorption_rate: Option<SemanticId>,
}

/// The compiled form of `StructuralComponent::GenericOde`. `derivatives[i]` is aligned 1:1 with
/// `compartments[i]`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledOdeComponent {
    pub id: SemanticId,
    pub compartments: Vec<SemanticId>,
    pub derivatives: Vec<Expression>,
    pub dose_compartment: SemanticId,
    /// Issue #136: a pre-lowered, indexed evaluation tape for `derivatives`, built once at
    /// compile time by `build_generic_ode_tape` and executed by `ExecutableModelPlan::
    /// ode_tape_forward`/`ode_tape_compartment` — see those functions' doc comments. Not
    /// serialized (this type has no `Serialize`/`JsonSchema` impl); a pure runtime artifact
    /// recomputed from `derivatives` on every model load.
    pub(crate) tape: GenericOdeTape,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompiledPeripheralCompartment {
    pub clearance: SemanticId,
    pub volume: SemanticId,
}

/// The compiled form of `StructuralComponent::MammillaryLinear`. `peripherals.len()` is always
/// 0-3, enforced by `compile()`; a `MammillaryDosing::Depot`'s `depots.len()` is unbounded — see
/// that variant's doc comment for why depots aren't subject to the same Abel-Ruffini bound.
/// `dosing` is carried through unchanged from the grammar — nothing about routing/kinetics is
/// resolved or transformed at compile time for this shape (mirroring how `absorption` was already
/// carried through as a raw `AbsorptionModel` before this type existed).
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledMammillaryLinear {
    pub id: SemanticId,
    pub dosing: MammillaryDosing,
    pub central_clearance: SemanticId,
    pub central_volume: SemanticId,
    pub peripherals: Vec<CompiledPeripheralCompartment>,
    /// Depot `dose_fraction` ids that are event-scoped (issue #99): read from the amounts still in
    /// the compartments at each dose's nominal time, so they are not part of the up-front
    /// individual-value list (`mammillary_component_ids`) and the engine resolves them per dose.
    pub event_scoped_fractions: BTreeSet<SemanticId>,
    /// `Absorption` dosing sources (amount, rate, lag, bioavailability, pathway fractions, ...)
    /// that are event-scoped (issue #99 Part B): read from the pre-dose amounts at each dose's
    /// nominal time and stored in that dose's history entry, so they are not part of the up-front
    /// individual-value list (`mammillary_component_ids`).
    pub event_scoped_absorption: BTreeSet<SemanticId>,
}

/// The compiled component kernel: exactly one structural-component kind, resolved from the
/// grammar's `StructuralComponent`. Matching on this exhaustively is the intended extension point
/// for a future component kind — see `docs/architecture.md`.
#[derive(Debug, Clone, PartialEq)]
pub enum CompiledComponent {
    OneCompartmentLinear(CompiledOneCompartment),
    GenericOde(CompiledOdeComponent),
    MammillaryLinear(CompiledMammillaryLinear),
    OneCompartmentMichaelisMenten(CompiledOneCompartmentMichaelisMenten),
    OneCompartmentZeroOrderElimination(CompiledOneCompartmentZeroOrderElimination),
    TransitAbsorptionLinear(CompiledTransitAbsorptionLinear),
    MatrixExponential(CompiledMatrixExponential),
}

impl CompiledComponent {
    pub fn id(&self) -> &SemanticId {
        match self {
            Self::OneCompartmentLinear(kernel) => &kernel.id,
            Self::GenericOde(kernel) => &kernel.id,
            Self::MammillaryLinear(kernel) => &kernel.id,
            Self::OneCompartmentMichaelisMenten(kernel) => &kernel.id,
            Self::OneCompartmentZeroOrderElimination(kernel) => &kernel.id,
            Self::TransitAbsorptionLinear(kernel) => &kernel.id,
            Self::MatrixExponential(kernel) => &kernel.id,
        }
    }
}

/// One resolved `initial_state` entry (issue #105): `index` is the compartment's position in
/// `CompiledComponent::compartment_names`, which is the single authority on compartment naming
/// and order for every kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledInitialValue {
    pub compartment: String,
    pub index: usize,
    pub source: InitialValueSource,
}

impl CompiledComponent {
    /// Every amount an event-scoped parameter may read (issue #99): the addressable compartments
    /// of [`Self::compartment_names`], then, for the absorption-history kernels, their absorption
    /// stages and the derived `unabsorbed` aggregate. Readable is not resettable: `initial_state`
    /// and `reset` still use [`Self::compartment_names`] alone. Must equal
    /// `StructuralComponent::declared_state_read_names`; a test pins that.
    pub fn state_read_names(&self) -> Vec<String> {
        let mut names = self.compartment_names();
        match self {
            Self::MammillaryLinear(kernel) => {
                if let MammillaryDosing::Absorption { model } = &kernel.dosing {
                    names.extend(model.stage_names());
                }
            }
            Self::TransitAbsorptionLinear(kernel) => {
                let CompiledAbsorptionModel::Transit { n, .. } = &kernel.absorption;
                names.extend(match n {
                    CompiledTransitShape::Fixed(v) => transit_stage_names(&TransitShape::Fixed(*v)),
                    CompiledTransitShape::Parameter(_) => Vec::new(),
                });
                names.push("unabsorbed".into());
            }
            _ => {}
        }
        names
    }

    /// The addressable state compartments of this kernel, in a fixed order (issue #105).
    /// `generic_ode` and `matrix_exponential` use their declared compartment ids. The analytical
    /// kernels use fixed names: `central`; `peripheral_1..N` (in declared order); and, for a
    /// `one_compartment_linear` extravascular component, `depot`, or, for a `mammillary_linear`
    /// component with `Depot` dosing, `depot_1..M` (in declared order). Absorption-model stages
    /// (`transit_absorption_linear`, `mammillary_linear` with `Absorption` dosing) are dose-history
    /// state, not addressable compartments.
    pub fn compartment_names(&self) -> Vec<String> {
        match self {
            Self::OneCompartmentLinear(kernel) => {
                let mut names = vec!["central".to_string()];
                if kernel.absorption_rate.is_some() {
                    names.push("depot".to_string());
                }
                names
            }
            Self::GenericOde(kernel) => kernel.compartments.iter().map(|c| c.0.clone()).collect(),
            Self::MammillaryLinear(kernel) => {
                let mut names = vec!["central".to_string()];
                names.extend((1..=kernel.peripherals.len()).map(|i| format!("peripheral_{i}")));
                if let MammillaryDosing::Depot { depots } = &kernel.dosing {
                    names.extend((1..=depots.len()).map(|i| format!("depot_{i}")));
                }
                names
            }
            Self::OneCompartmentMichaelisMenten(_)
            | Self::OneCompartmentZeroOrderElimination(_) => vec!["central".to_string()],
            Self::TransitAbsorptionLinear(kernel) => {
                let mut names = vec!["central".to_string()];
                names.extend((1..=kernel.peripherals.len()).map(|i| format!("peripheral_{i}")));
                names
            }
            Self::MatrixExponential(kernel) => {
                kernel.compartments.iter().map(|c| c.0.clone()).collect()
            }
        }
    }
}

/// The kernels whose event loops resolve model-level `dose_values` (issue #99). Every other
/// kernel rejects a declared block explicitly rather than ignoring it.
pub fn dose_values_supported(kernel: &CompiledComponent) -> bool {
    matches!(
        kernel,
        CompiledComponent::OneCompartmentLinear(_)
            | CompiledComponent::TransitAbsorptionLinear(_)
            | CompiledComponent::MammillaryLinear(_)
            | CompiledComponent::OneCompartmentMichaelisMenten(_)
            | CompiledComponent::OneCompartmentZeroOrderElimination(_)
            | CompiledComponent::MatrixExponential(_)
            | CompiledComponent::GenericOde(_)
    )
}

/// A human-readable kernel kind name for error messages (issue #52 Stage 2's occasion-execution
/// kernel-capability rejection names the actual kernel, rather than restating a fixed list).
fn kernel_kind_name(kernel: &CompiledComponent) -> &'static str {
    match kernel {
        CompiledComponent::OneCompartmentLinear(_) => "one_compartment_linear",
        CompiledComponent::GenericOde(_) => "generic_ode",
        CompiledComponent::MammillaryLinear(_) => "mammillary_linear",
        CompiledComponent::OneCompartmentMichaelisMenten(_) => "one_compartment_michaelis_menten",
        CompiledComponent::OneCompartmentZeroOrderElimination(_) => {
            "one_compartment_zero_order_elimination"
        }
        CompiledComponent::TransitAbsorptionLinear(_) => "transit_absorption_linear",
        CompiledComponent::MatrixExponential(_) => "matrix_exponential",
    }
}

/// The compiled form of `StructuralComponent::TransitAbsorptionLinear`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledTransitAbsorptionLinear {
    pub id: SemanticId,
    pub central_clearance: SemanticId,
    pub central_volume: SemanticId,
    pub peripherals: Vec<CompiledPeripheralCompartment>,
    pub absorption: CompiledAbsorptionModel,
    /// The event-scoped parameter that supplies each dose's bioavailability (issue #99 Part B).
    /// The compiled `absorption`'s own `bioavailability` is then `None`, so no up-front
    /// individual-value evaluation reads it; the engine resolves it per dose instead.
    pub event_scoped_bioavailability: Option<SemanticId>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CompiledAbsorptionModel {
    Transit {
        rate: SemanticId,
        n: CompiledTransitShape,
        bioavailability: Option<SemanticId>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum CompiledTransitShape {
    Fixed(f64),
    Parameter(SemanticId),
}

/// Individual parameter values and forward derivatives for a `TransitAbsorptionLinear` component.
#[derive(Debug, Clone, PartialEq)]
pub struct TransitAbsorptionValues<T> {
    pub central_clearance: T,
    pub central_volume: T,
    pub peripherals: Vec<(T, T)>,
    pub transit_rate: T,
    pub transit_shape: T,
    pub bioavailability: Option<T>,
}

/// The compiled form of `StructuralComponent::OneCompartmentMichaelisMenten`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledOneCompartmentMichaelisMenten {
    pub id: SemanticId,
    pub vmax: SemanticId,
    pub km: SemanticId,
    pub volume: SemanticId,
}

/// The compiled form of `StructuralComponent::OneCompartmentZeroOrderElimination`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledOneCompartmentZeroOrderElimination {
    pub id: SemanticId,
    pub k0: SemanticId,
    pub volume: SemanticId,
}

/// The compiled form of `StructuralComponent::MatrixExponential`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledMatrixExponential {
    pub id: SemanticId,
    pub compartments: Vec<SemanticId>,
    pub transfers: Vec<CompiledLinearTransfer>,
    pub eliminations: Vec<CompiledLinearElimination>,
    pub dose_compartment: SemanticId,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompiledLinearTransfer {
    pub from: SemanticId,
    pub to: SemanticId,
    pub from_index: usize,
    pub to_index: usize,
    pub rate: SemanticId,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompiledLinearElimination {
    pub compartment: SemanticId,
    pub compartment_index: usize,
    pub rate: SemanticId,
}

/// Evaluated transfer rates and elimination rates for a `MatrixExponential` component.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixExponentialValues<T> {
    pub transfers: Vec<(usize, usize, T)>,
    pub eliminations: Vec<(usize, T)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IndividualValues {
    pub clearance: f64,
    pub volume: f64,
    pub absorption_rate: Option<f64>,
}

/// One compiled individual parameter together with exact forward derivatives in the
/// executable plan's declared coordinate orders. Fixed-effect derivatives are with respect
/// to `fixed_log_coordinates()`; random-effect derivatives are with respect to `eta_ids`.
#[derive(Debug, Clone, PartialEq)]
pub struct DifferentiatedValue {
    pub value: f64,
    pub fixed_log_derivatives: Vec<f64>,
    pub eta_derivatives: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DifferentiatedIndividualValues {
    pub clearance: DifferentiatedValue,
    pub volume: DifferentiatedValue,
    pub absorption_rate: Option<DifferentiatedValue>,
}

/// One compiled individual parameter together with its exact eta-gradient and eta-Hessian
/// (`eta_ids` order). Unlike `DifferentiatedValue`, fixed effects are treated as constants here
/// (zero gradient/Hessian contribution) — this is scoped to the conditional-mode objective's
/// eta-only second-order closure; see `ExecutableModelPlan::second_order_individual_values`.
#[derive(Debug, Clone, PartialEq)]
pub struct SecondOrderIndividualValue {
    pub value: f64,
    pub eta_gradient: Vec<f64>,
    pub eta_hessian: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SecondOrderIndividualValues {
    pub clearance: SecondOrderIndividualValue,
    pub volume: SecondOrderIndividualValue,
    pub absorption_rate: Option<SecondOrderIndividualValue>,
}

/// One compiled individual parameter together with its exact gradient and Hessian in the *joint*
/// `[fixed_log; eta]` coordinate (`fixed_parameter_ids` order, then `eta_ids` order — the same
/// convention `DifferentiatedValue`'s split uses) — the population-level (issue #25) extension of
/// `SecondOrderIndividualValue`, which treats fixed effects as constants.
#[derive(Debug, Clone, PartialEq)]
pub struct JointSecondOrderIndividualValue {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointSecondOrderIndividualValues {
    pub clearance: JointSecondOrderIndividualValue,
    pub volume: JointSecondOrderIndividualValue,
    pub absorption_rate: Option<JointSecondOrderIndividualValue>,
}

/// How a joint `[fixed_log; eta]` `HigherOrderDual` carrier is seeded.
///
/// `policy` picks which `d3`/`d4` slots are retained. `fixed_direction`, when present, has one
/// entry per estimated fixed effect. It appends one trailing, eta-typed coordinate `t` (the
/// carrier becomes `[fixed_log; eta; t]`), and fixed effect `j` is seeded as
/// `x_j(theta_j + t * fixed_direction[j])`. Every derivative along `t` is therefore the contraction
/// of the ordinary jet with the direction. This is the forward-mode direction column the exact
/// Laplace Hessian-vector product needs (issue #129 research question 3). Eta coordinates never
/// carry a `t` component.
///
/// `max_order` must match `policy`'s own contract: in particular `GradingPolicy::Gradient` is
/// only ever valid at `max_order <= 3` (its own doc comment: "the gradient path never builds a
/// `Tensor4` at all"), since its `d4` grading is unconditionally dense — building a *real*
/// (non-zero-dimensional) `d4` under that policy would silently mix a dense `d4` with a
/// degree-capped `d3`, breaking the down-set invariant `multiply_owned`/`compose_scalar_owned`
/// rely on. Defaults to 4 (the historical implicit max order every `joint_higher_order_*`
/// evaluator built at, truncated by the caller afterward when 3 was wanted) so existing callers
/// using `JointJetSeeding::default()` are unaffected.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointJetSeeding<'a> {
    pub policy: GradingPolicy,
    pub fixed_direction: Option<&'a [f64]>,
    pub max_order: u8,
}

impl Default for JointJetSeeding<'_> {
    fn default() -> Self {
        Self {
            policy: GradingPolicy::Dense,
            fixed_direction: None,
            max_order: 4,
        }
    }
}

/// One compiled individual parameter's full `HigherOrderDual` (value plus gradient/Hessian/third-
/// /fourth-order tensors) in the same joint `[fixed_log; eta]` coordinate as
/// `JointSecondOrderIndividualValue` — the issue #27 extension of that type to third and fourth
/// order, needed for the Laplace log-determinant term's exact `theta`-sensitivity.
#[derive(Debug, Clone, PartialEq)]
pub struct JointHigherOrderIndividualValues {
    pub clearance: HigherOrderDual,
    pub volume: HigherOrderDual,
    pub absorption_rate: Option<HigherOrderDual>,
}

/// The compiled occasion-level random-effect block (issue #52 Stage 2): kappa ids, the Π
/// covariance, and the resolved occasion rule — the occasion-level sibling of `eta_ids`/`omega`
/// on `ExecutableModelPlan`. `None` on the plan for every model without an occasion-level block,
/// including every pre-v1alpha5 fixture, so `eta_ids`/`omega`-only code paths are unaffected.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledOccasionBlock {
    pub kappa_ids: Vec<SemanticId>,
    pub pi: Vec<Vec<f64>>,
    pub rule: OccasionRule,
}

/// A compiled "same" covariance replication (issues #98/#186): index positions into the owning
/// `ExecutableModelPlan.eta_ids`/`omega` of one free source sub-block and one replica sub-block
/// that mirrors it exactly. A `CovarianceReplicationGroup` with k replicas produces k
/// `CompiledCovarianceReplica` entries sharing the same `source_indices`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledCovarianceReplica {
    pub source_indices: Vec<usize>,
    pub replica_indices: Vec<usize>,
}

/// A compiled lumped-eta IOV declaration (issue #183): `eta_indices` are index positions into
/// the owning `ExecutableModelPlan.eta_ids`/`omega`, resolved once here so the engine never
/// re-resolves `SemanticId`s per subject. `eta_indices[g]` is occasion group `g`'s eta.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledIovLumped {
    pub id: SemanticId,
    pub parameter: SemanticId,
    pub rule: OccasionRule,
    pub max_groups: usize,
    pub eta_indices: Vec<usize>,
}

/// Which random-effect block a `CompiledRandomEffectTransform` targets (issues #110/#191).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RandomEffectTransformLevel {
    /// A subject-level eta: `effect_index` indexes `ExecutableModelPlan::eta_ids`.
    Subject,
    /// An occasion-level kappa: `effect_index` indexes `CompiledOccasionBlock::kappa_ids`.
    Occasion,
}

/// A resolved `RandomEffectTransformDeclaration` (issue #110): `effect_index` is this
/// declaration's position in the targeted block's ids — the subject-level block's
/// `eta_ids`/`omega` for `RandomEffectTransformLevel::Subject`, the occasion block's
/// `kappa_ids`/`pi` for `RandomEffectTransformLevel::Occasion` (issue #191). Not consulted
/// by any evaluator — the AST substitution performed by `compile()` already bakes the
/// transform's semantics into `individual_parameter_definitions`/the compiled ODE tape, so every
/// existing Laplace/Omega/Fisher-information consumer needs zero changes. This exists purely for
/// introspection (`mantra inspect-model`) and diagnostics cross-referencing, exactly like
/// `CompiledIovLumped`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledRandomEffectTransform {
    pub id: SemanticId,
    pub effect: SemanticId,
    pub level: RandomEffectTransformLevel,
    pub effect_index: usize,
    pub transform: RandomEffectTransform,
}

/// One endpoint resolved against the compiled component (issue #46).
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledEndpoint {
    pub id: SemanticId,
    /// Observed compartment index for a `compartment` prediction; `None` for the analytical
    /// kernels' `central_concentration` readout.
    pub compartment_index: Option<usize>,
    pub residual: ResidualError,
    /// This endpoint's slice of `ExecutableModelPlan::residual_parameter_ids()`; endpoints own
    /// disjoint residual parameters, laid out in declared endpoint order.
    pub residual_range: std::ops::Range<usize>,
    /// True when this endpoint's likelihood reads the `lag`, `has_lag` or `dt` leaf (issue #82,
    /// stage 6). Only then does execution derive each record's [`ObservedLag`]; every other model
    /// is scored and reported exactly as before.
    pub reads_observed_lag: bool,
    /// The declared summary-statistic ids this endpoint's likelihood reads through a `summary` or
    /// `has_summary` leaf (issue #206). Empty for every model without them, and only a non-empty
    /// set makes execution attach `Prediction::summary`, so every other report is unchanged.
    pub summary_statistic_ids: BTreeSet<SemanticId>,
}
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutableModelPlan {
    pub model: ScientificModel,
    pub kernel: CompiledComponent,
    pub eta_ids: Vec<SemanticId>,
    pub omega: Vec<Vec<f64>>,
    /// "same" covariance replication for the subject-level Omega block (issues #98/#186). Empty
    /// for every model without it, including every pre-existing fixture — a provable bitwise
    /// no-op for every consumer that hasn't been updated, exactly like `chart_scale: None` below.
    /// Consumers that build the Omega log-Cholesky chart (coordinate <-> `omega` round-trip, and
    /// anything differentiating `omega` with respect to that chart) MUST use
    /// `omega_free_indices`/`omega_free_dimension`/`free_omega_matrix`/`omega_coordinate_dimension`/
    /// `expand_omega_like` below instead of `eta_dimension()`/the raw `omega` matrix directly, or a
    /// replicated model's tied coordinates will silently stay free.
    pub omega_replicas: Vec<CompiledCovarianceReplica>,
    /// Lumped-eta IOV declarations (issue #183): empty for every model without them, including
    /// every pre-existing fixture. Execution that masks/re-evaluates per occasion segment (see
    /// `mantra_engine::iov_lumped`) must check this; every other consumer treats the tagged etas
    /// as ordinary Omega/eta, which they structurally still are.
    pub iov_lumped: Vec<CompiledIovLumped>,
    /// Resolved `random_effect_transforms` declarations (issue #110). Purely presentational —
    /// see `CompiledRandomEffectTransform`'s own doc comment for why no evaluator needs to
    /// consult it.
    pub random_effect_transforms: Vec<CompiledRandomEffectTransform>,
    /// The occasion-level random-effect block, when the model declares one (issue #52 Stage 2).
    /// Execution (kernels, Laplace, information, fit) that does not yet understand occasions must
    /// check this and reject explicitly rather than silently ignoring it — see
    /// `mantra_engine::occasion_execution` for the kernels that do understand it.
    pub occasion_block: Option<CompiledOccasionBlock>,
    /// Declared initial compartment amounts (issue #105), resolved against
    /// `kernel.compartment_names()` and sorted by compartment index. Empty for every model
    /// without an `initial_state` declaration — a provable no-op for every consumer, since an
    /// undeclared compartment starts at exactly zero. A reset event re-evaluates these values.
    pub initial_state: Vec<CompiledInitialValue>,
    /// Compiled endpoints in declared order (issue #46). Every observation record names one of
    /// these; the likelihood factorizes as a sum over records of that record's own endpoint
    /// error model, so endpoints are conditionally independent given the random effects.
    pub endpoints: Vec<CompiledEndpoint>,
    pub fixed_parameter_ids: Vec<SemanticId>,
    /// Issue #146 round 2: an optional diagonal affine chart-scale vector over
    /// `[fixed_log; residual_log]` (length `fixed_parameter_ids.len() +
    /// residual_parameter_ids().len()`, fixed positions first matching
    /// `fixed_parameter_ids` order, then residual positions matching
    /// `residual_parameter_ids()` order). For a diagonal affine reparametrization
    /// `theta_c = theta_c0 + scale_c * theta_tilde_c`, an order-`n` coordinate
    /// derivative in `theta_tilde_c` is exactly `scale_c^n` times the unscaled
    /// one, so every reader of this field applies a pure `scale.powi(n)`
    /// multiply — zero new chain-rule derivation. `None` (set by every
    /// `compile()` call) is a provable bitwise no-op: `1.0_f64.powi(n) == 1.0`
    /// exactly, so omitting a scale reproduces today's derivatives bit-for-bit.
    ///
    /// **Wiring scope is deliberately partial (see issue #146 round 2).** Only
    /// two seeding sites honor this field: `mantra_engine::ode::
    /// seed_joint_higher_order_through` (fixed-effect higher-order seeding for
    /// `GenericOde`) and `mantra_engine::seed_residual_log_positive_through`
    /// (residual higher-order seeding). It is **not** honored by: the five
    /// analytical component kinds' own higher-order seeding
    /// (`joint_higher_order_individual_values` and siblings in this crate),
    /// second-order seeding (`seed_joint_second_order`), or first-order/
    /// value-only seeding. `with_chart_scale` below rejects non-`GenericOde`
    /// kernels for exactly this reason — do not remove that check without
    /// wiring the other sites.
    pub chart_scale: Option<Vec<f64>>,
    /// Issue #136 decision-gate profiling found every evaluation entry point
    /// (`individual_values` and its five analytical-kernel siblings,
    /// `ode_derivative_forward`, `matrix_exponential_values_forward`) independently rebuilding
    /// this exact `id -> expression` map from `model.individual_parameters` on every single call
    /// — a real, measurable fraction of `generic_ode` wall time at Tier 6
    /// (`validation/generic_ode_tape_evaluator/README.md`), since diffsol invokes a `generic_ode`
    /// RHS/Jacobian/JVP closure many times per step. `model.individual_parameters` never changes
    /// after `compile()`, so this is computed once here and reused by every call site instead.
    /// Owned `Expression` clones (not `&Expression`, which would make this field
    /// self-referential into `model`) — cheap, since this only happens once per `compile()`.
    pub individual_parameter_definitions: BTreeMap<SemanticId, Expression>,
    /// Individual parameters whose expression reads `State`, directly or through another
    /// individual parameter (issue #99). They have no value until an event supplies the current
    /// compartment amounts, so every up-front evaluation sweep skips them and only
    /// `ExecutableModelPlan::evaluate_event_scoped` produces their values. Empty for every model
    /// without one — a provable no-op for every consumer.
    pub event_scoped_parameters: BTreeSet<SemanticId>,
    /// Structural parameter ids held at their declared value during estimation (issue #199).
    /// Always a subset of `fixed_parameter_ids`. Empty for every plan `compile()` produces — set
    /// only by `with_held_parameters`, itself a provable no-op for every existing consumer that
    /// keeps using `fixed_parameter_ids`/`fixed_coordinates` directly. Consumers assembling the
    /// *fitting* coordinate vector must use `free_fixed_parameter_ids` instead once this is
    /// nonempty.
    pub held_fixed_parameter_ids: BTreeSet<SemanticId>,
    /// Residual parameter ids held at their declared value during estimation (issue #199). Same
    /// no-op-when-empty precedent as `held_fixed_parameter_ids`; see `free_residual_parameter_ids`.
    pub held_residual_parameter_ids: BTreeSet<SemanticId>,
    /// Subject-level (Omega) random-effect groups held at their declared covariance during
    /// estimation (issue #199): whole blocks or diagonal sub-blocks, index positions into
    /// `eta_ids`/`omega`, each tagged zero (the deterministic boundary case) or nonzero. Set only
    /// by `with_held_parameters`; empty is a provable no-op for `omega_free_indices`/
    /// `expand_omega_like`, which fall back to their `omega_replicas`-only behavior. Disjoint from
    /// every `omega_replicas` entry's `replica_indices` (`with_held_parameters` enforces this) —
    /// holding and `same`-tying are mutually exclusive for one effect.
    pub omega_held: Vec<held::CompiledHeldGroup>,
    /// Occasion-level (Pi) random-effect groups held at their declared covariance during
    /// estimation (issue #199). Same shape and no-op-when-empty precedent as `omega_held`; `same`
    /// does not reach occasion-level blocks at all, so there is no replica case to be disjoint
    /// from here.
    pub pi_held: Vec<held::CompiledHeldGroup>,
    /// A subject's resolved declared covariate values (issue #60, Stage 1), keyed by covariate id.
    /// Empty for every plan `compile()` produces — a provable no-op for every consumer, since
    /// nothing reads a `covariate` leaf unless the model declares one, and unresolved lookups are
    /// an explicit error (never a silent default) — set only by `with_covariates`, once per
    /// subject, exactly like `eta` is supplied once per subject to `individual_values` and its
    /// siblings. Every "individual values" entry point's own `fixed`-map assembly from
    /// `model.parameters` chains this in, because `Expression::Covariate` resolves through the
    /// same runtime map as `Expression::Fixed` (see its doc comment) — so a covariate id must
    /// never collide with a declared `PopulationParameter` id; `with_covariates` rejects that
    /// explicitly rather than letting one silently shadow the other.
    pub resolved_covariates: BTreeMap<SemanticId, f64>,
}

/// A `SecondOrderDual` seeded as coordinate `index` of a `dimension`-wide space: `value` at that
/// value, the standard basis vector for the gradient, zero Hessian — shared by
/// `second_order_individual_values` and its occasion-aware sibling
/// `second_order_individual_values_with_kappa` so both build the identical seeded-coordinate
/// shape regardless of whether `index` names an eta or a kappa slot.
fn seeded_second_order_dual(value: f64, index: usize, dimension: usize) -> SecondOrderDual {
    let mut gradient = vec![0.0; dimension];
    gradient[index] = 1.0;
    SecondOrderDual {
        value,
        gradient,
        hessian: vec![vec![0.0; dimension]; dimension],
    }
}

impl ExecutableModelPlan {
    pub fn endpoint_count(&self) -> usize {
        self.endpoints.len()
    }

    /// The first endpoint's error model. Meaningful as "the" error model only for a plan with a
    /// single endpoint; every production consumer selects a record's error model with
    /// `endpoint_residual(prediction.endpoint)` instead (issue #46).
    pub fn primary_residual(&self) -> &ResidualError {
        &self.endpoints[0].residual
    }

    pub fn endpoint_residual(&self, endpoint: usize) -> &ResidualError {
        &self.endpoints[endpoint].residual
    }

    /// Resolves an observation record's endpoint id. An omitted id is legal only when the plan
    /// declares exactly one endpoint; an unknown id is always an error.
    pub fn endpoint_index(&self, id: Option<&SemanticId>) -> Result<usize> {
        match id {
            Some(id) => self
                .endpoints
                .iter()
                .position(|endpoint| endpoint.id == *id)
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "observation record names endpoint {}, which the model does not declare",
                        id.0
                    ))
                }),
            None if self.endpoints.len() == 1 => Ok(0),
            None => Err(MantraError::Validation(format!(
                "observation record omits its endpoint but the model declares {} endpoints",
                self.endpoints.len()
            ))),
        }
    }

    pub fn eta_dimension(&self) -> usize {
        self.eta_ids.len()
    }

    /// Every index named by any `omega_held` group (issue #199), regardless of `zero`. Held
    /// indices are excluded from the fitting chart exactly like replicas, but unlike replicas
    /// `expand_omega_like` copies their cell verbatim from `self.omega` rather than from another
    /// index's chart-derived value.
    ///
    /// **Deliberately not derived from `self.omega`'s current diagonal.** `self.omega` is
    /// replaced wholesale on every fitting trial iterate (`with_omega`), so a coordinate that is
    /// merely *numerically* zero at some intermediate trial point — a legitimate, ordinary
    /// occurrence during optimization, not a declared boundary condition — must never be
    /// silently reclassified as deterministic mid-fit. `omega_held` is set once, by
    /// `with_held_parameters`, from `resolve_held_parameters`'s reading of the *original*,
    /// user-authored covariance; that is the only source of truth for which indices are held.
    fn omega_held_indices(&self) -> BTreeSet<usize> {
        self.omega_held
            .iter()
            .flat_map(|group| group.indices.iter().copied())
            .collect()
    }

    /// Indices into `eta_ids`/`omega` that are neither any `omega_replicas` entry's target nor
    /// any `omega_held` entry's target — the log-Cholesky chart treats exactly these as
    /// free/independently fit (issues #98/#186/#199).
    pub fn omega_free_indices(&self) -> Vec<usize> {
        let replicated: BTreeSet<usize> = self
            .omega_replicas
            .iter()
            .flat_map(|replica| replica.replica_indices.iter().copied())
            .collect();
        let held = self.omega_held_indices();
        (0..self.eta_dimension())
            .filter(|index| !replicated.contains(index) && !held.contains(index))
            .collect()
    }

    /// The number of free Omega log-Cholesky coordinates' underlying dimension — equals
    /// `eta_dimension()` exactly when `omega_replicas` and `omega_held` are both empty (issues
    /// #98/#186/#199).
    pub fn omega_free_dimension(&self) -> usize {
        self.omega_free_indices().len()
    }

    /// The reduced principal submatrix of `omega` restricted to `omega_free_indices()` — the
    /// matrix the Omega log-Cholesky chart is actually built on (issues #98/#186/#199).
    pub fn free_omega_matrix(&self) -> Vec<Vec<f64>> {
        let indices = self.omega_free_indices();
        indices
            .iter()
            .map(|&i| indices.iter().map(|&j| self.omega[i][j]).collect())
            .collect()
    }

    /// The number of free Omega log-Cholesky coordinates: `omega_free_dimension() *
    /// (omega_free_dimension()+1) / 2`. Exactly equals `eta_dimension()*(eta_dimension()+1)/2`
    /// when `omega_replicas` and `omega_held` are both empty — every consumer that switches to
    /// this method is a provable no-op on every model without replication/holding (issues
    /// #98/#186/#199).
    pub fn omega_coordinate_dimension(&self) -> usize {
        let n = self.omega_free_dimension();
        n * (n + 1) / 2
    }

    /// Scatters a `omega_free_dimension()`-square matrix of **natural values** back to the full
    /// `eta_dimension()`-square shape (issues #98/#186/#199): a cell touching a held index is
    /// copied verbatim from the model's own declared `omega` (never differentiated — there is no
    /// fitting coordinate for it); otherwise, both free copied through unchanged; otherwise, a
    /// cell touching a replica target is nonzero only when both indices belong to the same
    /// replica sub-block (mirroring source's own cell at the matching relative position); every
    /// remaining cross-block cell is exactly `0.0`.
    ///
    /// **Values only** — use [`Self::expand_omega_derivative_like`] to expand a *derivative*
    /// slice (a Jacobian column or Hessian slice with respect to a free fitting coordinate)
    /// instead. The two rules genuinely differ at a held cell: a replica cell's derivative w.r.t.
    /// its source's own chart coordinate is nonzero (it moves exactly as its source does, so
    /// copying the value-rule's cell commutes with differentiation there), but a *held* cell is a
    /// constant independent of every free coordinate — its derivative is always exactly `0.0`,
    /// never its raw declared value. An earlier version of this function used the value rule
    /// unconditionally for both cases; every derivative call site has been moved to the dedicated
    /// method below.
    pub fn expand_omega_like(&self, free: &[Vec<f64>]) -> Vec<Vec<f64>> {
        self.expand_omega_like_with(free, |i, j| self.omega[i][j])
    }

    /// Scatters a `omega_free_dimension()`-square **derivative** slice (one Jacobian column or
    /// Hessian slice, with respect to a single free fitting coordinate) back to the full
    /// `eta_dimension()`-square shape (issue #199): a held cell's derivative is always exactly
    /// `0.0` (it is a constant, independent of every free coordinate); a replica cell's derivative
    /// is a copy of its source's own cell at the matching relative position, exactly as
    /// [`Self::expand_omega_like`] copies its *value* (differentiation commutes with the replica
    /// map, since a replica cell is genuinely defined as equal to its source's); every other rule
    /// is identical to `expand_omega_like`'s. See that method's doc comment for why the held rule
    /// must differ between the two.
    pub fn expand_omega_derivative_like(&self, free: &[Vec<f64>]) -> Vec<Vec<f64>> {
        self.expand_omega_like_with(free, |_, _| 0.0)
    }

    fn expand_omega_like_with(
        &self,
        free: &[Vec<f64>],
        held_cell: impl Fn(usize, usize) -> f64,
    ) -> Vec<Vec<f64>> {
        let n = self.eta_dimension();
        let free_indices = self.omega_free_indices();
        let held = self.omega_held_indices();
        // free_position[i] = position of eta index i within `free_indices`, when i is free.
        let mut free_position = vec![None; n];
        for (position, &index) in free_indices.iter().enumerate() {
            free_position[index] = Some(position);
        }
        let mut expanded = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                expanded[i][j] = if held.contains(&i) || held.contains(&j) {
                    held_cell(i, j)
                } else {
                    match (free_position[i], free_position[j]) {
                        (Some(pi), Some(pj)) => free[pi][pj],
                        _ => {
                            // At least one of i, j is a replica target. Non-zero only when both i
                            // and j belong to the same replica sub-block (mirroring source's own
                            // cell at the matching relative position); every cross-block cell is
                            // exactly zero.
                            self.omega_replicas
                                .iter()
                                .find_map(|replica| {
                                    let oi = replica.replica_indices.iter().position(|&x| x == i);
                                    let oj = replica.replica_indices.iter().position(|&x| x == j);
                                    match (oi, oj) {
                                        (Some(oi), Some(oj)) => {
                                            let si = free_position[replica.source_indices[oi]]
                                                .expect("source index must be free");
                                            let sj = free_position[replica.source_indices[oj]]
                                                .expect("source index must be free");
                                            Some(free[si][sj])
                                        }
                                        _ => None,
                                    }
                                })
                                .unwrap_or(0.0)
                        }
                    }
                };
            }
        }
        expanded
    }

    /// The number of occasion-level random effects `r` per occasion group; `0` when the model has
    /// no occasion-level block (issue #52 Stage 2).
    pub fn kappa_dimension(&self) -> usize {
        self.occasion_block
            .as_ref()
            .map_or(0, |occasion_block| occasion_block.kappa_ids.len())
    }

    /// Every index named by any `pi_held` group (issue #199) — the occasion-level analogue of
    /// `omega_held_indices`, same "never derived from the current matrix's numeric content"
    /// discipline (see that doc comment). `same` does not reach occasion-level blocks, so there
    /// is no replica case here at all.
    fn pi_held_indices(&self) -> BTreeSet<usize> {
        self.pi_held
            .iter()
            .flat_map(|group| group.indices.iter().copied())
            .collect()
    }

    /// Indices into the occasion block's `kappa_ids`/`pi` that are not any `pi_held` entry's
    /// target — the occasion-level analogue of `omega_free_indices` (issue #199).
    pub fn pi_free_indices(&self) -> Vec<usize> {
        let held = self.pi_held_indices();
        (0..self.kappa_dimension())
            .filter(|index| !held.contains(index))
            .collect()
    }

    /// The occasion-level analogue of `omega_free_dimension` (issue #199).
    pub fn pi_free_dimension(&self) -> usize {
        self.pi_free_indices().len()
    }

    /// The occasion-level analogue of `free_omega_matrix` (issue #199): the reduced principal
    /// submatrix of the occasion block's `pi` restricted to `pi_free_indices()`. Returns an empty
    /// matrix when the model has no occasion block.
    pub fn free_pi_matrix(&self) -> Vec<Vec<f64>> {
        let indices = self.pi_free_indices();
        let Some(occasion_block) = self.occasion_block.as_ref() else {
            return Vec::new();
        };
        indices
            .iter()
            .map(|&i| indices.iter().map(|&j| occasion_block.pi[i][j]).collect())
            .collect()
    }

    /// The occasion-level analogue of `omega_coordinate_dimension` (issue #199).
    pub fn pi_coordinate_dimension(&self) -> usize {
        let n = self.pi_free_dimension();
        n * (n + 1) / 2
    }

    /// The occasion-level analogue of `expand_omega_like` (issue #199), simpler because there is
    /// no replica case: a cell touching a held index is copied verbatim from the model's own
    /// declared `pi`; a free/free cell is copied through unchanged; every remaining cell (free
    /// paired with something outside its own held group) is exactly `0.0`, matching what
    /// `resolve_held_parameters`'s cross-covariance-zero validation already requires there.
    ///
    /// **Values only** — see [`Self::expand_pi_derivative_like`] for the derivative-slice
    /// analogue, and `expand_omega_like`'s doc comment for why the held-cell rule must differ
    /// between the two.
    pub fn expand_pi_like(&self, free: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let Some(occasion_block) = self.occasion_block.as_ref() else {
            return Vec::new();
        };
        self.expand_pi_like_with(free, |i, j| occasion_block.pi[i][j])
    }

    /// The occasion-level analogue of `expand_omega_derivative_like` (issue #199): a held cell's
    /// derivative is always exactly `0.0`.
    pub fn expand_pi_derivative_like(&self, free: &[Vec<f64>]) -> Vec<Vec<f64>> {
        if self.occasion_block.is_none() {
            return Vec::new();
        }
        self.expand_pi_like_with(free, |_, _| 0.0)
    }

    fn expand_pi_like_with(
        &self,
        free: &[Vec<f64>],
        held_cell: impl Fn(usize, usize) -> f64,
    ) -> Vec<Vec<f64>> {
        let n = self.kappa_dimension();
        let free_indices = self.pi_free_indices();
        let held = self.pi_held_indices();
        let mut free_position = vec![None; n];
        for (position, &index) in free_indices.iter().enumerate() {
            free_position[index] = Some(position);
        }
        let mut expanded = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                expanded[i][j] = if held.contains(&i) || held.contains(&j) {
                    held_cell(i, j)
                } else {
                    match (free_position[i], free_position[j]) {
                        (Some(pi), Some(pj)) => free[pi][pj],
                        _ => 0.0,
                    }
                };
            }
        }
        expanded
    }

    pub fn fixed_coordinates(&self) -> Vec<f64> {
        self.fixed_parameter_ids
            .iter()
            .map(|id| {
                let p = self
                    .model
                    .parameters
                    .iter()
                    .find(|parameter| parameter.id == *id)
                    .expect("compiled parameter");
                p.domain.to_coordinate(p.value).expect("valid coordinate")
            })
            .collect()
    }

    pub fn fixed_log_coordinates(&self) -> Vec<f64> {
        self.fixed_coordinates()
    }

    fn compiled_parameter_domain(&self, id: &SemanticId) -> ParameterDomain {
        self.model
            .parameters
            .iter()
            .find(|parameter| parameter.id == *id)
            .expect("compiled parameter")
            .domain
    }

    /// Labels for `fixed_coordinates()`, each named by the chart its own domain actually uses
    /// (`ParameterDomain::coordinate_label`).
    pub fn fixed_coordinate_labels(&self) -> Vec<String> {
        self.fixed_parameter_ids
            .iter()
            .map(|id| self.compiled_parameter_domain(id).coordinate_label(&id.0))
            .collect()
    }

    /// Labels for `residual_log_coordinates()`, each named by the chart its own domain actually
    /// uses.
    pub fn residual_coordinate_labels(&self) -> Vec<String> {
        self.residual_parameter_ids()
            .iter()
            .map(|id| {
                residual_chart_domain(self.compiled_parameter_domain(id)).coordinate_label(&id.0)
            })
            .collect()
    }

    /// The chart statement for a matrix over `fixed_coordinates()`: `"log-positive"` when every
    /// fixed effect is on the log chart (the historical label, still exact there), otherwise
    /// each coordinate's own chart.
    pub fn fixed_chart_description(&self) -> String {
        self.chart_description(&self.fixed_parameter_ids)
    }

    /// [`Self::fixed_chart_description`] for `residual_log_coordinates()`.
    pub fn residual_chart_description(&self) -> String {
        self.chart_description_with(&self.residual_parameter_ids(), residual_chart_domain)
    }

    fn chart_description(&self, ids: &[SemanticId]) -> String {
        self.chart_description_with(ids, |domain| domain)
    }

    fn chart_description_with(
        &self,
        ids: &[SemanticId],
        chart_domain: fn(ParameterDomain) -> ParameterDomain,
    ) -> String {
        let domains: Vec<ParameterDomain> = ids
            .iter()
            .map(|id| chart_domain(self.compiled_parameter_domain(id)))
            .collect();
        if domains
            .iter()
            .all(|domain| domain.chart_name() == "log_positive")
        {
            return "log-positive".into();
        }
        let charts: Vec<String> = ids
            .iter()
            .zip(&domains)
            .map(|(id, domain)| format!("{}={}", id.0, domain.chart_name()))
            .collect();
        format!("per-parameter domain charts: {}", charts.join(", "))
    }

    pub fn fixed_parameter_values(&self) -> Vec<(String, f64)> {
        self.fixed_parameter_ids
            .iter()
            .map(|id| {
                (
                    id.0.clone(),
                    self.parameter_value(id).expect("compiled parameter"),
                )
            })
            .collect()
    }

    pub fn with_fixed_coordinates(&self, coordinates: &[f64]) -> Result<Self> {
        if coordinates.len() != self.fixed_parameter_ids.len() {
            return Err(MantraError::Validation(
                "fixed-effect coordinate dimension mismatch".into(),
            ));
        }
        let mut model = self.model.clone();
        for (id, &coordinate) in self.fixed_parameter_ids.iter().zip(coordinates) {
            let parameter = model
                .parameters
                .iter_mut()
                .find(|parameter| parameter.id == *id)
                .ok_or_else(|| MantraError::Numerical("compiled parameter disappeared".into()))?;
            parameter.value = parameter.domain.from_coordinate(coordinate)?;
        }
        Ok(self.carry_held_into(model.compile()?))
    }

    pub fn with_fixed_log_coordinates(&self, coordinates: &[f64]) -> Result<Self> {
        self.with_fixed_coordinates(coordinates)
    }

    /// The likelihood-referenced residual-error scale parameters, in the fixed field order
    /// `resolve_likelihood` uses to build `ResidualError` (so index `i` here always lines up
    /// with the same physical scale as index `i` of `residual_log_coordinates`).
    pub fn residual_parameter_ids(&self) -> Vec<SemanticId> {
        self.model
            .endpoints
            .iter()
            .flat_map(|endpoint| likelihood_residual_parameter_ids(&endpoint.likelihood))
            .collect()
    }

    pub fn residual_log_coordinates(&self) -> Vec<f64> {
        self.residual_parameter_ids()
            .iter()
            .map(|id| {
                let p = self
                    .model
                    .parameters
                    .iter()
                    .find(|parameter| parameter.id == *id)
                    .expect("compiled residual parameter");
                match p.domain {
                    ParameterDomain::Positive | ParameterDomain::Nonnegative => p.value.ln(),
                    _ => p.domain.to_coordinate(p.value).expect("valid coordinate"),
                }
            })
            .collect()
    }

    /// The chart map of every residual coordinate at the current values: entry `a` is
    /// `(dσ/dθ, d²σ/dθ², d³σ/dθ³, d⁴σ/dθ⁴)` for residual coordinate `θ_a`, in
    /// `residual_parameter_ids` order. A `positive`/`nonnegative` scale is on the log chart (every
    /// derivative is `σ`), a `bounded` parameter on the scaled-logit chart, a `greater_than` one on
    /// the shifted-log chart and a `real` one on the identity chart — the same
    /// `ParameterDomain::coordinate_derivatives` a fixed effect uses, so the engine never assumes
    /// `dσ/dθ = σ`.
    pub fn residual_chart_derivatives(&self) -> Vec<(f64, f64, f64, f64)> {
        self.residual_parameter_ids()
            .iter()
            .map(|id| {
                residual_chart_domain(self.compiled_parameter_domain(id)).coordinate_derivatives(
                    self.parameter_value(id)
                        .expect("compiled residual parameter"),
                )
            })
            .collect()
    }

    /// Errors if any endpoint's likelihood has no closed-form expected information, naming the
    /// endpoint and the reason. Every expected-information consumer calls this first so an
    /// unsupported likelihood is an explicit rejection, never a silent default weight.
    pub fn require_expected_information(&self, context: &str) -> Result<()> {
        for endpoint in &self.endpoints {
            if endpoint.residual.expected_information_support()
                == ExpectedInformationSupport::MonteCarloScore
            {
                return Err(MantraError::Unsupported(format!(
                    "{context} needs a per-record expected-information weight, which endpoint {} \
does not have: a {} is not a sum of independent records and its expected information is a Monte \
Carlo score outer product (the `monte_carlo_expected_fim` information kind)",
                    endpoint.id.0,
                    self.endpoint_residual_family_name(&endpoint.id)
                )));
            }
            if let ExpectedInformationSupport::Unsupported(reason) =
                endpoint.residual.expected_information_support()
            {
                return Err(MantraError::Unsupported(format!(
                    "{context} needs closed-form expected information, which endpoint {} does not \
have: {reason}. Use an observed-curvature or Monte Carlo path instead",
                    endpoint.id.0
                )));
            }
        }
        Ok(())
    }

    fn endpoint_residual_family_name(&self, id: &SemanticId) -> &'static str {
        self.endpoints
            .iter()
            .find(|endpoint| endpoint.id == *id)
            .and_then(|endpoint| match &endpoint.residual {
                ResidualError::Custom(custom) => Some(custom.family.name()),
                _ => None,
            })
            .unwrap_or("likelihood")
    }

    /// True when some endpoint has no usable per-record Fisher weight, so a fitter's Fisher-type
    /// metric must come from the Monte Carlo score outer product instead: a `hidden_markov_likelihood`
    /// (`MonteCarloScore`, no per-record weight exists) or a likelihood whose closed-form weight is
    /// `Unsupported` (beta, Student-t shapes, ...). The estimator only needs simulation and the Laplace
    /// gradient, so it applies to any such model.
    pub fn uses_monte_carlo_information(&self) -> bool {
        self.endpoints.iter().any(|endpoint| {
            matches!(
                endpoint.residual.expected_information_support(),
                ExpectedInformationSupport::MonteCarloScore
                    | ExpectedInformationSupport::Unsupported(_)
            )
        })
    }

    pub fn residual_parameter_values(&self) -> Vec<(String, f64)> {
        self.residual_parameter_ids()
            .iter()
            .map(|id| {
                (
                    id.0.clone(),
                    self.parameter_value(id)
                        .expect("compiled residual parameter"),
                )
            })
            .collect()
    }

    pub fn with_residual_log_coordinates(&self, coordinates: &[f64]) -> Result<Self> {
        let ids = self.residual_parameter_ids();
        if coordinates.len() != ids.len() {
            return Err(MantraError::Validation(
                "residual-error coordinate dimension mismatch".into(),
            ));
        }
        let mut model = self.model.clone();
        for (id, coordinate) in ids.iter().zip(coordinates) {
            let parameter = model
                .parameters
                .iter_mut()
                .find(|parameter| parameter.id == *id)
                .ok_or_else(|| {
                    MantraError::Numerical("compiled residual parameter disappeared".into())
                })?;
            parameter.value = match parameter.domain {
                ParameterDomain::Positive | ParameterDomain::Nonnegative => coordinate.exp(),
                _ => parameter.domain.from_coordinate(*coordinate)?,
            };
        }
        Ok(self.carry_held_into(model.compile()?))
    }

    /// Replaces the single random-effect block's covariance with `matrix` and recompiles,
    /// so symmetry/SPD/dimension validation is the same `compile()` path every other mutator
    /// goes through rather than a second bespoke check.
    pub fn with_omega(&self, matrix: &[Vec<f64>]) -> Result<Self> {
        if matrix.len() != self.eta_dimension() {
            return Err(MantraError::Validation(
                "omega dimension does not match the compiled random-effect block".into(),
            ));
        }
        let mut model = self.model.clone();
        let subject = model
            .random_effects
            .iter_mut()
            .find(|block| block.level.is_subject())
            .ok_or_else(|| MantraError::Validation("model has no subject-level block".into()))?;
        subject.covariance = matrix.iter().map(|row| row.to_vec()).collect();
        Ok(self.carry_held_into(model.compile()?))
    }

    /// Replaces the occasion-level random-effect block's Π covariance with `matrix` and
    /// recompiles, mirroring `with_omega` exactly (issue #52 Stage 2). Errs if the model has no
    /// occasion-level block.
    pub fn with_pi(&self, matrix: &[Vec<f64>]) -> Result<Self> {
        if matrix.len() != self.kappa_dimension() {
            return Err(MantraError::Validation(
                "pi dimension does not match the compiled occasion-level random-effect block"
                    .into(),
            ));
        }
        let mut model = self.model.clone();
        let occasion = model
            .random_effects
            .iter_mut()
            .find(|block| !block.level.is_subject())
            .ok_or_else(|| MantraError::Validation("model has no occasion-level block".into()))?;
        occasion.covariance = matrix.iter().map(|row| row.to_vec()).collect();
        Ok(self.carry_held_into(model.compile()?))
    }

    /// Issue #146 round 2: sets a diagonal affine chart-scale vector over
    /// `[fixed_log; residual_log]` (see `chart_scale`'s own doc comment for the exact
    /// ordering and the seeding sites that honor it). Unlike `with_omega`/`with_fixed_log_coordinates`,
    /// this does not go through `model.compile()` — the chart scale isn't part of `self.model`
    /// and needs no domain revalidation, it only affects how higher-order derivatives are seeded.
    pub fn with_chart_scale(&self, scale: &[f64]) -> Result<Self> {
        let expected = self.fixed_parameter_ids.len() + self.residual_parameter_ids().len();
        if scale.len() != expected {
            return Err(MantraError::Validation(format!(
                "chart scale dimension {} does not match [fixed_log; residual_log] dimension {expected}",
                scale.len()
            )));
        }
        if !matches!(self.kernel, CompiledComponent::GenericOde(_)) {
            return Err(MantraError::Unsupported(
                "chart_scale is only wired for the GenericOde component kind (issue #146 round 2)"
                    .into(),
            ));
        }
        let mut plan = self.clone();
        plan.chart_scale = Some(scale.to_vec());
        Ok(plan)
    }

    /// Sets a subject's resolved declared covariate values (issue #60, Stage 1), returning a plan
    /// scoped to that one subject — the same "clone, mutate one field, return" shape as
    /// `with_chart_scale`/`with_pi`. Called once per subject, exactly like `eta` is supplied once
    /// per subject to `individual_values` and its siblings; every "individual values" entry point
    /// reads `self.resolved_covariates` when it builds its own `fixed` map from `model.parameters`.
    /// Rejects a covariate id that collides with a declared `PopulationParameter` id, since both
    /// resolve through the same runtime map (see `Expression::Covariate`'s doc comment) — an
    /// explicit error rather than one silently shadowing the other.
    pub fn with_covariates(&self, covariates: &BTreeMap<SemanticId, f64>) -> Result<Self> {
        if let Some(id) = self
            .model
            .parameters
            .iter()
            .map(|parameter| &parameter.id)
            .find(|id| covariates.contains_key(*id))
        {
            return Err(MantraError::Validation(format!(
                "covariate '{}' collides with a declared parameter of the same id",
                id.0
            )));
        }
        let mut plan = self.clone();
        plan.resolved_covariates = covariates.clone();
        Ok(plan)
    }

    pub fn individual_values(&self, eta: &[f64]) -> Result<IndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .zip(eta.iter().copied())
            .collect();
        self.individual_values_from_random(&random)
    }

    /// Occasion-aware sibling of `individual_values` (issue #52 Stage 2): evaluates clearance,
    /// volume, and absorption rate with one occasion group's kappa in scope alongside eta. `kappa`
    /// must be empty when the model has no occasion-level block, and must match its
    /// `kappa_dimension()` otherwise — there is no partial or default-kappa evaluation.
    pub fn individual_values_with_kappa(
        &self,
        eta: &[f64],
        kappa: &[f64],
    ) -> Result<IndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        if kappa.len() != self.kappa_dimension() {
            return Err(MantraError::Validation(format!(
                "kappa dimension {} does not match the compiled occasion-level block's dimension {}",
                kappa.len(),
                self.kappa_dimension()
            )));
        }
        let mut random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .zip(eta.iter().copied())
            .collect();
        if let Some(occasion_block) = &self.occasion_block {
            random.extend(
                occasion_block
                    .kappa_ids
                    .iter()
                    .cloned()
                    .zip(kappa.iter().copied()),
            );
        }
        self.individual_values_from_random(&random)
    }

    fn individual_values_from_random(
        &self,
        random: &BTreeMap<SemanticId, f64>,
    ) -> Result<IndividualValues> {
        let kernel = self.analytical_kernel()?;
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| (parameter.id.clone(), parameter.value))
            .collect();
        fixed.extend(
            self.resolved_covariates
                .iter()
                .map(|(id, value)| (id.clone(), *value)),
        );
        let definitions = &self.individual_parameter_definitions;
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let clearance = evaluate_individual(
            &kernel.clearance,
            definitions,
            &fixed,
            random,
            &mut cache,
            &mut visiting,
        )?;
        let volume = evaluate_individual(
            &kernel.volume,
            definitions,
            &fixed,
            random,
            &mut cache,
            &mut visiting,
        )?;
        let absorption_rate = kernel
            .absorption_rate
            .as_ref()
            .map(|id| {
                evaluate_individual(id, definitions, &fixed, random, &mut cache, &mut visiting)
            })
            .transpose()?;
        if !clearance.is_finite() || clearance <= 0.0 || !volume.is_finite() || volume <= 0.0 {
            return Err(MantraError::Numerical(
                "individual clearance and volume must be positive and finite".into(),
            ));
        }
        if absorption_rate.is_some_and(|value| !value.is_finite() || value <= 0.0) {
            return Err(MantraError::Numerical(
                "individual absorption rate must be positive and finite".into(),
            ));
        }
        Ok(IndividualValues {
            clearance,
            volume,
            absorption_rate,
        })
    }

    /// Whether execution must keep doses at their nominal time and resolve them against the
    /// compartment amounts (issue #99): a declared `dose_values` block, or an event-scoped depot
    /// `dose_fraction`. Every other model keeps the static lowering, bit for bit.
    pub fn resolves_doses_at_execution(&self) -> bool {
        self.model
            .dose_values
            .as_ref()
            .is_some_and(|values| !values.is_empty())
            || match &self.kernel {
                CompiledComponent::MammillaryLinear(mammillary) => {
                    !mammillary.event_scoped_fractions.is_empty()
                        || !mammillary.event_scoped_absorption.is_empty()
                }
                CompiledComponent::TransitAbsorptionLinear(transit) => {
                    transit.event_scoped_bioavailability.is_some()
                }
                _ => false,
            }
    }

    /// Evaluates one individual parameter with the current compartment amounts in scope
    /// (issue #99): `state` maps each addressable compartment name to its amount, carrying the
    /// same derivative type as `fixed` and `random`, so sensitivities of the state flow through
    /// the expression exactly. Uses a fresh cache on every call — an event-scoped value is only
    /// valid at the event whose state produced it and must never be reused at another.
    pub fn evaluate_individual_with_state<T: DualNumber>(
        &self,
        id: &SemanticId,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        state: &BTreeMap<SemanticId, T>,
    ) -> Result<T> {
        evaluate_individual_forward(
            id,
            &self.individual_parameter_definitions,
            fixed,
            random,
            state,
            &mut BTreeMap::new(),
            &mut BTreeSet::new(),
        )
    }

    /// Evaluates all declared individual parameter expressions in the model graph for a given eta vector.
    pub fn evaluate_all_individual_parameters(&self, eta: &[f64]) -> Result<Vec<(String, f64)>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| (parameter.id.clone(), parameter.value))
            .collect();
        fixed.extend(
            self.resolved_covariates
                .iter()
                .map(|(id, value)| (id.clone(), *value)),
        );
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .zip(eta.iter().copied())
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let mut results = Vec::with_capacity(self.model.individual_parameters.len());
        for parameter in &self.model.individual_parameters {
            // Event-scoped parameters have no value outside an event (issue #99).
            if self.event_scoped_parameters.contains(&parameter.id) {
                continue;
            }
            let value = evaluate_individual(
                &parameter.id,
                definitions,
                &fixed,
                &random,
                &mut cache,
                &mut visiting,
            )?;
            results.push((parameter.id.0.clone(), value));
        }
        Ok(results)
    }

    /// Evaluates the compiled expression graph once with vector forward-mode derivatives.
    /// This keeps sensitivities tied to semantic ids and the compiled plan instead of assuming
    /// that `CL`, `V`, or `Ka` are direct source fields or use lognormal expressions.
    pub fn differentiated_individual_values(
        &self,
        eta: &[f64],
    ) -> Result<DifferentiatedIndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.analytical_kernel()?;
        let dimension = self.fixed_parameter_ids.len() + self.eta_ids.len();
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut derivatives = vec![0.0; dimension];
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    let (d1, _, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    derivatives[index] = d1;
                }
                (
                    parameter.id.clone(),
                    ForwardValue {
                        value: parameter.value,
                        derivatives,
                    },
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut derivatives = vec![0.0; dimension];
                derivatives[self.fixed_parameter_ids.len() + index] = 1.0;
                (
                    id,
                    ForwardValue {
                        value: eta[index],
                        derivatives,
                    },
                )
            })
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let clearance = evaluate_individual_forward(
            &kernel.clearance,
            definitions,
            &fixed,
            &random,
            &state,
            &mut cache,
            &mut visiting,
        )?;
        let volume = evaluate_individual_forward(
            &kernel.volume,
            definitions,
            &fixed,
            &random,
            &state,
            &mut cache,
            &mut visiting,
        )?;
        let absorption_rate = kernel
            .absorption_rate
            .as_ref()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .transpose()?;
        if !clearance.value.is_finite()
            || clearance.value <= 0.0
            || !volume.value.is_finite()
            || volume.value <= 0.0
        {
            return Err(MantraError::Numerical(
                "individual clearance and volume must be positive and finite".into(),
            ));
        }
        if absorption_rate
            .as_ref()
            .is_some_and(|v| !v.value.is_finite() || v.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "individual absorption rate must be positive and finite".into(),
            ));
        }
        let split = |value: ForwardValue| DifferentiatedValue {
            value: value.value,
            fixed_log_derivatives: value.derivatives[..self.fixed_parameter_ids.len()].to_vec(),
            eta_derivatives: value.derivatives[self.fixed_parameter_ids.len()..].to_vec(),
        };
        Ok(DifferentiatedIndividualValues {
            clearance: split(clearance),
            volume: split(volume),
            absorption_rate: absorption_rate.map(split),
        })
    }

    /// Exact eta-gradient and eta-Hessian of each compiled individual parameter, via the same
    /// generic forward-mode evaluator as `differentiated_individual_values`, instantiated at
    /// `SecondOrderDual` and eta-only dimension. Fixed effects are held as constants (this
    /// push's scope is the conditional-mode objective, not the population-level closure).
    pub fn second_order_individual_values(
        &self,
        eta: &[f64],
    ) -> Result<SecondOrderIndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let dimension = self.eta_ids.len();
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| (id, seeded_second_order_dual(eta[index], index, dimension)))
            .collect();
        self.second_order_individual_values_from_random(&random, dimension)
    }

    /// "Transform-masked-to-zero" (issue #110): returns a plan whose
    /// `individual_parameter_definitions` have every `TransformedRandomEffect` wrapper belonging
    /// to one of `masked_indices` replaced by an exact `Constant { value: 0.0 }`, for every
    /// `iov_lumped`-masking entry point below to evaluate against instead of `self` directly.
    ///
    /// This exists *in addition to*, not instead of, those functions' own existing per-leaf
    /// `SecondOrderDual`/`HigherOrderDual` *constant* seeding for a masked eta's raw
    /// `RandomEffect` leaf (see `second_order_individual_values_masked`'s own doc for why a
    /// constant, not merely a zero value, is required there). That seeding alone is exactly
    /// correct for a masked eta with **no** declared transform: zeroing the raw leaf's dual
    /// value/derivative is algebraically equivalent to the eta contributing nothing, because
    /// every existing composition (e.g. a summed occasion expression `eta_1 + eta_2 + eta_3`) is
    /// zero-preserving at its own origin. It is **not** sufficient for a masked eta *with* a
    /// declared transform whose zero-point isn't itself zero — e.g. SHASH's
    /// `sinh((asinh(0)+epsilon)/delta)` is `sinh(epsilon/delta)`, nonzero whenever the fitted
    /// `epsilon != 0` — so seeding the raw leaf to zero and letting it flow through the transform
    /// leaks a spurious constant contribution into every occasion segment, not just the eta's
    /// own. Rewriting the *transform's own output* to a hard zero, ahead of evaluation, fixes
    /// this for any transform kind uniformly, with no per-transform masking logic.
    ///
    /// Returns `self` unchanged (`Cow::Borrowed`, zero allocation) when none of `masked_indices`
    /// has a declared transform — the overwhelmingly common case (no `random_effect_transforms`
    /// declared at all, or a masked index that isn't one of them).
    pub fn with_transform_masked_definitions(&self, masked_indices: &[usize]) -> Cow<'_, Self> {
        if self.random_effect_transforms.is_empty() {
            return Cow::Borrowed(self);
        }
        let masked_effects: BTreeSet<SemanticId> = self
            .random_effect_transforms
            .iter()
            .filter(|declaration| {
                declaration.level == RandomEffectTransformLevel::Subject
                    && masked_indices.contains(&declaration.effect_index)
            })
            .map(|declaration| declaration.effect.clone())
            .collect();
        if masked_effects.is_empty() {
            return Cow::Borrowed(self);
        }
        let mut plan = self.clone();
        for expression in plan.individual_parameter_definitions.values_mut() {
            *expression = mask_transformed_random_effects(expression, &masked_effects);
        }
        Cow::Owned(plan)
    }

    /// As `second_order_individual_values`, but every eta index in `masked_indices` is seeded as
    /// a `SecondOrderDual` *constant* at value 0.0 — never given a coordinate tangent — rather
    /// than as a genuine coordinate (issue #183 round 2's masking contract for `iov_lumped`'s
    /// inactive occasion-group etas). This matters because a masked eta's *unmasked* partial
    /// derivative can be nonzero even at `eta = 0` (e.g. in a summed occasion expression like
    /// `CL * exp(eta_1 + eta_2 + eta_3)`), so evaluating at zero is not enough — the derivative
    /// itself must be zero, which seeding as a constant guarantees automatically through every
    /// product/composition rule, at every order, with no per-order special-casing.
    ///
    /// Combined with `with_transform_masked_definitions` (issue #110) when any masked index has a
    /// declared transform, so a transform's nonzero-at-origin output (e.g. SHASH with a nonzero
    /// fitted `epsilon`) is hard-zeroed rather than merely fed a zero raw input.
    pub fn second_order_individual_values_masked(
        &self,
        eta: &[f64],
        masked_indices: &[usize],
    ) -> Result<SecondOrderIndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let dimension = self.eta_ids.len();
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let dual = if masked_indices.contains(&index) {
                    SecondOrderDual::constant(0.0, dimension)
                } else {
                    seeded_second_order_dual(eta[index], index, dimension)
                };
                (id, dual)
            })
            .collect();
        self.with_transform_masked_definitions(masked_indices)
            .second_order_individual_values_from_random(&random, dimension)
    }

    /// Occasion-aware sibling of `second_order_individual_values` (issue #52 Stage 2): exact
    /// gradient and Hessian of each compiled individual parameter in the *local*
    /// `[eta; kappa_local]` coordinate (dimension `q + r`) — one occasion group's own kappa
    /// alongside eta, mirroring `individual_values_with_kappa`'s scope exactly. Fixed effects are
    /// held constant, matching `second_order_individual_values`'s own scope (the conditional-mode
    /// objective, not the population-level closure). Callers embed the result into the subject's
    /// shared global latent width via `mantra_engine::occasions::kappa_slot_map` and
    /// `SecondOrderDual::embed` before combining segments, since two different groups' local
    /// coordinates are not the same global coordinate.
    pub fn second_order_individual_values_with_kappa(
        &self,
        eta: &[f64],
        kappa: &[f64],
    ) -> Result<SecondOrderIndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        if kappa.len() != self.kappa_dimension() {
            return Err(MantraError::Validation(format!(
                "kappa dimension {} does not match the compiled occasion-level block's dimension {}",
                kappa.len(),
                self.kappa_dimension()
            )));
        }
        let dimension = self.eta_ids.len() + kappa.len();
        let mut random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| (id, seeded_second_order_dual(eta[index], index, dimension)))
            .collect();
        if let Some(occasion_block) = &self.occasion_block {
            let offset = self.eta_ids.len();
            random.extend(occasion_block.kappa_ids.iter().cloned().enumerate().map(
                |(index, id)| {
                    (
                        id,
                        seeded_second_order_dual(kappa[index], offset + index, dimension),
                    )
                },
            ));
        }
        self.second_order_individual_values_from_random(&random, dimension)
    }

    fn second_order_individual_values_from_random(
        &self,
        random: &BTreeMap<SemanticId, SecondOrderDual>,
        dimension: usize,
    ) -> Result<SecondOrderIndividualValues> {
        let kernel = self.analytical_kernel()?;
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                (
                    parameter.id.clone(),
                    SecondOrderDual::constant(parameter.value, dimension),
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let clearance = evaluate_individual_forward(
            &kernel.clearance,
            definitions,
            &fixed,
            random,
            &state,
            &mut cache,
            &mut visiting,
        )?;
        let volume = evaluate_individual_forward(
            &kernel.volume,
            definitions,
            &fixed,
            random,
            &state,
            &mut cache,
            &mut visiting,
        )?;
        let absorption_rate = kernel
            .absorption_rate
            .as_ref()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    &fixed,
                    random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .transpose()?;
        if !clearance.value.is_finite()
            || clearance.value <= 0.0
            || !volume.value.is_finite()
            || volume.value <= 0.0
        {
            return Err(MantraError::Numerical(
                "individual clearance and volume must be positive and finite".into(),
            ));
        }
        if absorption_rate
            .as_ref()
            .is_some_and(|v| !v.value.is_finite() || v.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "individual absorption rate must be positive and finite".into(),
            ));
        }
        let split = |value: SecondOrderDual| SecondOrderIndividualValue {
            value: value.value,
            eta_gradient: value.gradient,
            eta_hessian: value.hessian,
        };
        Ok(SecondOrderIndividualValues {
            clearance: split(clearance),
            volume: split(volume),
            absorption_rate: absorption_rate.map(split),
        })
    }

    /// Exact gradient and Hessian of each compiled individual parameter in the *joint*
    /// `[fixed_log; eta]` coordinate, via the same generic forward-mode evaluator as
    /// `second_order_individual_values`, instantiated at the wider `p + q` dimension. Fixed
    /// effects are seeded with the log-positive chart's exact first- *and* second-order
    /// derivatives (`d(exp(theta))/d(theta) = d²(exp(theta))/d(theta)² = parameter`, since both
    /// orders of the exponential map coincide) at their own coordinate slot — the population-level
    /// (issue #25) extension of `second_order_individual_values`, which holds fixed effects
    /// constant. This is purely a new call site into the unchanged generic evaluator: no change to
    /// `evaluate_expression_forward`, `evaluate_individual_forward`, or `SecondOrderDual` itself.
    pub fn joint_second_order_individual_values(
        &self,
        eta: &[f64],
    ) -> Result<JointSecondOrderIndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let p = self.fixed_parameter_ids.len();
        let dimension = p + self.eta_ids.len();
        let fixed = self.joint_second_order_fixed_seeds(dimension);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                (
                    id,
                    seeded_second_order_dual(eta[index], p + index, dimension),
                )
            })
            .collect();
        self.joint_second_order_individual_values_from_maps(&fixed, &random)
    }

    /// As [`Self::joint_second_order_individual_values`], but every eta index in
    /// `masked_indices` is seeded as a `SecondOrderDual` *constant* at value 0.0 rather than as a
    /// genuine coordinate (issue #183 round 2's masking contract for `iov_lumped`'s inactive
    /// occasion-group etas — see [`Self::second_order_individual_values_masked`]'s doc for why a
    /// constant, not merely a zero value, is required). Fixed-effect seeding is unaffected:
    /// masking only ever applies to eta indices.
    pub fn joint_second_order_individual_values_masked(
        &self,
        eta: &[f64],
        masked_indices: &[usize],
    ) -> Result<JointSecondOrderIndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let p = self.fixed_parameter_ids.len();
        let dimension = p + self.eta_ids.len();
        let fixed = self.joint_second_order_fixed_seeds(dimension);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let dual = if masked_indices.contains(&index) {
                    SecondOrderDual::constant(0.0, dimension)
                } else {
                    seeded_second_order_dual(eta[index], p + index, dimension)
                };
                (id, dual)
            })
            .collect();
        self.with_transform_masked_definitions(masked_indices)
            .joint_second_order_individual_values_from_maps(&fixed, &random)
    }

    /// Occasion-aware sibling of [`Self::joint_second_order_individual_values`] (issue #52 Stage 4):
    /// exact gradient and Hessian of each compiled individual parameter in the *local joint*
    /// `[fixed_log; eta; kappa_local]` coordinate (dimension `p + q + r`) — one occasion group's
    /// own kappa alongside eta, with fixed effects seeded exactly as the joint eta-only evaluator
    /// seeds them (log-positive chart derivatives at their own slot), rather than held constant
    /// the way [`Self::second_order_individual_values_with_kappa`] holds them. Callers embed the
    /// result into the subject's shared global width `p + q + r·K` via
    /// `mantra_engine::occasions::kappa_slot_map(group, p, q, r)` and `SecondOrderDual::embed`.
    pub fn joint_second_order_individual_values_with_kappa(
        &self,
        eta: &[f64],
        kappa: &[f64],
    ) -> Result<JointSecondOrderIndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        if kappa.len() != self.kappa_dimension() {
            return Err(MantraError::Validation(format!(
                "kappa dimension {} does not match the compiled occasion-level block's dimension {}",
                kappa.len(),
                self.kappa_dimension()
            )));
        }
        let p = self.fixed_parameter_ids.len();
        let q = self.eta_ids.len();
        let dimension = p + q + kappa.len();
        let fixed = self.joint_second_order_fixed_seeds(dimension);
        let mut random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                (
                    id,
                    seeded_second_order_dual(eta[index], p + index, dimension),
                )
            })
            .collect();
        if let Some(occasion_block) = &self.occasion_block {
            random.extend(occasion_block.kappa_ids.iter().cloned().enumerate().map(
                |(index, id)| {
                    (
                        id,
                        seeded_second_order_dual(kappa[index], p + q + index, dimension),
                    )
                },
            ));
        }
        self.joint_second_order_individual_values_from_maps(&fixed, &random)
    }

    /// The fixed-effect seeds of a joint second-order carrier of the given `dimension`: every
    /// estimated fixed effect carries its domain chart's exact first- and second-order coordinate
    /// derivatives at its own `fixed_parameter_ids` slot; every other parameter is a constant.
    fn joint_second_order_fixed_seeds(
        &self,
        dimension: usize,
    ) -> BTreeMap<SemanticId, SecondOrderDual> {
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut gradient = vec![0.0; dimension];
                let mut hessian = vec![vec![0.0; dimension]; dimension];
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    let (d1, d2, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    gradient[index] = d1;
                    hessian[index][index] = d2;
                }
                (
                    parameter.id.clone(),
                    SecondOrderDual {
                        value: parameter.value,
                        gradient,
                        hessian,
                    },
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        fixed
    }

    /// Shared tail of the joint second-order evaluators: runs the generic forward-mode evaluator
    /// over already-seeded `fixed`/`random` maps and validates the resulting kernel parameters.
    fn joint_second_order_individual_values_from_maps(
        &self,
        fixed: &BTreeMap<SemanticId, SecondOrderDual>,
        random: &BTreeMap<SemanticId, SecondOrderDual>,
    ) -> Result<JointSecondOrderIndividualValues> {
        let kernel = self.analytical_kernel()?;
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let clearance = evaluate_individual_forward(
            &kernel.clearance,
            definitions,
            fixed,
            random,
            &state,
            &mut cache,
            &mut visiting,
        )?;
        let volume = evaluate_individual_forward(
            &kernel.volume,
            definitions,
            fixed,
            random,
            &state,
            &mut cache,
            &mut visiting,
        )?;
        let absorption_rate = kernel
            .absorption_rate
            .as_ref()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    fixed,
                    random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .transpose()?;
        if !clearance.value.is_finite()
            || clearance.value <= 0.0
            || !volume.value.is_finite()
            || volume.value <= 0.0
        {
            return Err(MantraError::Numerical(
                "individual clearance and volume must be positive and finite".into(),
            ));
        }
        if absorption_rate
            .as_ref()
            .is_some_and(|v| !v.value.is_finite() || v.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "individual absorption rate must be positive and finite".into(),
            ));
        }
        let split = |value: SecondOrderDual| JointSecondOrderIndividualValue {
            value: value.value,
            gradient: value.gradient,
            hessian: value.hessian,
        };
        Ok(JointSecondOrderIndividualValues {
            clearance: split(clearance),
            volume: split(volume),
            absorption_rate: absorption_rate.map(split),
        })
    }

    /// Seeds the fixed-effect and eta `HigherOrderDual` maps for a joint `[fixed_log; eta]` carrier
    /// (plus `seeding`'s optional trailing direction column), shared by every analytical
    /// `joint_higher_order_*` evaluator. With `JointJetSeeding::default()` it writes exactly the
    /// dense one-hot seed those evaluators always wrote.
    #[allow(clippy::type_complexity)]
    pub fn joint_higher_order_seeds(
        &self,
        eta: &[f64],
        seeding: &JointJetSeeding<'_>,
    ) -> Result<(
        BTreeMap<SemanticId, HigherOrderDual>,
        BTreeMap<SemanticId, HigherOrderDual>,
    )> {
        let p = self.fixed_parameter_ids.len();
        let q = self.eta_ids.len();
        if let Some(direction) = seeding.fixed_direction {
            if direction.len() != p {
                return Err(MantraError::Validation(format!(
                    "fixed-effect direction has length {} but the model has {p} estimated fixed \
                     effects",
                    direction.len()
                )));
            }
        }
        let dimension = p + q + usize::from(seeding.fixed_direction.is_some());
        let mut fixed: BTreeMap<SemanticId, HigherOrderDual> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let dual = match self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    Some(index) => {
                        let (d1, d2, d3, d4) =
                            parameter.domain.coordinate_derivatives(parameter.value);
                        HigherOrderDual::seeded_coordinate_through_order(
                            parameter.value,
                            dimension,
                            seeding.max_order,
                            p,
                            seeding.policy,
                            index,
                            [d1, d2, d3, d4],
                            seeding.fixed_direction.map(|v| (p + q, v[index])),
                        )
                    }
                    None => HigherOrderDual::constant_through_order_graded(
                        parameter.value,
                        dimension,
                        seeding.max_order,
                        p,
                        seeding.policy,
                    ),
                };
                (parameter.id.clone(), dual)
            })
            .collect();
        // A covariate is never seeded (constant at every order), but must still match the
        // surrounding map's grading/max_order (issue #60, Stage 1) — `DualNumber::constant`
        // always builds `HigherOrderDual`'s dense max_order-4 shape, which would silently mismatch
        // a caller-chosen `seeding.max_order`/`seeding.policy` here, unlike `ForwardValue`/
        // `SecondOrderDual`, which have no grading concept to mismatch.
        for (id, value) in &self.resolved_covariates {
            fixed.insert(
                id.clone(),
                HigherOrderDual::constant_through_order_graded(
                    *value,
                    dimension,
                    seeding.max_order,
                    p,
                    seeding.policy,
                ),
            );
        }
        let random = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut dual = HigherOrderDual::constant_through_order_graded(
                    eta[index],
                    dimension,
                    seeding.max_order,
                    p,
                    seeding.policy,
                );
                dual.d1[p + index] = 1.0;
                (id, dual)
            })
            .collect();
        Ok((fixed, random))
    }

    /// As [`Self::joint_higher_order_seeds`], but every eta index in `masked_indices` is seeded
    /// as a pure `HigherOrderDual` constant — the `dual.d1[p + index] = 1.0` coordinate-tangent
    /// mutation is skipped entirely, and the seed value is `0.0` rather than `eta[index]` — so it
    /// contributes zero derivative at every order through every composition rule (issue #183
    /// round 2's masking contract). `seeding.fixed_direction` is unaffected: masking only ever
    /// applies to the eta block, never the trailing direction column.
    #[allow(clippy::type_complexity)]
    pub fn joint_higher_order_seeds_masked(
        &self,
        eta: &[f64],
        seeding: &JointJetSeeding<'_>,
        masked_indices: &[usize],
    ) -> Result<(
        BTreeMap<SemanticId, HigherOrderDual>,
        BTreeMap<SemanticId, HigherOrderDual>,
    )> {
        let p = self.fixed_parameter_ids.len();
        let q = self.eta_ids.len();
        if let Some(direction) = seeding.fixed_direction {
            if direction.len() != p {
                return Err(MantraError::Validation(format!(
                    "fixed-effect direction has length {} but the model has {p} estimated fixed \
                     effects",
                    direction.len()
                )));
            }
        }
        let dimension = p + q + usize::from(seeding.fixed_direction.is_some());
        let mut fixed: BTreeMap<SemanticId, HigherOrderDual> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let dual = match self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    Some(index) => {
                        let (d1, d2, d3, d4) =
                            parameter.domain.coordinate_derivatives(parameter.value);
                        HigherOrderDual::seeded_coordinate_through_order(
                            parameter.value,
                            dimension,
                            seeding.max_order,
                            p,
                            seeding.policy,
                            index,
                            [d1, d2, d3, d4],
                            seeding.fixed_direction.map(|v| (p + q, v[index])),
                        )
                    }
                    None => HigherOrderDual::constant_through_order_graded(
                        parameter.value,
                        dimension,
                        seeding.max_order,
                        p,
                        seeding.policy,
                    ),
                };
                (parameter.id.clone(), dual)
            })
            .collect();
        // A covariate is never seeded (constant at every order), but must still match the
        // surrounding map's grading/max_order (issue #60, Stage 1) — `DualNumber::constant`
        // always builds `HigherOrderDual`'s dense max_order-4 shape, which would silently mismatch
        // a caller-chosen `seeding.max_order`/`seeding.policy` here, unlike `ForwardValue`/
        // `SecondOrderDual`, which have no grading concept to mismatch.
        for (id, value) in &self.resolved_covariates {
            fixed.insert(
                id.clone(),
                HigherOrderDual::constant_through_order_graded(
                    *value,
                    dimension,
                    seeding.max_order,
                    p,
                    seeding.policy,
                ),
            );
        }
        let random = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let masked = masked_indices.contains(&index);
                let mut dual = HigherOrderDual::constant_through_order_graded(
                    if masked { 0.0 } else { eta[index] },
                    dimension,
                    seeding.max_order,
                    p,
                    seeding.policy,
                );
                if !masked {
                    dual.d1[p + index] = 1.0;
                }
                (id, dual)
            })
            .collect();
        Ok((fixed, random))
    }

    /// Occasion-aware sibling of [`Self::joint_higher_order_seeds`] (issue #52 Stage 4 Gate A
    /// spike): seeds fixed effects, eta, and one occasion group's own local kappa block at *local*
    /// joint width `p + q + r (+1 if a direction column is requested)`, `[fixed_log; eta;
    /// kappa_local(; w)]` — the same local order
    /// [`Self::joint_second_order_individual_values_with_kappa`] uses, ready for a caller to
    /// `HigherOrderDual::embed` into the subject's shared global width via
    /// `mantra_engine::occasions::kappa_slot_map` (plus one more slot mapping the local trailing
    /// direction column to the global one, since every group shares the same direction column).
    ///
    /// `seeding.fixed_direction` behaves exactly as in [`Self::joint_higher_order_seeds`].
    /// `latent_direction` (length `q + r`, `[eta; kappa_local]` order) additionally seeds each
    /// eta/kappa coordinate with the *same* trailing direction column: since eta and kappa have
    /// trivial (identity) charts, this needs no `seeded_coordinate_through_order` machinery — only
    /// `d1[p + index] = 1.0` and `d1[w] += latent_direction[index]`, exactly mirroring how
    /// [`Self::joint_higher_order_seeds`] itself seeds plain eta. Both directions share one
    /// trailing column, consistent with `JointJetSeeding`'s own convention that a direction column
    /// is eta-typed (not counted against `theta_count = p`) and appended once, at the last index.
    #[allow(clippy::type_complexity)]
    pub fn joint_higher_order_seeds_with_kappa(
        &self,
        eta: &[f64],
        kappa: &[f64],
        seeding: &JointJetSeeding<'_>,
        latent_direction: Option<&[f64]>,
    ) -> Result<(
        BTreeMap<SemanticId, HigherOrderDual>,
        BTreeMap<SemanticId, HigherOrderDual>,
    )> {
        let p = self.fixed_parameter_ids.len();
        let q = self.eta_ids.len();
        let r = kappa.len();
        if kappa.len() != self.kappa_dimension() {
            return Err(MantraError::Validation(format!(
                "kappa dimension {} does not match the compiled occasion-level block's dimension \
                 {}",
                kappa.len(),
                self.kappa_dimension()
            )));
        }
        if let Some(direction) = seeding.fixed_direction {
            if direction.len() != p {
                return Err(MantraError::Validation(format!(
                    "fixed-effect direction has length {} but the model has {p} estimated fixed \
                     effects",
                    direction.len()
                )));
            }
        }
        if let Some(direction) = latent_direction {
            if direction.len() != q + r {
                return Err(MantraError::Validation(format!(
                    "latent direction has length {} but the local latent block [eta; kappa] has \
                     dimension {}",
                    direction.len(),
                    q + r
                )));
            }
        }
        let has_direction = seeding.fixed_direction.is_some() || latent_direction.is_some();
        let dimension = p + q + r + usize::from(has_direction);
        let w = p + q + r;
        let mut fixed: BTreeMap<SemanticId, HigherOrderDual> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let dual = match self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    Some(index) => {
                        let (d1, d2, d3, d4) =
                            parameter.domain.coordinate_derivatives(parameter.value);
                        HigherOrderDual::seeded_coordinate_through_order(
                            parameter.value,
                            dimension,
                            seeding.max_order,
                            p,
                            seeding.policy,
                            index,
                            [d1, d2, d3, d4],
                            seeding.fixed_direction.map(|v| (w, v[index])),
                        )
                    }
                    None => HigherOrderDual::constant_through_order_graded(
                        parameter.value,
                        dimension,
                        seeding.max_order,
                        p,
                        seeding.policy,
                    ),
                };
                (parameter.id.clone(), dual)
            })
            .collect();
        // A covariate is never seeded (constant at every order), but must still match the
        // surrounding map's grading/max_order (issue #60, Stage 1) — `DualNumber::constant`
        // always builds `HigherOrderDual`'s dense max_order-4 shape, which would silently mismatch
        // a caller-chosen `seeding.max_order`/`seeding.policy` here, unlike `ForwardValue`/
        // `SecondOrderDual`, which have no grading concept to mismatch.
        for (id, value) in &self.resolved_covariates {
            fixed.insert(
                id.clone(),
                HigherOrderDual::constant_through_order_graded(
                    *value,
                    dimension,
                    seeding.max_order,
                    p,
                    seeding.policy,
                ),
            );
        }
        let mut random: BTreeMap<SemanticId, HigherOrderDual> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut dual = HigherOrderDual::constant_through_order_graded(
                    eta[index],
                    dimension,
                    seeding.max_order,
                    p,
                    seeding.policy,
                );
                dual.d1[p + index] = 1.0;
                if let Some(direction) = latent_direction {
                    dual.d1[w] += direction[index];
                }
                (id, dual)
            })
            .collect();
        if let Some(occasion_block) = &self.occasion_block {
            random.extend(occasion_block.kappa_ids.iter().cloned().enumerate().map(
                |(index, id)| {
                    let mut dual = HigherOrderDual::constant_through_order_graded(
                        kappa[index],
                        dimension,
                        seeding.max_order,
                        p,
                        seeding.policy,
                    );
                    dual.d1[p + q + index] = 1.0;
                    if let Some(direction) = latent_direction {
                        dual.d1[w] += direction[q + index];
                    }
                    (id, dual)
                },
            ));
        }
        Ok((fixed, random))
    }

    fn check_eta_kappa_dimensions(&self, eta: &[f64], kappa: &[f64]) -> Result<()> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        if kappa.len() != self.kappa_dimension() {
            return Err(MantraError::Validation(format!(
                "kappa dimension {} does not match the compiled occasion-level block's dimension {}",
                kappa.len(),
                self.kappa_dimension()
            )));
        }
        Ok(())
    }

    /// Initial-amount baseline (issue #105) for one occasion group, value style: eta and that
    /// group's own kappa are zero-derivative constants, mirroring
    /// [`Self::individual_values_with_kappa`]'s scope. A baseline that references a kappa is
    /// re-drawn with the kappa of whichever group is active when it is (re)evaluated, so callers
    /// evaluate it once at time zero and again at every reset — never once per subject.
    pub fn initial_state_with_kappa_value(
        &self,
        eta: &[f64],
        kappa: &[f64],
    ) -> Result<Vec<Option<ForwardValue>>> {
        if self.initial_state.is_empty() {
            return Ok(Vec::new());
        }
        let (fixed, random) = self.seeds_with_kappa_value(eta, kappa)?;
        self.initial_state_forward(&fixed, &random, 0)
    }

    /// The fixed-effect and random-effect maps [`Self::individual_values_with_kappa`]'s scope
    /// seeds, value style: eta and one occasion group's own kappa are zero-derivative constants.
    /// Shared by the baseline above and by execution-time dose resolution (issue #99), so an
    /// event-scoped dose quantity sees exactly the parameters the group's own individual
    /// values do.
    #[allow(clippy::type_complexity)]
    pub fn seeds_with_kappa_value(
        &self,
        eta: &[f64],
        kappa: &[f64],
    ) -> Result<(
        BTreeMap<SemanticId, ForwardValue>,
        BTreeMap<SemanticId, ForwardValue>,
    )> {
        self.check_eta_kappa_dimensions(eta, kappa)?;
        let mut fixed = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                (
                    parameter.id.clone(),
                    ForwardValue::constant(parameter.value, 0),
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let mut random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .zip(eta.iter().map(|value| ForwardValue::constant(*value, 0)))
            .collect();
        if let Some(occasion_block) = &self.occasion_block {
            random.extend(
                occasion_block
                    .kappa_ids
                    .iter()
                    .cloned()
                    .zip(kappa.iter().map(|value| ForwardValue::constant(*value, 0))),
            );
        }
        Ok((fixed, random))
    }

    /// As [`Self::initial_state_with_kappa_value`], second order, in the *local* `[eta;
    /// kappa_local]` coordinate (dimension `q + r`) with fixed effects held constant — the
    /// baseline sibling of [`Self::second_order_individual_values_with_kappa`], to be embedded into
    /// the subject's global width by the same slot map.
    pub fn initial_state_with_kappa_second_order(
        &self,
        eta: &[f64],
        kappa: &[f64],
    ) -> Result<Vec<Option<SecondOrderDual>>> {
        if self.initial_state.is_empty() {
            return Ok(Vec::new());
        }
        let (fixed, random) = self.seeds_with_kappa_second_order(eta, kappa)?;
        let dimension = self.eta_ids.len() + kappa.len();
        self.initial_state_forward(&fixed, &random, dimension)
    }

    /// The maps [`Self::second_order_individual_values_with_kappa`] seeds: local `[eta;
    /// kappa_local]` coordinate (dimension `q + r`), fixed effects held constant.
    #[allow(clippy::type_complexity)]
    pub fn seeds_with_kappa_second_order(
        &self,
        eta: &[f64],
        kappa: &[f64],
    ) -> Result<(
        BTreeMap<SemanticId, SecondOrderDual>,
        BTreeMap<SemanticId, SecondOrderDual>,
    )> {
        self.check_eta_kappa_dimensions(eta, kappa)?;
        let dimension = self.eta_ids.len() + kappa.len();
        let mut fixed = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                (
                    parameter.id.clone(),
                    SecondOrderDual::constant(parameter.value, dimension),
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let mut random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| (id, seeded_second_order_dual(eta[index], index, dimension)))
            .collect();
        if let Some(occasion_block) = &self.occasion_block {
            let offset = self.eta_ids.len();
            random.extend(occasion_block.kappa_ids.iter().cloned().enumerate().map(
                |(index, id)| {
                    (
                        id,
                        seeded_second_order_dual(kappa[index], offset + index, dimension),
                    )
                },
            ));
        }
        Ok((fixed, random))
    }

    /// As [`Self::initial_state_with_kappa_second_order`] in the *local joint* `[fixed_log; eta;
    /// kappa_local]` coordinate (dimension `p + q + r`) — the baseline sibling of
    /// [`Self::joint_second_order_individual_values_with_kappa`].
    pub fn joint_initial_state_with_kappa_second_order(
        &self,
        eta: &[f64],
        kappa: &[f64],
    ) -> Result<Vec<Option<SecondOrderDual>>> {
        if self.initial_state.is_empty() {
            return Ok(Vec::new());
        }
        let (fixed, random) = self.joint_seeds_with_kappa_second_order(eta, kappa)?;
        let dimension = self.fixed_parameter_ids.len() + self.eta_ids.len() + kappa.len();
        self.initial_state_forward(&fixed, &random, dimension)
    }

    /// The maps [`Self::joint_second_order_individual_values_with_kappa`] seeds: local joint
    /// `[fixed_log; eta; kappa_local]` coordinate (dimension `p + q + r`).
    #[allow(clippy::type_complexity)]
    pub fn joint_seeds_with_kappa_second_order(
        &self,
        eta: &[f64],
        kappa: &[f64],
    ) -> Result<(
        BTreeMap<SemanticId, SecondOrderDual>,
        BTreeMap<SemanticId, SecondOrderDual>,
    )> {
        self.check_eta_kappa_dimensions(eta, kappa)?;
        let p = self.fixed_parameter_ids.len();
        let q = self.eta_ids.len();
        let dimension = p + q + kappa.len();
        let fixed = self.joint_second_order_fixed_seeds(dimension);
        let mut random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                (
                    id,
                    seeded_second_order_dual(eta[index], p + index, dimension),
                )
            })
            .collect();
        if let Some(occasion_block) = &self.occasion_block {
            random.extend(occasion_block.kappa_ids.iter().cloned().enumerate().map(
                |(index, id)| {
                    (
                        id,
                        seeded_second_order_dual(kappa[index], p + q + index, dimension),
                    )
                },
            ));
        }
        Ok((fixed, random))
    }

    /// As [`Self::initial_state_with_kappa_value`] for `iov_lumped`'s masking contract (issue
    /// #183): every eta in `masked_indices` is a hard-zero constant, and the individual-parameter
    /// definitions are the transform-masked ones (issue #110), so an inactive occasion group's
    /// eta contributes nothing to a baseline either — including through a transform that is
    /// nonzero at the origin.
    pub fn initial_state_masked_value(
        &self,
        eta: &[f64],
        masked_indices: &[usize],
    ) -> Result<Vec<Option<ForwardValue>>> {
        if self.initial_state.is_empty() {
            return Ok(Vec::new());
        }
        let (fixed, random) = self.seeds_masked_value(eta, masked_indices)?;
        self.with_transform_masked_definitions(masked_indices)
            .initial_state_forward(&fixed, &random, 0)
    }

    /// The maps [`Self::initial_state_masked_value`] evaluates against (issue #99 reuses them to
    /// resolve doses): every eta in `masked_indices` is a hard-zero constant. Evaluate them
    /// against [`Self::with_transform_masked_definitions`], never the unmasked plan.
    #[allow(clippy::type_complexity)]
    pub fn seeds_masked_value(
        &self,
        eta: &[f64],
        masked_indices: &[usize],
    ) -> Result<(
        BTreeMap<SemanticId, ForwardValue>,
        BTreeMap<SemanticId, ForwardValue>,
    )> {
        self.check_eta_kappa_dimensions(eta, &[])?;
        let mut fixed = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                (
                    parameter.id.clone(),
                    ForwardValue::constant(parameter.value, 0),
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let value = if masked_indices.contains(&index) {
                    0.0
                } else {
                    eta[index]
                };
                (id, ForwardValue::constant(value, 0))
            })
            .collect();
        Ok((fixed, random))
    }

    /// As [`Self::second_order_individual_values_masked`], for the initial-amount baseline
    /// (issue #105): eta-only coordinate (dimension `q`), fixed effects held constant.
    pub fn initial_state_masked_second_order(
        &self,
        eta: &[f64],
        masked_indices: &[usize],
    ) -> Result<Vec<Option<SecondOrderDual>>> {
        if self.initial_state.is_empty() {
            return Ok(Vec::new());
        }
        let (fixed, random) = self.seeds_masked_second_order(eta, masked_indices)?;
        self.with_transform_masked_definitions(masked_indices)
            .initial_state_forward(&fixed, &random, self.eta_ids.len())
    }

    /// The maps [`Self::initial_state_masked_second_order`] evaluates against: eta-only
    /// coordinate (dimension `q`), masked etas seeded as constants, fixed effects constant.
    #[allow(clippy::type_complexity)]
    pub fn seeds_masked_second_order(
        &self,
        eta: &[f64],
        masked_indices: &[usize],
    ) -> Result<(
        BTreeMap<SemanticId, SecondOrderDual>,
        BTreeMap<SemanticId, SecondOrderDual>,
    )> {
        self.check_eta_kappa_dimensions(eta, &[])?;
        let dimension = self.eta_ids.len();
        let mut fixed = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                (
                    parameter.id.clone(),
                    SecondOrderDual::constant(parameter.value, dimension),
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let dual = if masked_indices.contains(&index) {
                    SecondOrderDual::constant(0.0, dimension)
                } else {
                    seeded_second_order_dual(eta[index], index, dimension)
                };
                (id, dual)
            })
            .collect();
        Ok((fixed, random))
    }

    /// As [`Self::joint_second_order_individual_values_masked`], for the initial-amount baseline
    /// (issue #105): joint `[fixed_log; eta]` coordinate (dimension `p + q`).
    pub fn joint_initial_state_masked_second_order(
        &self,
        eta: &[f64],
        masked_indices: &[usize],
    ) -> Result<Vec<Option<SecondOrderDual>>> {
        if self.initial_state.is_empty() {
            return Ok(Vec::new());
        }
        let (fixed, random) = self.joint_seeds_masked_second_order(eta, masked_indices)?;
        let dimension = self.fixed_parameter_ids.len() + self.eta_ids.len();
        self.with_transform_masked_definitions(masked_indices)
            .initial_state_forward(&fixed, &random, dimension)
    }

    /// The maps [`Self::joint_initial_state_masked_second_order`] evaluates against: joint
    /// `[fixed_log; eta]` coordinate (dimension `p + q`), masked etas as constants.
    #[allow(clippy::type_complexity)]
    pub fn joint_seeds_masked_second_order(
        &self,
        eta: &[f64],
        masked_indices: &[usize],
    ) -> Result<(
        BTreeMap<SemanticId, SecondOrderDual>,
        BTreeMap<SemanticId, SecondOrderDual>,
    )> {
        self.check_eta_kappa_dimensions(eta, &[])?;
        let p = self.fixed_parameter_ids.len();
        let dimension = p + self.eta_ids.len();
        let fixed = self.joint_second_order_fixed_seeds(dimension);
        let random = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let dual = if masked_indices.contains(&index) {
                    SecondOrderDual::constant(0.0, dimension)
                } else {
                    seeded_second_order_dual(eta[index], p + index, dimension)
                };
                (id, dual)
            })
            .collect();
        Ok((fixed, random))
    }

    /// Exact gradient/Hessian/third-order/fourth-order tensors of each compiled individual
    /// parameter in the joint `[fixed_log; eta]` coordinate — the issue #27 extension of
    /// `joint_second_order_individual_values` to `HigherOrderDual`, via the *same* generic
    /// forward-mode evaluator (`evaluate_expression_forward`/`evaluate_individual_forward`
    /// remain unchanged; this is purely a new call site, per that function's own doc comment).
    /// Fixed effects are seeded with the log-positive chart's exact derivative at *every* order
    /// (`d^n(exp(theta))/d(theta)^n = parameter` for all `n`, since the exponential map is its own
    /// fixed point under differentiation — the same identity `joint_second_order_individual_values`
    /// already uses at orders 1-2, extended without new derivation).
    pub fn joint_higher_order_individual_values(
        &self,
        eta: &[f64],
    ) -> Result<JointHigherOrderIndividualValues> {
        self.joint_higher_order_individual_values_seeded(eta, &JointJetSeeding::default())
    }

    /// Same as [`Self::joint_higher_order_individual_values`], seeded per `seeding` (grading policy and optional fixed-effect
    /// direction column, issue #129 research question 3).
    pub fn joint_higher_order_individual_values_seeded(
        &self,
        eta: &[f64],
        seeding: &JointJetSeeding<'_>,
    ) -> Result<JointHigherOrderIndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let (fixed, random) = self.joint_higher_order_seeds(eta, seeding)?;
        self.joint_higher_order_individual_values_from_maps(&fixed, &random)
    }

    /// As [`Self::joint_higher_order_individual_values_seeded`], but every eta index in
    /// `masked_indices` is seeded as a `HigherOrderDual` *constant* — never given a `d1`
    /// coordinate tangent — rather than as a genuine coordinate (issue #183 round 2's masking
    /// contract for `iov_lumped`'s inactive occasion-group etas; see
    /// [`Self::second_order_individual_values_masked`]'s doc for why a constant, not merely a
    /// zero value, is required). `seeding.fixed_direction` passes through unchanged, since
    /// masking only ever touches the eta block, never the trailing direction column — this one
    /// function transparently covers the Hessian-vector-product case too.
    pub fn joint_higher_order_individual_values_seeded_masked(
        &self,
        eta: &[f64],
        seeding: &JointJetSeeding<'_>,
        masked_indices: &[usize],
    ) -> Result<JointHigherOrderIndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let (fixed, random) = self.joint_higher_order_seeds_masked(eta, seeding, masked_indices)?;
        self.with_transform_masked_definitions(masked_indices)
            .joint_higher_order_individual_values_from_maps(&fixed, &random)
    }

    fn joint_higher_order_individual_values_from_maps(
        &self,
        fixed: &BTreeMap<SemanticId, HigherOrderDual>,
        random: &BTreeMap<SemanticId, HigherOrderDual>,
    ) -> Result<JointHigherOrderIndividualValues> {
        let kernel = self.analytical_kernel()?;
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let clearance = evaluate_individual_forward(
            &kernel.clearance,
            definitions,
            fixed,
            random,
            &state,
            &mut cache,
            &mut visiting,
        )?;
        let volume = evaluate_individual_forward(
            &kernel.volume,
            definitions,
            fixed,
            random,
            &state,
            &mut cache,
            &mut visiting,
        )?;
        let absorption_rate = kernel
            .absorption_rate
            .as_ref()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    fixed,
                    random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .transpose()?;
        if !clearance.value.is_finite()
            || clearance.value <= 0.0
            || !volume.value.is_finite()
            || volume.value <= 0.0
        {
            return Err(MantraError::Numerical(
                "individual clearance and volume must be positive and finite".into(),
            ));
        }
        if absorption_rate
            .as_ref()
            .is_some_and(|v| !v.value.is_finite() || v.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "individual absorption rate must be positive and finite".into(),
            ));
        }
        Ok(JointHigherOrderIndividualValues {
            clearance,
            volume,
            absorption_rate,
        })
    }

    /// Occasion-aware sibling of [`Self::joint_higher_order_individual_values_seeded`] (issue #52
    /// Stage 4 Gate A spike): one occasion group's own local `[fixed_log; eta; kappa_local(; w)]`
    /// individual values, via [`Self::joint_higher_order_seeds_with_kappa`] in place of
    /// [`Self::joint_higher_order_seeds`]. A caller embeds the result into the subject's shared
    /// global width exactly as [`Self::joint_second_order_individual_values_with_kappa`]'s callers
    /// already do for `SecondOrderDual`.
    pub fn joint_higher_order_individual_values_with_kappa_seeded(
        &self,
        eta: &[f64],
        kappa: &[f64],
        seeding: &JointJetSeeding<'_>,
        latent_direction: Option<&[f64]>,
    ) -> Result<JointHigherOrderIndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.analytical_kernel()?;
        let (fixed, random) =
            self.joint_higher_order_seeds_with_kappa(eta, kappa, seeding, latent_direction)?;
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let clearance = evaluate_individual_forward(
            &kernel.clearance,
            definitions,
            &fixed,
            &random,
            &state,
            &mut cache,
            &mut visiting,
        )?;
        let volume = evaluate_individual_forward(
            &kernel.volume,
            definitions,
            &fixed,
            &random,
            &state,
            &mut cache,
            &mut visiting,
        )?;
        let absorption_rate = kernel
            .absorption_rate
            .as_ref()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .transpose()?;
        if !clearance.value.is_finite()
            || clearance.value <= 0.0
            || !volume.value.is_finite()
            || volume.value <= 0.0
        {
            return Err(MantraError::Numerical(
                "individual clearance and volume must be positive and finite".into(),
            ));
        }
        if absorption_rate
            .as_ref()
            .is_some_and(|v| !v.value.is_finite() || v.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "individual absorption rate must be positive and finite".into(),
            ));
        }
        Ok(JointHigherOrderIndividualValues {
            clearance,
            volume,
            absorption_rate,
        })
    }

    /// The compiled `mammillary_linear` kernel's individual central clearance, central volume,
    /// each peripheral's clearance and volume, and absorption rate (if extravascular) — value only, no
    /// derivatives — in `Self::mammillary_component_ids`'s fixed order. The `mammillary_linear`
    /// analogue of `individual_values`.
    pub fn mammillary_values(&self, eta: &[f64]) -> Result<Vec<f64>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.mammillary_kernel()?;
        let ids = Self::mammillary_component_ids(kernel);
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| (parameter.id.clone(), parameter.value))
            .collect();
        fixed.extend(
            self.resolved_covariates
                .iter()
                .map(|(id, value)| (id.clone(), *value)),
        );
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .zip(eta.iter().copied())
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let values = ids
            .iter()
            .map(|id| {
                evaluate_individual(id, definitions, &fixed, &random, &mut cache, &mut visiting)
            })
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "mammillary_linear individual clearances, volumes, depot rate constants, and \
dose fractions must be positive and finite"
                    .into(),
            ));
        }
        Ok(values)
    }

    /// The `mammillary_linear` analogue of `differentiated_individual_values`: exact forward-mode
    /// `[fixed_log; eta]` derivatives of each value `mammillary_values` returns, in the same
    /// fixed order.
    pub fn differentiated_mammillary_values(
        &self,
        eta: &[f64],
    ) -> Result<Vec<DifferentiatedValue>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.mammillary_kernel()?;
        let ids = Self::mammillary_component_ids(kernel);
        let dimension = self.fixed_parameter_ids.len() + self.eta_ids.len();
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut derivatives = vec![0.0; dimension];
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    let (d1, _, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    derivatives[index] = d1;
                }
                (
                    parameter.id.clone(),
                    ForwardValue {
                        value: parameter.value,
                        derivatives,
                    },
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut derivatives = vec![0.0; dimension];
                derivatives[self.fixed_parameter_ids.len() + index] = 1.0;
                (
                    id,
                    ForwardValue {
                        value: eta[index],
                        derivatives,
                    },
                )
            })
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let values = ids
            .iter()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !value.value.is_finite() || value.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "mammillary_linear individual clearances, volumes, depot rate constants, and \
dose fractions must be positive and finite"
                    .into(),
            ));
        }
        Ok(values
            .into_iter()
            .map(|value| DifferentiatedValue {
                value: value.value,
                fixed_log_derivatives: value.derivatives[..self.fixed_parameter_ids.len()].to_vec(),
                eta_derivatives: value.derivatives[self.fixed_parameter_ids.len()..].to_vec(),
            })
            .collect())
    }

    /// The `mammillary_linear` analogue of `second_order_individual_values`: exact eta-gradient
    /// and eta-Hessian of each value `mammillary_values` returns, in the same fixed order.
    pub fn second_order_mammillary_values(
        &self,
        eta: &[f64],
    ) -> Result<Vec<SecondOrderIndividualValue>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.mammillary_kernel()?;
        let ids = Self::mammillary_component_ids(kernel);
        let dimension = self.eta_ids.len();
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                (
                    parameter.id.clone(),
                    SecondOrderDual::constant(parameter.value, dimension),
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut gradient = vec![0.0; dimension];
                gradient[index] = 1.0;
                (
                    id,
                    SecondOrderDual {
                        value: eta[index],
                        gradient,
                        hessian: vec![vec![0.0; dimension]; dimension],
                    },
                )
            })
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let values = ids
            .iter()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !value.value.is_finite() || value.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "mammillary_linear individual clearances, volumes, depot rate constants, and \
dose fractions must be positive and finite"
                    .into(),
            ));
        }
        Ok(values
            .into_iter()
            .map(|value| SecondOrderIndividualValue {
                value: value.value,
                eta_gradient: value.gradient,
                eta_hessian: value.hessian,
            })
            .collect())
    }

    /// The `mammillary_linear` analogue of `joint_second_order_individual_values`: exact gradient
    /// and Hessian in the joint `[fixed_log; eta]` coordinate of each value `mammillary_values`
    /// returns, in the same fixed order.
    pub fn joint_second_order_mammillary_values(
        &self,
        eta: &[f64],
    ) -> Result<Vec<JointSecondOrderIndividualValue>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.mammillary_kernel()?;
        let ids = Self::mammillary_component_ids(kernel);
        let p = self.fixed_parameter_ids.len();
        let dimension = p + self.eta_ids.len();
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut gradient = vec![0.0; dimension];
                let mut hessian = vec![vec![0.0; dimension]; dimension];
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    let (d1, d2, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    gradient[index] = d1;
                    hessian[index][index] = d2;
                }
                (
                    parameter.id.clone(),
                    SecondOrderDual {
                        value: parameter.value,
                        gradient,
                        hessian,
                    },
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut gradient = vec![0.0; dimension];
                gradient[p + index] = 1.0;
                (
                    id,
                    SecondOrderDual {
                        value: eta[index],
                        gradient,
                        hessian: vec![vec![0.0; dimension]; dimension],
                    },
                )
            })
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let values = ids
            .iter()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !value.value.is_finite() || value.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "mammillary_linear individual clearances, volumes, depot rate constants, and \
dose fractions must be positive and finite"
                    .into(),
            ));
        }
        Ok(values
            .into_iter()
            .map(|value| JointSecondOrderIndividualValue {
                value: value.value,
                gradient: value.gradient,
                hessian: value.hessian,
            })
            .collect())
    }

    /// The `mammillary_linear` analogue of `joint_higher_order_individual_values`: each value
    /// `mammillary_values` returns, as a full `HigherOrderDual` in the joint `[fixed_log; eta]`
    /// coordinate, in the same fixed order.
    pub fn joint_higher_order_mammillary_values(
        &self,
        eta: &[f64],
    ) -> Result<Vec<HigherOrderDual>> {
        self.joint_higher_order_mammillary_values_seeded(eta, &JointJetSeeding::default())
    }

    /// Same as [`Self::joint_higher_order_mammillary_values`], seeded per `seeding` (grading policy and optional fixed-effect
    /// direction column, issue #129 research question 3).
    pub fn joint_higher_order_mammillary_values_seeded(
        &self,
        eta: &[f64],
        seeding: &JointJetSeeding<'_>,
    ) -> Result<Vec<HigherOrderDual>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.mammillary_kernel()?;
        let ids = Self::mammillary_component_ids(kernel);
        let (fixed, random) = self.joint_higher_order_seeds(eta, seeding)?;
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let values = ids
            .iter()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !value.value.is_finite() || value.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "mammillary_linear individual clearances, volumes, depot rate constants, and \
dose fractions must be positive and finite"
                    .into(),
            ));
        }
        Ok(values)
    }

    /// The semantic ids of a `one_compartment_michaelis_menten` kernel's individual parameters,
    /// in the fixed order every `*_michaelis_menten_values` method returns values in: `Vmax`,
    /// `Km`, `volume`.
    fn michaelis_menten_component_ids(
        kernel: &CompiledOneCompartmentMichaelisMenten,
    ) -> Vec<SemanticId> {
        vec![
            kernel.vmax.clone(),
            kernel.km.clone(),
            kernel.volume.clone(),
        ]
    }

    /// The compiled `one_compartment_michaelis_menten` kernel's individual Vmax, Km, and volume —
    /// value only, no derivatives — in `Self::michaelis_menten_component_ids`'s fixed order. The
    /// `one_compartment_michaelis_menten` analogue of `individual_values`.
    pub fn michaelis_menten_values(&self, eta: &[f64]) -> Result<Vec<f64>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.michaelis_menten_kernel()?;
        let ids = Self::michaelis_menten_component_ids(kernel);
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| (parameter.id.clone(), parameter.value))
            .collect();
        fixed.extend(
            self.resolved_covariates
                .iter()
                .map(|(id, value)| (id.clone(), *value)),
        );
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .zip(eta.iter().copied())
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let values = ids
            .iter()
            .map(|id| {
                evaluate_individual(id, definitions, &fixed, &random, &mut cache, &mut visiting)
            })
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "one_compartment_michaelis_menten individual Vmax, Km, and volume must be \
positive and finite"
                    .into(),
            ));
        }
        Ok(values)
    }

    /// The `one_compartment_michaelis_menten` analogue of `differentiated_individual_values`:
    /// exact forward-mode `[fixed_log; eta]` derivatives of each value `michaelis_menten_values`
    /// returns, in the same fixed order.
    pub fn differentiated_michaelis_menten_values(
        &self,
        eta: &[f64],
    ) -> Result<Vec<DifferentiatedValue>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.michaelis_menten_kernel()?;
        let ids = Self::michaelis_menten_component_ids(kernel);
        let dimension = self.fixed_parameter_ids.len() + self.eta_ids.len();
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut derivatives = vec![0.0; dimension];
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    let (d1, _, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    derivatives[index] = d1;
                }
                (
                    parameter.id.clone(),
                    ForwardValue {
                        value: parameter.value,
                        derivatives,
                    },
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut derivatives = vec![0.0; dimension];
                derivatives[self.fixed_parameter_ids.len() + index] = 1.0;
                (
                    id,
                    ForwardValue {
                        value: eta[index],
                        derivatives,
                    },
                )
            })
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let values = ids
            .iter()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !value.value.is_finite() || value.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "one_compartment_michaelis_menten individual Vmax, Km, and volume must be \
positive and finite"
                    .into(),
            ));
        }
        Ok(values
            .into_iter()
            .map(|value| DifferentiatedValue {
                value: value.value,
                fixed_log_derivatives: value.derivatives[..self.fixed_parameter_ids.len()].to_vec(),
                eta_derivatives: value.derivatives[self.fixed_parameter_ids.len()..].to_vec(),
            })
            .collect())
    }

    /// The `one_compartment_michaelis_menten` analogue of `second_order_individual_values`: exact
    /// eta-gradient and eta-Hessian of each value `michaelis_menten_values` returns, in the same
    /// fixed order.
    pub fn second_order_michaelis_menten_values(
        &self,
        eta: &[f64],
    ) -> Result<Vec<SecondOrderIndividualValue>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.michaelis_menten_kernel()?;
        let ids = Self::michaelis_menten_component_ids(kernel);
        let dimension = self.eta_ids.len();
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                (
                    parameter.id.clone(),
                    SecondOrderDual::constant(parameter.value, dimension),
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut gradient = vec![0.0; dimension];
                gradient[index] = 1.0;
                (
                    id,
                    SecondOrderDual {
                        value: eta[index],
                        gradient,
                        hessian: vec![vec![0.0; dimension]; dimension],
                    },
                )
            })
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let values = ids
            .iter()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !value.value.is_finite() || value.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "one_compartment_michaelis_menten individual Vmax, Km, and volume must be \
positive and finite"
                    .into(),
            ));
        }
        Ok(values
            .into_iter()
            .map(|value| SecondOrderIndividualValue {
                value: value.value,
                eta_gradient: value.gradient,
                eta_hessian: value.hessian,
            })
            .collect())
    }

    /// The `one_compartment_michaelis_menten` analogue of `joint_second_order_individual_values`:
    /// exact gradient and Hessian in the joint `[fixed_log; eta]` coordinate of each value
    /// `michaelis_menten_values` returns, in the same fixed order.
    pub fn joint_second_order_michaelis_menten_values(
        &self,
        eta: &[f64],
    ) -> Result<Vec<JointSecondOrderIndividualValue>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.michaelis_menten_kernel()?;
        let ids = Self::michaelis_menten_component_ids(kernel);
        let p = self.fixed_parameter_ids.len();
        let dimension = p + self.eta_ids.len();
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut gradient = vec![0.0; dimension];
                let mut hessian = vec![vec![0.0; dimension]; dimension];
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    let (d1, d2, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    gradient[index] = d1;
                    hessian[index][index] = d2;
                }
                (
                    parameter.id.clone(),
                    SecondOrderDual {
                        value: parameter.value,
                        gradient,
                        hessian,
                    },
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut gradient = vec![0.0; dimension];
                gradient[p + index] = 1.0;
                (
                    id,
                    SecondOrderDual {
                        value: eta[index],
                        gradient,
                        hessian: vec![vec![0.0; dimension]; dimension],
                    },
                )
            })
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let values = ids
            .iter()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !value.value.is_finite() || value.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "one_compartment_michaelis_menten individual Vmax, Km, and volume must be \
positive and finite"
                    .into(),
            ));
        }
        Ok(values
            .into_iter()
            .map(|value| JointSecondOrderIndividualValue {
                value: value.value,
                gradient: value.gradient,
                hessian: value.hessian,
            })
            .collect())
    }

    /// The `one_compartment_michaelis_menten` analogue of `joint_higher_order_individual_values`:
    /// each value `michaelis_menten_values` returns, as a full `HigherOrderDual` in the joint
    /// `[fixed_log; eta]` coordinate, in the same fixed order.
    pub fn joint_higher_order_michaelis_menten_values(
        &self,
        eta: &[f64],
    ) -> Result<Vec<HigherOrderDual>> {
        self.joint_higher_order_michaelis_menten_values_seeded(eta, &JointJetSeeding::default())
    }

    /// Same as [`Self::joint_higher_order_michaelis_menten_values`], seeded per `seeding` (grading policy and optional fixed-effect
    /// direction column, issue #129 research question 3).
    pub fn joint_higher_order_michaelis_menten_values_seeded(
        &self,
        eta: &[f64],
        seeding: &JointJetSeeding<'_>,
    ) -> Result<Vec<HigherOrderDual>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.michaelis_menten_kernel()?;
        let ids = Self::michaelis_menten_component_ids(kernel);
        let (fixed, random) = self.joint_higher_order_seeds(eta, seeding)?;
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let values = ids
            .iter()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !value.value.is_finite() || value.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "one_compartment_michaelis_menten individual Vmax, Km, and volume must be \
positive and finite"
                    .into(),
            ));
        }
        Ok(values)
    }

    /// The semantic ids of a `one_compartment_zero_order_elimination` kernel's individual
    /// parameters, in the fixed order every `*_zero_order_elimination_values` method returns
    /// values in: `K0`, `volume`.
    fn zero_order_elimination_component_ids(
        kernel: &CompiledOneCompartmentZeroOrderElimination,
    ) -> Vec<SemanticId> {
        vec![kernel.k0.clone(), kernel.volume.clone()]
    }

    /// The compiled `one_compartment_zero_order_elimination` kernel's individual K0 and volume —
    /// value only, no derivatives — in `Self::zero_order_elimination_component_ids`'s fixed
    /// order. The `one_compartment_zero_order_elimination` analogue of `individual_values`.
    pub fn zero_order_elimination_values(&self, eta: &[f64]) -> Result<Vec<f64>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.zero_order_elimination_kernel()?;
        let ids = Self::zero_order_elimination_component_ids(kernel);
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| (parameter.id.clone(), parameter.value))
            .collect();
        fixed.extend(
            self.resolved_covariates
                .iter()
                .map(|(id, value)| (id.clone(), *value)),
        );
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .zip(eta.iter().copied())
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let values = ids
            .iter()
            .map(|id| {
                evaluate_individual(id, definitions, &fixed, &random, &mut cache, &mut visiting)
            })
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "one_compartment_zero_order_elimination individual K0 and volume must be \
positive and finite"
                    .into(),
            ));
        }
        Ok(values)
    }

    /// The `one_compartment_zero_order_elimination` analogue of `differentiated_individual_values`:
    /// exact forward-mode `[fixed_log; eta]` derivatives of each value
    /// `zero_order_elimination_values` returns, in the same fixed order.
    pub fn differentiated_zero_order_elimination_values(
        &self,
        eta: &[f64],
    ) -> Result<Vec<DifferentiatedValue>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.zero_order_elimination_kernel()?;
        let ids = Self::zero_order_elimination_component_ids(kernel);
        let dimension = self.fixed_parameter_ids.len() + self.eta_ids.len();
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut derivatives = vec![0.0; dimension];
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    let (d1, _, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    derivatives[index] = d1;
                }
                (
                    parameter.id.clone(),
                    ForwardValue {
                        value: parameter.value,
                        derivatives,
                    },
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut derivatives = vec![0.0; dimension];
                derivatives[self.fixed_parameter_ids.len() + index] = 1.0;
                (
                    id,
                    ForwardValue {
                        value: eta[index],
                        derivatives,
                    },
                )
            })
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let values = ids
            .iter()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !value.value.is_finite() || value.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "one_compartment_zero_order_elimination individual K0 and volume must be \
positive and finite"
                    .into(),
            ));
        }
        Ok(values
            .into_iter()
            .map(|value| DifferentiatedValue {
                value: value.value,
                fixed_log_derivatives: value.derivatives[..self.fixed_parameter_ids.len()].to_vec(),
                eta_derivatives: value.derivatives[self.fixed_parameter_ids.len()..].to_vec(),
            })
            .collect())
    }

    /// The `one_compartment_zero_order_elimination` analogue of `second_order_individual_values`:
    /// exact eta-gradient and eta-Hessian of each value `zero_order_elimination_values` returns,
    /// in the same fixed order.
    pub fn second_order_zero_order_elimination_values(
        &self,
        eta: &[f64],
    ) -> Result<Vec<SecondOrderIndividualValue>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.zero_order_elimination_kernel()?;
        let ids = Self::zero_order_elimination_component_ids(kernel);
        let dimension = self.eta_ids.len();
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                (
                    parameter.id.clone(),
                    SecondOrderDual::constant(parameter.value, dimension),
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut gradient = vec![0.0; dimension];
                gradient[index] = 1.0;
                (
                    id,
                    SecondOrderDual {
                        value: eta[index],
                        gradient,
                        hessian: vec![vec![0.0; dimension]; dimension],
                    },
                )
            })
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let values = ids
            .iter()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !value.value.is_finite() || value.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "one_compartment_zero_order_elimination individual K0 and volume must be \
positive and finite"
                    .into(),
            ));
        }
        Ok(values
            .into_iter()
            .map(|value| SecondOrderIndividualValue {
                value: value.value,
                eta_gradient: value.gradient,
                eta_hessian: value.hessian,
            })
            .collect())
    }

    /// The `one_compartment_zero_order_elimination` analogue of
    /// `joint_second_order_individual_values`: exact gradient and Hessian in the joint
    /// `[fixed_log; eta]` coordinate of each value `zero_order_elimination_values` returns, in
    /// the same fixed order.
    pub fn joint_second_order_zero_order_elimination_values(
        &self,
        eta: &[f64],
    ) -> Result<Vec<JointSecondOrderIndividualValue>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.zero_order_elimination_kernel()?;
        let ids = Self::zero_order_elimination_component_ids(kernel);
        let p = self.fixed_parameter_ids.len();
        let dimension = p + self.eta_ids.len();
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut gradient = vec![0.0; dimension];
                let mut hessian = vec![vec![0.0; dimension]; dimension];
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    let (d1, d2, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    gradient[index] = d1;
                    hessian[index][index] = d2;
                }
                (
                    parameter.id.clone(),
                    SecondOrderDual {
                        value: parameter.value,
                        gradient,
                        hessian,
                    },
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut gradient = vec![0.0; dimension];
                gradient[p + index] = 1.0;
                (
                    id,
                    SecondOrderDual {
                        value: eta[index],
                        gradient,
                        hessian: vec![vec![0.0; dimension]; dimension],
                    },
                )
            })
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let values = ids
            .iter()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !value.value.is_finite() || value.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "one_compartment_zero_order_elimination individual K0 and volume must be \
positive and finite"
                    .into(),
            ));
        }
        Ok(values
            .into_iter()
            .map(|value| JointSecondOrderIndividualValue {
                value: value.value,
                gradient: value.gradient,
                hessian: value.hessian,
            })
            .collect())
    }

    /// The `one_compartment_zero_order_elimination` analogue of
    /// `joint_higher_order_individual_values`: each value `zero_order_elimination_values`
    /// returns, as a full `HigherOrderDual` in the joint `[fixed_log; eta]` coordinate, in the
    /// same fixed order.
    pub fn joint_higher_order_zero_order_elimination_values(
        &self,
        eta: &[f64],
    ) -> Result<Vec<HigherOrderDual>> {
        self.joint_higher_order_zero_order_elimination_values_seeded(
            eta,
            &JointJetSeeding::default(),
        )
    }

    /// Same as [`Self::joint_higher_order_zero_order_elimination_values`], seeded per `seeding` (grading policy and optional fixed-effect
    /// direction column, issue #129 research question 3).
    pub fn joint_higher_order_zero_order_elimination_values_seeded(
        &self,
        eta: &[f64],
        seeding: &JointJetSeeding<'_>,
    ) -> Result<Vec<HigherOrderDual>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.zero_order_elimination_kernel()?;
        let ids = Self::zero_order_elimination_component_ids(kernel);
        let (fixed, random) = self.joint_higher_order_seeds(eta, seeding)?;
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let values = ids
            .iter()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !value.value.is_finite() || value.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "one_compartment_zero_order_elimination individual K0 and volume must be \
positive and finite"
                    .into(),
            ));
        }
        Ok(values)
    }

    /// The compiled `one_compartment_zero_order_elimination` kernel, or an explicit `Unsupported`
    /// error otherwise. The `one_compartment_zero_order_elimination` analogue of
    /// `analytical_kernel`.
    fn zero_order_elimination_kernel(&self) -> Result<&CompiledOneCompartmentZeroOrderElimination> {
        match &self.kernel {
            CompiledComponent::OneCompartmentZeroOrderElimination(kernel) => Ok(kernel),
            CompiledComponent::OneCompartmentLinear(_)
            | CompiledComponent::GenericOde(_)
            | CompiledComponent::MammillaryLinear(_)
            | CompiledComponent::OneCompartmentMichaelisMenten(_)
            | CompiledComponent::TransitAbsorptionLinear(_)
            | CompiledComponent::MatrixExponential(_) => Err(MantraError::Unsupported(
                "this function requires a one_compartment_zero_order_elimination component".into(),
            )),
        }
    }

    fn parameter_value(&self, id: &SemanticId) -> Option<f64> {
        self.model
            .parameters
            .iter()
            .find(|p| p.id == *id)
            .map(|p| p.value)
    }

    /// The compiled analytical one-compartment kernel, or an explicit `Unsupported` error for a
    /// `GenericOde` plan. Shared by the five `*_individual_values` methods below, which exist
    /// purely to feed the analytical kernel's `clearance`/`volume`/`absorption_rate` scalars into
    /// `mantra-engine`'s closed-form event loop and stay analytical-kernel-specific by design — a
    /// `GenericOde` component's derivatives are evaluated directly from its own compiled
    /// `Expression` tree via `ode_derivative_forward`, never through these structs.
    fn analytical_kernel(&self) -> Result<&CompiledOneCompartment> {
        match &self.kernel {
            CompiledComponent::OneCompartmentLinear(kernel) => Ok(kernel),
            CompiledComponent::GenericOde(_) => Err(MantraError::Unsupported(
                "generic_ode components do not support individual_values, \
differentiated_individual_values, second_order_individual_values, \
joint_second_order_individual_values, or joint_higher_order_individual_values; \
ODE derivatives are evaluated directly via ExecutableModelPlan::ode_derivative_forward \
(see issue #29)"
                    .into(),
            )),
            CompiledComponent::MammillaryLinear(_) => Err(MantraError::Unsupported(
                "mammillary_linear components do not support individual_values, \
differentiated_individual_values, second_order_individual_values, \
joint_second_order_individual_values, or joint_higher_order_individual_values; use the \
mammillary_values/differentiated_mammillary_values/second_order_mammillary_values/\
joint_second_order_mammillary_values/joint_higher_order_mammillary_values family instead \
(see issue #32)"
                    .into(),
            )),
            CompiledComponent::OneCompartmentMichaelisMenten(_) => Err(MantraError::Unsupported(
                "one_compartment_michaelis_menten components do not support individual_values, \
differentiated_individual_values, second_order_individual_values, \
joint_second_order_individual_values, or joint_higher_order_individual_values; use the \
michaelis_menten_values/differentiated_michaelis_menten_values/\
second_order_michaelis_menten_values/joint_second_order_michaelis_menten_values/\
joint_higher_order_michaelis_menten_values family instead (see issue #32)"
                    .into(),
            )),
            CompiledComponent::OneCompartmentZeroOrderElimination(_) => {
                Err(MantraError::Unsupported(
                    "one_compartment_zero_order_elimination components do not support \
individual_values, differentiated_individual_values, second_order_individual_values, \
joint_second_order_individual_values, or joint_higher_order_individual_values; use the \
zero_order_elimination_values/differentiated_zero_order_elimination_values/\
second_order_zero_order_elimination_values/joint_second_order_zero_order_elimination_values/\
joint_higher_order_zero_order_elimination_values family instead (see issue #63)"
                        .into(),
                ))
            }
            CompiledComponent::TransitAbsorptionLinear(_) => Err(MantraError::Unsupported(
                "transit_absorption_linear components do not support individual_values, \
differentiated_individual_values, second_order_individual_values, \
joint_second_order_individual_values, or joint_higher_order_individual_values; use the \
transit_absorption_values/differentiated_transit_absorption_values/\
second_order_transit_absorption_values/joint_second_order_transit_absorption_values/\
higher_order_dual_transit_absorption_values family instead (see issue #62)"
                    .into(),
            )),
            CompiledComponent::MatrixExponential(_) => Err(MantraError::Unsupported(
                "matrix_exponential components do not support individual_values, \
differentiated_individual_values, second_order_individual_values, \
joint_second_order_individual_values, or joint_higher_order_individual_values; use the \
matrix_exponential_values family instead (see issue #37)"
                    .into(),
            )),
        }
    }

    /// The compiled `transit_absorption_linear` kernel, or an explicit `Unsupported` error otherwise.
    fn transit_absorption_kernel(&self) -> Result<&CompiledTransitAbsorptionLinear> {
        match &self.kernel {
            CompiledComponent::TransitAbsorptionLinear(kernel) => Ok(kernel),
            _ => Err(MantraError::Unsupported(
                "this function requires a transit_absorption_linear component".into(),
            )),
        }
    }

    /// The compiled `matrix_exponential` kernel, or an explicit `Unsupported` error otherwise.
    pub fn matrix_exponential_kernel(&self) -> Result<&CompiledMatrixExponential> {
        match &self.kernel {
            CompiledComponent::MatrixExponential(kernel) => Ok(kernel),
            _ => Err(MantraError::Unsupported(
                "this function requires a matrix_exponential component".into(),
            )),
        }
    }

    /// Evaluates individual parameter values (value only, no derivatives) for a `TransitAbsorptionLinear` component.
    pub fn transit_absorption_values(&self, eta: &[f64]) -> Result<TransitAbsorptionValues<f64>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.transit_absorption_kernel()?;
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| (parameter.id.clone(), parameter.value))
            .collect();
        fixed.extend(
            self.resolved_covariates
                .iter()
                .map(|(id, value)| (id.clone(), *value)),
        );
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .zip(eta.iter().copied())
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();

        let central_clearance = evaluate_individual(
            &kernel.central_clearance,
            definitions,
            &fixed,
            &random,
            &mut cache,
            &mut visiting,
        )?;
        let central_volume = evaluate_individual(
            &kernel.central_volume,
            definitions,
            &fixed,
            &random,
            &mut cache,
            &mut visiting,
        )?;
        let mut peripherals = Vec::with_capacity(kernel.peripherals.len());
        for p in &kernel.peripherals {
            let cl = evaluate_individual(
                &p.clearance,
                definitions,
                &fixed,
                &random,
                &mut cache,
                &mut visiting,
            )?;
            let v = evaluate_individual(
                &p.volume,
                definitions,
                &fixed,
                &random,
                &mut cache,
                &mut visiting,
            )?;
            peripherals.push((cl, v));
        }
        let (transit_rate, transit_shape, bioavailability) = match &kernel.absorption {
            CompiledAbsorptionModel::Transit {
                rate,
                n,
                bioavailability,
            } => {
                let ktr = evaluate_individual(
                    rate,
                    definitions,
                    &fixed,
                    &random,
                    &mut cache,
                    &mut visiting,
                )?;
                let shape = match n {
                    CompiledTransitShape::Fixed(v) => *v,
                    CompiledTransitShape::Parameter(param_id) => evaluate_individual(
                        param_id,
                        definitions,
                        &fixed,
                        &random,
                        &mut cache,
                        &mut visiting,
                    )?,
                };
                let bio = match bioavailability {
                    Some(bio_id) => Some(evaluate_individual(
                        bio_id,
                        definitions,
                        &fixed,
                        &random,
                        &mut cache,
                        &mut visiting,
                    )?),
                    None => None,
                };
                (ktr, shape, bio)
            }
        };

        if !central_clearance.is_finite()
            || central_clearance <= 0.0
            || !central_volume.is_finite()
            || central_volume <= 0.0
            || !transit_rate.is_finite()
            || transit_rate <= 0.0
            || !transit_shape.is_finite()
            || transit_shape <= 0.0
            || peripherals
                .iter()
                .any(|(cl, v)| !cl.is_finite() || *cl <= 0.0 || !v.is_finite() || *v <= 0.0)
            || bioavailability.is_some_and(|b| !b.is_finite() || b <= 0.0)
        {
            return Err(MantraError::Numerical(
                "transit_absorption_linear individual parameters must be positive and finite"
                    .into(),
            ));
        }

        Ok(TransitAbsorptionValues {
            central_clearance,
            central_volume,
            peripherals,
            transit_rate,
            transit_shape,
            bioavailability,
        })
    }

    /// Evaluates individual parameter values and exact forward-mode `[fixed_log; eta]` derivatives.
    pub fn differentiated_transit_absorption_values(
        &self,
        eta: &[f64],
    ) -> Result<TransitAbsorptionValues<DifferentiatedValue>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.transit_absorption_kernel()?;
        let p = self.fixed_parameter_ids.len();
        let dimension = p + self.eta_ids.len();
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut derivatives = vec![0.0; dimension];
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    let (d1, _, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    derivatives[index] = d1;
                }
                (
                    parameter.id.clone(),
                    ForwardValue {
                        value: parameter.value,
                        derivatives,
                    },
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut derivatives = vec![0.0; dimension];
                derivatives[p + index] = 1.0;
                (
                    id,
                    ForwardValue {
                        value: eta[index],
                        derivatives,
                    },
                )
            })
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();

        let to_diff = |fv: ForwardValue| DifferentiatedValue {
            value: fv.value,
            fixed_log_derivatives: fv.derivatives[..p].to_vec(),
            eta_derivatives: fv.derivatives[p..].to_vec(),
        };

        let central_clearance = to_diff(evaluate_individual_forward(
            &kernel.central_clearance,
            definitions,
            &fixed,
            &random,
            &state,
            &mut cache,
            &mut visiting,
        )?);
        let central_volume = to_diff(evaluate_individual_forward(
            &kernel.central_volume,
            definitions,
            &fixed,
            &random,
            &state,
            &mut cache,
            &mut visiting,
        )?);
        let mut peripherals = Vec::with_capacity(kernel.peripherals.len());
        for periph in &kernel.peripherals {
            let cl = to_diff(evaluate_individual_forward(
                &periph.clearance,
                definitions,
                &fixed,
                &random,
                &state,
                &mut cache,
                &mut visiting,
            )?);
            let v = to_diff(evaluate_individual_forward(
                &periph.volume,
                definitions,
                &fixed,
                &random,
                &state,
                &mut cache,
                &mut visiting,
            )?);
            peripherals.push((cl, v));
        }

        let (transit_rate, transit_shape, bioavailability) = match &kernel.absorption {
            CompiledAbsorptionModel::Transit {
                rate,
                n,
                bioavailability,
            } => {
                let ktr = to_diff(evaluate_individual_forward(
                    rate,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )?);
                let shape = match n {
                    CompiledTransitShape::Fixed(val) => DifferentiatedValue {
                        value: *val,
                        fixed_log_derivatives: vec![0.0; p],
                        eta_derivatives: vec![0.0; self.eta_ids.len()],
                    },
                    CompiledTransitShape::Parameter(param_id) => {
                        to_diff(evaluate_individual_forward(
                            param_id,
                            definitions,
                            &fixed,
                            &random,
                            &state,
                            &mut cache,
                            &mut visiting,
                        )?)
                    }
                };
                let bio = match bioavailability {
                    Some(bio_id) => Some(to_diff(evaluate_individual_forward(
                        bio_id,
                        definitions,
                        &fixed,
                        &random,
                        &state,
                        &mut cache,
                        &mut visiting,
                    )?)),
                    None => None,
                };
                (ktr, shape, bio)
            }
        };

        if !central_clearance.value.is_finite()
            || central_clearance.value <= 0.0
            || !central_volume.value.is_finite()
            || central_volume.value <= 0.0
            || !transit_rate.value.is_finite()
            || transit_rate.value <= 0.0
            || !transit_shape.value.is_finite()
            || transit_shape.value <= 0.0
            || peripherals.iter().any(|(cl, v)| {
                !cl.value.is_finite() || cl.value <= 0.0 || !v.value.is_finite() || v.value <= 0.0
            })
            || bioavailability
                .as_ref()
                .is_some_and(|b| !b.value.is_finite() || b.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "transit_absorption_linear individual parameters must be positive and finite"
                    .into(),
            ));
        }

        Ok(TransitAbsorptionValues {
            central_clearance,
            central_volume,
            peripherals,
            transit_rate,
            transit_shape,
            bioavailability,
        })
    }

    /// Evaluates individual parameter values and exact second-order eta derivatives.
    pub fn second_order_transit_absorption_values(
        &self,
        eta: &[f64],
    ) -> Result<TransitAbsorptionValues<SecondOrderIndividualValue>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.transit_absorption_kernel()?;
        let dimension = self.eta_ids.len();
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                (
                    parameter.id.clone(),
                    SecondOrderDual::constant(parameter.value, dimension),
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut gradient = vec![0.0; dimension];
                gradient[index] = 1.0;
                (
                    id,
                    SecondOrderDual {
                        value: eta[index],
                        gradient,
                        hessian: vec![vec![0.0; dimension]; dimension],
                    },
                )
            })
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();

        let to_second = |v: SecondOrderDual| SecondOrderIndividualValue {
            value: v.value,
            eta_gradient: v.gradient,
            eta_hessian: v.hessian,
        };

        let central_clearance = to_second(evaluate_individual_forward(
            &kernel.central_clearance,
            definitions,
            &fixed,
            &random,
            &state,
            &mut cache,
            &mut visiting,
        )?);
        let central_volume = to_second(evaluate_individual_forward(
            &kernel.central_volume,
            definitions,
            &fixed,
            &random,
            &state,
            &mut cache,
            &mut visiting,
        )?);
        let mut peripherals = Vec::with_capacity(kernel.peripherals.len());
        for periph in &kernel.peripherals {
            let cl = to_second(evaluate_individual_forward(
                &periph.clearance,
                definitions,
                &fixed,
                &random,
                &state,
                &mut cache,
                &mut visiting,
            )?);
            let v = to_second(evaluate_individual_forward(
                &periph.volume,
                definitions,
                &fixed,
                &random,
                &state,
                &mut cache,
                &mut visiting,
            )?);
            peripherals.push((cl, v));
        }

        let (transit_rate, transit_shape, bioavailability) = match &kernel.absorption {
            CompiledAbsorptionModel::Transit {
                rate,
                n,
                bioavailability,
            } => {
                let ktr = to_second(evaluate_individual_forward(
                    rate,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )?);
                let shape = match n {
                    CompiledTransitShape::Fixed(val) => SecondOrderIndividualValue {
                        value: *val,
                        eta_gradient: vec![0.0; dimension],
                        eta_hessian: vec![vec![0.0; dimension]; dimension],
                    },
                    CompiledTransitShape::Parameter(param_id) => {
                        to_second(evaluate_individual_forward(
                            param_id,
                            definitions,
                            &fixed,
                            &random,
                            &state,
                            &mut cache,
                            &mut visiting,
                        )?)
                    }
                };
                let bio = match bioavailability {
                    Some(bio_id) => Some(to_second(evaluate_individual_forward(
                        bio_id,
                        definitions,
                        &fixed,
                        &random,
                        &state,
                        &mut cache,
                        &mut visiting,
                    )?)),
                    None => None,
                };
                (ktr, shape, bio)
            }
        };

        if !central_clearance.value.is_finite()
            || central_clearance.value <= 0.0
            || !central_volume.value.is_finite()
            || central_volume.value <= 0.0
            || !transit_rate.value.is_finite()
            || transit_rate.value <= 0.0
            || !transit_shape.value.is_finite()
            || transit_shape.value <= 0.0
            || peripherals.iter().any(|(cl, v)| {
                !cl.value.is_finite() || cl.value <= 0.0 || !v.value.is_finite() || v.value <= 0.0
            })
            || bioavailability
                .as_ref()
                .is_some_and(|b| !b.value.is_finite() || b.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "transit_absorption_linear individual parameters must be positive and finite"
                    .into(),
            ));
        }

        Ok(TransitAbsorptionValues {
            central_clearance,
            central_volume,
            peripherals,
            transit_rate,
            transit_shape,
            bioavailability,
        })
    }

    /// Evaluates individual parameter values and exact joint `[fixed_log; eta]` second-order derivatives.
    pub fn joint_second_order_transit_absorption_values(
        &self,
        eta: &[f64],
    ) -> Result<TransitAbsorptionValues<JointSecondOrderIndividualValue>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.transit_absorption_kernel()?;
        let dimension = self.fixed_parameter_ids.len() + self.eta_ids.len();
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut gradient = vec![0.0; dimension];
                let mut hessian = vec![vec![0.0; dimension]; dimension];
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    let (d1, d2, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    gradient[index] = d1;
                    hessian[index][index] = d2;
                }
                (
                    parameter.id.clone(),
                    SecondOrderDual {
                        value: parameter.value,
                        gradient,
                        hessian,
                    },
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut gradient = vec![0.0; dimension];
                gradient[self.fixed_parameter_ids.len() + index] = 1.0;
                (
                    id,
                    SecondOrderDual {
                        value: eta[index],
                        gradient,
                        hessian: vec![vec![0.0; dimension]; dimension],
                    },
                )
            })
            .collect();
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();

        let to_joint = |v: SecondOrderDual| JointSecondOrderIndividualValue {
            value: v.value,
            gradient: v.gradient,
            hessian: v.hessian,
        };

        let central_clearance = to_joint(evaluate_individual_forward(
            &kernel.central_clearance,
            definitions,
            &fixed,
            &random,
            &state,
            &mut cache,
            &mut visiting,
        )?);
        let central_volume = to_joint(evaluate_individual_forward(
            &kernel.central_volume,
            definitions,
            &fixed,
            &random,
            &state,
            &mut cache,
            &mut visiting,
        )?);
        let mut peripherals = Vec::with_capacity(kernel.peripherals.len());
        for periph in &kernel.peripherals {
            let cl = to_joint(evaluate_individual_forward(
                &periph.clearance,
                definitions,
                &fixed,
                &random,
                &state,
                &mut cache,
                &mut visiting,
            )?);
            let v = to_joint(evaluate_individual_forward(
                &periph.volume,
                definitions,
                &fixed,
                &random,
                &state,
                &mut cache,
                &mut visiting,
            )?);
            peripherals.push((cl, v));
        }

        let (transit_rate, transit_shape, bioavailability) = match &kernel.absorption {
            CompiledAbsorptionModel::Transit {
                rate,
                n,
                bioavailability,
            } => {
                let ktr = to_joint(evaluate_individual_forward(
                    rate,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )?);
                let shape = match n {
                    CompiledTransitShape::Fixed(val) => JointSecondOrderIndividualValue {
                        value: *val,
                        gradient: vec![0.0; dimension],
                        hessian: vec![vec![0.0; dimension]; dimension],
                    },
                    CompiledTransitShape::Parameter(param_id) => {
                        to_joint(evaluate_individual_forward(
                            param_id,
                            definitions,
                            &fixed,
                            &random,
                            &state,
                            &mut cache,
                            &mut visiting,
                        )?)
                    }
                };
                let bio = match bioavailability {
                    Some(bio_id) => Some(to_joint(evaluate_individual_forward(
                        bio_id,
                        definitions,
                        &fixed,
                        &random,
                        &state,
                        &mut cache,
                        &mut visiting,
                    )?)),
                    None => None,
                };
                (ktr, shape, bio)
            }
        };

        if !central_clearance.value.is_finite()
            || central_clearance.value <= 0.0
            || !central_volume.value.is_finite()
            || central_volume.value <= 0.0
            || !transit_rate.value.is_finite()
            || transit_rate.value <= 0.0
            || !transit_shape.value.is_finite()
            || transit_shape.value <= 0.0
            || peripherals.iter().any(|(cl, v)| {
                !cl.value.is_finite() || cl.value <= 0.0 || !v.value.is_finite() || v.value <= 0.0
            })
            || bioavailability
                .as_ref()
                .is_some_and(|b| !b.value.is_finite() || b.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "transit_absorption_linear individual parameters must be positive and finite"
                    .into(),
            ));
        }

        Ok(TransitAbsorptionValues {
            central_clearance,
            central_volume,
            peripherals,
            transit_rate,
            transit_shape,
            bioavailability,
        })
    }

    /// Evaluates individual parameter values and exact joint `[fixed_log; eta]` higher-order dual tensors.
    pub fn higher_order_dual_transit_absorption_values(
        &self,
        eta: &[f64],
    ) -> Result<TransitAbsorptionValues<HigherOrderDual>> {
        self.higher_order_dual_transit_absorption_values_seeded(eta, &JointJetSeeding::default())
    }

    /// Same as [`Self::higher_order_dual_transit_absorption_values`], seeded per `seeding` (grading policy and optional fixed-effect
    /// direction column, issue #129 research question 3).
    pub fn higher_order_dual_transit_absorption_values_seeded(
        &self,
        eta: &[f64],
        seeding: &JointJetSeeding<'_>,
    ) -> Result<TransitAbsorptionValues<HigherOrderDual>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let kernel = self.transit_absorption_kernel()?;
        let (fixed, random) = self.joint_higher_order_seeds(eta, seeding)?;
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();

        let central_clearance = evaluate_individual_forward(
            &kernel.central_clearance,
            definitions,
            &fixed,
            &random,
            &state,
            &mut cache,
            &mut visiting,
        )?;
        let central_volume = evaluate_individual_forward(
            &kernel.central_volume,
            definitions,
            &fixed,
            &random,
            &state,
            &mut cache,
            &mut visiting,
        )?;
        let mut peripherals = Vec::with_capacity(kernel.peripherals.len());
        for periph in &kernel.peripherals {
            let cl = evaluate_individual_forward(
                &periph.clearance,
                definitions,
                &fixed,
                &random,
                &state,
                &mut cache,
                &mut visiting,
            )?;
            let v = evaluate_individual_forward(
                &periph.volume,
                definitions,
                &fixed,
                &random,
                &state,
                &mut cache,
                &mut visiting,
            )?;
            peripherals.push((cl, v));
        }

        let (transit_rate, transit_shape, bioavailability) = match &kernel.absorption {
            CompiledAbsorptionModel::Transit {
                rate,
                n,
                bioavailability,
            } => {
                let ktr = evaluate_individual_forward(
                    rate,
                    definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )?;
                let shape = match n {
                    CompiledTransitShape::Fixed(val) => {
                        HigherOrderDual::constant(*val, central_clearance.dimension())
                    }
                    CompiledTransitShape::Parameter(param_id) => evaluate_individual_forward(
                        param_id,
                        definitions,
                        &fixed,
                        &random,
                        &state,
                        &mut cache,
                        &mut visiting,
                    )?,
                };
                let bio = match bioavailability {
                    Some(bio_id) => Some(evaluate_individual_forward(
                        bio_id,
                        definitions,
                        &fixed,
                        &random,
                        &state,
                        &mut cache,
                        &mut visiting,
                    )?),
                    None => None,
                };
                (ktr, shape, bio)
            }
        };

        if !central_clearance.value.is_finite()
            || central_clearance.value <= 0.0
            || !central_volume.value.is_finite()
            || central_volume.value <= 0.0
            || !transit_rate.value.is_finite()
            || transit_rate.value <= 0.0
            || !transit_shape.value.is_finite()
            || transit_shape.value <= 0.0
            || peripherals.iter().any(|(cl, v)| {
                !cl.value.is_finite() || cl.value <= 0.0 || !v.value.is_finite() || v.value <= 0.0
            })
            || bioavailability
                .as_ref()
                .is_some_and(|b| !b.value.is_finite() || b.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "transit_absorption_linear individual parameters must be positive and finite"
                    .into(),
            ));
        }

        Ok(TransitAbsorptionValues {
            central_clearance,
            central_volume,
            peripherals,
            transit_rate,
            transit_shape,
            bioavailability,
        })
    }

    /// The compiled `mammillary_linear` kernel, or an explicit `Unsupported` error otherwise.
    /// The `mammillary_linear` analogue of `analytical_kernel`.
    fn mammillary_kernel(&self) -> Result<&CompiledMammillaryLinear> {
        match &self.kernel {
            CompiledComponent::MammillaryLinear(kernel) => Ok(kernel),
            CompiledComponent::OneCompartmentLinear(_)
            | CompiledComponent::GenericOde(_)
            | CompiledComponent::OneCompartmentMichaelisMenten(_)
            | CompiledComponent::OneCompartmentZeroOrderElimination(_)
            | CompiledComponent::TransitAbsorptionLinear(_)
            | CompiledComponent::MatrixExponential(_) => Err(MantraError::Unsupported(
                "this function requires a mammillary_linear component".into(),
            )),
        }
    }

    /// The compiled `one_compartment_michaelis_menten` kernel, or an explicit `Unsupported` error
    /// otherwise. The `one_compartment_michaelis_menten` analogue of `analytical_kernel`.
    fn michaelis_menten_kernel(&self) -> Result<&CompiledOneCompartmentMichaelisMenten> {
        match &self.kernel {
            CompiledComponent::OneCompartmentMichaelisMenten(kernel) => Ok(kernel),
            CompiledComponent::OneCompartmentLinear(_)
            | CompiledComponent::GenericOde(_)
            | CompiledComponent::MammillaryLinear(_)
            | CompiledComponent::OneCompartmentZeroOrderElimination(_)
            | CompiledComponent::TransitAbsorptionLinear(_)
            | CompiledComponent::MatrixExponential(_) => Err(MantraError::Unsupported(
                "this function requires a one_compartment_michaelis_menten component".into(),
            )),
        }
    }

    /// The semantic ids of a `mammillary_linear` kernel's individual parameters, in the fixed
    /// order every `*_mammillary_values` method returns values in: central clearance, central
    /// volume, then each peripheral's clearance and volume in declaration order, then each
    /// depot's rate constant followed by its dose fraction (only if declared) in declaration
    /// order — see `mantra_engine::mammillary::unpack`, which splits this same flat order back
    /// apart using `kernel.depots`' `dose_fraction: Option<_>` shape as the guide.
    fn mammillary_component_ids(kernel: &CompiledMammillaryLinear) -> Vec<SemanticId> {
        let mut ids = vec![
            kernel.central_clearance.clone(),
            kernel.central_volume.clone(),
        ];
        for peripheral in &kernel.peripherals {
            ids.push(peripheral.clearance.clone());
            ids.push(peripheral.volume.clone());
        }
        match &kernel.dosing {
            MammillaryDosing::Direct { .. } => {}
            MammillaryDosing::Depot { depots } => {
                for depot in depots {
                    ids.push(depot.rate_constant.clone());
                    if let Some(dose_fraction) = &depot.dose_fraction {
                        // An event-scoped fraction has no value up front (issue #99).
                        if !kernel.event_scoped_fractions.contains(dose_fraction) {
                            ids.push(dose_fraction.clone());
                        }
                    }
                }
            }
            MammillaryDosing::Absorption { model: absorption } => {
                for source in absorption.dose_value_sources() {
                    if let DoseValueSource::Individual { id } = source {
                        // An event-scoped source has no value up front (issue #99 Part B): the
                        // engine resolves it from the pre-dose amounts at each dose.
                        if !kernel.event_scoped_absorption.contains(id) {
                            ids.push(id.clone());
                        }
                    }
                }
            }
        }
        ids
    }

    /// One `GenericOde` compartment's derivative expression, evaluated at the given state and
    /// coordinate seeding. Validates `self.kernel` is `GenericOde`; the analogue of
    /// `analytical_kernel` on the ODE side of the component-kind dispatch. This is the sole
    /// mantra-engine-facing entry point into the (crate-private) `Expression`/`DualNumber`
    /// evaluator for the generic-ODE path: mantra-model owns expression evaluation including
    /// `State` leaves, mantra-engine owns event timing, segment boundaries, and diffsol wiring.
    pub fn ode_derivative_forward<T: DualNumber>(
        &self,
        compartment_index: usize,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        state: &BTreeMap<SemanticId, T>,
    ) -> Result<T> {
        let kernel = match &self.kernel {
            CompiledComponent::GenericOde(kernel) => kernel,
            CompiledComponent::OneCompartmentLinear(_)
            | CompiledComponent::MammillaryLinear(_)
            | CompiledComponent::OneCompartmentMichaelisMenten(_)
            | CompiledComponent::OneCompartmentZeroOrderElimination(_)
            | CompiledComponent::TransitAbsorptionLinear(_)
            | CompiledComponent::MatrixExponential(_) => {
                return Err(MantraError::Unsupported(
                    "ode_derivative_forward requires a generic_ode component".into(),
                ))
            }
        };
        let expression = kernel.derivatives.get(compartment_index).ok_or_else(|| {
            MantraError::Validation(format!(
                "compartment index {compartment_index} out of range for generic_ode component {}",
                kernel.id.0
            ))
        })?;
        let definitions = &self.individual_parameter_definitions;
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        evaluate_expression_forward(
            expression,
            definitions,
            fixed,
            random,
            state,
            &mut cache,
            &mut visiting,
            None,
        )
    }

    /// Issue #136: evaluates every compartment's derivative for a `generic_ode` component in one
    /// pass over its precompiled `GenericOdeTape`, writing each op's result into `scratch[slot]`
    /// (resized to the tape's length on first use, then reused — no reallocation across calls of
    /// the same length). Replaces `ode_derivative_forward`'s per-compartment
    /// map-lookup/tree-walk/`cache`+`visiting` construction; read a compartment's result back with
    /// `ode_tape_compartment`. Cross-compartment common-subexpression sharing (issue #136 item 3)
    /// falls directly out of every compartment's derivative having been lowered into the *same*
    /// tape at compile time — a subexpression shared by two compartments is one slot, computed
    /// once here, not once per compartment.
    pub fn ode_tape_forward<T: DualNumber>(
        &self,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        state: &BTreeMap<SemanticId, T>,
        scratch: &mut Vec<T>,
    ) -> Result<()> {
        let kernel = match &self.kernel {
            CompiledComponent::GenericOde(kernel) => kernel,
            CompiledComponent::OneCompartmentLinear(_)
            | CompiledComponent::MammillaryLinear(_)
            | CompiledComponent::OneCompartmentMichaelisMenten(_)
            | CompiledComponent::OneCompartmentZeroOrderElimination(_)
            | CompiledComponent::TransitAbsorptionLinear(_)
            | CompiledComponent::MatrixExponential(_) => {
                return Err(MantraError::Unsupported(
                    "ode_tape_forward requires a generic_ode component".into(),
                ))
            }
        };
        let dimension = fixed
            .values()
            .next()
            .or_else(|| random.values().next())
            .or_else(|| state.values().next())
            .map_or(0, |value| value.dimension());
        let op_count = kernel.tape.ops.len();
        if scratch.len() != op_count {
            *scratch = vec![T::constant(0.0, dimension); op_count];
        }
        for slot in 0..op_count {
            let value = execute_tape_op(
                &kernel.tape.ops[slot],
                &scratch[..slot],
                dimension,
                fixed,
                random,
                state,
            )?;
            scratch[slot] = value;
        }
        Ok(())
    }

    /// Reads compartment `compartment_index`'s derivative out of a `scratch` buffer already
    /// populated by `ode_tape_forward`.
    pub fn ode_tape_compartment<'a, T: DualNumber>(
        &self,
        scratch: &'a [T],
        compartment_index: usize,
    ) -> Result<&'a T> {
        let kernel = match &self.kernel {
            CompiledComponent::GenericOde(kernel) => kernel,
            CompiledComponent::OneCompartmentLinear(_)
            | CompiledComponent::MammillaryLinear(_)
            | CompiledComponent::OneCompartmentMichaelisMenten(_)
            | CompiledComponent::OneCompartmentZeroOrderElimination(_)
            | CompiledComponent::TransitAbsorptionLinear(_)
            | CompiledComponent::MatrixExponential(_) => {
                return Err(MantraError::Unsupported(
                    "ode_tape_compartment requires a generic_ode component".into(),
                ))
            }
        };
        let slot = kernel
            .tape
            .output_slot
            .get(compartment_index)
            .ok_or_else(|| {
                MantraError::Validation(format!(
                "compartment index {compartment_index} out of range for generic_ode component {}",
                kernel.id.0
            ))
            })?;
        Ok(&scratch[*slot])
    }

    /// The declared initial compartment amounts (issue #105), one slot per
    /// `kernel.compartment_names()` entry: `None` for an undeclared compartment (exactly zero, no
    /// sensitivity), `Some` for a declared literal (a constant carrying no derivative) or an
    /// individual-parameter expression evaluated at the given coordinate seeding. Generic over the
    /// dual-number order, so a parameter-valued baseline carries exact first/second/third-order
    /// sensitivities through the same chain rule as every other individual quantity. Empty when the
    /// model declares no `initial_state`. `dimension` is the derivative dimension of `T`.
    pub fn initial_state_forward<T: DualNumber>(
        &self,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        dimension: usize,
    ) -> Result<Vec<Option<T>>> {
        if self.initial_state.is_empty() {
            return Ok(Vec::new());
        }
        let mut amounts: Vec<Option<T>> = vec![None; self.kernel.compartment_names().len()];
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        for entry in &self.initial_state {
            let value = match &entry.source {
                InitialValueSource::Literal { value } => T::constant(*value, dimension),
                InitialValueSource::Individual { id } => evaluate_individual_forward(
                    id,
                    definitions,
                    fixed,
                    random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )?,
            };
            if !value.value().is_finite() || value.value() < 0.0 {
                return Err(MantraError::Numerical(format!(
                    "initial amount for compartment {} must be finite and non-negative; got {}",
                    entry.compartment,
                    value.value()
                )));
            }
            amounts[entry.index] = Some(value);
        }
        Ok(amounts)
    }

    /// Evaluates individual parameter values and exact forward sensitivities for a `MatrixExponential`
    /// component given seeded fixed and random effect maps.
    pub fn matrix_exponential_values_forward<T: DualNumber>(
        &self,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
    ) -> Result<MatrixExponentialValues<T>> {
        let kernel = self.matrix_exponential_kernel()?;
        let definitions = &self.individual_parameter_definitions;
        let state = BTreeMap::new();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();

        let mut transfers = Vec::with_capacity(kernel.transfers.len());
        for t in &kernel.transfers {
            let rate = evaluate_individual_forward(
                &t.rate,
                definitions,
                fixed,
                random,
                &state,
                &mut cache,
                &mut visiting,
            )?;
            if !rate.value().is_finite() || rate.value() < 0.0 {
                return Err(MantraError::Numerical(format!(
                    "matrix_exponential transfer rate {} must be non-negative and finite; got {}",
                    t.rate.0,
                    rate.value()
                )));
            }
            transfers.push((t.from_index, t.to_index, rate));
        }

        let mut eliminations = Vec::with_capacity(kernel.eliminations.len());
        for e in &kernel.eliminations {
            let rate = evaluate_individual_forward(
                &e.rate,
                definitions,
                fixed,
                random,
                &state,
                &mut cache,
                &mut visiting,
            )?;
            if !rate.value().is_finite() || rate.value() < 0.0 {
                return Err(MantraError::Numerical(format!(
                    "matrix_exponential elimination rate {} must be non-negative and finite; got {}",
                    e.rate.0,
                    rate.value()
                )));
            }
            eliminations.push((e.compartment_index, rate));
        }

        Ok(MatrixExponentialValues {
            transfers,
            eliminations,
        })
    }

    /// Evaluates individual parameter values (value only, no derivatives) for a `MatrixExponential` component.
    pub fn matrix_exponential_values(&self, eta: &[f64]) -> Result<MatrixExponentialValues<f64>> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let mut fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|p| (p.id.clone(), ForwardValue::constant(p.value, 0)))
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .zip(eta.iter().map(|&e| ForwardValue::constant(e, 0)))
            .collect();
        let dual_values = self.matrix_exponential_values_forward(&fixed, &random)?;
        Ok(MatrixExponentialValues {
            transfers: dual_values
                .transfers
                .into_iter()
                .map(|(from, to, r)| (from, to, r.value))
                .collect(),
            eliminations: dual_values
                .eliminations
                .into_iter()
                .map(|(c, r)| (c, r.value))
                .collect(),
        })
    }
}

/// A coordinate-declared component contract: any type that can carry a value plus enough
/// derivative information through the small arithmetic/transcendental primitive set the
/// executable expression grammar (`Expression`) and the analytical event-propagation kernels are
/// built from (`+ - * / scale exp log`). `ForwardValue` (first order) and `SecondOrderDual`
/// (second order) are the two implementors today; a future closed-form multi-compartment kernel
/// could implement this trait the same way. This is *not* the seam a future arbitrary-ODE
/// executor (#4) would use directly — such an executor would almost certainly integrate
/// forward-sensitivity or adjoint equations rather than propagate dual numbers through a solver.
/// What must generalize instead is the *output shape* downstream code consumes (a value, its
/// gradient, and — where second order is needed — its Hessian, in the plan's declared
/// coordinate order): whatever mechanism a future component executor uses internally, it only
/// needs to produce that shape for `mantra-engine`'s objective-assembly code to consume it
/// unchanged.
pub trait DualNumber: Clone {
    fn constant(value: f64, dimension: usize) -> Self;
    fn value(&self) -> f64;
    fn dimension(&self) -> usize;
    fn add(&self, other: &Self) -> Self;
    fn subtract(&self, other: &Self) -> Self;
    fn multiply(&self, other: &Self) -> Self;
    fn divide(&self, other: &Self) -> Self;
    fn scale(&self, factor: f64) -> Self;
    fn exp(&self) -> Self;
    fn log(&self) -> Result<Self>;
    fn sin(&self) -> Self;
    fn cos(&self) -> Self;
    fn asin(&self) -> Result<Self>;
    fn atan(&self) -> Self;
    fn sqrt(&self) -> Result<Self>;
    fn abs(&self) -> Self;
    fn lgamma(&self) -> Result<Self>;
    fn digamma(&self) -> Result<Self>;
    fn special_unary(&self, op: SpecialUnary) -> Result<Self>;
    fn min(&self, other: &Self) -> Self;
    fn max(&self, other: &Self) -> Self;
    fn is_finite(&self) -> bool;

    // Ownership-aware counterparts let large derivative carriers reuse the consumed left-hand
    // side's storage. Defaults preserve the existing contract for lightweight implementors.
    fn add_owned(self, other: &Self) -> Self {
        self.add(other)
    }
    fn subtract_owned(self, other: &Self) -> Self {
        self.subtract(other)
    }
    fn multiply_owned(self, other: &Self) -> Self {
        self.multiply(other)
    }
    fn divide_owned(self, other: &Self) -> Self {
        self.divide(other)
    }
    fn scale_owned(self, factor: f64) -> Self {
        self.scale(factor)
    }
    fn exp_owned(self) -> Self {
        self.exp()
    }
    fn log_owned(self) -> Result<Self> {
        self.log()
    }
    fn sin_owned(self) -> Self {
        self.sin()
    }
    fn cos_owned(self) -> Self {
        self.cos()
    }
    fn asin_owned(self) -> Result<Self> {
        self.asin()
    }
    fn atan_owned(self) -> Self {
        self.atan()
    }
    fn sqrt_owned(self) -> Result<Self> {
        self.sqrt()
    }
    fn abs_owned(self) -> Self {
        self.abs()
    }
    fn lgamma_owned(self) -> Result<Self> {
        self.lgamma()
    }
    fn digamma_owned(self) -> Result<Self> {
        self.digamma()
    }
    fn special_unary_owned(self, op: SpecialUnary) -> Result<Self> {
        self.special_unary(op)
    }
    fn min_owned(self, other: &Self) -> Self {
        self.min(other)
    }
    fn max_owned(self, other: &Self) -> Self {
        self.max(other)
    }

    /// `self + c` for a plain scalar literal `c`. The default preserves the current
    /// `add_owned(&Self::constant(c, ..))` behavior exactly for any implementor that doesn't
    /// override it. Implementors whose derivative carrier is expensive to allocate at full width
    /// (see `HigherOrderDual`) should override this: a constant's derivative is zero at every
    /// order, so adding one can never change any derivative entry, only `value()` — no derivative
    /// storage needs to be touched, let alone freshly allocated (issue #123).
    fn add_scalar_owned(self, c: f64) -> Self {
        let dimension = self.dimension();
        self.add_owned(&Self::constant(c, dimension))
    }
}

/// Closed-form derivative sequences `[phi(x0), phi'(x0), phi''(x0), phi'''(x0), phi''''(x0)]` for
/// the `DualNumber` primitives that need genuinely new calculus (as opposed to the grammar's other
/// new operators, which are pure compositions of these plus `exp`/`log`/arithmetic — see
/// `docs/model-ir.md`). Each closed form is derived once here (verified against `sympy`/known
/// closed-form values in this module's tests and in `special_functions`'s own tests) and consumed
/// by every implementor's own composition mechanism — `ForwardValue`/`SecondOrderDual`'s
/// `compose1`, `HigherOrderDual`'s `compose_scalar` — rather than re-derived per type, so an
/// algebra slip can only happen once, not up to three times.
pub(crate) fn sin_outer(x0: f64) -> [f64; 5] {
    let (s, c) = (x0.sin(), x0.cos());
    [s, c, -s, -c, s]
}

pub(crate) fn cos_outer(x0: f64) -> [f64; 5] {
    let (s, c) = (x0.sin(), x0.cos());
    [c, -s, -c, s, c]
}

/// Errors only when the *value* `asin(x0)` is undefined (`|x0| > 1`); the derivative singularity
/// at the defined boundary `x0 = ±1` is allowed to propagate as `±∞`, caught downstream by the
/// trait's `is_finite` check, matching this grammar's domain-error convention (see
/// `docs/model-ir.md`).
pub(crate) fn asin_outer(x0: f64) -> Result<[f64; 5]> {
    if x0.abs() > 1.0 {
        return Err(MantraError::Numerical(
            "asin expression received a value outside [-1, 1]".into(),
        ));
    }
    let base = 1.0 - x0 * x0;
    Ok([
        x0.asin(),
        base.powf(-0.5),
        x0 * base.powf(-1.5),
        (2.0 * x0 * x0 + 1.0) * base.powf(-2.5),
        3.0 * x0 * (2.0 * x0 * x0 + 3.0) * base.powf(-3.5),
    ])
}

pub(crate) fn atan_outer(x0: f64) -> [f64; 5] {
    let x2 = x0 * x0;
    let base = 1.0 + x2;
    [
        x0.atan(),
        base.powi(-1),
        -2.0 * x0 * base.powi(-2),
        2.0 * (3.0 * x2 - 1.0) * base.powi(-3),
        24.0 * x0 * (1.0 - x2) * base.powi(-4),
    ]
}

/// Errors only for `x0 < 0.0` (the value `sqrt(x0)` is undefined there); `x0 = 0.0` is allowed —
/// the derivative is `+∞`, a singular-but-defined-value case, not a domain error.
pub(crate) fn sqrt_outer(x0: f64) -> Result<[f64; 5]> {
    if x0 < 0.0 {
        return Err(MantraError::Numerical(
            "sqrt expression received a negative value".into(),
        ));
    }
    Ok([
        x0.sqrt(),
        0.5 * x0.powf(-0.5),
        -0.25 * x0.powf(-1.5),
        0.375 * x0.powf(-2.5),
        -0.9375 * x0.powf(-3.5),
    ])
}

/// `abs`'s subgradient convention: the derivative at the kink `x0 = 0` is `0` (not `±1`, not
/// undefined), and every order-2-and-above derivative is `0` everywhere, including at the kink —
/// a documented, auditable choice (see `docs/model-ir.md`), not an approximation.
pub(crate) fn abs_outer(x0: f64) -> [f64; 5] {
    let sign = if x0 > 0.0 {
        1.0
    } else if x0 < 0.0 {
        -1.0
    } else {
        0.0
    };
    [x0.abs(), sign, 0.0, 0.0, 0.0]
}

/// Errors only for `x0 <= 0.0`. Raw `gamma` is intentionally absent from the grammar (see
/// `docs/model-ir.md`); this is `lgamma`'s closed form, `[ln_gamma, digamma, trigamma, ...]` via
/// `special_functions::polygamma`.
pub(crate) fn lgamma_outer(x0: f64) -> Result<[f64; 5]> {
    if x0 <= 0.0 {
        return Err(MantraError::Numerical(
            "lgamma expression received a non-positive value".into(),
        ));
    }
    Ok([
        special_functions::ln_gamma(x0),
        special_functions::polygamma(0, x0),
        special_functions::polygamma(1, x0),
        special_functions::polygamma(2, x0),
        special_functions::polygamma(3, x0),
    ])
}

/// Errors only for `x0 <= 0.0`.
pub(crate) fn digamma_outer(x0: f64) -> Result<[f64; 5]> {
    if x0 <= 0.0 {
        return Err(MantraError::Numerical(
            "digamma expression received a non-positive value".into(),
        ));
    }
    Ok([
        special_functions::polygamma(0, x0),
        special_functions::polygamma(1, x0),
        special_functions::polygamma(2, x0),
        special_functions::polygamma(3, x0),
        special_functions::polygamma(4, x0),
    ])
}

/// The grammar's accuracy-critical unary special functions (`log1p`, `expm1`, `erf`,
/// `log_ndtr`). Unlike the operators composed from `exp`/`log`/arithmetic, composing these from
/// the other primitives would lose precision (`log(1 + x)` near `0`, `1 - erfc` in a tail,
/// `log(Phi(x))` for very negative `x`), so each carries its own closed-form derivative sequence
/// through [`DualNumber::special_unary`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecialUnary {
    Log1p,
    Expm1,
    Erf,
    LogNdtr,
    /// `psi'(x)`, the derivative of `digamma`. Needs `x > 0`.
    Trigamma,
}

/// The value of a [`SpecialUnary`] alone, with the grammar's domain rules: `log1p` requires
/// `x > -1`; `trigamma` requires `x > 0`; the others are defined on the whole real line.
pub(crate) fn special_unary_value(op: SpecialUnary, x0: f64) -> Result<f64> {
    match op {
        SpecialUnary::Log1p => {
            if x0 <= -1.0 {
                return Err(MantraError::Numerical(
                    "log1p expression received a value at or below -1".into(),
                ));
            }
            Ok(x0.ln_1p())
        }
        SpecialUnary::Expm1 => Ok(x0.exp_m1()),
        SpecialUnary::Erf => Ok(special_functions::erf(x0)),
        SpecialUnary::LogNdtr => Ok(special_functions::ln_ndtr(x0)),
        SpecialUnary::Trigamma => {
            if x0 <= 0.0 {
                return Err(MantraError::Numerical(
                    "trigamma expression received a non-positive value".into(),
                ));
            }
            Ok(special_functions::polygamma(1, x0))
        }
    }
}

/// Closed-form derivative sequence `[phi, phi', phi'', phi''', phi'''']` at `x0` for a
/// [`SpecialUnary`].
pub(crate) fn special_unary_outer(op: SpecialUnary, x0: f64) -> Result<[f64; 5]> {
    let value = special_unary_value(op, x0)?;
    Ok(match op {
        SpecialUnary::Log1p => {
            let inv = 1.0 / (1.0 + x0);
            [
                value,
                inv,
                -inv * inv,
                2.0 * inv.powi(3),
                -6.0 * inv.powi(4),
            ]
        }
        SpecialUnary::Expm1 => {
            let e = x0.exp();
            [value, e, e, e, e]
        }
        SpecialUnary::Erf => {
            // erf' = (2/sqrt(pi)) exp(-x^2) =: g, and g' = -2x g, so the higher derivatives are
            // the Hermite-polynomial multiples of g below.
            let g = 2.0 / std::f64::consts::PI.sqrt() * (-x0 * x0).exp();
            [
                value,
                g,
                -2.0 * x0 * g,
                (4.0 * x0 * x0 - 2.0) * g,
                (12.0 * x0 - 8.0 * x0.powi(3)) * g,
            ]
        }
        SpecialUnary::LogNdtr => {
            // r = phi(x)/Phi(x) = exp(-x^2/2 - ln sqrt(2 pi) - ln Phi(x)) is the inverse Mills
            // ratio; phi' = -x phi gives r' = -r (x + r), and the remaining derivatives follow
            // by differentiating that recurrence.
            let u = -x0 / std::f64::consts::SQRT_2;
            let r = if u >= 1.0 {
                // Far lower tail: `r = sqrt(2/pi) / erfcx(u)` with no exponential of a large
                // quantity, so the rounding error of `ln Phi` cannot leak into `r` (and, through
                // the recurrence below, into every higher derivative).
                (2.0 / std::f64::consts::PI).sqrt() / special_functions::erfcx_continued_fraction(u)
            } else {
                (-0.5 * x0 * x0 - 0.5 * (2.0 * std::f64::consts::PI).ln() - value).exp()
            };
            let f2 = -r * (x0 + r);
            let f3 = -r - x0 * f2 - 2.0 * r * f2;
            let f4 = -2.0 * f2 - x0 * f3 - 2.0 * f2 * f2 - 2.0 * r * f3;
            [value, r, f2, f3, f4]
        }
        SpecialUnary::Trigamma => [
            value,
            special_functions::polygamma(2, x0),
            special_functions::polygamma(3, x0),
            special_functions::polygamma(4, x0),
            special_functions::polygamma(5, x0),
        ],
    })
}

/// First-order forward-mode dual number: `value` plus its exact gradient with respect to a
/// declared coordinate vector (the joint `fixed_log_coordinates() ⊕ eta_ids` order for
/// individual-parameter expressions; the eta-only order for the closed-form kernel's own use).
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardValue {
    pub value: f64,
    pub derivatives: Vec<f64>,
}

impl ForwardValue {
    /// Composes a scalar function `phi` with `self`, given `phi`'s value and first derivative at
    /// `self.value` — the standard single-variable chain rule. Shared by every new primitive that
    /// needs genuinely new calculus (`sin`, `cos`, `asin`, `atan`, `sqrt`, `abs`, `lgamma`,
    /// `digamma`), so the closed form lives once (in `*_outer` above), not once per `DualNumber`
    /// implementor. `exp`/`log` predate this helper and are left as they are, unrefactored.
    fn compose1(&self, phi0: f64, phi1: f64) -> Self {
        Self {
            value: phi0,
            derivatives: self.derivatives.iter().map(|d| phi1 * d).collect(),
        }
    }

    /// Re-injects `self` (local dimension `slot_map.len()`) into a wider `n`-dimensional space:
    /// local index `j` becomes global index `slot_map[j]`; every other global coordinate's
    /// derivative is exactly zero (issue #52 Stage 2). `slot_map` must be injective.
    pub fn embed(&self, slot_map: &[usize], n: usize) -> Self {
        debug_assert_eq!(slot_map.len(), self.derivatives.len());
        let mut derivatives = vec![0.0; n];
        for (local, &global) in slot_map.iter().enumerate() {
            derivatives[global] = self.derivatives[local];
        }
        Self {
            value: self.value,
            derivatives,
        }
    }
}

impl DualNumber for ForwardValue {
    fn constant(value: f64, dimension: usize) -> Self {
        Self {
            value,
            derivatives: vec![0.0; dimension],
        }
    }

    fn value(&self) -> f64 {
        self.value
    }

    fn dimension(&self) -> usize {
        self.derivatives.len()
    }

    fn add(&self, other: &Self) -> Self {
        Self {
            value: self.value + other.value,
            derivatives: self
                .derivatives
                .iter()
                .zip(&other.derivatives)
                .map(|(left, right)| left + right)
                .collect(),
        }
    }

    fn subtract(&self, other: &Self) -> Self {
        Self {
            value: self.value - other.value,
            derivatives: self
                .derivatives
                .iter()
                .zip(&other.derivatives)
                .map(|(left, right)| left - right)
                .collect(),
        }
    }

    fn multiply(&self, other: &Self) -> Self {
        Self {
            value: self.value * other.value,
            derivatives: self
                .derivatives
                .iter()
                .zip(&other.derivatives)
                .map(|(left, right)| left * other.value + self.value * right)
                .collect(),
        }
    }

    fn divide(&self, other: &Self) -> Self {
        Self {
            value: self.value / other.value,
            derivatives: self
                .derivatives
                .iter()
                .zip(&other.derivatives)
                .map(|(left, right)| {
                    (left * other.value - self.value * right) / other.value.powi(2)
                })
                .collect(),
        }
    }

    fn scale(&self, factor: f64) -> Self {
        Self {
            value: self.value * factor,
            derivatives: self.derivatives.iter().map(|d| d * factor).collect(),
        }
    }

    fn exp(&self) -> Self {
        let value = self.value.exp();
        Self {
            value,
            derivatives: self.derivatives.iter().map(|d| value * d).collect(),
        }
    }

    fn log(&self) -> Result<Self> {
        if self.value <= 0.0 {
            return Err(MantraError::Numerical(
                "log expression received a non-positive value".into(),
            ));
        }
        Ok(Self {
            value: self.value.ln(),
            derivatives: self.derivatives.iter().map(|d| d / self.value).collect(),
        })
    }

    fn sin(&self) -> Self {
        let outer = sin_outer(self.value);
        self.compose1(outer[0], outer[1])
    }

    fn cos(&self) -> Self {
        let outer = cos_outer(self.value);
        self.compose1(outer[0], outer[1])
    }

    fn asin(&self) -> Result<Self> {
        let outer = asin_outer(self.value)?;
        Ok(self.compose1(outer[0], outer[1]))
    }

    fn atan(&self) -> Self {
        let outer = atan_outer(self.value);
        self.compose1(outer[0], outer[1])
    }

    fn sqrt(&self) -> Result<Self> {
        let outer = sqrt_outer(self.value)?;
        Ok(self.compose1(outer[0], outer[1]))
    }

    fn abs(&self) -> Self {
        let outer = abs_outer(self.value);
        self.compose1(outer[0], outer[1])
    }

    fn lgamma(&self) -> Result<Self> {
        let outer = lgamma_outer(self.value)?;
        Ok(self.compose1(outer[0], outer[1]))
    }

    fn digamma(&self) -> Result<Self> {
        let outer = digamma_outer(self.value)?;
        Ok(self.compose1(outer[0], outer[1]))
    }

    fn special_unary(&self, op: SpecialUnary) -> Result<Self> {
        let outer = special_unary_outer(op, self.value)?;
        Ok(self.compose1(outer[0], outer[1]))
    }

    fn min(&self, other: &Self) -> Self {
        if self.value < other.value {
            self.clone()
        } else if other.value < self.value {
            other.clone()
        } else {
            self.add(other).scale(0.5)
        }
    }

    fn max(&self, other: &Self) -> Self {
        if self.value > other.value {
            self.clone()
        } else if other.value > self.value {
            other.clone()
        } else {
            self.add(other).scale(0.5)
        }
    }

    fn is_finite(&self) -> bool {
        self.value.is_finite() && self.derivatives.iter().all(|d| d.is_finite())
    }
}

/// Second-order forward-mode dual number ("hyper-dual number"): `value` plus its exact gradient
/// and Hessian with respect to a declared coordinate vector. Propagation rules are the standard
/// multivariate second-derivative chain/product/quotient rules; see `docs/architecture.md` for
/// the derivations. Scoped to the eta coordinate today (see
/// `ExecutableModelPlan::second_order_individual_values`) — nothing here is dimension-semantics
/// aware, so extending to a joint fixed/eta coordinate later is a call-site change, not a
/// redesign of this type or the generic evaluator below.
#[derive(Debug, Clone, PartialEq)]
pub struct SecondOrderDual {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}

// The Hessian propagation rules below index three separate `dimension x dimension` matrices
// (`self.hessian`, `other.hessian`, the output) by the same `(i, j)` pair; `enumerate()` only
// helps when a single container is walked, so the range loop is the clearer form here (same
// precedent as `mantra-information`/`mantra-manifolds`/`mantra-geometry`'s matrix code).
impl SecondOrderDual {
    /// Composes a scalar function `phi` with `self`, given `phi`'s value and first two
    /// derivatives at `self.value` — the standard second-order chain rule
    /// (`hessian[i][j] = phi1 * self.hessian[i][j] + phi2 * gradient[i] * gradient[j]`). Shared by
    /// every new primitive that needs genuinely new calculus, mirroring `ForwardValue::compose1`;
    /// `exp`/`log` predate it and are left unrefactored.
    /// Re-injects `self` (local dimension `slot_map.len()`) into a wider `n`-dimensional space:
    /// local index `j` becomes global index `slot_map[j]`; every other global coordinate's
    /// gradient/Hessian entry is exactly zero (issue #52 Stage 2). `slot_map` must be injective.
    pub fn embed(&self, slot_map: &[usize], n: usize) -> Self {
        debug_assert_eq!(slot_map.len(), self.gradient.len());
        let mut gradient = vec![0.0; n];
        let mut hessian = vec![vec![0.0; n]; n];
        for (local_i, &global_i) in slot_map.iter().enumerate() {
            gradient[global_i] = self.gradient[local_i];
            for (local_j, &global_j) in slot_map.iter().enumerate() {
                hessian[global_i][global_j] = self.hessian[local_i][local_j];
            }
        }
        Self {
            value: self.value,
            gradient,
            hessian,
        }
    }

    fn compose1(&self, phi0: f64, phi1: f64, phi2: f64) -> Self {
        let gradient: Vec<f64> = self.gradient.iter().map(|g| phi1 * g).collect();
        let hessian: Vec<Vec<f64>> = self
            .hessian
            .iter()
            .zip(&self.gradient)
            .map(|(row, gi)| {
                row.iter()
                    .zip(&self.gradient)
                    .map(|(h, gj)| phi1 * h + phi2 * gi * gj)
                    .collect()
            })
            .collect();
        Self {
            value: phi0,
            gradient,
            hessian,
        }
    }
}

#[allow(clippy::needless_range_loop)]
impl DualNumber for SecondOrderDual {
    fn constant(value: f64, dimension: usize) -> Self {
        Self {
            value,
            gradient: vec![0.0; dimension],
            hessian: vec![vec![0.0; dimension]; dimension],
        }
    }

    fn value(&self) -> f64 {
        self.value
    }

    fn dimension(&self) -> usize {
        self.gradient.len()
    }

    fn add(&self, other: &Self) -> Self {
        let dimension = self.dimension();
        let mut hessian = vec![vec![0.0; dimension]; dimension];
        for i in 0..dimension {
            for j in 0..dimension {
                hessian[i][j] = self.hessian[i][j] + other.hessian[i][j];
            }
        }
        Self {
            value: self.value + other.value,
            gradient: self
                .gradient
                .iter()
                .zip(&other.gradient)
                .map(|(left, right)| left + right)
                .collect(),
            hessian,
        }
    }

    fn subtract(&self, other: &Self) -> Self {
        let dimension = self.dimension();
        let mut hessian = vec![vec![0.0; dimension]; dimension];
        for i in 0..dimension {
            for j in 0..dimension {
                hessian[i][j] = self.hessian[i][j] - other.hessian[i][j];
            }
        }
        Self {
            value: self.value - other.value,
            gradient: self
                .gradient
                .iter()
                .zip(&other.gradient)
                .map(|(left, right)| left - right)
                .collect(),
            hessian,
        }
    }

    fn multiply(&self, other: &Self) -> Self {
        let dimension = self.dimension();
        let value = self.value * other.value;
        let gradient: Vec<f64> = (0..dimension)
            .map(|i| self.value * other.gradient[i] + other.value * self.gradient[i])
            .collect();
        let mut hessian = vec![vec![0.0; dimension]; dimension];
        for i in 0..dimension {
            for j in 0..dimension {
                hessian[i][j] = self.value * other.hessian[i][j]
                    + other.value * self.hessian[i][j]
                    + self.gradient[i] * other.gradient[j]
                    + other.gradient[i] * self.gradient[j];
            }
        }
        Self {
            value,
            gradient,
            hessian,
        }
    }

    fn divide(&self, other: &Self) -> Self {
        let dimension = self.dimension();
        let value = self.value / other.value;
        let gradient: Vec<f64> = (0..dimension)
            .map(|i| (self.gradient[i] - value * other.gradient[i]) / other.value)
            .collect();
        let mut hessian = vec![vec![0.0; dimension]; dimension];
        for i in 0..dimension {
            for j in 0..dimension {
                hessian[i][j] = (self.hessian[i][j]
                    - gradient[i] * other.gradient[j]
                    - gradient[j] * other.gradient[i]
                    - value * other.hessian[i][j])
                    / other.value;
            }
        }
        Self {
            value,
            gradient,
            hessian,
        }
    }

    fn scale(&self, factor: f64) -> Self {
        Self {
            value: self.value * factor,
            gradient: self.gradient.iter().map(|g| g * factor).collect(),
            hessian: self
                .hessian
                .iter()
                .map(|row| row.iter().map(|h| h * factor).collect())
                .collect(),
        }
    }

    fn exp(&self) -> Self {
        let value = self.value.exp();
        let dimension = self.dimension();
        let gradient: Vec<f64> = self.gradient.iter().map(|g| value * g).collect();
        let mut hessian = vec![vec![0.0; dimension]; dimension];
        for i in 0..dimension {
            for j in 0..dimension {
                hessian[i][j] = value * (self.hessian[i][j] + self.gradient[i] * self.gradient[j]);
            }
        }
        Self {
            value,
            gradient,
            hessian,
        }
    }

    fn log(&self) -> Result<Self> {
        if self.value <= 0.0 {
            return Err(MantraError::Numerical(
                "log expression received a non-positive value".into(),
            ));
        }
        let dimension = self.dimension();
        let gradient: Vec<f64> = self.gradient.iter().map(|g| g / self.value).collect();
        let mut hessian = vec![vec![0.0; dimension]; dimension];
        for i in 0..dimension {
            for j in 0..dimension {
                hessian[i][j] = self.hessian[i][j] / self.value
                    - self.gradient[i] * self.gradient[j] / (self.value * self.value);
            }
        }
        Ok(Self {
            value: self.value.ln(),
            gradient,
            hessian,
        })
    }

    fn sin(&self) -> Self {
        let outer = sin_outer(self.value);
        self.compose1(outer[0], outer[1], outer[2])
    }

    fn cos(&self) -> Self {
        let outer = cos_outer(self.value);
        self.compose1(outer[0], outer[1], outer[2])
    }

    fn asin(&self) -> Result<Self> {
        let outer = asin_outer(self.value)?;
        Ok(self.compose1(outer[0], outer[1], outer[2]))
    }

    fn atan(&self) -> Self {
        let outer = atan_outer(self.value);
        self.compose1(outer[0], outer[1], outer[2])
    }

    fn sqrt(&self) -> Result<Self> {
        let outer = sqrt_outer(self.value)?;
        Ok(self.compose1(outer[0], outer[1], outer[2]))
    }

    fn abs(&self) -> Self {
        let outer = abs_outer(self.value);
        self.compose1(outer[0], outer[1], outer[2])
    }

    fn lgamma(&self) -> Result<Self> {
        let outer = lgamma_outer(self.value)?;
        Ok(self.compose1(outer[0], outer[1], outer[2]))
    }

    fn digamma(&self) -> Result<Self> {
        let outer = digamma_outer(self.value)?;
        Ok(self.compose1(outer[0], outer[1], outer[2]))
    }

    fn special_unary(&self, op: SpecialUnary) -> Result<Self> {
        let outer = special_unary_outer(op, self.value)?;
        Ok(self.compose1(outer[0], outer[1], outer[2]))
    }

    fn min(&self, other: &Self) -> Self {
        if self.value < other.value {
            self.clone()
        } else if other.value < self.value {
            other.clone()
        } else {
            self.add(other).scale(0.5)
        }
    }

    fn max(&self, other: &Self) -> Self {
        if self.value > other.value {
            self.clone()
        } else if other.value > self.value {
            other.clone()
        } else {
            self.add(other).scale(0.5)
        }
    }

    fn is_finite(&self) -> bool {
        self.value.is_finite()
            && self.gradient.iter().all(|g| g.is_finite())
            && self
                .hessian
                .iter()
                .all(|row| row.iter().all(|h| h.is_finite()))
    }
}

fn evaluate_individual_forward<T: DualNumber>(
    id: &SemanticId,
    definitions: &BTreeMap<SemanticId, Expression>,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    state: &BTreeMap<SemanticId, T>,
    cache: &mut BTreeMap<SemanticId, T>,
    visiting: &mut BTreeSet<SemanticId>,
) -> Result<T> {
    if let Some(value) = cache.get(id) {
        return Ok(value.clone());
    }
    if !visiting.insert(id.clone()) {
        return Err(MantraError::Validation(format!(
            "individual-parameter expression cycle at {}",
            id.0
        )));
    }
    let expression = definitions.get(id).ok_or_else(|| {
        MantraError::Validation(format!("unresolved individual parameter {}", id.0))
    })?;
    let value = evaluate_expression_forward(
        expression,
        definitions,
        fixed,
        random,
        state,
        cache,
        visiting,
        None,
    )?;
    visiting.remove(id);
    cache.insert(id.clone(), value.clone());
    Ok(value)
}

const NO_LAG_MESSAGE: &str = "the lag leaf was read on a record with no lag (its immediately \
preceding record of the same subject and endpoint is not an observation); guard it with \
`select` on `has_lag`";
const NO_DT_MESSAGE: &str = "the dt leaf was read on a record with no lag (its immediately \
preceding record of the same subject and endpoint is not an observation); guard it with \
`select` on `has_lag`";

/// The `summary` counterpart of [`NO_LAG_MESSAGE`], naming the statistic that was missing.
fn no_summary_message(id: &SemanticId) -> String {
    format!(
        "the summary leaf '{}' was read on a record that does not report it (it is not an \
aggregate record, or it declared that statistic missing); guard it with `select` on \
`has_summary`",
        id.0
    )
}

/// Dynamic leaf values for evaluating likelihood expressions.
#[derive(Debug, Clone, Default)]
pub struct LikelihoodLeaves<T> {
    pub prediction: Option<T>,
    pub observation: Option<T>,
    pub lloq: Option<T>,
    pub uloq: Option<T>,
    pub lag: Option<T>,
    pub dt: Option<T>,
    pub has_lag: Option<T>,
    /// The declared summary statistics an aggregate record reports (issue #206), by id. A
    /// statistic the record declared missing is absent, so `has_summary` is 0 for it and reading
    /// `summary` on it is an error — exactly the `lag`/`has_lag` contract, per statistic.
    pub summary: BTreeMap<SemanticId, T>,
}

/// `-x`, shared by the `Negate` arm itself and the internal `Sinh`/`Cosh`/`Tanh`/`Expit`
/// compositions below, which all need unary negation. Issue #123: this used to be
/// `T::constant(0.0, dimension).subtract_owned(x)`, which for `HigherOrderDual` allocates a full
/// dense-width `Tensor3`/`Tensor4` purely to discard it again one subtraction later; `scale_owned`
/// negates in place against the existing derivative storage instead. `0.0 - a` and `a * -1.0` are
/// bit-identical under IEEE-754 for every finite `a` except the `+0.0`/`-0.0` sign bit, which every
/// `==`-based comparison in this crate (including the tape/tree-walk cross-check) treats as equal.
fn negate<T: DualNumber>(x: &T) -> T {
    x.clone().scale_owned(-1.0)
}

/// `expm1_over_arg`/`box_cox_value_f64`'s direct-formula/Taylor-series switch threshold — one
/// constant shared by the `DualNumber`-generic and plain-`f64` `BoxCox` evaluators so they can
/// never drift apart. See `expm1_over_arg`'s doc comment.
const BOX_COX_SWITCH: f64 = 1e-2;

/// `(exp(x) - 1) / x`, the removable-singularity-free analytic function whose value and every
/// derivative are finite at `x = 0` (Taylor limit `1, 1/2, 1/6, 1/24, ...`), shared by
/// `Expression::BoxCox`'s two evaluators (tape and tree-walk) so the direct-formula/Taylor-series
/// switch threshold — and any future correction to it — lives in exactly one place. Composed
/// entirely from `DualNumber`'s existing primitives; no new trait method. The two branches are
/// validated to agree at `BOX_COX_SWITCH` to well under 1 ULP through 4th derivative order in
/// this module's own tests (`box_cox_matches_finite_differences_straddling_the_switch_threshold`).
fn expm1_over_arg<T: DualNumber>(x: &T) -> T {
    if x.value().abs() >= BOX_COX_SWITCH {
        x.clone().exp_owned().add_scalar_owned(-1.0).divide_owned(x)
    } else {
        // Horner evaluation of 1 + x/2 + x^2/6 + x^3/24 + x^4/120 + x^5/720 + x^6/5040 +
        // x^7/40320 — the next omitted term (x^8/9!) is <3e-22 at |x|=SWITCH, utterly negligible
        // even after four more derivatives, so 8 terms is deliberately generous headroom rather
        // than a tightly tuned minimum.
        const COEFFICIENTS: [f64; 7] = [
            1.0 / 5040.0,
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            1.0 / 2.0,
            1.0,
        ];
        let dimension = x.dimension();
        let mut accumulator = T::constant(1.0 / 40320.0, dimension);
        for &coefficient in &COEFFICIENTS {
            accumulator = accumulator.multiply_owned(x).add_scalar_owned(coefficient);
        }
        accumulator
    }
}

/// `z * expm1_over_arg(lambda * z)`, i.e. the exact, numerically stable form of
/// `(exp(lambda*z) - 1) / lambda` — see `Expression::BoxCox`'s doc comment.
fn eval_box_cox<T: DualNumber>(lambda: &T, z: &T) -> T {
    let scaled = lambda.multiply(z);
    z.clone().multiply_owned(&expm1_over_arg(&scaled))
}

/// Plain-`f64` (value-only) sibling of `eval_box_cox`, for the non-`DualNumber` tree-walk
/// evaluator used by simulation paths that never need derivatives. Shares `BOX_COX_SWITCH` with
/// the generic version so a value-only evaluation and a derivative-carrying one of the same
/// model never silently disagree at the switch boundary.
fn box_cox_value_f64(lambda: f64, z: f64) -> f64 {
    let x = lambda * z;
    let expm1_over_x = if x.abs() >= BOX_COX_SWITCH {
        (x.exp() - 1.0) / x
    } else {
        let coefficients = [
            1.0 / 5040.0,
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            1.0 / 2.0,
            1.0,
        ];
        let mut accumulator = 1.0 / 40320.0;
        for coefficient in coefficients {
            accumulator = accumulator * x + coefficient;
        }
        accumulator
    };
    z * expm1_over_x
}

/// `P(a, x)` (`Expression::LgammaP`) and `Q(a, x)` (`Expression::LgammaQ`), computed by
/// differentiating directly through their own defining series/continued-fraction algorithm rather
/// than composing a hand-derived closed form: unlike every other special function in this grammar,
/// `partial P / partial a` has no elementary closed form (DLMF 8.11), so there is nothing for a
/// `*_outer`-style derivative array to hold. Instead `gamma_series_dual`/`gamma_continued_fraction_dual`
/// mirror `special_functions::gamma_series`/`gamma_continued_fraction` formula-for-formula, but
/// written against `DualNumber`'s generic arithmetic (`add`/`subtract`/`multiply`/`divide`/`exp`/
/// `log`/`lgamma`) so the exact derivative of the converged numerical approximation falls out of
/// the same multivariate product/chain rule every `+`/`*`/`/` in this crate already carries — the
/// standard technique for auto-differentiating an iterative special-function kernel (used, for the
/// same function, by e.g. Stan's autodiff math library). The series/continued-fraction branch is
/// decided on plain values only (`a.value()`, `x.value()`), the same convention
/// `Expression::Select` documents: the branch a floating-point `(a, x)` falls into cannot change
/// under an infinitesimal parameter perturbation, so this is exact, not a subgradient choice.
///
/// At `x.value() == 0.0` exactly, `P`/`Q` short-circuit to the exact constant `0`/`1` (true for
/// every `a > 0`, so the `a`-derivative is correctly zero there) rather than running the series,
/// which would otherwise hit `x.log()`'s own domain error at `x = 0`. This is a narrow, documented
/// edge case: the true `x`-derivative diverges at that exact boundary when `a < 1`, which this
/// returns as `0` instead. `x = 0` as a literal censoring threshold together with a shape
/// parameter fitted below `1` is a degenerate model choice not expected in practice; the value
/// itself (what every consumer of a censored likelihood actually reads) is exact either way.
fn regularized_gamma_p_dual<T: DualNumber>(a: &T, x: &T) -> Result<T> {
    if a.value() <= 0.0 {
        return Err(MantraError::Numerical(
            "lgamma_p/lgamma_q expression received a non-positive shape parameter".into(),
        ));
    }
    if x.value() < 0.0 {
        return Err(MantraError::Numerical(
            "lgamma_p/lgamma_q expression received a negative argument".into(),
        ));
    }
    let dimension = a.dimension();
    if x.value() == 0.0 {
        return Ok(T::constant(0.0, dimension));
    }
    if x.value() < a.value() + 1.0 {
        gamma_series_dual(a, x)
    } else {
        Ok(T::constant(1.0, dimension).subtract(&gamma_continued_fraction_dual(a, x)?))
    }
}

/// See `regularized_gamma_p_dual`; computed directly (not as `1 - P`) so it stays accurate deep in
/// its own tail, mirroring `special_functions::regularized_gamma_q`.
fn regularized_gamma_q_dual<T: DualNumber>(a: &T, x: &T) -> Result<T> {
    if a.value() <= 0.0 {
        return Err(MantraError::Numerical(
            "lgamma_p/lgamma_q expression received a non-positive shape parameter".into(),
        ));
    }
    if x.value() < 0.0 {
        return Err(MantraError::Numerical(
            "lgamma_p/lgamma_q expression received a negative argument".into(),
        ));
    }
    let dimension = a.dimension();
    if x.value() == 0.0 {
        return Ok(T::constant(1.0, dimension));
    }
    if x.value() < a.value() + 1.0 {
        Ok(T::constant(1.0, dimension).subtract(&gamma_series_dual(a, x)?))
    } else {
        gamma_continued_fraction_dual(a, x)
    }
}

/// `P(a,x)` by direct series summation; mirrors `special_functions::gamma_series` term-for-term.
fn gamma_series_dual<T: DualNumber>(a: &T, x: &T) -> Result<T> {
    let (sum, log_prefactor) = gamma_series_core(a, x)?;
    Ok(sum.multiply(&log_prefactor.exp()))
}

/// `ln P(a,x)`, computed as `ln(sum) + log_prefactor` directly, without ever forming the
/// (possibly underflowing) linear-scale `P(a,x)` -- the same motivation as
/// `special_functions::ln_regularized_gamma_p`, which this mirrors, extended to carry exact
/// derivatives. `Cdf` construction (issue #82, stage 8e correction) uses this instead of
/// `regularized_gamma_p_dual(a, x)?.log()`, which would hit `log`'s own domain check whenever the
/// true probability underflows to an exact `0.0` -- not a rare pathology: a discrete emission's
/// observed value looking "surprising" under a trial parameter is routine during a conditional-mode
/// search.
fn ln_regularized_gamma_p_dual<T: DualNumber>(a: &T, x: &T) -> Result<T> {
    if a.value() <= 0.0 {
        return Err(MantraError::Numerical(
            "lgamma_p/lgamma_q expression received a non-positive shape parameter".into(),
        ));
    }
    if x.value() < 0.0 {
        return Err(MantraError::Numerical(
            "lgamma_p/lgamma_q expression received a negative argument".into(),
        ));
    }
    if x.value() == 0.0 {
        // P(a, 0) = 0 exactly for every a > 0; ln(0) is not representable in this grammar (see
        // `regularized_gamma_p_dual`'s doc comment on this narrow boundary), so this reproduces
        // the same domain error `T::log` gives for any other exact-zero value.
        return T::constant(0.0, a.dimension()).log();
    }
    if x.value() < a.value() + 1.0 {
        let (sum, log_prefactor) = gamma_series_core(a, x)?;
        Ok(sum.log()?.add(&log_prefactor))
    } else {
        // P = 1 - Q; Q itself is not near zero in this branch (that is why the algorithm uses the
        // continued fraction here instead of the series), so `ln(1 - Q)` needs no special care.
        T::constant(1.0, a.dimension())
            .subtract(&gamma_continued_fraction_dual(a, x)?)
            .log()
    }
}

/// `ln Q(a,x)`; see `ln_regularized_gamma_p_dual`.
fn ln_regularized_gamma_q_dual<T: DualNumber>(a: &T, x: &T) -> Result<T> {
    if a.value() <= 0.0 {
        return Err(MantraError::Numerical(
            "lgamma_p/lgamma_q expression received a non-positive shape parameter".into(),
        ));
    }
    if x.value() < 0.0 {
        return Err(MantraError::Numerical(
            "lgamma_p/lgamma_q expression received a negative argument".into(),
        ));
    }
    if x.value() == 0.0 {
        // Q(a, 0) = 1 exactly; ln(1) = 0, so this is always the finite, well-defined value 0 --
        // unlike `ln_regularized_gamma_p_dual`'s boundary, there is no domain error here.
        return T::constant(1.0, a.dimension()).log();
    }
    if x.value() < a.value() + 1.0 {
        T::constant(1.0, a.dimension())
            .subtract(&gamma_series_dual(a, x)?)
            .log()
    } else {
        let (h, log_prefactor) = gamma_continued_fraction_core(a, x)?;
        Ok(h.log()?.add(&log_prefactor))
    }
}

/// The series-summation core shared by `gamma_series_dual` (linear value) and
/// `ln_regularized_gamma_p_dual` (log value): the raw series total and the log prefactor
/// `a*ln(x) - x - lgamma(a)`, before the caller decides whether to multiply-then-return or
/// add-in-log-space-then-return. Mirrors `special_functions::gamma_series_core` term-for-term.
fn gamma_series_core<T: DualNumber>(a: &T, x: &T) -> Result<(T, T)> {
    let dimension = a.dimension();
    let gln = a.lgamma()?;
    let one = T::constant(1.0, dimension);
    let mut ap = a.clone();
    let mut sum = one.divide(a);
    let mut del = sum.clone();
    for _ in 0..special_functions::INCOMPLETE_GAMMA_MAX_ITERATIONS {
        ap = ap.add(&one);
        del = del.multiply(x).divide(&ap);
        sum = sum.add(&del);
        if del.value().abs() < sum.value().abs() * special_functions::INCOMPLETE_GAMMA_EPSILON {
            break;
        }
    }
    let log_prefactor = a.multiply(&x.log()?).subtract(x).subtract(&gln);
    Ok((sum, log_prefactor))
}

/// `Q(a,x)` by the modified-Lentz continued fraction; mirrors
/// `special_functions::gamma_continued_fraction` term-for-term. The recurrence coefficient
/// `an = -i(i-a) = i*a - i^2` is the only place `a` enters; `i` is the plain loop counter.
fn gamma_continued_fraction_dual<T: DualNumber>(a: &T, x: &T) -> Result<T> {
    let (h, log_prefactor) = gamma_continued_fraction_core(a, x)?;
    Ok(log_prefactor.exp().multiply(&h))
}

/// The continued-fraction core shared by `gamma_continued_fraction_dual` (linear value) and
/// `ln_regularized_gamma_q_dual` (log value); see `gamma_series_core`. Mirrors
/// `special_functions::gamma_continued_fraction_core` term-for-term.
fn gamma_continued_fraction_core<T: DualNumber>(a: &T, x: &T) -> Result<(T, T)> {
    let dimension = a.dimension();
    let gln = a.lgamma()?;
    let one = T::constant(1.0, dimension);
    let two = T::constant(2.0, dimension);
    let tiny = T::constant(special_functions::INCOMPLETE_GAMMA_TINY, dimension);
    let mut b = x.add(&one).subtract(a);
    let mut c = T::constant(1.0 / special_functions::INCOMPLETE_GAMMA_TINY, dimension);
    let mut d = one.divide(&b);
    let mut h = d.clone();
    for i in 1..=special_functions::INCOMPLETE_GAMMA_MAX_ITERATIONS {
        let i_f = f64::from(i);
        let an = T::constant(i_f, dimension)
            .multiply(a)
            .subtract(&T::constant(i_f * i_f, dimension));
        b = b.add(&two);
        d = an.multiply(&d).add(&b);
        if d.value().abs() < special_functions::INCOMPLETE_GAMMA_TINY {
            d = tiny.clone();
        }
        c = b.add(&an.divide(&c));
        if c.value().abs() < special_functions::INCOMPLETE_GAMMA_TINY {
            c = tiny.clone();
        }
        d = one.divide(&d);
        let del = d.multiply(&c);
        h = h.multiply(&del);
        if (del.value() - 1.0).abs() < special_functions::INCOMPLETE_GAMMA_EPSILON {
            break;
        }
    }
    let log_prefactor = a.multiply(&x.log()?).subtract(x).subtract(&gln);
    Ok((h, log_prefactor))
}

/// `I_x(a, b)` (`Expression::LgammaIx`); same derivative-propagation technique as
/// `regularized_gamma_p_dual` (differentiates through the defining continued fraction, since
/// `partial I_x / partial a` and `partial I_x / partial b` have no elementary closed form either).
/// Mirrors `special_functions::regularized_incomplete_beta` formula-for-formula, including the
/// complementary-argument symmetry `I_x(a,b) = 1 - I_{1-x}(b,a)` used to keep the continued fraction
/// in its well-conditioned regime.
fn incomplete_beta_ix_dual<T: DualNumber>(x: &T, a: &T, b: &T) -> Result<T> {
    if a.value() <= 0.0 || b.value() <= 0.0 {
        return Err(MantraError::Numerical(
            "lgamma_ix expression received a non-positive shape parameter".into(),
        ));
    }
    if x.value() < 0.0 || x.value() > 1.0 {
        return Err(MantraError::Numerical(
            "lgamma_ix expression received an argument outside [0, 1]".into(),
        ));
    }
    let dimension = a.dimension();
    if x.value() <= 0.0 {
        return Ok(T::constant(0.0, dimension));
    }
    if x.value() >= 1.0 {
        return Ok(T::constant(1.0, dimension));
    }
    let one = T::constant(1.0, dimension);
    let one_minus_x = one.subtract(x);
    let log_front = a
        .add(b)
        .lgamma()?
        .subtract(&a.lgamma()?)
        .subtract(&b.lgamma()?)
        .add(&a.multiply(&x.log()?))
        .add(&b.multiply(&one_minus_x.log()?));
    let front = log_front.exp();
    if x.value() < (a.value() + 1.0) / (a.value() + b.value() + 2.0) {
        Ok(front
            .multiply(&incomplete_beta_continued_fraction_dual(a, b, x)?)
            .divide(a))
    } else {
        Ok(one.subtract(
            &front
                .multiply(&incomplete_beta_continued_fraction_dual(
                    b,
                    a,
                    &one_minus_x,
                )?)
                .divide(b),
        ))
    }
}

/// `ln I_x(a, b)`, computed directly in log space in the branch where the continued fraction is
/// evaluated (`x < (a+1)/(a+b+2)`, where `I_x` itself can be arbitrarily close to `0`); the other
/// branch reuses `incomplete_beta_ix_dual` directly, since `I_x` is close to `1` there (not `0`) and
/// needs no such care. See `ln_regularized_gamma_p_dual`'s doc comment for why this exists; mirrors
/// `special_functions::ln_regularized_incomplete_beta` term-for-term.
fn ln_incomplete_beta_ix_dual<T: DualNumber>(x: &T, a: &T, b: &T) -> Result<T> {
    if a.value() <= 0.0 || b.value() <= 0.0 {
        return Err(MantraError::Numerical(
            "lgamma_ix expression received a non-positive shape parameter".into(),
        ));
    }
    if x.value() < 0.0 || x.value() > 1.0 {
        return Err(MantraError::Numerical(
            "lgamma_ix expression received an argument outside [0, 1]".into(),
        ));
    }
    let dimension = a.dimension();
    if x.value() <= 0.0 {
        return T::constant(0.0, dimension).log();
    }
    if x.value() >= 1.0 {
        return T::constant(1.0, dimension).log();
    }
    if x.value() < (a.value() + 1.0) / (a.value() + b.value() + 2.0) {
        let one_minus_x = T::constant(1.0, dimension).subtract(x);
        let log_front = a
            .add(b)
            .lgamma()?
            .subtract(&a.lgamma()?)
            .subtract(&b.lgamma()?)
            .add(&a.multiply(&x.log()?))
            .add(&b.multiply(&one_minus_x.log()?));
        Ok(log_front
            .add(&incomplete_beta_continued_fraction_dual(a, b, x)?.log()?)
            .subtract(&a.log()?))
    } else {
        incomplete_beta_ix_dual(x, a, b)?.log()
    }
}

/// The continued fraction underlying `incomplete_beta_ix_dual`; mirrors
/// `special_functions::incomplete_beta_continued_fraction` term-for-term.
fn incomplete_beta_continued_fraction_dual<T: DualNumber>(a: &T, b: &T, x: &T) -> Result<T> {
    let dimension = a.dimension();
    let one = T::constant(1.0, dimension);
    let tiny = T::constant(special_functions::INCOMPLETE_BETA_TINY, dimension);
    let qab = a.add(b);
    let qap = a.add(&one);
    let qam = a.subtract(&one);
    let mut c = one.clone();
    let mut d = one.subtract(&qab.multiply(x).divide(&qap));
    if d.value().abs() < special_functions::INCOMPLETE_BETA_TINY {
        d = tiny.clone();
    }
    d = one.divide(&d);
    let mut h = d.clone();
    for m in 1..=special_functions::INCOMPLETE_BETA_MAX_ITERATIONS {
        let mf = f64::from(m);
        let m_const = T::constant(mf, dimension);
        let m2 = T::constant(2.0 * mf, dimension);

        let numerator_even = m_const.multiply(&b.subtract(&m_const)).multiply(x);
        let denominator_even = qam.add(&m2).multiply(&a.add(&m2));
        let aa_even = numerator_even.divide(&denominator_even);
        d = one.add(&aa_even.multiply(&d));
        if d.value().abs() < special_functions::INCOMPLETE_BETA_TINY {
            d = tiny.clone();
        }
        c = one.add(&aa_even.divide(&c));
        if c.value().abs() < special_functions::INCOMPLETE_BETA_TINY {
            c = tiny.clone();
        }
        d = one.divide(&d);
        h = h.multiply(&d).multiply(&c);

        let numerator_odd = negate(&a.add(&m_const).multiply(&qab.add(&m_const)).multiply(x));
        let denominator_odd = a.add(&m2).multiply(&qap.add(&m2));
        let aa_odd = numerator_odd.divide(&denominator_odd);
        d = one.add(&aa_odd.multiply(&d));
        if d.value().abs() < special_functions::INCOMPLETE_BETA_TINY {
            d = tiny.clone();
        }
        c = one.add(&aa_odd.divide(&c));
        if c.value().abs() < special_functions::INCOMPLETE_BETA_TINY {
            c = tiny.clone();
        }
        d = one.divide(&d);
        let del = d.multiply(&c);
        h = h.multiply(&del);

        if (del.value() - 1.0).abs() < special_functions::INCOMPLETE_BETA_EPSILON {
            break;
        }
    }
    Ok(h)
}

/// Evaluates one declared `RandomEffectTransform`'s forward map at a raw latent value `z`,
/// looking up shape-parameter values from `fixed` (issue #110). For reporting only — e.g.
/// `mantra_engine::diagnostics`'s per-subject `transformed_etas` — never consulted by any
/// production likelihood/derivative path, which differentiates through the desugared
/// `Expression` graph directly instead. Reuses `box_cox_value_f64`
/// exactly (same formulas, same stability handling) rather than re-deriving them; `shash`/
/// `heavy_tail_t_dist`/`tukey_gh` have no stability concerns of their own, so their plain-`f64`
/// forms are written directly here, matching the `Expression`-graph desugaring formula-for-formula
/// (cross-checked by this module's own closed-form tests).
pub fn evaluate_random_effect_transform_value(
    transform: &RandomEffectTransform,
    fixed: &BTreeMap<SemanticId, f64>,
    z: f64,
) -> Result<f64> {
    let value = |id: &SemanticId| -> Result<f64> {
        fixed
            .get(id)
            .copied()
            .ok_or_else(|| MantraError::Validation(format!("unresolved fixed parameter {}", id.0)))
    };
    match transform {
        RandomEffectTransform::Shash {
            epsilon,
            delta,
            mu,
            sigma,
        } => {
            let epsilon = value(epsilon)?;
            let delta = value(delta)?;
            let mu = mu.as_ref().map(&value).transpose()?.unwrap_or(0.0);
            let sigma = sigma.as_ref().map(&value).transpose()?.unwrap_or(1.0);
            Ok(mu + sigma * ((z.asinh() + epsilon) / delta).sinh())
        }
        RandomEffectTransform::BoxCox { lambda } => Ok(box_cox_value_f64(value(lambda)?, z)),
        RandomEffectTransform::HeavyTail { .. } => {
            Err(MantraError::Unsupported(HEAVY_TAIL_REMOVED.into()))
        }
        RandomEffectTransform::HeavyTailTDist { df } => {
            let df = value(df)?;
            Ok(z * (1.0
                + (z.powi(2) + 1.0) / (4.0 * df)
                + (5.0 * z.powi(4) + 16.0 * z.powi(2) + 3.0) / (96.0 * df.powi(2))
                + (3.0 * z.powi(6) + 19.0 * z.powi(4) + 17.0 * z.powi(2) - 15.0)
                    / (384.0 * df.powi(3))))
        }
        RandomEffectTransform::TukeyGH { g, h, s } => {
            let g = value(g)?;
            let h = value(h)?;
            let s = s.as_ref().map(&value).transpose()?.unwrap_or(1.0);
            Ok(s * box_cox_value_f64(g, z) * (h * z * z / 2.0).exp())
        }
    }
}

/// Issue #136: a single instruction in a `GenericOdeTape`, in dependency-first (topological)
/// order. Every arithmetic/elementary/special-function `Expression` variant lowers to exactly one
/// `TapeOp` (see `lower_tape_expression`); operands are integer indices into the same tape's
/// already-computed `scratch` slots, never a `SemanticId` map lookup. `Expression::Individual`
/// has no dedicated variant here — lowering resolves an `Individual` reference directly to the
/// slot of its (memoized, shared-across-compartments) underlying definition; see
/// `build_generic_ode_tape`'s `individual_slot` accumulator.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TapeOp {
    Constant(f64),
    /// Also emitted for `Expression::Covariate` (issue #60, Stage 1): both resolve from the same
    /// runtime `fixed` map — see `Expression::Covariate`'s doc comment.
    Fixed(SemanticId),
    RandomEffect(SemanticId),
    State(SemanticId),
    Add(Vec<usize>),
    Subtract(usize, usize),
    Multiply(Vec<usize>),
    Divide(usize, usize),
    Exp(usize),
    Log(usize),
    Sin(usize),
    Cos(usize),
    Tan(usize),
    Asin(usize),
    Acos(usize),
    Atan(usize),
    Sinh(usize),
    Cosh(usize),
    Tanh(usize),
    Asinh(usize),
    Acosh(usize),
    Atanh(usize),
    Logit(usize),
    Expit(usize),
    Lgamma(usize),
    Digamma(usize),
    Special(usize, SpecialUnary),
    Sqrt(usize),
    Abs(usize),
    Negate(usize),
    Softplus(usize),
    Relu(usize),
    Pow(usize, usize),
    Min(usize, usize),
    Max(usize, usize),
    /// `(lambda, arg)` — see `Expression::BoxCox`.
    BoxCox(usize, usize),
}

/// Issue #136: a `CompiledOdeComponent`'s pre-lowered evaluation tape. `ops[i]`'s operands are
/// always indices `< i` (dependency-first order), so executing `ops` in order into a `scratch`
/// buffer of length `ops.len()` never reads an uninitialized slot. `output_slot[i]` is the slot
/// holding `compartments[i]`'s derivative once every op has executed. Built once by
/// `build_generic_ode_tape` at `ScientificModel::compile()` time, after
/// `validate_ode_component_references` has already guaranteed every reference resolves and every
/// individual-parameter definition is acyclic — this type performs no validation of its own.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct GenericOdeTape {
    ops: Vec<TapeOp>,
    output_slot: Vec<usize>,
}

/// Lowers every `derivatives[i]` expression of a `GenericOde` component into one shared
/// `GenericOdeTape`. Threading one set of accumulators (`ops`, `individual_slot`, `fixed_slot`,
/// `random_slot`, `state_slot`) across all `compartments` — rather than resetting them per
/// compartment — is what gives cross-compartment common-subexpression sharing for free (issue
/// #136 item 3): if compartment 2's derivative references an `Individual{id}` compartment 1
/// already lowered, `individual_slot` hits immediately and no new ops are emitted; both
/// compartments' output slots end up depending on the same underlying slot.
fn build_generic_ode_tape(
    derivatives: &[Expression],
    definitions: &BTreeMap<SemanticId, &Expression>,
) -> Result<GenericOdeTape> {
    let mut ops = Vec::new();
    let mut individual_slot = BTreeMap::new();
    let mut fixed_slot = BTreeMap::new();
    let mut random_slot = BTreeMap::new();
    let mut state_slot = BTreeMap::new();
    let mut in_progress = BTreeSet::new();
    let mut output_slot = Vec::with_capacity(derivatives.len());
    for derivative in derivatives {
        let slot = lower_tape_expression(
            derivative,
            definitions,
            &mut ops,
            &mut individual_slot,
            &mut fixed_slot,
            &mut random_slot,
            &mut state_slot,
            &mut in_progress,
        )?;
        output_slot.push(slot);
    }
    Ok(GenericOdeTape { ops, output_slot })
}

#[allow(clippy::too_many_arguments)]
fn lower_tape_expression(
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, &Expression>,
    ops: &mut Vec<TapeOp>,
    individual_slot: &mut BTreeMap<SemanticId, usize>,
    fixed_slot: &mut BTreeMap<SemanticId, usize>,
    random_slot: &mut BTreeMap<SemanticId, usize>,
    state_slot: &mut BTreeMap<SemanticId, usize>,
    in_progress: &mut BTreeSet<SemanticId>,
) -> Result<usize> {
    macro_rules! lower {
        ($arg:expr) => {
            lower_tape_expression(
                $arg,
                definitions,
                ops,
                individual_slot,
                fixed_slot,
                random_slot,
                state_slot,
                in_progress,
            )?
        };
    }
    macro_rules! push {
        ($op:expr) => {{
            ops.push($op);
            ops.len() - 1
        }};
    }
    let slot = match expression {
        Expression::Constant { value } => push!(TapeOp::Constant(*value)),
        // `Covariate` shares `Fixed`'s slot map and opcode: both resolve from the same runtime
        // `fixed` map (issue #60, Stage 1) — see `Expression::Covariate`'s doc comment.
        Expression::Fixed { id } | Expression::Covariate { id } => {
            if let Some(&slot) = fixed_slot.get(id) {
                slot
            } else {
                let slot = push!(TapeOp::Fixed(id.clone()));
                fixed_slot.insert(id.clone(), slot);
                slot
            }
        }
        Expression::RandomEffect { id } => {
            if let Some(&slot) = random_slot.get(id) {
                slot
            } else {
                let slot = push!(TapeOp::RandomEffect(id.clone()));
                random_slot.insert(id.clone(), slot);
                slot
            }
        }
        Expression::State { id } => {
            if let Some(&slot) = state_slot.get(id) {
                slot
            } else {
                let slot = push!(TapeOp::State(id.clone()));
                state_slot.insert(id.clone(), slot);
                slot
            }
        }
        Expression::Individual { id } => {
            if let Some(&slot) = individual_slot.get(id) {
                slot
            } else {
                if !in_progress.insert(id.clone()) {
                    // Defensive only: `validate_expression_references` already proved
                    // `individual_parameter_definitions` acyclic before this function runs.
                    return Err(MantraError::Validation(format!(
                        "individual-parameter expression cycle at {}",
                        id.0
                    )));
                }
                let definition = definitions.get(id).ok_or_else(|| {
                    MantraError::Validation(format!("unresolved individual parameter {}", id.0))
                })?;
                let slot = lower!(definition);
                in_progress.remove(id);
                individual_slot.insert(id.clone(), slot);
                slot
            }
        }
        Expression::Prediction
        | Expression::Observation
        | Expression::Lloq
        | Expression::Uloq
        | Expression::Lag
        | Expression::HasLag
        | Expression::Dt
        | Expression::Summary { .. }
        | Expression::HasSummary { .. } => {
            // Defensive only: `validate_ode_component_references` already rejects these leaves
            // inside a `generic_ode` component's `derivatives`.
            return Err(MantraError::Validation(
                "likelihood-only expression leaf is not legal inside a generic_ode derivative"
                    .into(),
            ));
        }
        Expression::Add { args } => {
            let arg_slots = args
                .iter()
                .map(|arg| {
                    lower_tape_expression(
                        arg,
                        definitions,
                        ops,
                        individual_slot,
                        fixed_slot,
                        random_slot,
                        state_slot,
                        in_progress,
                    )
                })
                .collect::<Result<Vec<usize>>>()?;
            push!(TapeOp::Add(arg_slots))
        }
        Expression::Subtract { left, right } => {
            let (left, right) = (lower!(left), lower!(right));
            push!(TapeOp::Subtract(left, right))
        }
        Expression::Multiply { args } => {
            let arg_slots = args
                .iter()
                .map(|arg| {
                    lower_tape_expression(
                        arg,
                        definitions,
                        ops,
                        individual_slot,
                        fixed_slot,
                        random_slot,
                        state_slot,
                        in_progress,
                    )
                })
                .collect::<Result<Vec<usize>>>()?;
            push!(TapeOp::Multiply(arg_slots))
        }
        Expression::Divide {
            numerator,
            denominator,
        } => {
            let (numerator, denominator) = (lower!(numerator), lower!(denominator));
            push!(TapeOp::Divide(numerator, denominator))
        }
        Expression::Exp { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Exp(arg))
        }
        Expression::Log { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Log(arg))
        }
        Expression::Sin { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Sin(arg))
        }
        Expression::Cos { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Cos(arg))
        }
        Expression::Tan { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Tan(arg))
        }
        Expression::Asin { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Asin(arg))
        }
        Expression::Acos { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Acos(arg))
        }
        Expression::Atan { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Atan(arg))
        }
        Expression::Sinh { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Sinh(arg))
        }
        Expression::Cosh { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Cosh(arg))
        }
        Expression::Tanh { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Tanh(arg))
        }
        Expression::Asinh { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Asinh(arg))
        }
        Expression::Acosh { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Acosh(arg))
        }
        Expression::Atanh { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Atanh(arg))
        }
        Expression::Logit { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Logit(arg))
        }
        Expression::Expit { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Expit(arg))
        }
        Expression::Lgamma { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Lgamma(arg))
        }
        Expression::Digamma { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Digamma(arg))
        }
        Expression::Trigamma { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Special(arg, SpecialUnary::Trigamma))
        }
        Expression::Log1p { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Special(arg, SpecialUnary::Log1p))
        }
        Expression::Expm1 { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Special(arg, SpecialUnary::Expm1))
        }
        Expression::Erf { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Special(arg, SpecialUnary::Erf))
        }
        Expression::LogNdtr { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Special(arg, SpecialUnary::LogNdtr))
        }
        Expression::Lbeta { .. }
        | Expression::LgammaP { .. }
        | Expression::LgammaQ { .. }
        | Expression::LgammaIx { .. }
        | Expression::LnLgammaP { .. }
        | Expression::LnLgammaQ { .. }
        | Expression::LnLgammaIx { .. }
        | Expression::Logsumexp { .. }
        | Expression::Select { .. } => {
            // Defensive only: these operators are likelihood-only, and
            // `validate_ode_component_references` rejects them inside a `generic_ode`
            // component's `derivatives`.
            return Err(MantraError::Validation(
                "lbeta, lgamma_p, lgamma_q, lgamma_ix, logsumexp and select are only valid inside likelihood expressions"
                    .into(),
            ));
        }
        Expression::Sqrt { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Sqrt(arg))
        }
        Expression::Abs { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Abs(arg))
        }
        Expression::Negate { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Negate(arg))
        }
        Expression::Softplus { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Softplus(arg))
        }
        Expression::Relu { arg } => {
            let arg = lower!(arg);
            push!(TapeOp::Relu(arg))
        }
        Expression::Pow { base, exponent } => {
            let (base, exponent) = (lower!(base), lower!(exponent));
            push!(TapeOp::Pow(base, exponent))
        }
        Expression::Min { left, right } => {
            let (left, right) = (lower!(left), lower!(right));
            push!(TapeOp::Min(left, right))
        }
        Expression::Max { left, right } => {
            let (left, right) = (lower!(left), lower!(right));
            push!(TapeOp::Max(left, right))
        }
        // Transparent passthrough (issue #110): the `generic_ode` tape path never reaches
        // `iov_lumped`'s masking, so there is no runtime need for a dedicated tape op here —
        // unwrap entirely at lowering time, reusing whatever slot `transformed` lowers to.
        Expression::TransformedRandomEffect { transformed, .. } => lower!(transformed),
        Expression::BoxCox { lambda, arg } => {
            let (lambda, arg) = (lower!(lambda), lower!(arg));
            push!(TapeOp::BoxCox(lambda, arg))
        }
    };
    Ok(slot)
}

/// Executes one `TapeOp`, reading its operands from the already-computed prefix `scratch[..slot]`
/// (dependency-first tape order guarantees every operand index is `< slot`, so a lowering bug that
/// violated this ordering would panic here on an out-of-bounds index rather than silently reading
/// an uninitialized value). Every arm is a verbatim port of `evaluate_expression_forward`'s
/// corresponding match arm — same composed formulas for `Tan`/`Sinh`/`Cosh`/`Tanh`/`Asinh`/
/// `Acosh`/`Atanh`/`Logit`/`Expit`/`Softplus`/`Relu`, same `Min`/`Max`/`Pow` domain handling — so
/// the documented nonsmooth tie convention and every domain-error contract carry over unchanged;
/// do not "simplify" any arm without re-deriving it against `evaluate_expression_forward` first.
#[allow(clippy::too_many_arguments)]
fn execute_tape_op<T: DualNumber>(
    op: &TapeOp,
    scratch: &[T],
    dimension: usize,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    state: &BTreeMap<SemanticId, T>,
) -> Result<T> {
    let result = match op {
        TapeOp::Constant(value) => T::constant(*value, dimension),
        // `Covariate` shares `Fixed`'s opcode and lookup: both are per-subject-constant values
        // resolved from the same `fixed` map at runtime (issue #60, Stage 1) — see
        // `Expression::Covariate`'s doc comment for why the distinction is grammar-level only.
        TapeOp::Fixed(id) => fixed.get(id).cloned().ok_or_else(|| {
            MantraError::Validation(format!("unresolved fixed parameter or covariate {}", id.0))
        })?,
        TapeOp::RandomEffect(id) => random
            .get(id)
            .cloned()
            .ok_or_else(|| MantraError::Validation(format!("unresolved random effect {}", id.0)))?,
        TapeOp::State(id) => state.get(id).cloned().ok_or_else(|| {
            MantraError::Validation(format!("unresolved state reference {}", id.0))
        })?,
        TapeOp::Add(args) => match args.split_first() {
            // Issue #123: fold from the first real operand instead of seeding with a
            // manufactured `T::constant(0.0, dimension)` — for `HigherOrderDual` that seed is a
            // full dense-width `Tensor3`/`Tensor4` allocation immediately discarded by the first
            // `add_owned`. `0.0 + a == a` exactly under IEEE-754 (elementwise, at every
            // derivative order), so this is bit-identical for the non-empty case. No
            // schema/lowering invariant guarantees `args` is non-empty, so the empty case keeps
            // the old identity-seed behavior rather than panicking.
            Some((&first, rest)) => {
                let mut total = scratch[first].clone();
                for &slot in rest {
                    total = total.add_owned(&scratch[slot]);
                }
                total
            }
            None => T::constant(0.0, dimension),
        },
        TapeOp::Subtract(left, right) => scratch[*left].clone().subtract_owned(&scratch[*right]),
        TapeOp::Multiply(args) => match args.split_first() {
            // Same reasoning as `Add` above, with `1.0 * a == a` as the identity.
            Some((&first, rest)) => {
                let mut product = scratch[first].clone();
                for &slot in rest {
                    product = product.multiply_owned(&scratch[slot]);
                }
                product
            }
            None => T::constant(1.0, dimension),
        },
        TapeOp::Divide(numerator, denominator) => scratch[*numerator]
            .clone()
            .divide_owned(&scratch[*denominator]),
        TapeOp::Exp(a) => scratch[*a].clone().exp_owned(),
        TapeOp::Log(a) => scratch[*a].clone().log_owned()?,
        TapeOp::Sin(a) => scratch[*a].clone().sin_owned(),
        TapeOp::Cos(a) => scratch[*a].clone().cos_owned(),
        TapeOp::Tan(a) => {
            let x = scratch[*a].clone();
            let cosine = x.cos();
            x.sin_owned().divide_owned(&cosine)
        }
        TapeOp::Asin(a) => scratch[*a].clone().asin_owned()?,
        TapeOp::Acos(a) => {
            let x = scratch[*a].clone().asin()?;
            x.scale_owned(-1.0)
                .add_scalar_owned(std::f64::consts::FRAC_PI_2)
        }
        TapeOp::Atan(a) => scratch[*a].clone().atan_owned(),
        TapeOp::Sinh(a) => {
            let x = scratch[*a].clone();
            let neg_x = negate(&x);
            x.exp_owned()
                .subtract_owned(&neg_x.exp_owned())
                .scale_owned(0.5)
        }
        TapeOp::Cosh(a) => {
            let x = scratch[*a].clone();
            let neg_x = negate(&x);
            x.exp_owned().add_owned(&neg_x.exp_owned()).scale_owned(0.5)
        }
        TapeOp::Tanh(a) => {
            let x = scratch[*a].clone();
            let neg_x = negate(&x);
            let (e_pos, e_neg) = (x.exp_owned(), neg_x.exp_owned());
            let denominator = e_pos.add(&e_neg);
            e_pos.subtract_owned(&e_neg).divide_owned(&denominator)
        }
        TapeOp::Asinh(a) => {
            let x = scratch[*a].clone();
            let inner = x.multiply(&x).add_scalar_owned(1.0).sqrt_owned()?;
            x.add_owned(&inner).log_owned()?
        }
        TapeOp::Acosh(a) => {
            let x = scratch[*a].clone();
            let inner = x.multiply(&x).add_scalar_owned(-1.0).sqrt_owned()?;
            x.add_owned(&inner).log_owned()?
        }
        TapeOp::Atanh(a) => {
            let x = scratch[*a].clone();
            let numerator = x.clone().add_scalar_owned(1.0);
            let denominator = x.scale_owned(-1.0).add_scalar_owned(1.0);
            numerator
                .divide_owned(&denominator)
                .log_owned()?
                .scale_owned(0.5)
        }
        TapeOp::Logit(a) => {
            let x = scratch[*a].clone();
            let denominator = x.clone().scale_owned(-1.0).add_scalar_owned(1.0);
            x.divide_owned(&denominator).log_owned()?
        }
        TapeOp::Expit(a) => {
            let x = scratch[*a].clone();
            let neg_x = negate(&x);
            // The `+1` seed is avoidable (see `add_scalar_owned`); the final `1 / denominator` is
            // a genuine reciprocal of a graded quantity (nonzero derivatives at every order in
            // general), so it still needs a real dense-meets-graded `divide_owned` here.
            let denominator = neg_x.exp_owned().add_scalar_owned(1.0);
            T::constant(1.0, dimension).divide_owned(&denominator)
        }
        TapeOp::Lgamma(a) => scratch[*a].clone().lgamma_owned()?,
        TapeOp::Digamma(a) => scratch[*a].clone().digamma_owned()?,
        TapeOp::Special(a, op) => scratch[*a].clone().special_unary_owned(*op)?,
        TapeOp::Sqrt(a) => scratch[*a].clone().sqrt_owned()?,
        TapeOp::Abs(a) => scratch[*a].clone().abs_owned(),
        TapeOp::Negate(a) => negate(&scratch[*a]),
        TapeOp::Pow(base, exponent) => {
            let base = scratch[*base].clone();
            if base.value() <= 0.0 {
                return Err(MantraError::Numerical(
                    "pow expression received a non-positive base".into(),
                ));
            }
            let exponent = scratch[*exponent].clone();
            exponent.multiply_owned(&base.log()?).exp_owned()
        }
        TapeOp::Softplus(a) => {
            let x = scratch[*a].clone();
            x.exp_owned().add_scalar_owned(1.0).log_owned()?
        }
        // `Relu`'s `max` against a literal 0 isn't an add/subtract, so `add_scalar_owned` doesn't
        // apply; left as a genuine dense-vs-graded `max_owned` (issue #123 didn't add a
        // `max_scalar_owned` sibling since no exercised model currently uses `Relu`/`Min`/`Max`).
        TapeOp::Relu(a) => scratch[*a].clone().max_owned(&T::constant(0.0, dimension)),
        TapeOp::Min(left, right) => scratch[*left].clone().min_owned(&scratch[*right]),
        TapeOp::Max(left, right) => scratch[*left].clone().max_owned(&scratch[*right]),
        TapeOp::BoxCox(lambda, arg) => eval_box_cox(&scratch[*lambda], &scratch[*arg]),
    };
    if result.is_finite() {
        Ok(result)
    } else {
        Err(MantraError::Numerical(
            "generic_ode tape produced a non-finite value".into(),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_expression_forward<T: DualNumber>(
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, Expression>,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    state: &BTreeMap<SemanticId, T>,
    cache: &mut BTreeMap<SemanticId, T>,
    visiting: &mut BTreeSet<SemanticId>,
    leaves: Option<&LikelihoodLeaves<T>>,
) -> Result<T> {
    let dimension = fixed
        .values()
        .next()
        .or_else(|| random.values().next())
        .or_else(|| state.values().next())
        .or_else(|| leaves.and_then(|l| l.prediction.as_ref()))
        .map_or(0, |value| value.dimension());
    let evaluate = |arg: &Expression,
                    cache: &mut BTreeMap<SemanticId, T>,
                    visiting: &mut BTreeSet<SemanticId>| {
        evaluate_expression_forward(
            arg,
            definitions,
            fixed,
            random,
            state,
            cache,
            visiting,
            leaves,
        )
    };
    let result = match expression {
        Expression::Constant { value } => T::constant(*value, dimension),
        // `Covariate` resolves from the same `fixed` map as `Fixed` — see `Expression::Covariate`'s
        // doc comment for why the distinction is grammar-level only (issue #60, Stage 1).
        Expression::Fixed { id } | Expression::Covariate { id } => {
            fixed.get(id).cloned().ok_or_else(|| {
                MantraError::Validation(format!("unresolved fixed parameter or covariate {}", id.0))
            })?
        }
        Expression::RandomEffect { id } => random
            .get(id)
            .cloned()
            .ok_or_else(|| MantraError::Validation(format!("unresolved random effect {}", id.0)))?,
        Expression::State { id } => state.get(id).cloned().ok_or_else(|| {
            MantraError::Validation(format!("unresolved state reference {}", id.0))
        })?,
        Expression::Prediction => leaves
            .and_then(|l| l.prediction.as_ref())
            .cloned()
            .ok_or_else(|| {
                MantraError::Validation(
                    "prediction leaf evaluated outside likelihood context".into(),
                )
            })?,
        Expression::Observation => leaves
            .and_then(|l| l.observation.as_ref())
            .cloned()
            .ok_or_else(|| {
                MantraError::Validation(
                    "observation leaf evaluated outside likelihood context".into(),
                )
            })?,
        Expression::Lloq => leaves
            .and_then(|l| l.lloq.as_ref())
            .cloned()
            .ok_or_else(|| {
                MantraError::Validation("lloq leaf evaluated outside likelihood context".into())
            })?,
        Expression::Uloq => leaves
            .and_then(|l| l.uloq.as_ref())
            .cloned()
            .ok_or_else(|| {
                MantraError::Validation("uloq leaf evaluated outside likelihood context".into())
            })?,
        Expression::Lag => leaves
            .and_then(|l| l.lag.as_ref())
            .cloned()
            .ok_or_else(|| MantraError::Validation(NO_LAG_MESSAGE.into()))?,
        Expression::Dt => leaves
            .and_then(|l| l.dt.as_ref())
            .cloned()
            .ok_or_else(|| MantraError::Validation(NO_DT_MESSAGE.into()))?,
        Expression::HasLag => leaves
            .and_then(|l| l.has_lag.as_ref())
            .cloned()
            .ok_or_else(|| {
                MantraError::Validation("has_lag leaf evaluated outside likelihood context".into())
            })?,
        Expression::Summary { id } => leaves
            .and_then(|l| l.summary.get(id))
            .cloned()
            .ok_or_else(|| MantraError::Validation(no_summary_message(id)))?,
        // A summary statistic is record data, so its indicator carries no derivative. The
        // dimension comes from `prediction`, which every likelihood context populates.
        Expression::HasSummary { id } => {
            let present = leaves.is_some_and(|l| l.summary.contains_key(id));
            let dimension = leaves
                .and_then(|l| l.prediction.as_ref())
                .map(DualNumber::dimension)
                .ok_or_else(|| {
                    MantraError::Validation(
                        "has_summary leaf evaluated outside likelihood context".into(),
                    )
                })?;
            T::constant(if present { 1.0 } else { 0.0 }, dimension)
        }
        Expression::Individual { id } => {
            evaluate_individual_forward(id, definitions, fixed, random, state, cache, visiting)?
        }
        Expression::Add { args } => {
            // Issue #123: fold from the first real operand rather than seeding with a
            // manufactured `T::constant(0.0, dimension)` — see the matching comment on
            // `TapeOp::Add` in `execute_tape_op`, which this mirrors.
            let mut values = args.iter();
            match values.next() {
                Some(first) => {
                    let mut total = evaluate(first, cache, visiting)?;
                    for arg in values {
                        let value = evaluate(arg, cache, visiting)?;
                        total = total.add_owned(&value);
                    }
                    total
                }
                None => T::constant(0.0, dimension),
            }
        }
        Expression::Subtract { left, right } => {
            let left = evaluate(left, cache, visiting)?;
            let right = evaluate(right, cache, visiting)?;
            left.subtract_owned(&right)
        }
        Expression::Multiply { args } => {
            // Same reasoning as `Add` above, with `1.0` as the identity.
            let mut values = args.iter();
            match values.next() {
                Some(first) => {
                    let mut product = evaluate(first, cache, visiting)?;
                    for arg in values {
                        let factor = evaluate(arg, cache, visiting)?;
                        product = product.multiply_owned(&factor);
                    }
                    product
                }
                None => T::constant(1.0, dimension),
            }
        }
        Expression::Divide {
            numerator,
            denominator,
        } => {
            let numerator = evaluate(numerator, cache, visiting)?;
            let denominator = evaluate(denominator, cache, visiting)?;
            numerator.divide_owned(&denominator)
        }
        Expression::Exp { arg } => evaluate(arg, cache, visiting)?.exp_owned(),
        Expression::Log { arg } => evaluate(arg, cache, visiting)?.log_owned()?,
        Expression::Sin { arg } => evaluate(arg, cache, visiting)?.sin_owned(),
        Expression::Cos { arg } => evaluate(arg, cache, visiting)?.cos_owned(),
        Expression::Tan { arg } => {
            let x = evaluate(arg, cache, visiting)?;
            let cosine = x.cos();
            x.sin_owned().divide_owned(&cosine)
        }
        Expression::Asin { arg } => evaluate(arg, cache, visiting)?.asin_owned()?,
        Expression::Acos { arg } => {
            let x = evaluate(arg, cache, visiting)?.asin()?;
            x.scale_owned(-1.0)
                .add_scalar_owned(std::f64::consts::FRAC_PI_2)
        }
        Expression::Atan { arg } => evaluate(arg, cache, visiting)?.atan_owned(),
        Expression::Sinh { arg } => {
            let x = evaluate(arg, cache, visiting)?;
            let neg_x = negate(&x);
            x.exp_owned()
                .subtract_owned(&neg_x.exp_owned())
                .scale_owned(0.5)
        }
        Expression::Cosh { arg } => {
            let x = evaluate(arg, cache, visiting)?;
            let neg_x = negate(&x);
            x.exp_owned().add_owned(&neg_x.exp_owned()).scale_owned(0.5)
        }
        Expression::Tanh { arg } => {
            let x = evaluate(arg, cache, visiting)?;
            let neg_x = negate(&x);
            let (e_pos, e_neg) = (x.exp_owned(), neg_x.exp_owned());
            let denominator = e_pos.add(&e_neg);
            e_pos.subtract_owned(&e_neg).divide_owned(&denominator)
        }
        Expression::Asinh { arg } => {
            let x = evaluate(arg, cache, visiting)?;
            let inner = x.multiply(&x).add_scalar_owned(1.0).sqrt_owned()?;
            x.add_owned(&inner).log_owned()?
        }
        Expression::Acosh { arg } => {
            let x = evaluate(arg, cache, visiting)?;
            let inner = x.multiply(&x).add_scalar_owned(-1.0).sqrt_owned()?;
            x.add_owned(&inner).log_owned()?
        }
        Expression::Atanh { arg } => {
            let x = evaluate(arg, cache, visiting)?;
            let numerator = x.clone().add_scalar_owned(1.0);
            let denominator = x.scale_owned(-1.0).add_scalar_owned(1.0);
            numerator
                .divide_owned(&denominator)
                .log_owned()?
                .scale_owned(0.5)
        }
        Expression::Logit { arg } => {
            let x = evaluate(arg, cache, visiting)?;
            let denominator = x.clone().scale_owned(-1.0).add_scalar_owned(1.0);
            x.divide_owned(&denominator).log_owned()?
        }
        Expression::Expit { arg } => {
            let x = evaluate(arg, cache, visiting)?;
            let neg_x = negate(&x);
            let denominator = neg_x.exp_owned().add_scalar_owned(1.0);
            T::constant(1.0, dimension).divide_owned(&denominator)
        }
        Expression::Lgamma { arg } => evaluate(arg, cache, visiting)?.lgamma_owned()?,
        Expression::Digamma { arg } => evaluate(arg, cache, visiting)?.digamma_owned()?,
        Expression::Trigamma { arg } => {
            evaluate(arg, cache, visiting)?.special_unary_owned(SpecialUnary::Trigamma)?
        }
        Expression::Log1p { arg } => {
            evaluate(arg, cache, visiting)?.special_unary_owned(SpecialUnary::Log1p)?
        }
        Expression::Expm1 { arg } => {
            evaluate(arg, cache, visiting)?.special_unary_owned(SpecialUnary::Expm1)?
        }
        Expression::Erf { arg } => {
            evaluate(arg, cache, visiting)?.special_unary_owned(SpecialUnary::Erf)?
        }
        Expression::LogNdtr { arg } => {
            evaluate(arg, cache, visiting)?.special_unary_owned(SpecialUnary::LogNdtr)?
        }
        Expression::Lbeta { left, right } => {
            let a = evaluate(left, cache, visiting)?;
            let b = evaluate(right, cache, visiting)?;
            if a.value() <= 0.0 || b.value() <= 0.0 {
                return Err(MantraError::Numerical(
                    "lbeta expression received a non-positive argument".into(),
                ));
            }
            let sum = a.add(&b);
            a.lgamma_owned()?
                .add_owned(&b.lgamma_owned()?)
                .subtract_owned(&sum.lgamma_owned()?)
        }
        Expression::LgammaP { a, x } => {
            let a = evaluate(a, cache, visiting)?;
            let x = evaluate(x, cache, visiting)?;
            regularized_gamma_p_dual(&a, &x)?
        }
        Expression::LgammaQ { a, x } => {
            let a = evaluate(a, cache, visiting)?;
            let x = evaluate(x, cache, visiting)?;
            regularized_gamma_q_dual(&a, &x)?
        }
        Expression::LgammaIx { x, a, b } => {
            let x = evaluate(x, cache, visiting)?;
            let a = evaluate(a, cache, visiting)?;
            let b = evaluate(b, cache, visiting)?;
            incomplete_beta_ix_dual(&x, &a, &b)?
        }
        Expression::LnLgammaP { a, x } => {
            let a = evaluate(a, cache, visiting)?;
            let x = evaluate(x, cache, visiting)?;
            ln_regularized_gamma_p_dual(&a, &x)?
        }
        Expression::LnLgammaQ { a, x } => {
            let a = evaluate(a, cache, visiting)?;
            let x = evaluate(x, cache, visiting)?;
            ln_regularized_gamma_q_dual(&a, &x)?
        }
        Expression::LnLgammaIx { x, a, b } => {
            let x = evaluate(x, cache, visiting)?;
            let a = evaluate(a, cache, visiting)?;
            let b = evaluate(b, cache, visiting)?;
            ln_incomplete_beta_ix_dual(&x, &a, &b)?
        }
        Expression::Logsumexp { args } => {
            if args.is_empty() {
                return Err(MantraError::Validation(
                    "logsumexp requires at least one argument".into(),
                ));
            }
            let values = args
                .iter()
                .map(|arg| evaluate(arg, cache, visiting))
                .collect::<Result<Vec<T>>>()?;
            let shift = values
                .iter()
                .map(|value| value.value())
                .fold(f64::NEG_INFINITY, f64::max);
            if !shift.is_finite() {
                return Err(MantraError::Numerical(
                    "logsumexp received a non-finite maximum".into(),
                ));
            }
            let shift_constant = T::constant(shift, dimension);
            let mut terms = values
                .into_iter()
                .map(|value| value.subtract_owned(&shift_constant).exp_owned());
            let first = terms.next().expect("checked non-empty");
            let sum = terms.fold(first, |total, term| total.add_owned(&term));
            sum.log_owned()?.add_scalar_owned(shift)
        }
        Expression::Select {
            cmp,
            lhs,
            rhs,
            then,
            otherwise,
        } => {
            let lhs = evaluate(lhs, cache, visiting)?.value();
            let rhs = evaluate(rhs, cache, visiting)?.value();
            // Only the chosen branch is evaluated, so a domain error in the branch that does not
            // apply (e.g. the `log` of a quantity that is only meaningful when the condition
            // fails) can never surface.
            if cmp.holds(lhs, rhs) {
                evaluate(then, cache, visiting)?
            } else {
                evaluate(otherwise, cache, visiting)?
            }
        }
        Expression::Sqrt { arg } => evaluate(arg, cache, visiting)?.sqrt_owned()?,
        Expression::Abs { arg } => evaluate(arg, cache, visiting)?.abs_owned(),
        Expression::Negate { arg } => negate(&evaluate(arg, cache, visiting)?),
        Expression::Pow { base, exponent } => {
            let base = evaluate(base, cache, visiting)?;
            if base.value() <= 0.0 {
                return Err(MantraError::Numerical(
                    "pow expression received a non-positive base".into(),
                ));
            }
            let exponent = evaluate(exponent, cache, visiting)?;
            exponent.multiply_owned(&base.log()?).exp_owned()
        }
        Expression::Softplus { arg } => {
            let x = evaluate(arg, cache, visiting)?;
            x.exp_owned().add_scalar_owned(1.0).log_owned()?
        }
        Expression::Relu { arg } => {
            evaluate(arg, cache, visiting)?.max_owned(&T::constant(0.0, dimension))
        }
        Expression::Min { left, right } => {
            evaluate(left, cache, visiting)?.min_owned(&evaluate(right, cache, visiting)?)
        }
        Expression::Max { left, right } => {
            evaluate(left, cache, visiting)?.max_owned(&evaluate(right, cache, visiting)?)
        }
        // Transparent passthrough (issue #110): `effect` only matters to
        // `ExecutableModelPlan::with_transform_masked_definitions`, which replaces this whole
        // node with `Constant { value: 0.0 }` *before* evaluation for a masked effect — by the
        // time evaluation reaches here, either this node was replaced, or `effect` isn't masked
        // and evaluating `transformed` normally is exactly right.
        Expression::TransformedRandomEffect { transformed, .. } => {
            evaluate(transformed, cache, visiting)?
        }
        Expression::BoxCox { lambda, arg } => {
            let lambda = evaluate(lambda, cache, visiting)?;
            let arg = evaluate(arg, cache, visiting)?;
            eval_box_cox(&lambda, &arg)
        }
    };
    if result.is_finite() {
        Ok(result)
    } else {
        Err(MantraError::Numerical(
            "individual-parameter expression or derivative produced a non-finite value".into(),
        ))
    }
}

fn evaluate_individual(
    id: &SemanticId,
    definitions: &BTreeMap<SemanticId, Expression>,
    fixed: &BTreeMap<SemanticId, f64>,
    random: &BTreeMap<SemanticId, f64>,
    cache: &mut BTreeMap<SemanticId, f64>,
    visiting: &mut BTreeSet<SemanticId>,
) -> Result<f64> {
    if let Some(value) = cache.get(id) {
        return Ok(*value);
    }
    if !visiting.insert(id.clone()) {
        return Err(MantraError::Validation(format!(
            "individual-parameter expression cycle at {}",
            id.0
        )));
    }
    let expression = definitions.get(id).ok_or_else(|| {
        MantraError::Validation(format!("unresolved individual parameter {}", id.0))
    })?;
    let value = evaluate_expression(
        expression,
        definitions,
        fixed,
        random,
        cache,
        visiting,
        None,
    )?;
    visiting.remove(id);
    cache.insert(id.clone(), value);
    Ok(value)
}

fn evaluate_expression(
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, Expression>,
    fixed: &BTreeMap<SemanticId, f64>,
    random: &BTreeMap<SemanticId, f64>,
    cache: &mut BTreeMap<SemanticId, f64>,
    visiting: &mut BTreeSet<SemanticId>,
    leaves: Option<&LikelihoodLeaves<f64>>,
) -> Result<f64> {
    let eval = |arg: &Expression,
                cache: &mut BTreeMap<SemanticId, f64>,
                visiting: &mut BTreeSet<SemanticId>| {
        evaluate_expression(arg, definitions, fixed, random, cache, visiting, leaves)
    };
    let value = match expression {
        Expression::Constant { value } => *value,
        // `Covariate` resolves from the same `fixed` map as `Fixed` — see `Expression::Covariate`'s
        // doc comment for why the distinction is grammar-level only (issue #60, Stage 1).
        Expression::Fixed { id } | Expression::Covariate { id } => {
            *fixed.get(id).ok_or_else(|| {
                MantraError::Validation(format!("unresolved fixed parameter or covariate {}", id.0))
            })?
        }
        Expression::RandomEffect { id } => *random
            .get(id)
            .ok_or_else(|| MantraError::Validation(format!("unresolved random effect {}", id.0)))?,
        Expression::State { id } => {
            return Err(MantraError::Validation(format!(
                "state reference {} is only valid inside a generic_ode component's derivatives",
                id.0
            )))
        }
        Expression::Prediction => leaves.and_then(|l| l.prediction).ok_or_else(|| {
            MantraError::Validation("prediction leaf evaluated outside likelihood context".into())
        })?,
        Expression::Observation => leaves.and_then(|l| l.observation).ok_or_else(|| {
            MantraError::Validation("observation leaf evaluated outside likelihood context".into())
        })?,
        Expression::Lloq => leaves.and_then(|l| l.lloq).ok_or_else(|| {
            MantraError::Validation("lloq leaf evaluated outside likelihood context".into())
        })?,
        Expression::Uloq => leaves.and_then(|l| l.uloq).ok_or_else(|| {
            MantraError::Validation("uloq leaf evaluated outside likelihood context".into())
        })?,
        Expression::Lag => leaves
            .and_then(|l| l.lag)
            .ok_or_else(|| MantraError::Validation(NO_LAG_MESSAGE.into()))?,
        Expression::Dt => leaves
            .and_then(|l| l.dt)
            .ok_or_else(|| MantraError::Validation(NO_DT_MESSAGE.into()))?,
        Expression::HasLag => leaves.and_then(|l| l.has_lag).ok_or_else(|| {
            MantraError::Validation("has_lag leaf evaluated outside likelihood context".into())
        })?,
        Expression::Summary { id } => leaves
            .and_then(|l| l.summary.get(id))
            .copied()
            .ok_or_else(|| MantraError::Validation(no_summary_message(id)))?,
        Expression::HasSummary { id } => {
            if leaves.is_none() {
                return Err(MantraError::Validation(
                    "has_summary leaf evaluated outside likelihood context".into(),
                ));
            }
            f64::from(u8::from(leaves.is_some_and(|l| l.summary.contains_key(id))))
        }
        Expression::Individual { id } => {
            evaluate_individual(id, definitions, fixed, random, cache, visiting)?
        }
        Expression::Add { args } => {
            if args.len() < 2 {
                return Err(MantraError::Validation(
                    "add requires at least two arguments".into(),
                ));
            }
            let mut total = 0.0;
            for arg in args {
                total += eval(arg, cache, visiting)?;
            }
            total
        }
        Expression::Subtract { left, right } => {
            eval(left, cache, visiting)? - eval(right, cache, visiting)?
        }
        Expression::Multiply { args } => {
            if args.len() < 2 {
                return Err(MantraError::Validation(
                    "multiply requires at least two arguments".into(),
                ));
            }
            let mut product = 1.0;
            for arg in args {
                product *= eval(arg, cache, visiting)?;
            }
            product
        }
        Expression::Divide {
            numerator,
            denominator,
        } => eval(numerator, cache, visiting)? / eval(denominator, cache, visiting)?,
        Expression::Exp { arg } => eval(arg, cache, visiting)?.exp(),
        Expression::Log { arg } => {
            let argument = eval(arg, cache, visiting)?;
            if argument <= 0.0 {
                return Err(MantraError::Numerical(
                    "log expression received a non-positive value".into(),
                ));
            }
            argument.ln()
        }
        Expression::Sin { arg } => eval(arg, cache, visiting)?.sin(),
        Expression::Cos { arg } => eval(arg, cache, visiting)?.cos(),
        Expression::Tan { arg } => eval(arg, cache, visiting)?.tan(),
        Expression::Asin { arg } => {
            let v = eval(arg, cache, visiting)?;
            if v.abs() > 1.0 {
                return Err(MantraError::Numerical(
                    "asin expression received a value outside [-1, 1]".into(),
                ));
            }
            v.asin()
        }
        Expression::Acos { arg } => {
            let v = eval(arg, cache, visiting)?;
            if v.abs() > 1.0 {
                return Err(MantraError::Numerical(
                    "acos expression received a value outside [-1, 1]".into(),
                ));
            }
            v.acos()
        }
        Expression::Atan { arg } => eval(arg, cache, visiting)?.atan(),
        Expression::Sinh { arg } => eval(arg, cache, visiting)?.sinh(),
        Expression::Cosh { arg } => eval(arg, cache, visiting)?.cosh(),
        Expression::Tanh { arg } => eval(arg, cache, visiting)?.tanh(),
        Expression::Asinh { arg } => eval(arg, cache, visiting)?.asinh(),
        Expression::Acosh { arg } => {
            let v = eval(arg, cache, visiting)?;
            if v < 1.0 {
                return Err(MantraError::Numerical(
                    "acosh expression received a value below 1".into(),
                ));
            }
            v.acosh()
        }
        Expression::Atanh { arg } => {
            let v = eval(arg, cache, visiting)?;
            if v.abs() >= 1.0 {
                return Err(MantraError::Numerical(
                    "atanh expression received a value outside (-1, 1)".into(),
                ));
            }
            v.atanh()
        }
        Expression::Logit { arg } => {
            let v = eval(arg, cache, visiting)?;
            if v <= 0.0 || v >= 1.0 {
                return Err(MantraError::Numerical(
                    "logit expression received a value outside (0, 1)".into(),
                ));
            }
            (v / (1.0 - v)).ln()
        }
        Expression::Expit { arg } => {
            let v = eval(arg, cache, visiting)?;
            1.0 / (1.0 + (-v).exp())
        }
        Expression::Lgamma { arg } => {
            let v = eval(arg, cache, visiting)?;
            if v <= 0.0 {
                return Err(MantraError::Numerical(
                    "lgamma expression received a non-positive value".into(),
                ));
            }
            special_functions::ln_gamma(v)
        }
        Expression::Digamma { arg } => {
            let v = eval(arg, cache, visiting)?;
            if v <= 0.0 {
                return Err(MantraError::Numerical(
                    "digamma expression received a non-positive value".into(),
                ));
            }
            special_functions::polygamma(0, v)
        }
        Expression::Trigamma { arg } => {
            special_unary_value(SpecialUnary::Trigamma, eval(arg, cache, visiting)?)?
        }
        Expression::Log1p { arg } => {
            special_unary_value(SpecialUnary::Log1p, eval(arg, cache, visiting)?)?
        }
        Expression::Expm1 { arg } => {
            special_unary_value(SpecialUnary::Expm1, eval(arg, cache, visiting)?)?
        }
        Expression::Erf { arg } => {
            special_unary_value(SpecialUnary::Erf, eval(arg, cache, visiting)?)?
        }
        Expression::LogNdtr { arg } => {
            special_unary_value(SpecialUnary::LogNdtr, eval(arg, cache, visiting)?)?
        }
        Expression::Lbeta { left, right } => {
            let a = eval(left, cache, visiting)?;
            let b = eval(right, cache, visiting)?;
            if a <= 0.0 || b <= 0.0 {
                return Err(MantraError::Numerical(
                    "lbeta expression received a non-positive argument".into(),
                ));
            }
            special_functions::ln_gamma(a) + special_functions::ln_gamma(b)
                - special_functions::ln_gamma(a + b)
        }
        Expression::LgammaP { a, x } => {
            let a = eval(a, cache, visiting)?;
            let x = eval(x, cache, visiting)?;
            if a <= 0.0 {
                return Err(MantraError::Numerical(
                    "lgamma_p/lgamma_q expression received a non-positive shape parameter".into(),
                ));
            }
            if x < 0.0 {
                return Err(MantraError::Numerical(
                    "lgamma_p/lgamma_q expression received a negative argument".into(),
                ));
            }
            special_functions::regularized_gamma_p(a, x)
        }
        Expression::LgammaQ { a, x } => {
            let a = eval(a, cache, visiting)?;
            let x = eval(x, cache, visiting)?;
            if a <= 0.0 {
                return Err(MantraError::Numerical(
                    "lgamma_p/lgamma_q expression received a non-positive shape parameter".into(),
                ));
            }
            if x < 0.0 {
                return Err(MantraError::Numerical(
                    "lgamma_p/lgamma_q expression received a negative argument".into(),
                ));
            }
            special_functions::regularized_gamma_q(a, x)
        }
        Expression::LgammaIx { x, a, b } => {
            let x = eval(x, cache, visiting)?;
            let a = eval(a, cache, visiting)?;
            let b = eval(b, cache, visiting)?;
            if a <= 0.0 || b <= 0.0 {
                return Err(MantraError::Numerical(
                    "lgamma_ix expression received a non-positive shape parameter".into(),
                ));
            }
            if !(0.0..=1.0).contains(&x) {
                return Err(MantraError::Numerical(
                    "lgamma_ix expression received an argument outside [0, 1]".into(),
                ));
            }
            special_functions::regularized_incomplete_beta(x, a, b)
        }
        Expression::LnLgammaP { a, x } => {
            let a = eval(a, cache, visiting)?;
            let x = eval(x, cache, visiting)?;
            if a <= 0.0 {
                return Err(MantraError::Numerical(
                    "lgamma_p/lgamma_q expression received a non-positive shape parameter".into(),
                ));
            }
            if x < 0.0 {
                return Err(MantraError::Numerical(
                    "lgamma_p/lgamma_q expression received a negative argument".into(),
                ));
            }
            special_functions::ln_regularized_gamma_p(a, x)
        }
        Expression::LnLgammaQ { a, x } => {
            let a = eval(a, cache, visiting)?;
            let x = eval(x, cache, visiting)?;
            if a <= 0.0 {
                return Err(MantraError::Numerical(
                    "lgamma_p/lgamma_q expression received a non-positive shape parameter".into(),
                ));
            }
            if x < 0.0 {
                return Err(MantraError::Numerical(
                    "lgamma_p/lgamma_q expression received a negative argument".into(),
                ));
            }
            special_functions::ln_regularized_gamma_q(a, x)
        }
        Expression::LnLgammaIx { x, a, b } => {
            let x = eval(x, cache, visiting)?;
            let a = eval(a, cache, visiting)?;
            let b = eval(b, cache, visiting)?;
            if a <= 0.0 || b <= 0.0 {
                return Err(MantraError::Numerical(
                    "lgamma_ix expression received a non-positive shape parameter".into(),
                ));
            }
            if !(0.0..=1.0).contains(&x) {
                return Err(MantraError::Numerical(
                    "lgamma_ix expression received an argument outside [0, 1]".into(),
                ));
            }
            special_functions::ln_regularized_incomplete_beta(x, a, b)
        }
        Expression::Logsumexp { args } => {
            if args.is_empty() {
                return Err(MantraError::Validation(
                    "logsumexp requires at least one argument".into(),
                ));
            }
            let mut values = Vec::with_capacity(args.len());
            for arg in args {
                values.push(eval(arg, cache, visiting)?);
            }
            let shift = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if !shift.is_finite() {
                return Err(MantraError::Numerical(
                    "logsumexp received a non-finite maximum".into(),
                ));
            }
            shift + values.iter().map(|v| (v - shift).exp()).sum::<f64>().ln()
        }
        Expression::Select {
            cmp,
            lhs,
            rhs,
            then,
            otherwise,
        } => {
            let l = eval(lhs, cache, visiting)?;
            let r = eval(rhs, cache, visiting)?;
            if cmp.holds(l, r) {
                eval(then, cache, visiting)?
            } else {
                eval(otherwise, cache, visiting)?
            }
        }
        Expression::Sqrt { arg } => {
            let v = eval(arg, cache, visiting)?;
            if v < 0.0 {
                return Err(MantraError::Numerical(
                    "sqrt expression received a negative value".into(),
                ));
            }
            v.sqrt()
        }
        Expression::Abs { arg } => eval(arg, cache, visiting)?.abs(),
        Expression::Negate { arg } => -eval(arg, cache, visiting)?,
        Expression::Pow { base, exponent } => {
            let b = eval(base, cache, visiting)?;
            if b <= 0.0 {
                return Err(MantraError::Numerical(
                    "pow expression received a non-positive base".into(),
                ));
            }
            let e = eval(exponent, cache, visiting)?;
            b.powf(e)
        }
        Expression::Softplus { arg } => {
            let v = eval(arg, cache, visiting)?;
            (1.0 + v.exp()).ln()
        }
        Expression::Relu { arg } => eval(arg, cache, visiting)?.max(0.0),
        Expression::Min { left, right } => {
            let l = eval(left, cache, visiting)?;
            let r = eval(right, cache, visiting)?;
            l.min(r)
        }
        Expression::Max { left, right } => {
            let l = eval(left, cache, visiting)?;
            let r = eval(right, cache, visiting)?;
            l.max(r)
        }
        // Transparent passthrough — see `evaluate_expression_forward`'s identical arm.
        Expression::TransformedRandomEffect { transformed, .. } => {
            eval(transformed, cache, visiting)?
        }
        Expression::BoxCox { lambda, arg } => {
            let lambda = eval(lambda, cache, visiting)?;
            let arg = eval(arg, cache, visiting)?;
            box_cox_value_f64(lambda, arg)
        }
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(MantraError::Numerical(
            "expression produced a non-finite value".into(),
        ))
    }
}

/// The per-record data a likelihood expression may read: the observed value, the censoring
/// limits, the observed lag (issue #82, stage 6) and the declared summary statistics (issue
/// #206). Grouped into one argument so a new data leaf adds a field here rather than yet another
/// `_with_x` evaluator variant; the `_with_lag` entry points below remain as thin wrappers.
#[derive(Debug, Clone, Default)]
pub struct LikelihoodRecord<'a> {
    pub observation: Option<f64>,
    pub censoring: CensoringLimits,
    pub lag: Option<ObservedLag>,
    pub summary: Option<&'a BTreeMap<SemanticId, f64>>,
}

impl<'a> LikelihoodRecord<'a> {
    pub fn new(observation: Option<f64>, censoring: CensoringLimits) -> Self {
        Self {
            observation,
            censoring,
            lag: None,
            summary: None,
        }
    }

    pub fn with_lag(mut self, lag: Option<ObservedLag>) -> Self {
        self.lag = lag;
        self
    }

    pub fn with_summary(mut self, summary: Option<&'a BTreeMap<SemanticId, f64>>) -> Self {
        self.summary = summary;
        self
    }

    /// The record's leaves as plain `f64`s.
    fn leaves(&self, prediction: f64) -> LikelihoodLeaves<f64> {
        LikelihoodLeaves {
            prediction: Some(prediction),
            observation: self.observation,
            lloq: self.censoring.lloq,
            uloq: self.censoring.uloq,
            lag: self.lag.map(|lag| lag.value),
            dt: self.lag.map(|lag| lag.dt),
            has_lag: Some(if self.lag.is_some() { 1.0 } else { 0.0 }),
            summary: self.summary.cloned().unwrap_or_default(),
        }
    }

    /// The record's leaves as derivative-free constants of `prediction`'s carrier: every one of
    /// them is data, so none carries a derivative.
    fn leaves_forward<T: DualNumber>(&self, prediction: &T) -> LikelihoodLeaves<T> {
        let dimension = prediction.dimension();
        let constant = |value: f64| T::constant(value, dimension);
        LikelihoodLeaves {
            prediction: Some(prediction.clone()),
            observation: self.observation.map(constant),
            lloq: self.censoring.lloq.map(constant),
            uloq: self.censoring.uloq.map(constant),
            lag: self.lag.map(|lag| constant(lag.value)),
            dt: self.lag.map(|lag| constant(lag.dt)),
            has_lag: Some(constant(if self.lag.is_some() { 1.0 } else { 0.0 })),
            summary: self
                .summary
                .map(|summary| {
                    summary
                        .iter()
                        .map(|(id, value)| (id.clone(), constant(*value)))
                        .collect()
                })
                .unwrap_or_default(),
        }
    }
}

/// Evaluates a likelihood expression against one record's data.
pub fn evaluate_likelihood_expression_for_record(
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, Expression>,
    parameters: &BTreeMap<SemanticId, f64>,
    prediction: f64,
    record: &LikelihoodRecord<'_>,
) -> Result<f64> {
    let leaves = record.leaves(prediction);
    let random = BTreeMap::new();
    let mut cache = BTreeMap::new();
    let mut visiting = BTreeSet::new();
    evaluate_expression(
        expression,
        definitions,
        parameters,
        &random,
        &mut cache,
        &mut visiting,
        Some(&leaves),
    )
}

/// Forward-mode [`evaluate_likelihood_expression_for_record`]; every data leaf is a constant.
pub fn evaluate_likelihood_expression_forward_for_record<T: DualNumber>(
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, Expression>,
    parameters: &BTreeMap<SemanticId, T>,
    prediction: &T,
    record: &LikelihoodRecord<'_>,
) -> Result<T> {
    let leaves = record.leaves_forward(prediction);
    let random = BTreeMap::new();
    let state = BTreeMap::new();
    let mut cache = BTreeMap::new();
    let mut visiting = BTreeSet::new();
    evaluate_expression_forward(
        expression,
        definitions,
        parameters,
        &random,
        &state,
        &mut cache,
        &mut visiting,
        Some(&leaves),
    )
}

pub fn evaluate_likelihood_expression(
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, Expression>,
    parameters: &BTreeMap<SemanticId, f64>,
    prediction: f64,
    observation: Option<f64>,
    censoring: CensoringLimits,
) -> Result<f64> {
    evaluate_likelihood_expression_for_record(
        expression,
        definitions,
        parameters,
        prediction,
        &LikelihoodRecord::new(observation, censoring),
    )
}

/// [`evaluate_likelihood_expression`] for a record that may carry an [`ObservedLag`] (issue #82,
/// stage 6): `has_lag` is 1 with a lag and 0 without, and `lag`/`dt` are errors without one.
pub fn evaluate_likelihood_expression_with_lag(
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, Expression>,
    parameters: &BTreeMap<SemanticId, f64>,
    prediction: f64,
    observation: Option<f64>,
    censoring: CensoringLimits,
    lag: Option<ObservedLag>,
) -> Result<f64> {
    evaluate_likelihood_expression_for_record(
        expression,
        definitions,
        parameters,
        prediction,
        &LikelihoodRecord::new(observation, censoring).with_lag(lag),
    )
}

pub fn evaluate_likelihood_expression_forward<T: DualNumber>(
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, Expression>,
    parameters: &BTreeMap<SemanticId, T>,
    prediction: &T,
    observation: Option<f64>,
    censoring: CensoringLimits,
) -> Result<T> {
    evaluate_likelihood_expression_forward_for_record(
        expression,
        definitions,
        parameters,
        prediction,
        &LikelihoodRecord::new(observation, censoring),
    )
}

/// Forward-mode [`evaluate_likelihood_expression_with_lag`]; the lag leaves are constants.
pub fn evaluate_likelihood_expression_forward_with_lag<T: DualNumber>(
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, Expression>,
    parameters: &BTreeMap<SemanticId, T>,
    prediction: &T,
    observation: Option<f64>,
    censoring: CensoringLimits,
    lag: Option<ObservedLag>,
) -> Result<T> {
    evaluate_likelihood_expression_forward_for_record(
        expression,
        definitions,
        parameters,
        prediction,
        &LikelihoodRecord::new(observation, censoring).with_lag(lag),
    )
}

/// Collects the ids of `op`-tagged references (`random_effect`, `individual`) in a serialized
/// expression tree, independent of which expression variants contain them.
fn collect_expression_references(value: &serde_json::Value, op: &str, out: &mut BTreeSet<String>) {
    match value {
        serde_json::Value::Object(object) => {
            if object.get("op").and_then(serde_json::Value::as_str) == Some(op) {
                if let Some(id) = object.get("id").and_then(serde_json::Value::as_str) {
                    out.insert(id.to_owned());
                }
            }
            for child in object.values() {
                collect_expression_references(child, op, out);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                collect_expression_references(item, op, out);
            }
        }
        _ => {}
    }
}

impl ScientificModel {
    pub fn validate(&self) -> Result<()> {
        match self.occasion_block()? {
            None => self.compile().map(|_| ()),
            Some(_) => self.occasion_validation_model()?.compile().map(|_| ()),
        }
    }

    /// The occasion-level random-effect block, after validating its grammar (issue #52). At most
    /// one occasion-level block is supported.
    pub fn occasion_block(&self) -> Result<Option<&RandomEffectBlock>> {
        let mut occasion_blocks = self
            .random_effects
            .iter()
            .filter(|block| !block.level.is_subject());
        let Some(block) = occasion_blocks.next() else {
            return Ok(None);
        };
        if occasion_blocks.next().is_some() {
            return Err(MantraError::Unsupported(
                "at most one occasion-level random-effect block is supported".into(),
            ));
        }
        let RandomEffectLevel::Occasion(rule) = &block.level else {
            unreachable!("filtered to occasion-level blocks");
        };
        rule.validate()?;
        if block.effects.is_empty() {
            return Err(MantraError::Validation(
                "random-effect block cannot be empty".into(),
            ));
        }
        validate_covariance(&block.covariance, block.effects.len(), false)?;
        // Occasion effects vary within a subject's record, so a likelihood expression that reaches
        // one (directly or through individual parameters) has no defined single value; reject it.
        let kappa: BTreeSet<String> = block.effects.iter().map(|id| id.0.clone()).collect();
        let mut dependent: BTreeSet<String> = BTreeSet::new();
        loop {
            let before = dependent.len();
            for parameter in &self.individual_parameters {
                let value = serde_json::to_value(&parameter.expression)
                    .map_err(|error| MantraError::Serialization(error.to_string()))?;
                let mut random = BTreeSet::new();
                let mut individual = BTreeSet::new();
                collect_expression_references(&value, "random_effect", &mut random);
                collect_expression_references(&value, "individual", &mut individual);
                if random.iter().any(|id| kappa.contains(id))
                    || individual.iter().any(|id| dependent.contains(id))
                {
                    dependent.insert(parameter.id.0.clone());
                }
            }
            if dependent.len() == before {
                break;
            }
        }
        for endpoint in &self.endpoints {
            let value = serde_json::to_value(&endpoint.likelihood)
                .map_err(|error| MantraError::Serialization(error.to_string()))?;
            let mut random = BTreeSet::new();
            let mut individual = BTreeSet::new();
            collect_expression_references(&value, "random_effect", &mut random);
            collect_expression_references(&value, "individual", &mut individual);
            if let Some(id) = random
                .iter()
                .chain(individual.iter())
                .find(|id| kappa.contains(*id) || dependent.contains(*id))
            {
                return Err(MantraError::Unsupported(format!(
                    "endpoint {} likelihood reaches occasion-level random effect through {id}; occasion effects are not defined inside likelihood expressions",
                    endpoint.id.0
                )));
            }
        }
        Ok(Some(block))
    }

    /// A validation-only view of a model with an occasion-level block: the occasion effects are
    /// appended to the subject block with a block-diagonal covariance, so every reference,
    /// uniqueness, covariance, and zero-point evaluation check runs through the ordinary compiler.
    /// This is never executed; occasion effects are not subject effects.
    fn occasion_validation_model(&self) -> Result<ScientificModel> {
        let occasion = self
            .occasion_block()?
            .expect("called only for models with an occasion block")
            .clone();
        let mut model = self.clone();
        model
            .random_effects
            .retain(|block| block.level.is_subject());
        if model.random_effects.len() != 1 {
            return Err(MantraError::Unsupported(
                "an occasion-level random-effect block requires exactly one subject-level block"
                    .into(),
            ));
        }
        let colliding_id = self
            .parameters
            .iter()
            .map(|parameter| &parameter.id)
            .chain(
                self.individual_parameters
                    .iter()
                    .map(|parameter| &parameter.id),
            )
            .chain(std::iter::once(&model.random_effects[0].id))
            .chain(model.random_effects[0].effects.iter())
            .any(|id| *id == occasion.id);
        if colliding_id {
            return Err(MantraError::Validation(format!(
                "duplicate identifier {}",
                occasion.id.0
            )));
        }
        let subject = &mut model.random_effects[0];
        let q = subject.effects.len();
        let r = occasion.effects.len();
        let mut covariance = vec![vec![0.0; q + r]; q + r];
        for (i, row) in subject.covariance.iter().enumerate() {
            covariance[i][..row.len()].copy_from_slice(row);
        }
        for (i, row) in occasion.covariance.iter().enumerate() {
            covariance[q + i][q..q + row.len()].copy_from_slice(row);
        }
        subject.effects.extend(occasion.effects);
        subject.covariance = covariance;
        Ok(model)
    }

    /// Validates the model-level `dose_values` block against the compiled kernel (issue #99).
    fn validate_dose_values(
        &self,
        kernel: &CompiledComponent,
        definitions: &BTreeMap<SemanticId, Expression>,
        occasion: bool,
        iov_lumped: bool,
    ) -> Result<()> {
        let Some(values) = &self.dose_values else {
            return Ok(());
        };
        let declared = values.declared();
        if declared.is_empty() {
            return Ok(());
        }
        // The transit model declares neither an amount nor a lag, so the top-level block may
        // source those two (issue #99 Part B); its bioavailability is the model's own field, and
        // it has no rate or duration of a dose. A mammillary `absorption` model declares every
        // slot itself.
        if matches!(kernel, CompiledComponent::TransitAbsorptionLinear(_)) {
            if let Some((name, _)) = declared
                .iter()
                .find(|(name, _)| !matches!(*name, "amount" | "lag"))
            {
                return Err(MantraError::Validation(format!(
                    "dose_values.{name} cannot be combined with the transit_absorption_linear \
component: only amount and lag may be model-sourced (its bioavailability is the transit model's own \
field, and a transit input has no rate or duration of a dose)"
                )));
            }
        }
        let owns_dose_values = match kernel {
            CompiledComponent::MammillaryLinear(mammillary) => {
                matches!(mammillary.dosing, MammillaryDosing::Absorption { .. })
            }
            _ => false,
        };
        if owns_dose_values {
            return Err(MantraError::Validation(format!(
                "dose_values cannot be combined with the {} component's own absorption model, \
which already declares amount/rate/duration/lag/bioavailability sources",
                kernel_kind_name(kernel)
            )));
        }
        if !dose_values_supported(kernel) {
            return Err(MantraError::Unsupported(format!(
                "dose_values is not yet supported for the {} component (issue #99 tracks kernel \
coverage)",
                kernel_kind_name(kernel)
            )));
        }
        if matches!(kernel, CompiledComponent::GenericOde(_)) {
            if let Some((name, _)) = declared
                .iter()
                .find(|(name, _)| matches!(*name, "lag" | "rate" | "duration"))
            {
                return Err(MantraError::Unsupported(format!(
                    "dose_values.{name} is not supported for generic_ode: its dose jumps are \
instantaneous boluses (a model-sourced amount or bioavailability is supported; lag, rate and \
duration would change event timing or the infusion terms inside the right-hand side)"
                )));
            }
        }
        if occasion || iov_lumped {
            // A dose belongs to the occasion of its nominal record and its *magnitude* is resolved
            // under that occasion's parameters; lag, rate and duration would move event times with
            // occasion-level derivatives, which the occasion loops (fixed data times) cannot
            // represent, so they stay rejected rather than being approximated.
            let reason = if occasion {
                "occasion-level random effects"
            } else {
                "iov_lumped"
            };
            if iov_lumped && !matches!(kernel, CompiledComponent::OneCompartmentLinear(_)) {
                return Err(MantraError::Unsupported(format!(
                    "dose_values together with iov_lumped is only supported for the \
one_compartment_linear kernel (issue #99); this package compiles a {} kernel",
                    kernel_kind_name(kernel)
                )));
            }
            if let Some((name, _)) = declared
                .iter()
                .find(|(name, _)| !matches!(*name, "amount" | "bioavailability"))
            {
                return Err(MantraError::Unsupported(format!(
                    "dose_values.{name} cannot be model-sourced together with {reason}: only the \
magnitude quantities (amount, bioavailability) are resolved under an occasion's parameters, and a \
model-sourced {name} would make event times depend on them (issue #99)"
                )));
            }
        }
        for (name, source) in declared {
            match source {
                DoseValueSource::Event => {}
                DoseValueSource::Individual { id } => {
                    if !definitions.contains_key(id) {
                        return Err(MantraError::Validation(format!(
                            "dose_values.{name} references unresolved individual parameter {}",
                            id.0
                        )));
                    }
                }
                DoseValueSource::Literal { value } => {
                    let admissible = match name {
                        "lag" | "bioavailability" => value.is_finite() && *value >= 0.0,
                        _ => value.is_finite() && *value > 0.0,
                    };
                    if !admissible {
                        return Err(MantraError::Validation(format!(
                            "dose_values.{name} literal {value} is outside its admissible range \
({})",
                            if matches!(name, "lag" | "bioavailability") {
                                "finite and non-negative"
                            } else {
                                "finite and positive"
                            }
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn compile(&self) -> Result<ExecutableModelPlan> {
        // `mbma_truncated_summary` lowers to a term list, which the aggregate pass then rewrites;
        // aggregate terms may in turn be `sample_size_scaled`, which the pass after that handles.
        let desugared_mbma = self.desugar_mbma_composites()?;
        let desugared_aggregate = desugared_mbma.desugar_aggregate_likelihoods()?;
        let desugared_sss = desugared_aggregate.desugar_sample_size_scaled_likelihoods()?;
        let desugared_tbs = desugared_sss.desugar_transform_both_sides_likelihoods()?;
        let desugared = desugared_tbs.desugar_random_effect_transforms()?;
        let mut plan = desugared.compile_desugared()?;
        // Restore the ORIGINAL, undesugared model on the plan (matches every other declarative
        // sugar's precedent — e.g. `iov_lumped`/`same` are likewise stored un-expanded) and
        // resolve reporting indices against it (issue #110).
        plan.model = self.clone();
        plan.random_effect_transforms = resolve_random_effect_transform_reporting(
            self,
            &plan.eta_ids,
            plan.occasion_block
                .as_ref()
                .map_or(&[][..], |occasion| &occasion.kappa_ids),
        )?;
        self.mark_aggregate_endpoints(&mut plan)?;
        Ok(plan)
    }

    /// Marks every compiled endpoint whose *original* likelihood scores an aggregate
    /// (summary-statistic) record (issue #206). Resolved against the restored, undesugared model
    /// for the same reason the random-effect-transform reporting above is: desugaring erases the
    /// authored kind, and aggregate-ness is a property of the kind, not of the expressions it
    /// happened to produce.
    fn mark_aggregate_endpoints(&self, plan: &mut ExecutableModelPlan) -> Result<()> {
        for (index, endpoint) in self.endpoints.iter().enumerate() {
            let ObservationLikelihood::SampleSizeScaled { n, error } = &endpoint.likelihood else {
                continue;
            };
            let NBinding::Event { statistic } = n;
            let ResidualError::Custom(custom) = &mut plan.endpoints[index].residual else {
                return Err(MantraError::Validation(format!(
                    "endpoint {} declares sample_size_scaled but did not compile to a custom \
likelihood",
                    endpoint.id.0
                )));
            };
            custom.aggregate = Some(CompiledAggregate {
                statistic_ids: vec![statistic.clone()],
                // The reported mean is centred on the prediction with variance `V(pred)/n` — the
                // moments simulation must draw from.
                summary_moments: Some((
                    Expression::Prediction,
                    Expression::Divide {
                        numerator: Box::new(tbs_error_variance_expr(error, Expression::Prediction)),
                        denominator: Box::new(Expression::Summary {
                            id: statistic.clone(),
                        }),
                    },
                )),
                value_residual: None,
            });
        }
        let parameters: BTreeMap<SemanticId, f64> = self
            .parameters
            .iter()
            .map(|parameter| (parameter.id.clone(), parameter.value))
            .collect();
        let lowered = self.desugar_mbma_composites()?;
        for (index, endpoint) in lowered.endpoints.iter().enumerate() {
            let ObservationLikelihood::AggregateLikelihood { terms } = &endpoint.likelihood else {
                continue;
            };
            // A named composite knows its reported summary's own moments, so it simulates from what
            // it fits. The generic kind does not, and falls back to the value term's sampler.
            let summary_moments = match &self.endpoints[index].likelihood {
                ObservationLikelihood::MbmaTruncatedSummary {
                    error,
                    sample_size,
                    censoring,
                } => mbma::truncated_summary_moments(error, sample_size, censoring.as_ref()),
                _ => None,
            };
            // The value term is resolved on its own so simulation can draw the reported value from
            // its own family sampler — a gamma-distributed reported SD is not drawn as a Gaussian.
            let value_residual = match aggregate::value_term(terms) {
                Some(term) => Some(Box::new(resolve_likelihood(&term.likelihood, &parameters)?)),
                None => None,
            };
            let ResidualError::Custom(custom) = &mut plan.endpoints[index].residual else {
                return Err(MantraError::Validation(format!(
                    "endpoint {} declares aggregate_likelihood but did not compile to a custom \
likelihood",
                    endpoint.id.0
                )));
            };
            // The terms' combined expected-information support, which the desugared `custom`
            // likelihood cannot recover for itself: a `custom` declares `ClosedForm` whenever it
            // carries a `fisher_weight` expression, and a sum of terms may carry one and still not
            // be a closed form for the whole (see `aggregate::combine_expected_information`).
            custom.expected_information = aggregate::combine(terms)?.expected_information;
            custom.aggregate = Some(CompiledAggregate {
                statistic_ids: aggregate::statistic_ids(terms),
                summary_moments,
                value_residual,
            });
        }
        Ok(())
    }

    /// Validates one endpoint against the compiled component and resolves its readout and error
    /// model: the observed compartment index (`None` = the analytical kernels' central
    /// concentration) and the resolved `ResidualError`.
    fn compile_endpoint(
        &self,
        endpoint: &Endpoint,
        kernel: &CompiledComponent,
        definitions: &BTreeMap<SemanticId, &Expression>,
        fixed: &BTreeMap<SemanticId, f64>,
    ) -> Result<(Option<usize>, ResidualError)> {
        if endpoint.component != *kernel.id() {
            return Err(MantraError::Validation(
                "endpoint references an unresolved component".into(),
            ));
        }
        let compartment_index = match (&endpoint.prediction, kernel) {
            (
                PredictionSource::CentralConcentration,
                CompiledComponent::OneCompartmentLinear(_)
                | CompiledComponent::MammillaryLinear(_)
                | CompiledComponent::OneCompartmentMichaelisMenten(_)
                | CompiledComponent::OneCompartmentZeroOrderElimination(_)
                | CompiledComponent::TransitAbsorptionLinear(_),
            ) => None,
            (PredictionSource::Compartment { id }, CompiledComponent::GenericOde(ode)) => Some(
                ode.compartments
                    .iter()
                    .position(|c| c == id)
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "endpoint prediction references unresolved compartment {}",
                            id.0
                        ))
                    })?,
            ),
            (PredictionSource::Compartment { id }, CompiledComponent::MatrixExponential(m)) => {
                Some(m.compartments.iter().position(|c| c == id).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "endpoint prediction references unresolved compartment {}",
                        id.0
                    ))
                })?)
            }
            (
                PredictionSource::CentralConcentration,
                CompiledComponent::GenericOde(_) | CompiledComponent::MatrixExponential(_),
            ) => {
                return Err(MantraError::Validation(
                    "central_concentration prediction requires a one_compartment_linear, \
mammillary_linear, one_compartment_michaelis_menten, one_compartment_zero_order_elimination, or \
transit_absorption_linear component"
                        .into(),
                ));
            }
            (
                PredictionSource::Compartment { .. },
                CompiledComponent::OneCompartmentLinear(_)
                | CompiledComponent::MammillaryLinear(_)
                | CompiledComponent::OneCompartmentMichaelisMenten(_)
                | CompiledComponent::OneCompartmentZeroOrderElimination(_)
                | CompiledComponent::TransitAbsorptionLinear(_),
            ) => {
                return Err(MantraError::Validation(
                    "compartment prediction requires a generic_ode or matrix_exponential component"
                        .into(),
                ));
            }
        };
        match &endpoint.likelihood {
            ObservationLikelihood::Custom {
                parameters: param_ids,
                observed_nll,
                censored_nll,
                right_censored_nll,
                interval_censored_nll,
                fisher_weight,
                expected_observation,
            } => {
                for id in param_ids {
                    let p = self
                        .parameters
                        .iter()
                        .find(|p| p.id == *id)
                        .ok_or_else(|| {
                            MantraError::Validation(format!(
                                "custom likelihood references undeclared parameter {}",
                                id.0
                            ))
                        })?;
                    if p.role != ParameterRole::Residual {
                        return Err(MantraError::Validation(format!(
                            "custom likelihood parameter {} must have role 'residual'",
                            id.0
                        )));
                    }
                }
                visit_expression_references(
                    observed_nll,
                    definitions,
                    fixed,
                    &BTreeSet::new(),
                    None,
                    true,
                )?;
                for censored in [
                    censored_nll.as_ref(),
                    right_censored_nll.as_deref(),
                    interval_censored_nll.as_deref(),
                ]
                .into_iter()
                .flatten()
                {
                    visit_expression_references(
                        censored,
                        definitions,
                        fixed,
                        &BTreeSet::new(),
                        None,
                        true,
                    )?;
                }
                if let Some(fisher) = fisher_weight {
                    visit_expression_references(
                        fisher,
                        definitions,
                        fixed,
                        &BTreeSet::new(),
                        None,
                        true,
                    )?;
                }
                if let Some(expected) = expected_observation {
                    visit_expression_references(
                        expected,
                        definitions,
                        fixed,
                        &BTreeSet::new(),
                        None,
                        true,
                    )?;
                }
            }
            ObservationLikelihood::NegativeBinomial { alpha } => {
                let p = self
                    .parameters
                    .iter()
                    .find(|p| p.id == *alpha)
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "negative_binomial likelihood references undeclared parameter {}",
                            alpha.0
                        ))
                    })?;
                if p.role != ParameterRole::Residual {
                    return Err(MantraError::Validation(format!(
                        "negative_binomial parameter {} must have role 'residual'",
                        alpha.0
                    )));
                }
            }
            ObservationLikelihood::Distribution { family, parameters } => {
                if distributions::has_lagged_binding(parameters) {
                    return Err(MantraError::Validation(
                        "a `lagged` parameter binding is legal only inside an \
`observed_lag_likelihood` transition"
                            .into(),
                    ));
                }
                distributions::validate_residual_bindings(*family, parameters, &self.parameters)?;
                let built = distributions::build(*family, parameters)?;
                if !built.uses_prediction {
                    return Err(MantraError::Validation(format!(
                        "distribution {} binds no parameter to the prediction, so the endpoint's \
structural prediction would never enter the likelihood",
                        family.name()
                    )));
                }
                for expression in [
                    Some(&built.observed_nll),
                    built.censored_nll.as_ref(),
                    built.fisher_weight.as_ref().ok(),
                    built.expected_observation.as_ref(),
                ]
                .into_iter()
                .flatten()
                {
                    visit_expression_references(
                        expression,
                        definitions,
                        fixed,
                        &BTreeSet::new(),
                        None,
                        true,
                    )?;
                }
            }
            ObservationLikelihood::ObservedLagLikelihood {
                initial,
                transitions,
                otherwise,
            } => {
                distributions::observed_lag::validate_residual_bindings(
                    initial,
                    transitions,
                    otherwise.as_ref(),
                    &self.parameters,
                )?;
                let built =
                    distributions::observed_lag::build(initial, transitions, otherwise.as_ref())?
                        .built;
                if !built.uses_prediction {
                    return Err(MantraError::Validation(
                        "observed_lag_likelihood binds no distribution parameter to the \
prediction, so the endpoint's structural prediction would never enter the likelihood"
                            .into(),
                    ));
                }
                for expression in [
                    Some(&built.observed_nll),
                    built.fisher_weight.as_ref().ok(),
                    built.expected_observation.as_ref(),
                ]
                .into_iter()
                .flatten()
                {
                    visit_expression_references(
                        expression,
                        definitions,
                        fixed,
                        &BTreeSet::new(),
                        None,
                        true,
                    )?;
                }
            }
            ObservationLikelihood::HiddenMarkovLikelihood {
                states,
                initial,
                transitions,
                transition_rates,
            } => {
                distributions::hidden_markov::check_structure(
                    states,
                    initial,
                    transitions,
                    transition_rates,
                )?;
                distributions::hidden_markov::validate_residual_bindings(
                    states,
                    initial,
                    transitions,
                    transition_rates,
                    &self.parameters,
                )?;
                let built = distributions::hidden_markov::build(
                    states,
                    initial,
                    transitions,
                    transition_rates,
                    &self
                        .parameters
                        .iter()
                        .map(|p| (p.id.clone(), p.value))
                        .collect(),
                )?;
                if !built.uses_prediction {
                    return Err(MantraError::Validation(
                        "hidden_markov_likelihood binds no state emission parameter to the \
prediction, so the endpoint's structural prediction would never enter the likelihood"
                            .into(),
                    ));
                }
            }
            ObservationLikelihood::MixedLikelihood { components } => {
                distributions::mixed::validate_residual_bindings(components, &self.parameters)?;
                let built = distributions::mixed::build(components)?.built;
                if !built.uses_prediction {
                    return Err(MantraError::Validation(
                        "mixture binds no distribution parameter or weight to the prediction, so \
the endpoint's structural prediction would never enter the likelihood"
                            .into(),
                    ));
                }
                for expression in [
                    Some(&built.observed_nll),
                    built.expected_observation.as_ref(),
                ]
                .into_iter()
                .flatten()
                {
                    visit_expression_references(
                        expression,
                        definitions,
                        fixed,
                        &BTreeSet::new(),
                        None,
                        true,
                    )?;
                }
            }
            _ => {}
        }
        let residual = resolve_likelihood(&endpoint.likelihood, fixed)?;
        Ok((compartment_index, residual))
    }

    /// Compiles an already-desugared model (issue #110): every declared `random_effect_
    /// transforms` reparametrization has already been expanded into ordinary `Expression`
    /// composition by `desugar_random_effect_transforms`, so this body — otherwise identical to
    /// `compile()` prior to issue #110 — never needs to know the feature exists.
    fn compile_desugared(&self) -> Result<ExecutableModelPlan> {
        // `occasion_block()` fully validates an occasion-level block (rule consistency, empty/
        // duplicate effects, covariance, and that no likelihood expression reaches it); this is
        // the single source of truth compile() also relies on below (issue #52 Stage 2).
        let occasion = self.occasion_block()?;
        let mut identifiers = BTreeSet::new();
        let mut fixed = BTreeMap::new();
        for parameter in &self.parameters {
            require_unique(&mut identifiers, &parameter.id, "parameter")?;
            parameter
                .domain
                .validate_value(parameter.value)
                .map_err(|error| {
                    MantraError::Validation(format!(
                        "parameter {} violates its declared domain: {error}",
                        parameter.id.0
                    ))
                })?;
            if parameter.unit.symbol.trim().is_empty() {
                return Err(MantraError::Validation(
                    "parameter unit cannot be empty".into(),
                ));
            }
            fixed.insert(parameter.id.clone(), parameter.value);
        }
        let subject_blocks: Vec<&RandomEffectBlock> = self
            .random_effects
            .iter()
            .filter(|block| block.level.is_subject())
            .collect();
        if subject_blocks.len() != 1 {
            return Err(MantraError::Unsupported(
                "the initial executable subset requires exactly one subject-level random-effect block".into(),
            ));
        }
        let block = subject_blocks[0];
        require_unique(&mut identifiers, &block.id, "random-effect block")?;
        if block.effects.is_empty() {
            return Err(MantraError::Validation(
                "random-effect block cannot be empty".into(),
            ));
        }
        let mut eta_set = BTreeSet::new();
        for effect in &block.effects {
            require_unique(&mut identifiers, effect, "random effect")?;
            if !eta_set.insert(effect.clone()) {
                return Err(MantraError::Validation("duplicate random effect".into()));
            }
        }
        validate_covariance(&block.covariance, block.effects.len(), true)?;
        let omega_replicas = resolve_covariance_replication(block)?;
        // The occasion block's own id/effects are registered for global uniqueness here (issue
        // #52 Stage 2); `occasion_block()` already validated its rule, covariance, and likelihood
        // non-reachability, so this is the only check left to `compile()` itself.
        let mut kappa_set = BTreeSet::new();
        if let Some(occasion_block) = occasion {
            require_unique(&mut identifiers, &occasion_block.id, "random-effect block")?;
            for effect in &occasion_block.effects {
                require_unique(&mut identifiers, effect, "random effect")?;
                if !kappa_set.insert(effect.clone()) {
                    return Err(MantraError::Validation("duplicate random effect".into()));
                }
            }
            if !occasion_block.same.is_empty() {
                return Err(MantraError::Unsupported(
                    "covariance replication ('same') is not yet supported on occasion-level random-effect blocks — issues #98/#186".into(),
                ));
            }
        }
        let random_set: BTreeSet<SemanticId> = eta_set
            .iter()
            .cloned()
            .chain(kappa_set.iter().cloned())
            .collect();
        let mut definitions = BTreeMap::new();
        for parameter in &self.individual_parameters {
            require_unique(&mut identifiers, &parameter.id, "individual parameter")?;
            definitions.insert(parameter.id.clone(), &parameter.expression);
        }
        let state_scope: BTreeSet<SemanticId> = self
            .components
            .first()
            .map(|component| {
                component
                    .declared_state_read_names()
                    .into_iter()
                    .map(SemanticId)
                    .collect()
            })
            .unwrap_or_default();
        let event_scoped_parameters = event_scoped_parameter_ids(&definitions)?;
        validate_expression_references(
            &definitions,
            &fixed,
            &random_set,
            &state_scope,
            &event_scoped_parameters,
        )?;
        let iov_lumped =
            resolve_iov_lumped(&self.iov_lumped, block, &definitions, &mut identifiers)?;
        if occasion.is_some() && !iov_lumped.is_empty() {
            return Err(MantraError::Unsupported(
                "iov_lumped declarations and an occasion-level random-effect block are mutually \
exclusive on one model (issue #183) — the occasion-aware execution path has no iov_lumped \
awareness and would silently sum every declared group's eta across every occasion instead of \
masking to the active one; pick one IOV representation"
                    .into(),
            ));
        }
        // `desugar_random_effect_transforms` (called by the outer `compile()` wrapper before this
        // body runs) already validated every declaration semantically; this only registers each
        // declaration's own id in the model-wide uniqueness check every other compiled construct
        // participates in (issue #110).
        for declaration in &self.random_effect_transforms {
            require_unique(&mut identifiers, &declaration.id, "random-effect transform")?;
        }
        if self.components.len() != 1 {
            return Err(MantraError::Unsupported(
                "multi-component execution is not supported by the initial compiler".into(),
            ));
        }
        let kernel = match &self.components[0] {
            StructuralComponent::OneCompartmentLinear {
                id,
                administration,
                clearance,
                volume,
                absorption_rate,
                initial_state: _,
            } => {
                require_unique(&mut identifiers, id, "component")?;
                for parameter in [Some(clearance), Some(volume), absorption_rate.as_ref()]
                    .into_iter()
                    .flatten()
                {
                    if !definitions.contains_key(parameter) {
                        return Err(MantraError::Validation(format!(
                            "component references unresolved individual parameter {}",
                            parameter.0
                        )));
                    }
                }
                match (administration, absorption_rate) {
                    (AdministrationRoute::ExtravascularFirstOrder, None) => {
                        return Err(MantraError::Validation(
                            "extravascular component requires an absorption-rate expression".into(),
                        ))
                    }
                    (AdministrationRoute::IvBolus | AdministrationRoute::Infusion, Some(_)) => {
                        return Err(MantraError::Validation(
                            "non-extravascular component cannot declare an absorption rate".into(),
                        ))
                    }
                    _ => {}
                }
                CompiledComponent::OneCompartmentLinear(CompiledOneCompartment {
                    id: id.clone(),
                    administration: *administration,
                    clearance: clearance.clone(),
                    volume: volume.clone(),
                    absorption_rate: absorption_rate.clone(),
                })
            }
            StructuralComponent::GenericOde {
                id,
                compartments,
                derivatives,
                dose_compartment,
                initial_state: _,
            } => {
                require_unique(&mut identifiers, id, "component")?;
                if compartments.is_empty() {
                    return Err(MantraError::Validation(
                        "generic_ode component must declare at least one compartment".into(),
                    ));
                }
                let mut compartment_set = BTreeSet::new();
                for compartment in compartments {
                    if !compartment_set.insert(compartment.clone()) {
                        return Err(MantraError::Validation(format!(
                            "duplicate generic_ode compartment {}",
                            compartment.0
                        )));
                    }
                }
                if derivatives.len() != compartments.len() {
                    return Err(MantraError::Validation(
                        "generic_ode component must declare exactly one derivative per compartment"
                            .into(),
                    ));
                }
                if !compartment_set.contains(dose_compartment) {
                    return Err(MantraError::Validation(format!(
                        "generic_ode dose_compartment {} is not a declared compartment",
                        dose_compartment.0
                    )));
                }
                validate_ode_component_references(
                    &compartment_set,
                    derivatives,
                    &definitions,
                    &fixed,
                    &random_set,
                )?;
                let tape = build_generic_ode_tape(derivatives, &definitions)?;
                CompiledComponent::GenericOde(CompiledOdeComponent {
                    id: id.clone(),
                    compartments: compartments.clone(),
                    derivatives: derivatives.clone(),
                    dose_compartment: dose_compartment.clone(),
                    tape,
                })
            }
            StructuralComponent::MammillaryLinear {
                id,
                dosing,
                central_clearance,
                central_volume,
                peripherals,
                initial_state: _,
            } => {
                require_unique(&mut identifiers, id, "component")?;
                if peripherals.is_empty() && matches!(dosing, MammillaryDosing::Direct { .. }) {
                    return Err(MantraError::Validation(
                        "mammillary_linear component must declare at least one peripheral or \
depot compartment; a model with neither should use one_compartment_linear instead"
                            .into(),
                    ));
                }
                if peripherals.len() > 3 {
                    return Err(MantraError::Unsupported(format!(
                        "mammillary_linear supports at most 3 peripheral compartments (the \
central+peripheral rate matrix's characteristic polynomial has degree 1 + peripherals, and \
degree > 4 has no general closed-form root solution by the Abel-Ruffini theorem); {} peripheral \
compartments were declared. Depot compartments are not subject to this bound — see \
`StructuralComponent::MammillaryLinear`'s doc comment — so this checks peripherals alone. Use \
generic_ode instead, which solves this structure numerically.",
                        peripherals.len()
                    )));
                }
                let depots: &[DepotCompartment] = match dosing {
                    MammillaryDosing::Direct { route } => {
                        if *route == AdministrationRoute::ExtravascularFirstOrder {
                            return Err(MantraError::Validation(
                                "mammillary_linear does not use extravascular_first_order \
administration; declare a depot compartment (dosing: bolus) instead"
                                    .into(),
                            ));
                        }
                        &[]
                    }
                    MammillaryDosing::Depot { depots } => depots.as_slice(),
                    MammillaryDosing::Absorption { model: absorption } => {
                        if matches!(absorption, AbsorptionModel::Transit { .. }) {
                            return Err(MantraError::Validation(
                                "transit absorption requires transit_absorption_linear".into(),
                            ));
                        }
                        for source in absorption.dose_value_sources() {
                            match source {
                                DoseValueSource::Individual { id }
                                    if !definitions.contains_key(id) =>
                                {
                                    return Err(MantraError::Validation(format!(
                                        "absorption references unresolved individual parameter {}",
                                        id.0
                                    )))
                                }
                                DoseValueSource::Literal { value } if !value.is_finite() => {
                                    return Err(MantraError::Validation(
                                        "dose literal values must be finite".into(),
                                    ))
                                }
                                _ => {}
                            }
                        }
                        if let AbsorptionModel::ZeroOrder { rate, duration, .. } = absorption {
                            if rate.is_some() == duration.is_some() {
                                return Err(MantraError::Validation(
                                    "zero_order absorption requires exactly one of rate or \
duration"
                                        .into(),
                                ));
                            }
                        }
                        if let AbsorptionModel::Parallel { pathways, .. } = absorption {
                            if pathways.len() < 2 {
                                return Err(MantraError::Validation(
                                    "parallel absorption requires at least two pathways".into(),
                                ));
                            }
                        }
                        &[]
                    }
                };
                for parameter in [central_clearance, central_volume]
                    .into_iter()
                    .chain(peripherals.iter().flat_map(|p| [&p.clearance, &p.volume]))
                    .chain(depots.iter().flat_map(|d| {
                        [Some(&d.rate_constant), d.dose_fraction.as_ref()]
                            .into_iter()
                            .flatten()
                    }))
                {
                    if !definitions.contains_key(parameter) {
                        return Err(MantraError::Validation(format!(
                            "component references unresolved individual parameter {}",
                            parameter.0
                        )));
                    }
                }
                for dosing_mode in [DepotDosing::Bolus, DepotDosing::ZeroOrder] {
                    let eligible: Vec<&DepotCompartment> = depots
                        .iter()
                        .filter(|d| d.dosing == dosing_mode || d.dosing == DepotDosing::Both)
                        .collect();
                    if eligible.len() > 1 && eligible.iter().any(|d| d.dose_fraction.is_none()) {
                        return Err(MantraError::Validation(format!(
                            "{} depots are eligible for the same administered-dose event kind; \
each needs an explicit dose_fraction to split the dose between them",
                            eligible.len()
                        )));
                    }
                }
                CompiledComponent::MammillaryLinear(CompiledMammillaryLinear {
                    id: id.clone(),
                    dosing: dosing.clone(),
                    central_clearance: central_clearance.clone(),
                    central_volume: central_volume.clone(),
                    peripherals: peripherals
                        .iter()
                        .map(|p| CompiledPeripheralCompartment {
                            clearance: p.clearance.clone(),
                            volume: p.volume.clone(),
                        })
                        .collect(),
                    event_scoped_fractions: depots
                        .iter()
                        .filter_map(|depot| depot.dose_fraction.clone())
                        .filter(|id| event_scoped_parameters.contains(id))
                        .collect(),
                    event_scoped_absorption: match dosing {
                        MammillaryDosing::Absorption { model } => {
                            model.event_scoped_sources(&event_scoped_parameters)
                        }
                        _ => BTreeSet::new(),
                    },
                })
            }
            StructuralComponent::OneCompartmentMichaelisMenten {
                id,
                vmax,
                km,
                volume,
                initial_state: _,
            } => {
                require_unique(&mut identifiers, id, "component")?;
                for parameter in [vmax, km, volume] {
                    if !definitions.contains_key(parameter) {
                        return Err(MantraError::Validation(format!(
                            "component references unresolved individual parameter {}",
                            parameter.0
                        )));
                    }
                }
                CompiledComponent::OneCompartmentMichaelisMenten(
                    CompiledOneCompartmentMichaelisMenten {
                        id: id.clone(),
                        vmax: vmax.clone(),
                        km: km.clone(),
                        volume: volume.clone(),
                    },
                )
            }
            StructuralComponent::OneCompartmentZeroOrderElimination {
                id,
                k0,
                volume,
                initial_state: _,
            } => {
                require_unique(&mut identifiers, id, "component")?;
                for parameter in [k0, volume] {
                    if !definitions.contains_key(parameter) {
                        return Err(MantraError::Validation(format!(
                            "component references unresolved individual parameter {}",
                            parameter.0
                        )));
                    }
                }
                CompiledComponent::OneCompartmentZeroOrderElimination(
                    CompiledOneCompartmentZeroOrderElimination {
                        id: id.clone(),
                        k0: k0.clone(),
                        volume: volume.clone(),
                    },
                )
            }
            StructuralComponent::TransitAbsorptionLinear {
                id,
                central_clearance,
                central_volume,
                peripherals,
                absorption,
                initial_state: _,
            } => {
                require_unique(&mut identifiers, id, "component")?;
                if peripherals.len() > 3 {
                    return Err(MantraError::Unsupported(format!(
                        "transit_absorption_linear supports at most 3 peripheral compartments (the \
central+peripheral rate matrix's characteristic polynomial has degree 1 + peripherals, and \
degree > 4 has no general closed-form root solution by the Abel-Ruffini theorem); {} peripheral \
compartments were declared. Use generic_ode instead, which solves this structure numerically.",
                        peripherals.len()
                    )));
                }
                for parameter in [central_clearance, central_volume] {
                    if !definitions.contains_key(parameter) {
                        return Err(MantraError::Validation(format!(
                            "component references unresolved individual parameter {}",
                            parameter.0
                        )));
                    }
                }
                for peripheral in peripherals {
                    for parameter in [&peripheral.clearance, &peripheral.volume] {
                        if !definitions.contains_key(parameter) {
                            return Err(MantraError::Validation(format!(
                                "peripheral component references unresolved individual parameter {}",
                                parameter.0
                            )));
                        }
                    }
                }
                let (compiled_absorption, event_scoped_bioavailability) = match absorption {
                    AbsorptionModel::Transit {
                        rate,
                        n,
                        bioavailability,
                    } => {
                        if !definitions.contains_key(rate) {
                            return Err(MantraError::Validation(format!(
                                "transit absorption rate references unresolved individual parameter {}",
                                rate.0
                            )));
                        }
                        let compiled_n = match n {
                            TransitShape::Fixed(v) => {
                                if !v.is_finite() || *v <= 0.0 {
                                    return Err(MantraError::Validation(format!(
                                        "fixed transit compartment count n must be positive and finite; got {v}"
                                    )));
                                }
                                CompiledTransitShape::Fixed(*v)
                            }
                            TransitShape::Parameter(param_id) => {
                                if !definitions.contains_key(param_id) {
                                    return Err(MantraError::Validation(format!(
                                        "transit compartment shape n references unresolved individual parameter {}",
                                        param_id.0
                                    )));
                                }
                                CompiledTransitShape::Parameter(param_id.clone())
                            }
                        };
                        if let Some(ref bio) = bioavailability {
                            if !definitions.contains_key(bio) {
                                return Err(MantraError::Validation(format!(
                                    "transit absorption bioavailability references unresolved individual parameter {}",
                                    bio.0
                                )));
                            }
                        }
                        // An event-scoped bioavailability is read once per dose, so it is kept out of
                        // the compiled model that up-front value evaluation walks (issue #99).
                        let event_scoped_bio = bioavailability
                            .clone()
                            .filter(|id| event_scoped_parameters.contains(id));
                        let compiled = CompiledAbsorptionModel::Transit {
                            rate: rate.clone(),
                            n: compiled_n,
                            bioavailability: if event_scoped_bio.is_some() {
                                None
                            } else {
                                bioavailability.clone()
                            },
                        };
                        (compiled, event_scoped_bio)
                    }
                    _ => {
                        return Err(MantraError::Validation(
                            "transit_absorption_linear requires model: transit".into(),
                        ))
                    }
                };
                CompiledComponent::TransitAbsorptionLinear(CompiledTransitAbsorptionLinear {
                    id: id.clone(),
                    central_clearance: central_clearance.clone(),
                    central_volume: central_volume.clone(),
                    peripherals: peripherals
                        .iter()
                        .map(|p| CompiledPeripheralCompartment {
                            clearance: p.clearance.clone(),
                            volume: p.volume.clone(),
                        })
                        .collect(),
                    absorption: compiled_absorption,
                    event_scoped_bioavailability,
                })
            }
            StructuralComponent::MatrixExponential {
                id,
                compartments,
                transfers,
                eliminations,
                dose_compartment,
                initial_state: _,
            } => {
                require_unique(&mut identifiers, id, "component")?;
                if compartments.is_empty() {
                    return Err(MantraError::Validation(
                        "matrix_exponential component requires at least one compartment".into(),
                    ));
                }
                let mut comp_set = BTreeSet::new();
                for comp in compartments {
                    if !comp_set.insert(comp) {
                        return Err(MantraError::Validation(format!(
                            "duplicate compartment {} in matrix_exponential component",
                            comp.0
                        )));
                    }
                }
                if !comp_set.contains(dose_compartment) {
                    return Err(MantraError::Validation(format!(
                        "matrix_exponential dose_compartment {} is not in declared compartments",
                        dose_compartment.0
                    )));
                }
                let mut compiled_transfers = Vec::new();
                for transfer in transfers {
                    let from_index = compartments
                        .iter()
                        .position(|c| c == &transfer.from)
                        .ok_or_else(|| {
                            MantraError::Validation(format!(
                                "transfer from {} references undeclared compartment",
                                transfer.from.0
                            ))
                        })?;
                    let to_index = compartments
                        .iter()
                        .position(|c| c == &transfer.to)
                        .ok_or_else(|| {
                            MantraError::Validation(format!(
                                "transfer to {} references undeclared compartment",
                                transfer.to.0
                            ))
                        })?;
                    if from_index == to_index {
                        return Err(MantraError::Validation(format!(
                            "transfer from and to the same compartment {} is not allowed",
                            transfer.from.0
                        )));
                    }
                    if !definitions.contains_key(&transfer.rate) {
                        return Err(MantraError::Validation(format!(
                            "transfer rate references unresolved individual parameter {}",
                            transfer.rate.0
                        )));
                    }
                    compiled_transfers.push(CompiledLinearTransfer {
                        from: transfer.from.clone(),
                        to: transfer.to.clone(),
                        from_index,
                        to_index,
                        rate: transfer.rate.clone(),
                    });
                }
                let mut compiled_eliminations = Vec::new();
                for elim in eliminations {
                    let compartment_index = compartments
                        .iter()
                        .position(|c| c == &elim.compartment)
                        .ok_or_else(|| {
                            MantraError::Validation(format!(
                                "elimination references undeclared compartment {}",
                                elim.compartment.0
                            ))
                        })?;
                    if !definitions.contains_key(&elim.rate) {
                        return Err(MantraError::Validation(format!(
                            "elimination rate references unresolved individual parameter {}",
                            elim.rate.0
                        )));
                    }
                    compiled_eliminations.push(CompiledLinearElimination {
                        compartment: elim.compartment.clone(),
                        compartment_index,
                        rate: elim.rate.clone(),
                    });
                }
                CompiledComponent::MatrixExponential(CompiledMatrixExponential {
                    id: id.clone(),
                    compartments: compartments.clone(),
                    transfers: compiled_transfers,
                    eliminations: compiled_eliminations,
                    dose_compartment: dose_compartment.clone(),
                })
            }
        };
        if occasion.is_some()
            && !matches!(
                kernel,
                CompiledComponent::OneCompartmentLinear(_) | CompiledComponent::GenericOde(_)
            )
        {
            return Err(MantraError::Unsupported(format!(
                "occasion-level random-effect execution is only supported for the \
one-compartment analytical and generic_ode kernels (issue #52 Stage 2); this package compiles a \
{} kernel",
                kernel_kind_name(&kernel)
            )));
        }
        let mut compiled_endpoints = Vec::with_capacity(self.endpoints.len());
        let mut residual_owner: BTreeMap<SemanticId, SemanticId> = BTreeMap::new();
        let mut residual_offset = 0;
        for endpoint in &self.endpoints {
            require_unique(&mut identifiers, &endpoint.id, "endpoint")?;
            let (compartment_index, residual) =
                self.compile_endpoint(endpoint, &kernel, &definitions, &fixed)?;
            let residual_ids = likelihood_residual_parameter_ids(&endpoint.likelihood);
            for id in &residual_ids {
                if let Some(owner) = residual_owner.insert(id.clone(), endpoint.id.clone()) {
                    return Err(MantraError::Unsupported(format!(
                        "residual parameter {} is referenced by endpoints {} and {}; endpoints \
must own disjoint residual parameters so per-endpoint residual coordinates stay unambiguous",
                        id.0, owner.0, endpoint.id.0
                    )));
                }
            }
            compiled_endpoints.push(CompiledEndpoint {
                id: endpoint.id.clone(),
                compartment_index,
                residual,
                residual_range: residual_offset..residual_offset + residual_ids.len(),
                reads_observed_lag: likelihood_reads_observed_lag(&endpoint.likelihood),
                summary_statistic_ids: likelihood_summary_statistic_ids(&endpoint.likelihood),
            });
            residual_offset += residual_ids.len();
        }
        if compiled_endpoints.is_empty() {
            return Err(MantraError::Validation(
                "at least one endpoint is required".into(),
            ));
        }
        let fixed_parameter_ids = self
            .parameters
            .iter()
            .filter(|p| p.role == ParameterRole::Structural)
            .map(|p| match p.domain {
                ParameterDomain::Positive
                | ParameterDomain::Real
                | ParameterDomain::Bounded { .. }
                | ParameterDomain::GreaterThan { .. }
                | ParameterDomain::Nonnegative => Ok(p.id.clone()),
            })
            .collect::<Result<Vec<_>>>()?;
        // Every residual coordinate carries its own chart (`residual_chart_derivatives`): the log
        // chart for `positive`/`nonnegative`, the shifted-log chart for `greater_than`, the scaled
        // logit chart for `bounded` and the identity chart for `real`. The built-in Gaussian,
        // log-normal and negative-binomial scales are nonnegative by definition, so their declared
        // domain must lie in `[0, inf)`; a `custom` likelihood owns its own admissibility and a
        // value outside its support surfaces as a record error, never a filtered record.
        for endpoint in &self.endpoints {
            if matches!(
                endpoint.likelihood,
                ObservationLikelihood::Custom { .. }
                    | ObservationLikelihood::Distribution { .. }
                    | ObservationLikelihood::MixedLikelihood { .. }
                    | ObservationLikelihood::ObservedLagLikelihood { .. }
                    | ObservationLikelihood::HiddenMarkovLikelihood { .. }
            ) {
                continue;
            }
            // `power_normal`'s `power` exponent is a shape parameter, not a scale — it is
            // unrestricted (may be negative, zero or fractional), so only `sigma_prop` is checked
            // here for that kind.
            let scale_ids: Vec<SemanticId> = match &endpoint.likelihood {
                ObservationLikelihood::PowerNormal { sigma_prop, .. } => vec![sigma_prop.clone()],
                _ => likelihood_residual_parameter_ids(&endpoint.likelihood),
            };
            for id in scale_ids {
                let Some(p) = self
                    .parameters
                    .iter()
                    .find(|p| p.id == id && p.role == ParameterRole::Residual)
                else {
                    continue;
                };
                if !domain_lies_within(&p.domain, Some(0.0), true) {
                    return Err(MantraError::Validation(format!(
                        "residual parameter {} is a scale of the built-in {} likelihood but \
declares domain {:?}, which is not contained in [0, inf); declare positive, nonnegative, \
greater_than with lower >= 0 or bounded with lower >= 0",
                        p.id.0,
                        likelihood_kind_name(&endpoint.likelihood),
                        p.domain
                    )));
                }
            }
        }
        if fixed_parameter_ids.is_empty() {
            return Err(MantraError::Validation(
                "at least one structural fixed parameter is required".into(),
            ));
        }
        let individual_parameter_definitions = self
            .individual_parameters
            .iter()
            .map(|parameter| (parameter.id.clone(), parameter.expression.clone()))
            .collect();
        let occasion_block = occasion.map(|occasion_block| {
            let RandomEffectLevel::Occasion(rule) = &occasion_block.level else {
                unreachable!("occasion_block() returns only occasion-level blocks")
            };
            CompiledOccasionBlock {
                kappa_ids: occasion_block.effects.clone(),
                pi: occasion_block.covariance.clone(),
                rule: rule.clone(),
            }
        });
        let initial_state = compile_initial_state(
            self.components[0].initial_state(),
            &kernel,
            &individual_parameter_definitions,
        )?;
        let mut continuous_reads = self.components[0].continuous_individual_reads();
        for endpoint in &self.endpoints {
            if let ObservationLikelihood::Custom {
                observed_nll,
                censored_nll,
                right_censored_nll,
                interval_censored_nll,
                fisher_weight,
                expected_observation,
                ..
            } = &endpoint.likelihood
            {
                for expression in [
                    Some(observed_nll),
                    censored_nll.as_ref(),
                    right_censored_nll.as_deref(),
                    interval_censored_nll.as_deref(),
                    fisher_weight.as_ref(),
                    expected_observation.as_ref(),
                ]
                .into_iter()
                .flatten()
                {
                    for id in expression_leaf_ids(expression, "individual") {
                        continuous_reads.push(("a custom likelihood expression".into(), id));
                    }
                }
            }
        }
        reject_event_scoped_in_continuous_contexts(
            &continuous_reads,
            &individual_parameter_definitions,
            &event_scoped_parameters,
        )?;
        self.validate_dose_values(
            &kernel,
            &individual_parameter_definitions,
            occasion.is_some(),
            !iov_lumped.is_empty(),
        )?;
        let consumed_by_dose_values = self.dose_values.as_ref().is_some_and(|values| {
            values.declared().iter().any(|(_, source)| {
                matches!(source, DoseValueSource::Individual { id }
                    if event_scoped_parameters.contains(id))
            })
        });
        let consumed_by_depot_fractions = matches!(
            &kernel,
            CompiledComponent::MammillaryLinear(mammillary)
                if !mammillary.event_scoped_fractions.is_empty()
        );
        // An absorption model's own per-dose sources (issue #99 Part B).
        let consumed_by_absorption = match &kernel {
            CompiledComponent::MammillaryLinear(mammillary) => {
                !mammillary.event_scoped_absorption.is_empty()
            }
            CompiledComponent::TransitAbsorptionLinear(transit) => {
                transit.event_scoped_bioavailability.is_some()
            }
            _ => false,
        };
        if !event_scoped_parameters.is_empty()
            && !consumed_by_dose_values
            && !consumed_by_depot_fractions
            && !consumed_by_absorption
        {
            return Err(MantraError::Validation(format!(
                "individual parameter(s) {} read compartment state (event-scoped, issue #99) but \
no dose_values source, depot dose_fraction or absorption-model dose value consumes them",
                event_scoped_parameters
                    .iter()
                    .map(|id| id.0.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        let plan = ExecutableModelPlan {
            model: self.clone(),
            kernel,
            eta_ids: block.effects.clone(),
            omega: block.covariance.clone(),
            omega_replicas,
            iov_lumped,
            // Resolved by the outer `compile()` wrapper against the ORIGINAL (undesugared)
            // model, once this desugared plan's `eta_ids` are known (issue #110).
            random_effect_transforms: Vec::new(),
            occasion_block,
            initial_state,
            endpoints: compiled_endpoints,
            fixed_parameter_ids,
            chart_scale: None,
            individual_parameter_definitions,
            event_scoped_parameters,
            held_fixed_parameter_ids: BTreeSet::new(),
            held_residual_parameter_ids: BTreeSet::new(),
            omega_held: Vec::new(),
            pi_held: Vec::new(),
            resolved_covariates: BTreeMap::new(),
        };
        // Self-check by evaluating once at eta=0 (and, for a generic_ode component, state=0) to
        // fail fast on domain errors baked into the model, mirroring the analytical kernel's own
        // `individual_values` self-check below.
        //
        // `individual_values` and its five analytical-kernel siblings below only know how to seed
        // `eta_ids`; they have no kappa plumbing yet (issue #52 Stage 2 lands occasion-aware
        // kernel execution in a later phase). A model with an occasion block is therefore skipped
        // here for the kernels that don't yet support one at all (`compile()` already rejected
        // those above) — `OneCompartmentLinear` reaches this arm only when occasion-aware
        // execution is genuinely coming, but its own self-check is still eta-only until then, so
        // it's skipped too, deliberately: `validate_expression_references` above already ran this
        // exact domain-error check at eta=0 *and* kappa=0 (via `random_set`), so no coverage is
        // lost by skipping the kernel-specific duplicate of it here.
        if plan.occasion_block.is_some()
            && matches!(plan.kernel, CompiledComponent::OneCompartmentLinear(_))
        {
            return Ok(plan);
        }
        // A model reading a declared covariate has no resolved value yet — that's a per-subject,
        // post-compile concern via `with_covariates` — and no single synthetic constant is safe to
        // seed here (0.0 breaks a multiplicative formula; no constant is right for every formula
        // shape), so these five analytical-kernel self-checks are skipped entirely for such a model
        // (issue #60, Stage 1), the same treatment `validate_expression_references` already gives a
        // covariate-reading individual parameter earlier in `compile()`. A real domain error still
        // surfaces once a real covariate value is supplied. `GenericOde` below is unaffected: its
        // tape-vs-tree-walk cross-check is a different, narrower claim (the two evaluators agree
        // with each other, not that the formula is in-domain at some synthetic point), so it keeps
        // running with covariate ids seeded at 0.0 — safe there because it only compares two
        // evaluators against each other, never asserts positivity of the result.
        if plan.uses_covariates() && !matches!(plan.kernel, CompiledComponent::GenericOde(_)) {
            return Ok(plan);
        }
        match &plan.kernel {
            CompiledComponent::OneCompartmentLinear(_) => {
                plan.individual_values(&vec![0.0; plan.eta_dimension()])?;
            }
            CompiledComponent::MammillaryLinear(_) => {
                plan.mammillary_values(&vec![0.0; plan.eta_dimension()])?;
            }
            CompiledComponent::OneCompartmentMichaelisMenten(_) => {
                plan.michaelis_menten_values(&vec![0.0; plan.eta_dimension()])?;
            }
            CompiledComponent::OneCompartmentZeroOrderElimination(_) => {
                plan.zero_order_elimination_values(&vec![0.0; plan.eta_dimension()])?;
            }
            CompiledComponent::TransitAbsorptionLinear(_) => {
                plan.transit_absorption_values(&vec![0.0; plan.eta_dimension()])?;
            }
            CompiledComponent::MatrixExponential(_) => {
                plan.matrix_exponential_values(&vec![0.0; plan.eta_dimension()])?;
            }
            CompiledComponent::GenericOde(ode) => {
                // Covariate ids share `Fixed`'s runtime map (issue #60, Stage 1), so a
                // covariate-reading individual parameter needs an entry here too — the actual
                // value is a data-binding concern `compile()` can't know, so this compile-time
                // self-check (like the occasion block's kappa ids below) seeds 0.0.
                let fixed: BTreeMap<_, _> = plan
                    .model
                    .parameters
                    .iter()
                    .map(|parameter| {
                        (
                            parameter.id.clone(),
                            ForwardValue::constant(parameter.value, 0),
                        )
                    })
                    .chain(
                        plan.covariate_ids()
                            .into_iter()
                            .map(|id| (id, ForwardValue::constant(0.0, 0))),
                    )
                    .collect();
                // Includes the occasion block's kappa ids at 0.0 too (issue #52 Stage 2), so a
                // generic_ode component whose derivatives reference kappa still gets the tape-
                // vs-tree-walk cross-check below — that check is orthogonal to Phase 3's real
                // derivative-width occasion plumbing, since it only evaluates values (width 0).
                let random: BTreeMap<_, _> = plan
                    .eta_ids
                    .iter()
                    .cloned()
                    .chain(
                        plan.occasion_block
                            .iter()
                            .flat_map(|occasion_block| occasion_block.kappa_ids.iter().cloned()),
                    )
                    .map(|id| (id, ForwardValue::constant(0.0, 0)))
                    .collect();
                let state: BTreeMap<_, _> = ode
                    .compartments
                    .iter()
                    .cloned()
                    .map(|id| (id, ForwardValue::constant(0.0, 0)))
                    .collect();
                let mut scratch = Vec::new();
                plan.ode_tape_forward(&fixed, &random, &state, &mut scratch)?;
                for index in 0..ode.compartments.len() {
                    let tree_walk = plan.ode_derivative_forward(index, &fixed, &random, &state)?;
                    let tape = plan.ode_tape_compartment(&scratch, index)?;
                    if tree_walk.value != tape.value || tree_walk.derivatives != tape.derivatives {
                        return Err(MantraError::Validation(format!(
                            "generic_ode tape evaluator disagrees with the reference tree-walk \
                             evaluator at compartment {index} of component {} — this indicates a \
                             tape lowering/execution bug, not a model authoring error",
                            ode.id.0
                        )));
                    }
                }
            }
        }
        Ok(plan)
    }

    /// Desugars every endpoint's `sample_size_scaled` (MBMA, issue #188) likelihood into an
    /// equivalent `Custom` likelihood — mirrors `desugar_transform_both_sides_likelihoods`'s own
    /// precedent (a no-op clone when nothing needs desugaring, every scale parameter's role and
    /// domain validated first, `plan.model` restored to the undesugared input afterward so
    /// `sample_size_scaled` is still what reports/round-trips see). Runs before that pass in
    /// `compile()` — the two are independent (`sample_size_scaled` never wraps
    /// `transform_both_sides` or vice versa, since `error` is a `TbsErrorModel`, not a nested
    /// `ObservationLikelihood`), so the order between them doesn't matter, but keeping it fixed
    /// keeps `compile()` deterministic to read.
    ///
    /// `V_eff(pred) = error's own V(pred) / n`. The Fisher weight is **not** `n *
    /// error.fisher_weight(pred)`: for the general heteroscedastic-Gaussian expected-information
    /// identity `I(pred) = 1/V + 0.5*(V'/V)^2`, scaling `V -> V/n` scales `V'/V` by exactly 1 (the
    /// `n` cancels between numerator and denominator), so `I_eff = n/V + 0.5*(V'/V)^2 = I(pred) +
    /// (n-1)/V(pred)` — verified algebraically to reduce to the naive `n * I(pred)` only when
    /// `V' = 0` (i.e. `additive_normal`, where the two formulas agree) and cross-checked
    /// numerically against finite differences of the desugared NLL in this file's
    /// `sample_size_scaled_fisher_weight_matches_finite_difference_hessian` test.
    /// Lowers every endpoint's named MBMA composite (issue #206) into the equivalent
    /// `AggregateLikelihood` term list, so the composite is demonstrably sugar over the general
    /// kind rather than a parallel scoring rule.
    fn desugar_mbma_composites(&self) -> Result<ScientificModel> {
        let composite = |likelihood: &ObservationLikelihood| {
            matches!(
                likelihood,
                ObservationLikelihood::MbmaTruncatedSummary { .. }
                    | ObservationLikelihood::MbmaOrderStatisticSummary { .. }
            )
        };
        let anywhere = self.endpoints.iter().any(|endpoint| {
            composite(&endpoint.likelihood)
                || matches!(&endpoint.likelihood, ObservationLikelihood::AggregateLikelihood { terms }
                    if terms.iter().any(|term| composite(&term.likelihood)))
        });
        if !anywhere {
            return Ok(self.clone());
        }
        let mut model = self.clone();
        for endpoint in &mut model.endpoints {
            if composite(&endpoint.likelihood) {
                let terms = self.mbma_composite_terms(&endpoint.id, &endpoint.likelihood)?;
                endpoint.likelihood = ObservationLikelihood::AggregateLikelihood { terms };
                continue;
            }
            let ObservationLikelihood::AggregateLikelihood { terms } = &endpoint.likelihood else {
                continue;
            };
            // A composite used as a *term* lowers into the outer list rather than nesting: it is
            // already a term list, so splicing it in is what "a composite is sugar over terms"
            // means. The outer term's id prefixes the spliced ids so errors still name where a
            // term came from, and its guard rides along on every one of them — which is what lets
            // a guarded `mbma_truncated_summary` and a guarded `mbma_order_statistic_summary` sit
            // on one endpoint and score the trials that reported each.
            let mut lowered = Vec::with_capacity(terms.len());
            for term in terms {
                if !composite(&term.likelihood) {
                    lowered.push(term.clone());
                    continue;
                }
                if !matches!(term.observation, AggregateObservationSource::Value) {
                    return Err(MantraError::Validation(format!(
                        "endpoint {}: aggregate term '{}' is an MBMA composite, which binds every \
quantity it scores itself, so its observation must be the record's own value",
                        endpoint.id.0, term.id.0
                    )));
                }
                let inner = self.mbma_composite_terms(&endpoint.id, &term.likelihood)?;
                for mut spliced in inner {
                    spliced.id = SemanticId(format!("{}.{}", term.id.0, spliced.id.0));
                    spliced.when = term.when.clone();
                    lowered.push(spliced);
                }
            }
            endpoint.likelihood = ObservationLikelihood::AggregateLikelihood { terms: lowered };
        }
        Ok(model)
    }

    /// The term list one MBMA composite lowers to, with its error model's shape parameters checked.
    fn mbma_composite_terms(
        &self,
        endpoint: &SemanticId,
        likelihood: &ObservationLikelihood,
    ) -> Result<Vec<AggregateTerm>> {
        let error = match likelihood {
            ObservationLikelihood::MbmaTruncatedSummary { error, .. }
            | ObservationLikelihood::MbmaOrderStatisticSummary { error, .. } => error,
            _ => unreachable!("only called for a composite"),
        };
        for shape in tbs_error_shape_parameters(error) {
            require_transform_both_sides_shape_parameter(&shape, endpoint, self)?;
        }
        match likelihood {
            ObservationLikelihood::MbmaTruncatedSummary {
                sample_size,
                censoring,
                ..
            } => mbma::truncated_summary_terms(endpoint, error, sample_size, censoring.as_ref()),
            ObservationLikelihood::MbmaOrderStatisticSummary {
                sample_size,
                quantiles,
                ..
            } => mbma::order_statistic_summary_terms(endpoint, error, sample_size, quantiles),
            _ => unreachable!("only called for a composite"),
        }
    }

    /// Desugars every endpoint's `aggregate_likelihood` (issue #206) into an equivalent `Custom`
    /// likelihood: each term reduced to its expression slots, its `observation` leaf rebound to the
    /// quantity the term scores, and the slots summed. See [`crate::aggregate`] for why summing is
    /// a declared chain-rule factorization rather than an independence assumption.
    ///
    /// Mirrors `desugar_sample_size_scaled_likelihoods`'s precedent exactly: a no-op clone when
    /// nothing needs desugaring, and `plan.model` restored to the undesugared input afterward so
    /// `aggregate_likelihood` is still what reports and round-trips see.
    fn desugar_aggregate_likelihoods(&self) -> Result<ScientificModel> {
        if !self.endpoints.iter().any(|endpoint| {
            matches!(
                endpoint.likelihood,
                ObservationLikelihood::AggregateLikelihood { .. }
            )
        }) {
            return Ok(self.clone());
        }
        let mut model = self.clone();
        for endpoint in &mut model.endpoints {
            let ObservationLikelihood::AggregateLikelihood { terms } = &endpoint.likelihood else {
                continue;
            };
            let parts = aggregate::combine(terms).map_err(|error| match error {
                MantraError::Unsupported(message) => {
                    MantraError::Unsupported(format!("endpoint {}: {message}", endpoint.id.0))
                }
                other => other,
            })?;
            endpoint.likelihood = ObservationLikelihood::Custom {
                parameters: parts.parameters,
                observed_nll: parts.observed_nll,
                censored_nll: parts.censored_nll,
                right_censored_nll: parts.right_censored_nll.map(Box::new),
                interval_censored_nll: parts.interval_censored_nll.map(Box::new),
                fisher_weight: parts.fisher_weight,
                expected_observation: parts.expected_observation,
            };
        }
        Ok(model)
    }

    fn desugar_sample_size_scaled_likelihoods(&self) -> Result<ScientificModel> {
        if !self.endpoints.iter().any(|endpoint| {
            matches!(
                endpoint.likelihood,
                ObservationLikelihood::SampleSizeScaled { .. }
            )
        }) {
            return Ok(self.clone());
        }
        let mut model = self.clone();
        for endpoint in &mut model.endpoints {
            let ObservationLikelihood::SampleSizeScaled { n, error } = &endpoint.likelihood else {
                continue;
            };
            for shape in tbs_error_shape_parameters(error) {
                require_transform_both_sides_shape_parameter(&shape, &endpoint.id, self)?;
            }
            let NBinding::Event { statistic } = n;
            if statistic.0.trim().is_empty() {
                return Err(MantraError::Validation(format!(
                    "endpoint {}'s sample_size_scaled likelihood names an empty summary statistic \
for n",
                    endpoint.id.0
                )));
            }
            // `n`'s admissible range (finite, at least 1) is a property of the data, so it is
            // enforced per record against the statistic's own declared numeric domain rather than
            // once here against a literal.
            let n_expr = Expression::Summary {
                id: statistic.clone(),
            };
            let v = tbs_error_variance_expr(error, Expression::Prediction);
            let v_eff = Expression::Divide {
                numerator: Box::new(v.clone()),
                denominator: Box::new(n_expr.clone()),
            };
            let r = Expression::Subtract {
                left: Box::new(Expression::Observation),
                right: Box::new(Expression::Prediction),
            };
            let observed_nll = Expression::Multiply {
                args: vec![
                    Expression::Constant { value: 0.5 },
                    Expression::Add {
                        args: vec![
                            Expression::Log {
                                arg: Box::new(Expression::Multiply {
                                    args: vec![
                                        Expression::Constant {
                                            value: 2.0 * std::f64::consts::PI,
                                        },
                                        v_eff.clone(),
                                    ],
                                }),
                            },
                            Expression::Divide {
                                numerator: Box::new(Expression::Multiply {
                                    args: vec![r.clone(), r],
                                }),
                                denominator: Box::new(v_eff.clone()),
                            },
                        ],
                    },
                ],
            };
            let censored_z = Expression::Divide {
                numerator: Box::new(Expression::Subtract {
                    left: Box::new(Expression::Lloq),
                    right: Box::new(Expression::Prediction),
                }),
                denominator: Box::new(Expression::Sqrt {
                    arg: Box::new(v_eff),
                }),
            };
            let censored_nll = Expression::Multiply {
                args: vec![
                    Expression::Constant { value: -1.0 },
                    Expression::LogNdtr {
                        arg: Box::new(censored_z),
                    },
                ],
            };
            // I_eff(pred) = I(pred) + (n-1)/V(pred) — see this method's own doc comment.
            let fisher_weight = Expression::Add {
                args: vec![
                    tbs_error_fisher_weight_expr(error, Expression::Prediction),
                    Expression::Divide {
                        numerator: Box::new(Expression::Subtract {
                            left: Box::new(n_expr),
                            right: Box::new(Expression::Constant { value: 1.0 }),
                        }),
                        denominator: Box::new(v),
                    },
                ],
            };
            endpoint.likelihood = ObservationLikelihood::Custom {
                parameters: tbs_error_parameter_ids(error),
                observed_nll,
                censored_nll: Some(censored_nll),
                right_censored_nll: None,
                interval_censored_nll: None,
                fisher_weight: Some(fisher_weight),
                expected_observation: None,
            };
        }
        Ok(model)
    }

    /// Desugars every endpoint's `transform_both_sides` (dTBS, issue #188) likelihood into an
    /// equivalent `Custom` likelihood, returning a rewritten model for `compile_desugared` (and
    /// `desugar_random_effect_transforms`, which runs after this pass) to compile exactly as if
    /// the user had hand-authored the composed `observed_nll`/`censored_nll`/`fisher_weight`
    /// expressions — mirrors `desugar_random_effect_transforms`'s own precedent below (a no-op
    /// clone when nothing needs desugaring, `RandomEffectTransform::HeavyTail` explicitly
    /// rejected, every shape parameter's role and domain validated against `self.parameters`
    /// before building the substitute expressions). `plan.model` is restored to this method's
    /// undesugared input afterward (`compile`), matching every other declarative sugar's
    /// precedent, so `transform_both_sides` is still what reports/round-trips see.
    fn desugar_transform_both_sides_likelihoods(&self) -> Result<ScientificModel> {
        if !self.endpoints.iter().any(|endpoint| {
            matches!(
                endpoint.likelihood,
                ObservationLikelihood::TransformBothSides { .. }
            )
        }) {
            return Ok(self.clone());
        }
        let mut model = self.clone();
        for endpoint in &mut model.endpoints {
            let ObservationLikelihood::TransformBothSides { transform, error } =
                &endpoint.likelihood
            else {
                continue;
            };
            for shape in transform.shape_parameters() {
                require_transform_both_sides_shape_parameter(&shape, &endpoint.id, self)?;
            }
            for shape in tbs_error_shape_parameters(error) {
                require_transform_both_sides_shape_parameter(&shape, &endpoint.id, self)?;
            }
            // `power_normal`'s `power` (if `error` is one) is validated by the generic
            // `Custom`-parameter role check (`compile_endpoint`) once desugared, exactly like its
            // native counterpart — no separate domain check, matching `power_normal`'s own.
            let g_y = tbs_transform_value_expr(transform, Expression::Observation);
            let g_pred = tbs_transform_value_expr(transform, Expression::Prediction);
            let variance = tbs_error_variance_expr(error, g_pred.clone());
            let diff = Expression::Subtract {
                left: Box::new(g_y),
                right: Box::new(g_pred.clone()),
            };
            let gaussian_term = Expression::Multiply {
                args: vec![
                    Expression::Constant { value: 0.5 },
                    Expression::Add {
                        args: vec![
                            Expression::Log {
                                arg: Box::new(Expression::Multiply {
                                    args: vec![
                                        Expression::Constant {
                                            value: 2.0 * std::f64::consts::PI,
                                        },
                                        variance.clone(),
                                    ],
                                }),
                            },
                            Expression::Divide {
                                numerator: Box::new(Expression::Multiply {
                                    args: vec![diff.clone(), diff],
                                }),
                                denominator: Box::new(variance.clone()),
                            },
                        ],
                    },
                ],
            };
            // The Jacobian term (`-ln|dg/dy(y)|`) is a function of the observation and the
            // transform's own shape parameters only, never `pred` — exactly like `log_normal`'s
            // `+observation.ln()` term, which this generalizes.
            let jacobian_term =
                tbs_transform_log_abs_derivative_expr(transform, Expression::Observation);
            let observed_nll = Expression::Subtract {
                left: Box::new(gaussian_term),
                right: Box::new(jacobian_term),
            };
            // Censored (BLQ) branch: `-ln(Phi((g(lloq)-g(pred))/sqrt(V(g(pred)))))`, no Jacobian
            // term (censoring contributes a probability, not a density) — mirrors `log_normal`'s
            // own censored branch, generalized to `g` and to `error`'s own variance. `log_ndtr`
            // is `ln(Phi(x))`, numerically stable in both tails.
            let g_lloq = tbs_transform_value_expr(transform, Expression::Lloq);
            let censored_z = Expression::Divide {
                numerator: Box::new(Expression::Subtract {
                    left: Box::new(g_lloq),
                    right: Box::new(g_pred.clone()),
                }),
                denominator: Box::new(Expression::Sqrt {
                    arg: Box::new(variance),
                }),
            };
            let censored_nll = Expression::Multiply {
                args: vec![
                    Expression::Constant { value: -1.0 },
                    Expression::LogNdtr {
                        arg: Box::new(censored_z),
                    },
                ],
            };
            // Closed-form Fisher weight: `I_outer(pred) = I(g(pred)) * g'(pred)^2` — see
            // `tbs_error_fisher_weight_expr`'s doc comment for the reparametrization identity.
            // `g'(pred)` is the transform's derivative evaluated AT the raw prediction (not at
            // `g_pred`, the already-transformed value) — `tbs_transform_log_abs_derivative_expr`
            // always takes the raw leaf its `ln|g'(.)|` is evaluated at.
            let ln_g_prime_pred =
                tbs_transform_log_abs_derivative_expr(transform, Expression::Prediction);
            let g_prime_pred_squared = Expression::Exp {
                arg: Box::new(Expression::Multiply {
                    args: vec![Expression::Constant { value: 2.0 }, ln_g_prime_pred],
                }),
            };
            let fisher_weight = Expression::Multiply {
                args: vec![
                    tbs_error_fisher_weight_expr(error, g_pred),
                    g_prime_pred_squared,
                ],
            };
            endpoint.likelihood = ObservationLikelihood::Custom {
                parameters: transform_both_sides_parameter_ids(transform, error),
                observed_nll,
                censored_nll: Some(censored_nll),
                right_censored_nll: None,
                interval_censored_nll: None,
                fisher_weight: Some(fisher_weight),
                // No closed-form inverse transform for `tukey_gh`/`heavy_tail_t_dist` (and no
                // benefit to special-casing `box_cox`'s own closed-form inverse just for this):
                // omitted, so diagnostics fall back to `prediction` itself, the same convention
                // the library already documents for every other family without a closed-form
                // mean.
                expected_observation: None,
            };
        }
        Ok(model)
    }

    /// Validates and expands `random_effect_transforms` declarations (issue #110) into ordinary
    /// `Expression` composition wrapping each declared effect's own `RandomEffect { id }` leaf,
    /// returning a rewritten model for `compile_desugared` to compile exactly as if the user had
    /// hand-authored the composed expressions. `Omega`/`eta_ids` are therefore untouched by this
    /// pass — they keep meaning exactly what they mean today, the covariance of the raw
    /// pre-transform latent. A no-op clone when there are no declarations.
    fn desugar_random_effect_transforms(&self) -> Result<ScientificModel> {
        for parameter in &self.individual_parameters {
            if contains_transformed_random_effect(&parameter.expression) {
                return Err(MantraError::Validation(format!(
                    "individual parameter {} contains a transformed_random_effect expression — \
that operator is an internal compiled representation produced only by desugaring a declared \
random_effect_transforms entry, never authored directly",
                    parameter.id.0
                )));
            }
        }
        for component in &self.components {
            if let StructuralComponent::GenericOde {
                derivatives, id, ..
            } = component
            {
                if derivatives.iter().any(contains_transformed_random_effect) {
                    return Err(MantraError::Validation(format!(
                        "generic_ode component {} contains a transformed_random_effect expression \
— that operator is an internal compiled representation produced only by desugaring a declared \
random_effect_transforms entry, never authored directly",
                        id.0
                    )));
                }
            }
        }
        if self.random_effect_transforms.is_empty() {
            return Ok(self.clone());
        }
        let subject_blocks: Vec<&RandomEffectBlock> = self
            .random_effects
            .iter()
            .filter(|block| block.level.is_subject())
            .collect();
        // Let `compile_desugared`'s own existing check produce the canonical error when the model
        // doesn't have exactly one subject-level block; desugaring is a no-op pass-through here.
        let Some(block) = (subject_blocks.len() == 1).then(|| subject_blocks[0]) else {
            return Ok(self.clone());
        };
        let occasion_effects: BTreeSet<SemanticId> = self
            .occasion_block()?
            .map(|occasion| occasion.effects.iter().cloned().collect())
            .unwrap_or_default();
        let require_shape_parameter =
            |shape: &ShapeParameter<'_>, declaration_id: &SemanticId| -> Result<()> {
                let (id, name) = (shape.id, shape.name);
                let parameter = self
                    .parameters
                    .iter()
                    .find(|p| p.id == *id)
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "random-effect transform declaration {} references unresolved {name} \
parameter {}",
                            declaration_id.0, id.0
                        ))
                    })?;
                if parameter.role != ParameterRole::Structural {
                    return Err(MantraError::Validation(format!(
                        "random-effect transform declaration {}'s {name} parameter {} must have \
role 'structural' — a 'residual' parameter is not part of the fitted [fixed_log; ...] coordinate \
block the same way",
                        declaration_id.0, id.0
                    )));
                }
                if !domain_lies_within(
                    &parameter.domain,
                    shape.admissible_lower_bound,
                    shape.admissible_lower_inclusive,
                ) {
                    let relation = if shape.admissible_lower_inclusive {
                        ">="
                    } else {
                        ">"
                    };
                    let bound = shape
                        .admissible_lower_bound
                        .map_or("".to_string(), |lower| {
                            format!(" ({name} {relation} {lower})")
                        });
                    return Err(MantraError::Validation(format!(
                        "random-effect transform declaration {}'s {name} parameter {} declares \
domain {:?}, which is not contained in {name}'s admissible set{bound}: {}. Declare a domain \
inside it, e.g. greater_than or bounded with lower >= the bound",
                        declaration_id.0, id.0, parameter.domain, shape.admissibility_reason
                    )));
                }
                Ok(())
            };
        let mut claimed_effects: BTreeSet<SemanticId> = BTreeSet::new();
        let mut substitutions: BTreeMap<SemanticId, Expression> = BTreeMap::new();
        for declaration in &self.random_effect_transforms {
            if !claimed_effects.insert(declaration.effect.clone()) {
                return Err(MantraError::Validation(format!(
                    "random-effect transform declaration {} claims effect {}, already claimed by \
another declaration — each random effect has at most one declared transform",
                    declaration.id.0, declaration.effect.0
                )));
            }
            // A kappa (occasion-level effect) is transformed exactly like an eta (issue #191): the
            // declaration wraps its own `RandomEffect { id }` leaf, which every occasion-aware
            // evaluator resolves through the same desugared individual-parameter definitions.
            if !block.effects.contains(&declaration.effect)
                && !occasion_effects.contains(&declaration.effect)
            {
                return Err(MantraError::Validation(format!(
                    "random-effect transform declaration {} references unresolved random effect \
{}",
                    declaration.id.0, declaration.effect.0
                )));
            }
            if let RandomEffectTransform::HeavyTail { .. } = declaration.transform {
                return Err(MantraError::Unsupported(format!(
                    "random-effect transform declaration {}: {HEAVY_TAIL_REMOVED}",
                    declaration.id.0
                )));
            }
            for shape in declaration.transform.shape_parameters() {
                require_shape_parameter(&shape, &declaration.id)?;
            }
            let substitute = transform_value_expr(
                &declaration.transform,
                Expression::RandomEffect {
                    id: declaration.effect.clone(),
                },
            );
            // Wrapped uniformly for every transform kind (issue #110): this is what lets
            // `iov_lumped`'s masking short-circuit a masked effect's *entire* transformed output
            // to zero via `with_transform_masked_definitions`, rather than only zeroing the raw
            // leaf `substitute` still contains — see `Expression::TransformedRandomEffect`'s own
            // doc comment for why the distinction matters.
            substitutions.insert(
                declaration.effect.clone(),
                Expression::TransformedRandomEffect {
                    effect: declaration.effect.clone(),
                    transformed: Box::new(substitute),
                },
            );
        }
        let mut desugared = self.clone();
        for parameter in &mut desugared.individual_parameters {
            substitute_random_effect_transforms(&mut parameter.expression, &substitutions);
        }
        for component in &mut desugared.components {
            if let StructuralComponent::GenericOde { derivatives, .. } = component {
                for derivative in derivatives {
                    substitute_random_effect_transforms(derivative, &substitutions);
                }
            }
        }
        Ok(desugared)
    }
}

/// True if `expression` contains a `TransformedRandomEffect` node anywhere in its tree (issue
/// #110) — used only to reject a model that hand-authors this internal, compiler-produced-only
/// operator directly, before `desugar_random_effect_transforms` does anything else.
fn contains_transformed_random_effect(expression: &Expression) -> bool {
    match expression {
        Expression::TransformedRandomEffect { .. } => true,
        Expression::Constant { .. }
        | Expression::Fixed { .. }
        | Expression::RandomEffect { .. }
        | Expression::Individual { .. }
        | Expression::State { .. }
        | Expression::Covariate { .. }
        | Expression::Prediction
        | Expression::Observation
        | Expression::Lloq
        | Expression::Uloq
        | Expression::Lag
        | Expression::HasLag
        | Expression::Dt
        | Expression::Summary { .. }
        | Expression::HasSummary { .. } => false,
        Expression::Add { args }
        | Expression::Multiply { args }
        | Expression::Logsumexp { args } => args.iter().any(contains_transformed_random_effect),
        Expression::Select {
            lhs,
            rhs,
            then,
            otherwise,
            ..
        } => [lhs, rhs, then, otherwise]
            .into_iter()
            .any(|child| contains_transformed_random_effect(child)),
        Expression::Subtract { left, right }
        | Expression::Divide {
            numerator: left,
            denominator: right,
        }
        | Expression::Pow {
            base: left,
            exponent: right,
        }
        | Expression::Min { left, right }
        | Expression::Max { left, right }
        | Expression::Lbeta { left, right }
        | Expression::LgammaP { a: left, x: right }
        | Expression::LgammaQ { a: left, x: right }
        | Expression::LnLgammaP { a: left, x: right }
        | Expression::LnLgammaQ { a: left, x: right }
        | Expression::BoxCox {
            lambda: left,
            arg: right,
        } => contains_transformed_random_effect(left) || contains_transformed_random_effect(right),
        Expression::LgammaIx { x, a, b } | Expression::LnLgammaIx { x, a, b } => {
            contains_transformed_random_effect(x)
                || contains_transformed_random_effect(a)
                || contains_transformed_random_effect(b)
        }
        Expression::Exp { arg }
        | Expression::Log { arg }
        | Expression::Sin { arg }
        | Expression::Cos { arg }
        | Expression::Tan { arg }
        | Expression::Asin { arg }
        | Expression::Acos { arg }
        | Expression::Atan { arg }
        | Expression::Sinh { arg }
        | Expression::Cosh { arg }
        | Expression::Tanh { arg }
        | Expression::Asinh { arg }
        | Expression::Acosh { arg }
        | Expression::Atanh { arg }
        | Expression::Logit { arg }
        | Expression::Expit { arg }
        | Expression::Lgamma { arg }
        | Expression::Digamma { arg }
        | Expression::Trigamma { arg }
        | Expression::Log1p { arg }
        | Expression::Expm1 { arg }
        | Expression::Erf { arg }
        | Expression::LogNdtr { arg }
        | Expression::Sqrt { arg }
        | Expression::Abs { arg }
        | Expression::Negate { arg }
        | Expression::Softplus { arg }
        | Expression::Relu { arg } => contains_transformed_random_effect(arg),
    }
}

/// "Transform-masked-to-zero" (issue #110): returns a rewritten copy of `expression` with every
/// `TransformedRandomEffect { effect, .. }` node whose `effect` is in `masked_effects` replaced,
/// *whole node*, by `Constant { value: 0.0 }` — see `ExecutableModelPlan::
/// with_transform_masked_definitions`'s doc comment for why this must hard-zero the transform's
/// output rather than merely its raw input. Every other node is walked and rebuilt unchanged
/// (including recursing into an *unmasked* `TransformedRandomEffect`'s own `transformed` field,
/// in case a masked effect's transform composition somehow referenced another effect — not
/// possible for any transform kind implemented so far, but correct in general).
fn mask_transformed_random_effects(
    expression: &Expression,
    masked_effects: &BTreeSet<SemanticId>,
) -> Expression {
    if let Expression::TransformedRandomEffect { effect, .. } = expression {
        if masked_effects.contains(effect) {
            return Expression::Constant { value: 0.0 };
        }
    }
    match expression {
        Expression::Constant { .. }
        | Expression::Fixed { .. }
        | Expression::RandomEffect { .. }
        | Expression::Individual { .. }
        | Expression::State { .. }
        | Expression::Covariate { .. }
        | Expression::Prediction
        | Expression::Observation
        | Expression::Lloq
        | Expression::Uloq
        | Expression::Lag
        | Expression::HasLag
        | Expression::Dt
        | Expression::Summary { .. }
        | Expression::HasSummary { .. } => expression.clone(),
        Expression::Add { args } => Expression::Add {
            args: args
                .iter()
                .map(|arg| mask_transformed_random_effects(arg, masked_effects))
                .collect(),
        },
        Expression::Multiply { args } => Expression::Multiply {
            args: args
                .iter()
                .map(|arg| mask_transformed_random_effects(arg, masked_effects))
                .collect(),
        },
        Expression::Subtract { left, right } => Expression::Subtract {
            left: Box::new(mask_transformed_random_effects(left, masked_effects)),
            right: Box::new(mask_transformed_random_effects(right, masked_effects)),
        },
        Expression::Divide {
            numerator,
            denominator,
        } => Expression::Divide {
            numerator: Box::new(mask_transformed_random_effects(numerator, masked_effects)),
            denominator: Box::new(mask_transformed_random_effects(denominator, masked_effects)),
        },
        Expression::Pow { base, exponent } => Expression::Pow {
            base: Box::new(mask_transformed_random_effects(base, masked_effects)),
            exponent: Box::new(mask_transformed_random_effects(exponent, masked_effects)),
        },
        Expression::Min { left, right } => Expression::Min {
            left: Box::new(mask_transformed_random_effects(left, masked_effects)),
            right: Box::new(mask_transformed_random_effects(right, masked_effects)),
        },
        Expression::Max { left, right } => Expression::Max {
            left: Box::new(mask_transformed_random_effects(left, masked_effects)),
            right: Box::new(mask_transformed_random_effects(right, masked_effects)),
        },
        Expression::Exp { arg } => Expression::Exp {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Log { arg } => Expression::Log {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Sin { arg } => Expression::Sin {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Cos { arg } => Expression::Cos {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Tan { arg } => Expression::Tan {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Asin { arg } => Expression::Asin {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Acos { arg } => Expression::Acos {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Atan { arg } => Expression::Atan {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Sinh { arg } => Expression::Sinh {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Cosh { arg } => Expression::Cosh {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Tanh { arg } => Expression::Tanh {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Asinh { arg } => Expression::Asinh {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Acosh { arg } => Expression::Acosh {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Atanh { arg } => Expression::Atanh {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Logit { arg } => Expression::Logit {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Expit { arg } => Expression::Expit {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Lgamma { arg } => Expression::Lgamma {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Digamma { arg } => Expression::Digamma {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Trigamma { arg } => Expression::Trigamma {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Log1p { arg } => Expression::Log1p {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Expm1 { arg } => Expression::Expm1 {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Erf { arg } => Expression::Erf {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::LogNdtr { arg } => Expression::LogNdtr {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Lbeta { left, right } => Expression::Lbeta {
            left: Box::new(mask_transformed_random_effects(left, masked_effects)),
            right: Box::new(mask_transformed_random_effects(right, masked_effects)),
        },
        Expression::LgammaP { a, x } => Expression::LgammaP {
            a: Box::new(mask_transformed_random_effects(a, masked_effects)),
            x: Box::new(mask_transformed_random_effects(x, masked_effects)),
        },
        Expression::LgammaQ { a, x } => Expression::LgammaQ {
            a: Box::new(mask_transformed_random_effects(a, masked_effects)),
            x: Box::new(mask_transformed_random_effects(x, masked_effects)),
        },
        Expression::LgammaIx { x, a, b } => Expression::LgammaIx {
            x: Box::new(mask_transformed_random_effects(x, masked_effects)),
            a: Box::new(mask_transformed_random_effects(a, masked_effects)),
            b: Box::new(mask_transformed_random_effects(b, masked_effects)),
        },
        Expression::LnLgammaP { a, x } => Expression::LnLgammaP {
            a: Box::new(mask_transformed_random_effects(a, masked_effects)),
            x: Box::new(mask_transformed_random_effects(x, masked_effects)),
        },
        Expression::LnLgammaQ { a, x } => Expression::LnLgammaQ {
            a: Box::new(mask_transformed_random_effects(a, masked_effects)),
            x: Box::new(mask_transformed_random_effects(x, masked_effects)),
        },
        Expression::LnLgammaIx { x, a, b } => Expression::LnLgammaIx {
            x: Box::new(mask_transformed_random_effects(x, masked_effects)),
            a: Box::new(mask_transformed_random_effects(a, masked_effects)),
            b: Box::new(mask_transformed_random_effects(b, masked_effects)),
        },
        Expression::Logsumexp { args } => Expression::Logsumexp {
            args: args
                .iter()
                .map(|arg| mask_transformed_random_effects(arg, masked_effects))
                .collect(),
        },
        Expression::Select {
            cmp,
            lhs,
            rhs,
            then,
            otherwise,
        } => Expression::Select {
            cmp: *cmp,
            lhs: Box::new(mask_transformed_random_effects(lhs, masked_effects)),
            rhs: Box::new(mask_transformed_random_effects(rhs, masked_effects)),
            then: Box::new(mask_transformed_random_effects(then, masked_effects)),
            otherwise: Box::new(mask_transformed_random_effects(otherwise, masked_effects)),
        },
        Expression::Sqrt { arg } => Expression::Sqrt {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Abs { arg } => Expression::Abs {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Negate { arg } => Expression::Negate {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Softplus { arg } => Expression::Softplus {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::Relu { arg } => Expression::Relu {
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
        Expression::TransformedRandomEffect {
            effect,
            transformed,
        } => Expression::TransformedRandomEffect {
            effect: effect.clone(),
            transformed: Box::new(mask_transformed_random_effects(transformed, masked_effects)),
        },
        Expression::BoxCox { lambda, arg } => Expression::BoxCox {
            lambda: Box::new(mask_transformed_random_effects(lambda, masked_effects)),
            arg: Box::new(mask_transformed_random_effects(arg, masked_effects)),
        },
    }
}

/// Recursively rewrites every `Expression::RandomEffect { id }` leaf for an `id` present in
/// `substitutions` into its declared transform's composed replacement (issue #110). Every other
/// node is walked and rebuilt unchanged. `substitutions`' own replacement expressions still
/// bottom out in the original `RandomEffect { id }` leaf, so this is not applied recursively to
/// its own output — a single top-level substitution per matching leaf is exactly right.
fn substitute_random_effect_transforms(
    expression: &mut Expression,
    substitutions: &BTreeMap<SemanticId, Expression>,
) {
    if let Expression::RandomEffect { id } = expression {
        if let Some(replacement) = substitutions.get(id) {
            *expression = replacement.clone();
            return;
        }
    }
    match expression {
        Expression::Constant { .. }
        | Expression::Fixed { .. }
        | Expression::RandomEffect { .. }
        | Expression::Individual { .. }
        | Expression::State { .. }
        | Expression::Covariate { .. }
        | Expression::Prediction
        | Expression::Observation
        | Expression::Lloq
        | Expression::Uloq
        | Expression::Lag
        | Expression::HasLag
        | Expression::Dt
        | Expression::Summary { .. }
        | Expression::HasSummary { .. } => {}
        Expression::Add { args }
        | Expression::Multiply { args }
        | Expression::Logsumexp { args } => {
            for arg in args {
                substitute_random_effect_transforms(arg, substitutions);
            }
        }
        Expression::Select {
            lhs,
            rhs,
            then,
            otherwise,
            ..
        } => {
            substitute_random_effect_transforms(lhs, substitutions);
            substitute_random_effect_transforms(rhs, substitutions);
            substitute_random_effect_transforms(then, substitutions);
            substitute_random_effect_transforms(otherwise, substitutions);
        }
        Expression::Subtract { left, right }
        | Expression::Divide {
            numerator: left,
            denominator: right,
        }
        | Expression::Pow {
            base: left,
            exponent: right,
        }
        | Expression::Min { left, right }
        | Expression::Max { left, right }
        | Expression::Lbeta { left, right }
        | Expression::LgammaP { a: left, x: right }
        | Expression::LgammaQ { a: left, x: right }
        | Expression::LnLgammaP { a: left, x: right }
        | Expression::LnLgammaQ { a: left, x: right }
        | Expression::BoxCox {
            lambda: left,
            arg: right,
        } => {
            substitute_random_effect_transforms(left, substitutions);
            substitute_random_effect_transforms(right, substitutions);
        }
        Expression::LgammaIx { x, a, b } | Expression::LnLgammaIx { x, a, b } => {
            substitute_random_effect_transforms(x, substitutions);
            substitute_random_effect_transforms(a, substitutions);
            substitute_random_effect_transforms(b, substitutions);
        }
        Expression::Exp { arg }
        | Expression::Log { arg }
        | Expression::Sin { arg }
        | Expression::Cos { arg }
        | Expression::Tan { arg }
        | Expression::Asin { arg }
        | Expression::Acos { arg }
        | Expression::Atan { arg }
        | Expression::Sinh { arg }
        | Expression::Cosh { arg }
        | Expression::Tanh { arg }
        | Expression::Asinh { arg }
        | Expression::Acosh { arg }
        | Expression::Atanh { arg }
        | Expression::Logit { arg }
        | Expression::Expit { arg }
        | Expression::Lgamma { arg }
        | Expression::Digamma { arg }
        | Expression::Trigamma { arg }
        | Expression::Log1p { arg }
        | Expression::Expm1 { arg }
        | Expression::Erf { arg }
        | Expression::LogNdtr { arg }
        | Expression::Sqrt { arg }
        | Expression::Abs { arg }
        | Expression::Negate { arg }
        | Expression::Softplus { arg }
        | Expression::Relu { arg } => {
            substitute_random_effect_transforms(arg, substitutions);
        }
        // Not produced by this pass's own first substitution (each `RandomEffect` leaf is
        // replaced at most once, top-down, and a fresh substitution never re-enters this
        // function), but harmless and correct to recurse into if this function is ever reused
        // on an already-desugared graph.
        Expression::TransformedRandomEffect { transformed, .. } => {
            substitute_random_effect_transforms(transformed, substitutions);
        }
    }
}

/// Dispatches to the right `*_substitute` builder for a declared `random_effect_transforms`
/// entry's forward map `g(z)`, applied to its own effect's `RandomEffect { id }` leaf.
fn transform_value_expr(transform: &RandomEffectTransform, z: Expression) -> Expression {
    match transform {
        RandomEffectTransform::Shash {
            epsilon,
            delta,
            mu,
            sigma,
        } => shash_substitute(z, epsilon, delta, mu.as_ref(), sigma.as_ref()),
        RandomEffectTransform::BoxCox { lambda } => Expression::BoxCox {
            lambda: Box::new(Expression::Fixed { id: lambda.clone() }),
            arg: Box::new(z),
        },
        RandomEffectTransform::HeavyTail { .. } => {
            unreachable!("heavy_tail is rejected before desugaring")
        }
        RandomEffectTransform::HeavyTailTDist { df } => heavy_tail_tdist_substitute(z, df),
        RandomEffectTransform::TukeyGH { g, h, s } => tukey_gh_substitute(z, g, h, s.as_ref()),
    }
}

/// Dispatches to the right builder for a `transform_both_sides` (dTBS, issue #188) likelihood's
/// forward map `g(z)`, applied to an arbitrary leaf `z` (`Observation`/`Prediction`/`Lloq`).
/// `tukey_gh`/`heavy_tail_t_dist` reuse the exact same low-level builders the eta-transform
/// library uses (the formulas are identical, just applied to a different leaf — see
/// `TbsTransform`'s own doc comment on why `box_cox` does *not* similarly reuse
/// `RandomEffectTransform::BoxCox`).
fn tbs_transform_value_expr(transform: &TbsTransform, z: Expression) -> Expression {
    match transform {
        // (y^lambda - 1)/lambda via `Expression::BoxCox { lambda, arg: ln(y) }` — see
        // `TbsTransform::BoxCox`'s doc comment for the identity.
        TbsTransform::BoxCox { lambda } => Expression::BoxCox {
            lambda: Box::new(Expression::Fixed { id: lambda.clone() }),
            arg: Box::new(Expression::Log { arg: Box::new(z) }),
        },
        TbsTransform::TukeyGh { g, h, s } => tukey_gh_substitute(z, g, h, s.as_ref()),
        TbsTransform::HeavyTailTDist { df } => heavy_tail_tdist_substitute(z, df),
    }
}

/// The residual-parameter ids `error`'s own variance formula references, in the exact field
/// order used elsewhere for the equivalent built-in kind (`likelihood_residual_parameter_ids`).
fn tbs_error_parameter_ids(error: &TbsErrorModel) -> Vec<SemanticId> {
    match error {
        TbsErrorModel::AdditiveNormal { sigma_add } => vec![sigma_add.clone()],
        TbsErrorModel::ProportionalNormal { sigma_prop } => vec![sigma_prop.clone()],
        TbsErrorModel::CombinedNormal {
            sigma_add,
            sigma_prop,
        } => vec![sigma_add.clone(), sigma_prop.clone()],
        TbsErrorModel::PowerNormal { sigma_prop, power } => {
            vec![sigma_prop.clone(), power.clone()]
        }
        TbsErrorModel::CombinedSdNormal {
            sigma_add,
            sigma_prop,
        } => vec![sigma_add.clone(), sigma_prop.clone()],
    }
}

/// The residual-parameter ids a `transform_both_sides` (dTBS, issue #188) likelihood references,
/// in the exact order its desugared `Custom.parameters` list uses: `error`'s own ids first
/// (`tbs_error_parameter_ids`), then `transform`'s own shape parameters
/// (`TbsTransform::shape_parameters()` order). A shared helper so
/// `likelihood_residual_parameter_ids` (called against both the desugared `Custom` likelihood
/// and the restored, undesugared `plan.model` used for reporting — see
/// `ExecutableModelPlan::residual_parameter_ids`) and `desugar_transform_both_sides_likelihoods`
/// can never drift apart.
fn transform_both_sides_parameter_ids(
    transform: &TbsTransform,
    error: &TbsErrorModel,
) -> Vec<SemanticId> {
    let mut ids = tbs_error_parameter_ids(error);
    ids.extend(
        transform
            .shape_parameters()
            .into_iter()
            .map(|shape| shape.id.clone()),
    );
    ids
}

/// `error`'s own scale parameters, as `ShapeParameter`s admissible in `[0, inf)` — reuses the
/// same struct `TbsTransform::shape_parameters` uses so both flow through the same
/// `require_transform_both_sides_shape_parameter` validation. `power_normal`'s `power` is
/// omitted here, exactly like `power_normal`'s own domain check
/// (`ObservationLikelihood::PowerNormal`'s compile-time treatment): it is a shape exponent, not a
/// scale, and unrestricted.
fn tbs_error_shape_parameters(error: &TbsErrorModel) -> Vec<ShapeParameter<'_>> {
    const SCALE: &str =
        "a negative or unbounded-below scale is not a valid standard deviation contribution";
    let scale = |name, id| ShapeParameter {
        name,
        id,
        admissible_lower_bound: Some(0.0),
        admissible_lower_inclusive: true,
        admissibility_reason: SCALE,
    };
    match error {
        TbsErrorModel::AdditiveNormal { sigma_add } => vec![scale("sigma_add", sigma_add)],
        TbsErrorModel::ProportionalNormal { sigma_prop } => vec![scale("sigma_prop", sigma_prop)],
        TbsErrorModel::CombinedNormal {
            sigma_add,
            sigma_prop,
        } => vec![
            scale("sigma_add", sigma_add),
            scale("sigma_prop", sigma_prop),
        ],
        TbsErrorModel::PowerNormal { sigma_prop, .. } => vec![scale("sigma_prop", sigma_prop)],
        TbsErrorModel::CombinedSdNormal {
            sigma_add,
            sigma_prop,
        } => vec![
            scale("sigma_add", sigma_add),
            scale("sigma_prop", sigma_prop),
        ],
    }
}

/// `V(u)`, `error`'s own variance as a function of `u` — the *transformed* prediction `g(pred)`
/// (issue #188), not `pred` itself. Mirrors each built-in kind's own `ResidualError::variance`
/// formula exactly (`variance` method above), as an `Expression` tree so `transform_both_sides`
/// gets its derivative contract from the same generic AD tape every other `Custom` likelihood
/// uses, rather than a second, hand-derived native implementation. `Pow`'s base must be strictly
/// positive, so `power_normal`'s `|u|^power` floors `|u|` the same way the native kind floors its
/// own variance (`.max(1e-24)`-style) — a numerical edge at `u = 0`, not a crash.
fn tbs_error_variance_expr(error: &TbsErrorModel, u: Expression) -> Expression {
    fn fixed(id: &SemanticId) -> Expression {
        Expression::Fixed { id: id.clone() }
    }
    fn sq(e: Expression) -> Expression {
        Expression::Multiply {
            args: vec![e.clone(), e],
        }
    }
    fn abs_floor(u: Expression) -> Expression {
        Expression::Max {
            left: Box::new(Expression::Abs { arg: Box::new(u) }),
            right: Box::new(Expression::Constant { value: 1e-12 }),
        }
    }
    match error {
        TbsErrorModel::AdditiveNormal { sigma_add } => sq(fixed(sigma_add)),
        TbsErrorModel::ProportionalNormal { sigma_prop } => sq(Expression::Multiply {
            args: vec![fixed(sigma_prop), u],
        }),
        TbsErrorModel::CombinedNormal {
            sigma_add,
            sigma_prop,
        } => Expression::Add {
            args: vec![
                sq(fixed(sigma_add)),
                sq(Expression::Multiply {
                    args: vec![fixed(sigma_prop), u],
                }),
            ],
        },
        TbsErrorModel::PowerNormal { sigma_prop, power } => sq(Expression::Multiply {
            args: vec![
                fixed(sigma_prop),
                Expression::Pow {
                    base: Box::new(abs_floor(u)),
                    exponent: Box::new(fixed(power)),
                },
            ],
        }),
        TbsErrorModel::CombinedSdNormal {
            sigma_add,
            sigma_prop,
        } => sq(Expression::Add {
            args: vec![
                fixed(sigma_add),
                Expression::Multiply {
                    args: vec![fixed(sigma_prop), Expression::Abs { arg: Box::new(u) }],
                },
            ],
        }),
    }
}

/// `I(u)`, `error`'s own Fisher weight as a function of `u` — the building block
/// `transform_both_sides`'s overall Fisher weight needs: `I_outer(pred) = I(g(pred)) *
/// g'(pred)^2` (Fisher information scales by the squared score-transformation derivative under
/// reparametrization: `score_outer = score_inner * g'(pred)`, `g'(pred)` constant w.r.t. the
/// expectation over `Y`, so `E[score_outer^2] = E[score_inner^2] * g'(pred)^2`). Mirrors each
/// built-in kind's own `ResidualError::fisher_weight` formula, simplified where an
/// otherwise-needed `sign(u)` cancels once squared (`power_normal`'s and `combined_sd_normal`'s
/// own `fisher_weight` divide by `sign(pred)`-carrying derivatives, then square them — `sign(u)`
/// is not something this desugaring could build anyway, since `u = g(pred)` is not record data
/// `select` may condition on): each formula below is cross-checked to match the corresponding
/// native `fisher_weight` exactly (substituting `u` for `pred`) in this file's
/// `transform_both_sides_fisher_weight_matches_native_kind_fisher_weight` test.
fn tbs_error_fisher_weight_expr(error: &TbsErrorModel, u: Expression) -> Expression {
    fn fixed(id: &SemanticId) -> Expression {
        Expression::Fixed { id: id.clone() }
    }
    fn recip(e: Expression) -> Expression {
        Expression::Divide {
            numerator: Box::new(Expression::Constant { value: 1.0 }),
            denominator: Box::new(e),
        }
    }
    match error {
        TbsErrorModel::AdditiveNormal { .. } => recip(tbs_error_variance_expr(
            error,
            Expression::Constant { value: 0.0 },
        )),
        // I(u) = 1/V + 2/u^2 (the sign(u) that `dV/du / V = 2*sign(u)/|u|` would otherwise need
        // cancels exactly once squared: `(2*sign(u)/|u|)^2 = 4/u^2`).
        TbsErrorModel::ProportionalNormal { .. } => {
            let v = tbs_error_variance_expr(error, u.clone());
            Expression::Add {
                args: vec![
                    recip(v),
                    Expression::Divide {
                        numerator: Box::new(Expression::Constant { value: 2.0 }),
                        denominator: Box::new(Expression::Multiply {
                            args: vec![u.clone(), u],
                        }),
                    },
                ],
            }
        }
        // No clean cancellation here (the sigma_add^2 term keeps `dV/du / V` from reducing to a
        // function of `u` alone): built directly from `dV/du = 2*sigma_prop^2*u`, matching the
        // native `Combined::fisher_weight`'s own (unsimplified) formula exactly.
        TbsErrorModel::CombinedNormal { sigma_prop, .. } => {
            let v = tbs_error_variance_expr(error, u.clone());
            let dv_du = Expression::Multiply {
                args: vec![
                    Expression::Constant { value: 2.0 },
                    fixed(sigma_prop),
                    fixed(sigma_prop),
                    u,
                ],
            };
            let ratio = Expression::Divide {
                numerator: Box::new(dv_du),
                denominator: Box::new(v.clone()),
            };
            Expression::Add {
                args: vec![
                    recip(v),
                    Expression::Multiply {
                        args: vec![Expression::Constant { value: 0.5 }, ratio.clone(), ratio],
                    },
                ],
            }
        }
        // I(u) = 1/V + 2*power^2/u^2 (`dV/du / V = 2*power*sign(u)/|u|`, squares to
        // `4*power^2/u^2`).
        TbsErrorModel::PowerNormal { power, .. } => {
            let v = tbs_error_variance_expr(error, u.clone());
            Expression::Add {
                args: vec![
                    recip(v),
                    Expression::Divide {
                        numerator: Box::new(Expression::Multiply {
                            args: vec![
                                Expression::Constant { value: 2.0 },
                                fixed(power),
                                fixed(power),
                            ],
                        }),
                        denominator: Box::new(Expression::Multiply {
                            args: vec![u.clone(), u],
                        }),
                    },
                ],
            }
        }
        // I(u) = (1 + 2*sigma_prop^2) / V (`dV/du / V = 2*sigma_prop*sign(u)/sigma(u)`, and
        // `V = sigma(u)^2`, so the squared term is `4*sigma_prop^2/V` exactly — no `u`-dependence
        // survives beyond `V` itself).
        TbsErrorModel::CombinedSdNormal { sigma_prop, .. } => {
            let v = tbs_error_variance_expr(error, u);
            Expression::Divide {
                numerator: Box::new(Expression::Add {
                    args: vec![
                        Expression::Constant { value: 1.0 },
                        Expression::Multiply {
                            args: vec![
                                Expression::Constant { value: 2.0 },
                                fixed(sigma_prop),
                                fixed(sigma_prop),
                            ],
                        },
                    ],
                }),
                denominator: Box::new(v),
            }
        }
    }
}

/// Validates one `transform_both_sides` (dTBS, issue #188) residual parameter — a shape
/// parameter of `transform`, or a scale of `error` (`tbs_error_shape_parameters`): it must be
/// declared with `role: residual` (it is part of the likelihood, not the fitted structural
/// coordinate block a random-effect transform's own shape parameters share — see
/// `desugar_random_effect_transforms`'s `require_shape_parameter`, which this mirrors with the
/// residual role) and its domain must lie inside its admissible set.
fn require_transform_both_sides_shape_parameter(
    shape: &ShapeParameter<'_>,
    endpoint_id: &SemanticId,
    model: &ScientificModel,
) -> Result<()> {
    let (id, name) = (shape.id, shape.name);
    let parameter = model
        .parameters
        .iter()
        .find(|p| p.id == *id)
        .ok_or_else(|| {
            MantraError::Validation(format!(
                "endpoint {}'s transform_both_sides likelihood references unresolved {name} \
parameter {}",
                endpoint_id.0, id.0
            ))
        })?;
    if parameter.role != ParameterRole::Residual {
        return Err(MantraError::Validation(format!(
            "endpoint {}'s transform_both_sides likelihood's {name} parameter {} must have role \
'residual' — it is part of the likelihood, not the fitted structural coordinate block",
            endpoint_id.0, id.0
        )));
    }
    if !domain_lies_within(
        &parameter.domain,
        shape.admissible_lower_bound,
        shape.admissible_lower_inclusive,
    ) {
        let relation = if shape.admissible_lower_inclusive {
            ">="
        } else {
            ">"
        };
        let bound = shape
            .admissible_lower_bound
            .map_or("".to_string(), |lower| {
                format!(" ({name} {relation} {lower})")
            });
        return Err(MantraError::Validation(format!(
            "endpoint {}'s transform_both_sides likelihood's {name} parameter {} declares domain \
{:?}, which is not contained in {name}'s admissible set{bound}: {}. Declare a domain inside it, \
e.g. greater_than or bounded with lower >= the bound",
            endpoint_id.0, id.0, parameter.domain, shape.admissibility_reason
        )));
    }
    Ok(())
}

/// `ln|dg/dz|` at leaf `z`, for a `transform_both_sides` (dTBS, issue #188) likelihood's forward
/// map `g` — the Jacobian term the observed branch needs at `z = Observation`, and the building
/// block its closed-form Fisher weight needs (`exp(2*that)`, evaluated at `z = Prediction`, is
/// `g'(pred)^2`). Every family's `g'` is positive wherever the declared shape parameters satisfy
/// `TbsTransform::shape_parameters`'s admissibility bounds, so no `abs` is needed — see
/// `docs/likelihood-library.md`'s "Transform-both-sides (dTBS)" section for each derivation.
fn tbs_transform_log_abs_derivative_expr(transform: &TbsTransform, z: Expression) -> Expression {
    fn ln(arg: Expression) -> Expression {
        Expression::Log { arg: Box::new(arg) }
    }
    fn fixed(id: &SemanticId) -> Expression {
        Expression::Fixed { id: id.clone() }
    }
    fn constant(value: f64) -> Expression {
        Expression::Constant { value }
    }
    match transform {
        // g(y) = BoxCox{lambda, ln(y)} = (y^lambda - 1)/lambda; g'(y) = y^(lambda-1) > 0 for
        // every y > 0 and any real lambda: ln|g'(y)| = (lambda - 1) * ln(y).
        TbsTransform::BoxCox { lambda } => Expression::Multiply {
            args: vec![
                Expression::Subtract {
                    left: Box::new(fixed(lambda)),
                    right: Box::new(constant(1.0)),
                },
                ln(z),
            ],
        },
        // g(z) is the Cornish-Fisher polynomial (`heavy_tail_tdist_substitute`); g'(z) is its
        // term-by-term derivative in z, a plain polynomial in z and 1/df, positive throughout
        // exactly when df > HEAVY_TAIL_T_DIST_MIN_DF (the same bound that makes the forward map
        // itself monotone): g'(z) = 1 + (3z^2+1)/(4df) + (25z^4+48z^2+3)/(96df^2) +
        // (21z^6+95z^4+51z^2-15)/(384df^3).
        TbsTransform::HeavyTailTDist { df } => {
            fn mul(args: Vec<Expression>) -> Expression {
                Expression::Multiply { args }
            }
            fn add(args: Vec<Expression>) -> Expression {
                Expression::Add { args }
            }
            let df_expr = fixed(df);
            let z2 = mul(vec![z.clone(), z.clone()]);
            let z4 = mul(vec![z2.clone(), z2.clone()]);
            let z6 = mul(vec![z2.clone(), z4.clone()]);
            let df2 = mul(vec![df_expr.clone(), df_expr.clone()]);
            let df3 = mul(vec![df2.clone(), df_expr.clone()]);
            // (3*z^2 + 1) / (4*df)
            let term2 = Expression::Divide {
                numerator: Box::new(add(vec![
                    mul(vec![constant(3.0), z2.clone()]),
                    constant(1.0),
                ])),
                denominator: Box::new(mul(vec![constant(4.0), df_expr])),
            };
            // (25*z^4 + 48*z^2 + 3) / (96*df^2)
            let term3 = Expression::Divide {
                numerator: Box::new(add(vec![
                    mul(vec![constant(25.0), z4.clone()]),
                    mul(vec![constant(48.0), z2.clone()]),
                    constant(3.0),
                ])),
                denominator: Box::new(mul(vec![constant(96.0), df2])),
            };
            // (21*z^6 + 95*z^4 + 51*z^2 - 15) / (384*df^3)
            let term4 = Expression::Divide {
                numerator: Box::new(Expression::Subtract {
                    left: Box::new(add(vec![
                        mul(vec![constant(21.0), z6]),
                        mul(vec![constant(95.0), z4]),
                        mul(vec![constant(51.0), z2]),
                    ])),
                    right: Box::new(constant(15.0)),
                }),
                denominator: Box::new(mul(vec![constant(384.0), df3])),
            };
            ln(add(vec![constant(1.0), term2, term3, term4]))
        }
        // g(z) = s*boxcox(g,z)*exp(h*z^2/2), boxcox(g,z) = (exp(g*z)-1)/g; g'(z) =
        // s*exp(h*z^2/2)*[exp(g*z) + h*z*boxcox(g,z)] (boxcox's own z-derivative is exp(g*z), the
        // same identity `Expression::BoxCox` itself carries). h >= 0 and s > 0 by declared
        // domain, so the bracket is positive wherever g' is (the same monotonicity
        // `shape_parameters` already enforces): ln|g'| = ln(s) + h*z^2/2 + ln(exp(g*z) +
        // h*z*boxcox(g,z)).
        TbsTransform::TukeyGh { g, h, s } => {
            let exp_gz = Expression::Exp {
                arg: Box::new(Expression::Multiply {
                    args: vec![fixed(g), z.clone()],
                }),
            };
            let box_cox_gz = Expression::BoxCox {
                lambda: Box::new(fixed(g)),
                arg: Box::new(z.clone()),
            };
            let bracket = Expression::Add {
                args: vec![
                    exp_gz,
                    Expression::Multiply {
                        args: vec![fixed(h), z.clone(), box_cox_gz],
                    },
                ],
            };
            let h_term = Expression::Multiply {
                args: vec![constant(0.5), fixed(h), z.clone(), z],
            };
            let mut terms = vec![h_term, ln(bracket)];
            if let Some(s) = s {
                terms.push(ln(fixed(s)));
            }
            Expression::Add { args: terms }
        }
    }
}

/// Builds the SHASH (Jones & Pewsey 2009) forward-map substitute for one declared transform
/// (issue #110): `mu + sigma * sinh((asinh(RandomEffect{effect}) + epsilon) / delta)`, `mu`/
/// `sigma` omitted entirely (rather than multiplied/added as literal `0`/`1`) when not declared,
/// so the desugared expression is exactly what a model author would hand-write for the common
/// `mu=0, sigma=1` case. Composed entirely from pre-existing `Expression` primitives — no new
/// grammar operator, no new derivative code.
///
/// Takes the leaf to transform as an `Expression` rather than only a `SemanticId` random effect
/// (issue #188): `transform_both_sides` reuses this exact builder with `Expression::Observation`/
/// `Expression::Prediction` in `z`'s place, since the shape-parameter math is identical whatever
/// `z` names.
fn shash_substitute(
    z: Expression,
    epsilon: &SemanticId,
    delta: &SemanticId,
    mu: Option<&SemanticId>,
    sigma: Option<&SemanticId>,
) -> Expression {
    let asinh_z = Expression::Asinh { arg: Box::new(z) };
    let shifted = Expression::Add {
        args: vec![
            asinh_z,
            Expression::Fixed {
                id: epsilon.clone(),
            },
        ],
    };
    let scaled = Expression::Divide {
        numerator: Box::new(shifted),
        denominator: Box::new(Expression::Fixed { id: delta.clone() }),
    };
    let sinh = Expression::Sinh {
        arg: Box::new(scaled),
    };
    let scaled_by_sigma = match sigma {
        Some(sigma) => Expression::Multiply {
            args: vec![Expression::Fixed { id: sigma.clone() }, sinh],
        },
        None => sinh,
    };
    match mu {
        Some(mu) => Expression::Add {
            args: vec![Expression::Fixed { id: mu.clone() }, scaled_by_sigma],
        },
        None => scaled_by_sigma,
    }
}

/// Builds the alternative Cornish-Fisher-type heavy-tail forward-map substitute for one declared
/// transform (issue #110) — see `RandomEffectTransform::HeavyTailTDist`'s doc comment for the
/// exact polynomial and its provenance (Abramowitz & Stegun identity 26.7.5, not Petersson et
/// al. 2009). A plain polynomial in `z` and `1/df`, composed entirely from pre-existing
/// `Expression` primitives — no new grammar operator, no new derivative code. Integer powers of
/// `z` are built by repeated `multiply` rather than `pow`, since `z` may be negative and `Pow`'s
/// `base` must be positive.
/// Takes the leaf to transform as an `Expression` (see `shash_substitute`'s doc comment on why —
/// issue #188).
fn heavy_tail_tdist_substitute(z: Expression, df: &SemanticId) -> Expression {
    fn mul(args: Vec<Expression>) -> Expression {
        Expression::Multiply { args }
    }
    fn add(args: Vec<Expression>) -> Expression {
        Expression::Add { args }
    }
    fn constant(value: f64) -> Expression {
        Expression::Constant { value }
    }
    let df = Expression::Fixed { id: df.clone() };
    let z2 = mul(vec![z.clone(), z.clone()]);
    let z4 = mul(vec![z2.clone(), z2.clone()]);
    let z6 = mul(vec![z2.clone(), z4.clone()]);
    let df2 = mul(vec![df.clone(), df.clone()]);
    let df3 = mul(vec![df2.clone(), df.clone()]);

    // (z^2 + 1) / (4*df)
    let term2 = Expression::Divide {
        numerator: Box::new(add(vec![z2.clone(), constant(1.0)])),
        denominator: Box::new(mul(vec![constant(4.0), df])),
    };
    // (5*z^4 + 16*z^2 + 3) / (96*df^2)
    let term3 = Expression::Divide {
        numerator: Box::new(add(vec![
            mul(vec![constant(5.0), z4.clone()]),
            mul(vec![constant(16.0), z2.clone()]),
            constant(3.0),
        ])),
        denominator: Box::new(mul(vec![constant(96.0), df2])),
    };
    // (3*z^6 + 19*z^4 + 17*z^2 - 15) / (384*df^3)
    let term4 = Expression::Divide {
        numerator: Box::new(Expression::Subtract {
            left: Box::new(add(vec![
                mul(vec![constant(3.0), z6]),
                mul(vec![constant(19.0), z4]),
                mul(vec![constant(17.0), z2]),
            ])),
            right: Box::new(constant(15.0)),
        }),
        denominator: Box::new(mul(vec![constant(384.0), df3])),
    };
    mul(vec![z, add(vec![constant(1.0), term2, term3, term4])])
}

/// Builds the Tukey g-and-h forward-map substitute for one declared transform (issue #110) — see
/// `RandomEffectTransform::TukeyGH`'s doc comment for the exact formula and its provenance (Wang
/// et al. 2021). Reuses `Expression::BoxCox` directly for the `(exp(g*z)-1)/g` factor (`g` plays
/// `lambda`'s role exactly) rather than re-deriving the same removable-singularity handling with
/// different arithmetic; the `exp(h*z^2/2)` factor composes from pre-existing primitives, no
/// singularity for any real `h`. `s` is omitted entirely (rather than multiplied as a literal
/// `1`) when not declared, matching `shash_substitute`'s own convention for optional scale/
/// location parameters. Takes the leaf to transform as an `Expression` (see `shash_substitute`'s
/// doc comment on why — issue #188).
fn tukey_gh_substitute(
    z: Expression,
    g: &SemanticId,
    h: &SemanticId,
    s: Option<&SemanticId>,
) -> Expression {
    let box_cox_term = Expression::BoxCox {
        lambda: Box::new(Expression::Fixed { id: g.clone() }),
        arg: Box::new(z.clone()),
    };
    let z_squared = Expression::Multiply {
        args: vec![z.clone(), z],
    };
    let h_exponent = Expression::Divide {
        numerator: Box::new(Expression::Multiply {
            args: vec![Expression::Fixed { id: h.clone() }, z_squared],
        }),
        denominator: Box::new(Expression::Constant { value: 2.0 }),
    };
    let h_term = Expression::Exp {
        arg: Box::new(h_exponent),
    };
    let mut factors = vec![box_cox_term, h_term];
    if let Some(s) = s {
        factors.insert(0, Expression::Fixed { id: s.clone() });
    }
    Expression::Multiply { args: factors }
}

impl StructuralComponent {
    /// The component's declared `initial_state` (issue #105), whatever its kind.
    pub fn initial_state(&self) -> &BTreeMap<SemanticId, InitialValueSource> {
        match self {
            Self::OneCompartmentLinear { initial_state, .. }
            | Self::GenericOde { initial_state, .. }
            | Self::MammillaryLinear { initial_state, .. }
            | Self::OneCompartmentMichaelisMenten { initial_state, .. }
            | Self::OneCompartmentZeroOrderElimination { initial_state, .. }
            | Self::TransitAbsorptionLinear { initial_state, .. }
            | Self::MatrixExponential { initial_state, .. } => initial_state,
        }
    }

    /// The amounts an event-scoped parameter may read, computed from the declaration alone
    /// (issue #99): [`Self::declared_compartment_names`] plus, for the absorption-history kernels,
    /// their absorption stages and `unabsorbed`. Must equal
    /// `CompiledComponent::state_read_names`; a test pins that.
    pub fn declared_state_read_names(&self) -> Vec<String> {
        let mut names = self.declared_compartment_names();
        match self {
            Self::MammillaryLinear {
                dosing: MammillaryDosing::Absorption { model },
                ..
            } => names.extend(model.stage_names()),
            Self::TransitAbsorptionLinear { absorption, .. } => {
                if let AbsorptionModel::Transit { n, .. } = absorption {
                    names.extend(transit_stage_names(n));
                }
                names.push("unabsorbed".into());
            }
            _ => {}
        }
        names
    }

    /// The addressable compartment names, computed from the declaration alone so that individual
    /// parameters can be validated before the kernel is compiled (issue #99). Must equal
    /// `CompiledComponent::compartment_names` of the compiled kernel; a test pins that.
    pub fn declared_compartment_names(&self) -> Vec<String> {
        let peripherals = |count: usize| (1..=count).map(|i| format!("peripheral_{i}"));
        match self {
            Self::OneCompartmentLinear {
                absorption_rate, ..
            } => {
                let mut names = vec!["central".to_string()];
                if absorption_rate.is_some() {
                    names.push("depot".to_string());
                }
                names
            }
            Self::GenericOde { compartments, .. }
            | Self::MatrixExponential { compartments, .. } => {
                compartments.iter().map(|c| c.0.clone()).collect()
            }
            Self::MammillaryLinear {
                dosing,
                peripherals: declared,
                ..
            } => {
                let mut names = vec!["central".to_string()];
                names.extend(peripherals(declared.len()));
                if let MammillaryDosing::Depot { depots } = dosing {
                    names.extend((1..=depots.len()).map(|i| format!("depot_{i}")));
                }
                names
            }
            Self::OneCompartmentMichaelisMenten { .. }
            | Self::OneCompartmentZeroOrderElimination { .. } => vec!["central".to_string()],
            Self::TransitAbsorptionLinear {
                peripherals: declared,
                ..
            } => {
                let mut names = vec!["central".to_string()];
                names.extend(peripherals(declared.len()));
                names
            }
        }
    }

    /// Every individual parameter this component reads in a continuous context (rates, volumes,
    /// fractions, absorption parameters, initial amounts, ODE right-hand sides), each labelled
    /// with where it is read (issue #99). Event-scoped parameters are rejected on all of these.
    fn continuous_individual_reads(&self) -> Vec<(String, SemanticId)> {
        let mut reads: Vec<(String, SemanticId)> = Vec::new();
        let mut push = |label: &str, id: &SemanticId| reads.push((label.to_string(), id.clone()));
        match self {
            Self::OneCompartmentLinear {
                clearance,
                volume,
                absorption_rate,
                ..
            } => {
                push("the component's clearance", clearance);
                push("the component's volume", volume);
                if let Some(id) = absorption_rate {
                    push("the component's absorption rate", id);
                }
            }
            Self::GenericOde { derivatives, .. } => {
                let ids: BTreeSet<SemanticId> = derivatives
                    .iter()
                    .flat_map(|expression| expression_leaf_ids(expression, "individual"))
                    .collect();
                for id in &ids {
                    push("a generic_ode derivative", id);
                }
            }
            Self::MammillaryLinear {
                dosing,
                central_clearance,
                central_volume,
                peripherals,
                ..
            } => {
                push("the component's clearance", central_clearance);
                push("the component's volume", central_volume);
                for peripheral in peripherals {
                    push("a peripheral compartment", &peripheral.clearance);
                    push("a peripheral compartment", &peripheral.volume);
                }
                match dosing {
                    MammillaryDosing::Direct { .. } => {}
                    MammillaryDosing::Depot { depots } => {
                        for depot in depots {
                            push("a depot compartment", &depot.rate_constant);
                            // `dose_fraction` may be event-scoped (issue #99): it is read once
                            // per dose, at the nominal dose time, not continuously.
                        }
                    }
                    MammillaryDosing::Absorption { .. } => {
                        // The absorption model's dose values (amount, rate, lag, bioavailability,
                        // pathway fractions, ...) are read once per dose, at its nominal time, so
                        // an event-scoped one is legal there (issue #99 Part B).
                    }
                }
            }
            Self::OneCompartmentMichaelisMenten {
                vmax, km, volume, ..
            } => {
                push("the component's vmax", vmax);
                push("the component's km", km);
                push("the component's volume", volume);
            }
            Self::OneCompartmentZeroOrderElimination { k0, volume, .. } => {
                push("the component's k0", k0);
                push("the component's volume", volume);
            }
            Self::TransitAbsorptionLinear {
                central_clearance,
                central_volume,
                peripherals,
                absorption,
                ..
            } => {
                push("the component's clearance", central_clearance);
                push("the component's volume", central_volume);
                for peripheral in peripherals {
                    push("a peripheral compartment", &peripheral.clearance);
                    push("a peripheral compartment", &peripheral.volume);
                }
                if let AbsorptionModel::Transit {
                    rate,
                    n,
                    bioavailability,
                } = absorption
                {
                    push("the transit rate", rate);
                    if let TransitShape::Parameter(id) = n {
                        push("the transit shape", id);
                    }
                    // `bioavailability` is a per-dose quantity and may be event-scoped (issue #99
                    // Part B); the rate and the shape are read continuously.
                    let _ = bioavailability;
                }
            }
            Self::MatrixExponential {
                transfers,
                eliminations,
                ..
            } => {
                for transfer in transfers {
                    push("a linear transfer rate", &transfer.rate);
                }
                for elimination in eliminations {
                    push("a linear elimination rate", &elimination.rate);
                }
            }
        }
        for source in self.initial_state().values() {
            if let InitialValueSource::Individual { id } = source {
                push("an initial_state amount", id);
            }
        }
        reads
    }
}

/// Resolves and validates a component's `initial_state` (issue #105): every key must name an
/// addressable compartment of the compiled kernel, a literal must be finite and non-negative, and
/// an individual source must name a declared individual parameter. Nothing is dropped or
/// defaulted for a name the kernel cannot address — that is an explicit rejection.
fn compile_initial_state(
    declared: &BTreeMap<SemanticId, InitialValueSource>,
    kernel: &CompiledComponent,
    definitions: &BTreeMap<SemanticId, Expression>,
) -> Result<Vec<CompiledInitialValue>> {
    if declared.is_empty() {
        return Ok(Vec::new());
    }
    let names = kernel.compartment_names();
    let mut compiled = Vec::with_capacity(declared.len());
    for (name, source) in declared {
        let Some(index) = names.iter().position(|candidate| *candidate == name.0) else {
            return Err(MantraError::Validation(format!(
                "initial_state names {:?}, which is not an addressable compartment of the {} \
component (addressable: {}); absorption-model stages are dose-history state, not compartments",
                name.0,
                kernel_kind_name(kernel),
                names.join(", ")
            )));
        };
        match source {
            InitialValueSource::Literal { value } => {
                if !value.is_finite() || *value < 0.0 {
                    return Err(MantraError::Validation(format!(
                        "initial_state literal for compartment {} must be finite and \
non-negative; got {value}",
                        name.0
                    )));
                }
            }
            InitialValueSource::Individual { id } => {
                if !definitions.contains_key(id) {
                    return Err(MantraError::Validation(format!(
                        "initial_state for compartment {} references unresolved individual \
parameter {}",
                        name.0, id.0
                    )));
                }
            }
        }
        compiled.push(CompiledInitialValue {
            compartment: name.0.clone(),
            index,
            source: source.clone(),
        });
    }
    compiled.sort_by_key(|entry| entry.index);
    Ok(compiled)
}

fn require_unique(ids: &mut BTreeSet<SemanticId>, id: &SemanticId, kind: &str) -> Result<()> {
    if id.0.trim().is_empty() {
        return Err(MantraError::Validation(format!(
            "{kind} id cannot be empty"
        )));
    }
    if !ids.insert(id.clone()) {
        return Err(MantraError::Validation(format!(
            "duplicate semantic id {}",
            id.0
        )));
    }
    Ok(())
}

fn require_likelihood_only_operator(name: &str, allowed: bool) -> Result<()> {
    if allowed {
        Ok(())
    } else {
        Err(MantraError::Validation(format!(
            "{name} is only valid inside likelihood expressions"
        )))
    }
}

/// True when every leaf of `expression` is a constant or one of the record's data leaves
/// (`observation`, `lloq`, `uloq`, `lag`, `has_lag`, `dt`) — the only operands `Expression::Select` may compare.
pub(crate) fn expression_reads_only_data(expression: &Expression) -> bool {
    match expression {
        Expression::Constant { .. }
        | Expression::Observation
        | Expression::Lloq
        | Expression::Uloq
        | Expression::Lag
        | Expression::HasLag
        | Expression::Dt
        | Expression::Summary { .. }
        | Expression::HasSummary { .. }
        // A covariate is data, never a function of the parameters (issue #60, Stage 1) — same
        // reasoning as the record data leaves above, unlike `Fixed`/`RandomEffect`/`Individual`.
        | Expression::Covariate { .. } => true,
        Expression::Fixed { .. }
        | Expression::RandomEffect { .. }
        | Expression::Individual { .. }
        | Expression::State { .. }
        | Expression::Prediction => false,
        Expression::Add { args }
        | Expression::Multiply { args }
        | Expression::Logsumexp { args } => args.iter().all(expression_reads_only_data),
        Expression::Select {
            lhs,
            rhs,
            then,
            otherwise,
            ..
        } => [lhs, rhs, then, otherwise]
            .into_iter()
            .all(|child| expression_reads_only_data(child)),
        Expression::Subtract { left, right }
        | Expression::Divide {
            numerator: left,
            denominator: right,
        }
        | Expression::Pow {
            base: left,
            exponent: right,
        }
        | Expression::Min { left, right }
        | Expression::Max { left, right }
        | Expression::Lbeta { left, right }
        | Expression::LgammaP { a: left, x: right }
        | Expression::LgammaQ { a: left, x: right }
        | Expression::LnLgammaP { a: left, x: right }
        | Expression::LnLgammaQ { a: left, x: right }
        | Expression::BoxCox {
            lambda: left,
            arg: right,
        } => expression_reads_only_data(left) && expression_reads_only_data(right),
        Expression::LgammaIx { x, a, b } | Expression::LnLgammaIx { x, a, b } => {
            expression_reads_only_data(x)
                && expression_reads_only_data(a)
                && expression_reads_only_data(b)
        }
        Expression::TransformedRandomEffect { .. } => false,
        Expression::Exp { arg }
        | Expression::Log { arg }
        | Expression::Sin { arg }
        | Expression::Cos { arg }
        | Expression::Tan { arg }
        | Expression::Asin { arg }
        | Expression::Acos { arg }
        | Expression::Atan { arg }
        | Expression::Sinh { arg }
        | Expression::Cosh { arg }
        | Expression::Tanh { arg }
        | Expression::Asinh { arg }
        | Expression::Acosh { arg }
        | Expression::Atanh { arg }
        | Expression::Logit { arg }
        | Expression::Expit { arg }
        | Expression::Lgamma { arg }
        | Expression::Digamma { arg }
        | Expression::Trigamma { arg }
        | Expression::Log1p { arg }
        | Expression::Expm1 { arg }
        | Expression::Erf { arg }
        | Expression::LogNdtr { arg }
        | Expression::Sqrt { arg }
        | Expression::Abs { arg }
        | Expression::Negate { arg }
        | Expression::Softplus { arg }
        | Expression::Relu { arg } => expression_reads_only_data(arg),
    }
}

/// Walks `expression`'s reference graph, checking every `Fixed`/`RandomEffect`/`Individual`/
/// `State` leaf resolves. `compartments` is `None` when validating an `individual_parameters`
/// definition (where `Expression::State` is never legal) and `Some(set)` when validating a
/// `GenericOde` component's own `derivatives[i]` expression (where `State` is legal only for ids
/// in that component's own declared compartment set) — shared by
/// `validate_expression_references` and `validate_ode_component_references` rather than
/// duplicated per caller.
fn visit_expression_references(
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, &Expression>,
    fixed: &BTreeMap<SemanticId, f64>,
    random: &BTreeSet<SemanticId>,
    compartments: Option<&BTreeSet<SemanticId>>,
    allow_likelihood_leaves: bool,
) -> Result<()> {
    match expression {
        Expression::Constant { value } if value.is_finite() => Ok(()),
        Expression::Constant { .. } => Err(MantraError::Validation(
            "expression constant must be finite".into(),
        )),
        Expression::Prediction
        | Expression::Observation
        | Expression::Lloq
        | Expression::Uloq
        | Expression::Lag
        | Expression::HasLag
        | Expression::Dt
        | Expression::Summary { .. }
        | Expression::HasSummary { .. } => {
            if allow_likelihood_leaves {
                Ok(())
            } else {
                Err(MantraError::Validation(
                    "likelihood leaves (prediction, observation, lloq, uloq, lag, has_lag, dt, summary, has_summary) are only valid inside likelihood expressions".into(),
                ))
            }
        }
        Expression::Fixed { id } if fixed.contains_key(id) => Ok(()),
        Expression::RandomEffect { id } if random.contains(id) => Ok(()),
        Expression::Individual { id } if definitions.contains_key(id) => Ok(()),
        // Unlike `Fixed`/`RandomEffect`/`Individual`, a covariate id is never checked here:
        // `compile()` has no event document to check it against (model and data are separate
        // artifacts, exactly like an `Endpoint` id) — existence, type and missingness are a
        // binding-time concern (issue #60, Stage 1). Legal unconditionally, in every context this
        // function is called from (individual-parameter definitions, `generic_ode` `derivatives`,
        // and likelihood expressions alike), since a covariate is subject-constant data, never a
        // function of the parameters.
        Expression::Covariate { .. } => Ok(()),
        Expression::State { id } => match compartments {
            Some(set) if set.contains(id) => Ok(()),
            Some(_) => Err(MantraError::Validation(format!(
                "unresolved state reference {}",
                id.0
            ))),
            None => Err(MantraError::Validation(format!(
                "state reference {} is only valid inside a generic_ode component's derivatives",
                id.0
            ))),
        },
        Expression::Fixed { id }
        | Expression::RandomEffect { id }
        | Expression::Individual { id } => Err(MantraError::Validation(format!(
            "unresolved expression reference {}",
            id.0
        ))),
        Expression::Add { args } | Expression::Multiply { args } => {
            if args.len() < 2 {
                return Err(MantraError::Validation(
                    "variadic arithmetic requires at least two arguments".into(),
                ));
            }
            for arg in args {
                visit_expression_references(
                    arg,
                    definitions,
                    fixed,
                    random,
                    compartments,
                    allow_likelihood_leaves,
                )?;
            }
            Ok(())
        }
        Expression::Subtract { left, right } => {
            visit_expression_references(
                left,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )?;
            visit_expression_references(
                right,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )
        }
        Expression::Divide {
            numerator,
            denominator,
        } => {
            visit_expression_references(
                numerator,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )?;
            visit_expression_references(
                denominator,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )
        }
        Expression::Exp { arg }
        | Expression::Log { arg }
        | Expression::Sin { arg }
        | Expression::Cos { arg }
        | Expression::Tan { arg }
        | Expression::Asin { arg }
        | Expression::Acos { arg }
        | Expression::Atan { arg }
        | Expression::Sinh { arg }
        | Expression::Cosh { arg }
        | Expression::Tanh { arg }
        | Expression::Asinh { arg }
        | Expression::Acosh { arg }
        | Expression::Atanh { arg }
        | Expression::Logit { arg }
        | Expression::Expit { arg }
        | Expression::Lgamma { arg }
        | Expression::Digamma { arg }
        | Expression::Trigamma { arg }
        | Expression::Log1p { arg }
        | Expression::Expm1 { arg }
        | Expression::Erf { arg }
        | Expression::LogNdtr { arg }
        | Expression::Sqrt { arg }
        | Expression::Abs { arg }
        | Expression::Negate { arg }
        | Expression::Softplus { arg }
        | Expression::Relu { arg } => visit_expression_references(
            arg,
            definitions,
            fixed,
            random,
            compartments,
            allow_likelihood_leaves,
        ),
        Expression::Min { left, right } | Expression::Max { left, right } => {
            visit_expression_references(
                left,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )?;
            visit_expression_references(
                right,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )
        }
        Expression::Lbeta { left, right } => {
            require_likelihood_only_operator("lbeta", allow_likelihood_leaves)?;
            visit_expression_references(
                left,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )?;
            visit_expression_references(
                right,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )
        }
        Expression::LgammaP { a, x } | Expression::LgammaQ { a, x } => {
            require_likelihood_only_operator(
                if matches!(expression, Expression::LgammaP { .. }) {
                    "lgamma_p"
                } else {
                    "lgamma_q"
                },
                allow_likelihood_leaves,
            )?;
            visit_expression_references(
                a,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )?;
            visit_expression_references(
                x,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )
        }
        Expression::LgammaIx { x, a, b } => {
            require_likelihood_only_operator("lgamma_ix", allow_likelihood_leaves)?;
            visit_expression_references(
                x,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )?;
            visit_expression_references(
                a,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )?;
            visit_expression_references(
                b,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )
        }
        Expression::LnLgammaP { a, x } | Expression::LnLgammaQ { a, x } => {
            require_likelihood_only_operator(
                if matches!(expression, Expression::LnLgammaP { .. }) {
                    "ln_lgamma_p"
                } else {
                    "ln_lgamma_q"
                },
                allow_likelihood_leaves,
            )?;
            visit_expression_references(
                a,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )?;
            visit_expression_references(
                x,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )
        }
        Expression::LnLgammaIx { x, a, b } => {
            require_likelihood_only_operator("ln_lgamma_ix", allow_likelihood_leaves)?;
            visit_expression_references(
                x,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )?;
            visit_expression_references(
                a,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )?;
            visit_expression_references(
                b,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )
        }
        Expression::Logsumexp { args } => {
            require_likelihood_only_operator("logsumexp", allow_likelihood_leaves)?;
            if args.is_empty() {
                return Err(MantraError::Validation(
                    "logsumexp requires at least one argument".into(),
                ));
            }
            for arg in args {
                visit_expression_references(
                    arg,
                    definitions,
                    fixed,
                    random,
                    compartments,
                    allow_likelihood_leaves,
                )?;
            }
            Ok(())
        }
        Expression::Select {
            lhs,
            rhs,
            then,
            otherwise,
            ..
        } => {
            require_likelihood_only_operator("select", allow_likelihood_leaves)?;
            for condition_operand in [lhs, rhs] {
                if !expression_reads_only_data(condition_operand) {
                    return Err(MantraError::Validation(
                        "select compares only data (observation, lloq, uloq, lag, has_lag, dt) and constants: a comparison \
that read a parameter, random effect, prediction or state would make the branch a \
discontinuous function of the parameters, which the derivative contract does not cover"
                            .into(),
                    ));
                }
            }
            for child in [lhs, rhs, then, otherwise] {
                visit_expression_references(
                    child,
                    definitions,
                    fixed,
                    random,
                    compartments,
                    allow_likelihood_leaves,
                )?;
            }
            Ok(())
        }
        Expression::Pow { base, exponent } => {
            visit_expression_references(
                base,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )?;
            visit_expression_references(
                exponent,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )
        }
        Expression::TransformedRandomEffect {
            effect,
            transformed,
        } if random.contains(effect) => visit_expression_references(
            transformed,
            definitions,
            fixed,
            random,
            compartments,
            allow_likelihood_leaves,
        ),
        Expression::TransformedRandomEffect { effect, .. } => Err(MantraError::Validation(
            format!("unresolved expression reference {}", effect.0),
        )),
        Expression::BoxCox { lambda, arg } => {
            visit_expression_references(
                lambda,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )?;
            visit_expression_references(
                arg,
                definitions,
                fixed,
                random,
                compartments,
                allow_likelihood_leaves,
            )
        }
    }
}

fn validate_expression_references(
    definitions: &BTreeMap<SemanticId, &Expression>,
    fixed: &BTreeMap<SemanticId, f64>,
    random: &BTreeSet<SemanticId>,
    state_scope: &BTreeSet<SemanticId>,
    event_scoped: &BTreeSet<SemanticId>,
) -> Result<()> {
    for (id, expression) in definitions {
        // `State` is legal in an individual-parameter expression only as an event-scoped read of
        // the kernel's own addressable compartments (issue #99).
        visit_expression_references(
            expression,
            definitions,
            fixed,
            random,
            Some(state_scope),
            false,
        )
        .map_err(|error| match error {
            MantraError::Validation(message) if message.starts_with("unresolved state reference") => {
                MantraError::Validation(format!(
                    "individual parameter {} reads {}; addressable compartments of this component: {}",
                    id.0,
                    message.to_lowercase(),
                    state_scope
                        .iter()
                        .map(|name| name.0.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            }
            other => other,
        })?;
    }
    let zero_random: BTreeMap<_, _> = random.iter().cloned().map(|id| (id, 0.0)).collect();
    // No synthetic covariate value is safe to seed here (issue #60, Stage 1): 0.0 breaks a
    // multiplicative formula, and no single constant is right for every formula shape. Skip the
    // eager self-check for a covariate-reading definition entirely — exactly the same treatment
    // `event_scoped` already gets, for the same reason (no value exists yet); a real domain error
    // still surfaces once `with_covariates` supplies a real value.
    let covariate_scoped = covariate_scoped_parameter_ids(definitions);
    // `evaluate_individual` takes owned `Expression` values (issue #136 decision-gate profiling:
    // `ExecutableModelPlan::individual_parameter_definitions` caches this shape so hot-path
    // callers stop rebuilding it per call), but this function's own `definitions` is
    // `&Expression`-valued and shared with `visit_expression_references` above, which never calls
    // the evaluator — so clone once here rather than changing either signature.
    let owned_definitions: BTreeMap<SemanticId, Expression> = definitions
        .iter()
        .map(|(id, expression)| (id.clone(), (*expression).clone()))
        .collect();
    for id in definitions.keys() {
        // An event-scoped parameter has no value without compartment amounts; its domain errors
        // surface where it is evaluated, with the real pre-event state.
        if event_scoped.contains(id) || covariate_scoped.contains(id) {
            continue;
        }
        evaluate_individual(
            id,
            &owned_definitions,
            fixed,
            &zero_random,
            &mut BTreeMap::new(),
            &mut BTreeSet::new(),
        )?;
    }
    Ok(())
}

/// Ids of `op`-tagged leaves directly inside `expression` (not following `Individual` links).
fn expression_leaf_ids(expression: &Expression, op: &str) -> BTreeSet<SemanticId> {
    let mut found = BTreeSet::new();
    if let Ok(value) = serde_json::to_value(expression) {
        let mut raw = BTreeSet::new();
        collect_expression_references(&value, op, &mut raw);
        found.extend(raw.into_iter().map(SemanticId));
    }
    found
}

/// The individual parameters that read `State`, directly or through another individual parameter
/// (issue #99). A reference cycle is left to the ordinary evaluator's cycle check.
fn event_scoped_parameter_ids(
    definitions: &BTreeMap<SemanticId, &Expression>,
) -> Result<BTreeSet<SemanticId>> {
    let direct: BTreeMap<&SemanticId, (bool, BTreeSet<SemanticId>)> = definitions
        .iter()
        .map(|(id, expression)| {
            (
                id,
                (
                    !expression_leaf_ids(expression, "state").is_empty(),
                    expression_leaf_ids(expression, "individual"),
                ),
            )
        })
        .collect();
    let mut scoped: BTreeSet<SemanticId> = direct
        .iter()
        .filter(|(_, (reads_state, _))| *reads_state)
        .map(|(id, _)| (*id).clone())
        .collect();
    loop {
        let before = scoped.len();
        for (id, (_, references)) in &direct {
            if !scoped.contains(*id)
                && references
                    .iter()
                    .any(|reference| scoped.contains(reference))
            {
                scoped.insert((*id).clone());
            }
        }
        if scoped.len() == before {
            break;
        }
    }
    Ok(scoped)
}

/// The individual parameters that read a declared covariate, directly or through another
/// individual parameter (issue #60, Stage 1) — the `covariate` analogue of
/// `event_scoped_parameter_ids`'s `state` closure. No value exists for these at compile time (a
/// covariate's resolved value is a per-subject, post-compile concern via `with_covariates`, and
/// seeding it at any single synthetic constant — 0.0, 1.0, or otherwise — would either break a
/// multiplicative formula or mask an additive one), so `validate_expression_references` skips its
/// eager domain-error self-check for these, exactly like it already does for an event-scoped one;
/// a real domain error still surfaces once a real covariate value is supplied.
fn covariate_scoped_parameter_ids(
    definitions: &BTreeMap<SemanticId, &Expression>,
) -> BTreeSet<SemanticId> {
    let direct: BTreeMap<&SemanticId, (bool, BTreeSet<SemanticId>)> = definitions
        .iter()
        .map(|(id, expression)| {
            (
                id,
                (
                    !expression_leaf_ids(expression, "covariate").is_empty(),
                    expression_leaf_ids(expression, "individual"),
                ),
            )
        })
        .collect();
    let mut scoped: BTreeSet<SemanticId> = direct
        .iter()
        .filter(|(_, (reads_covariate, _))| *reads_covariate)
        .map(|(id, _)| (*id).clone())
        .collect();
    loop {
        let before = scoped.len();
        for (id, (_, references)) in &direct {
            if !scoped.contains(*id)
                && references
                    .iter()
                    .any(|reference| scoped.contains(reference))
            {
                scoped.insert((*id).clone());
            }
        }
        if scoped.len() == before {
            break;
        }
    }
    scoped
}

/// Rejects any event-scoped parameter reachable from a continuous context: a structural rate/
/// volume/fraction, an initial amount, an ODE right-hand side, or a likelihood expression
/// (issue #99). `roots` are the individual ids those contexts read directly.
fn reject_event_scoped_in_continuous_contexts(
    roots: &[(String, SemanticId)],
    definitions: &BTreeMap<SemanticId, Expression>,
    event_scoped: &BTreeSet<SemanticId>,
) -> Result<()> {
    if event_scoped.is_empty() {
        return Ok(());
    }
    for (context, root) in roots {
        let mut stack = vec![root.clone()];
        let mut seen = BTreeSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id.clone()) {
                continue;
            }
            if event_scoped.contains(&id) {
                return Err(MantraError::Validation(format!(
                    "individual parameter {} reads compartment state (event-scoped, issue #99) and \
is reached from {context}; event-scoped parameters may only feed dose value sources",
                    id.0
                )));
            }
            if let Some(expression) = definitions.get(&id) {
                stack.extend(expression_leaf_ids(expression, "individual"));
            }
        }
    }
    Ok(())
}

/// Validates a `GenericOde` component's `derivatives` expressions: every `Fixed`/`RandomEffect`/
/// `Individual` reference resolves as usual, and `Expression::State` references resolve against
/// `compartments` (that component's own declared state-variable ids) rather than being rejected.
/// Numeric self-consistency (finite value at a zero state/eta point) is checked separately by
/// `compile()`, via `ExecutableModelPlan::ode_derivative_forward` — this function only checks
/// reference resolution, matching `validate_expression_references`'s split of concerns.
fn validate_ode_component_references(
    compartments: &BTreeSet<SemanticId>,
    derivatives: &[Expression],
    definitions: &BTreeMap<SemanticId, &Expression>,
    fixed: &BTreeMap<SemanticId, f64>,
    random: &BTreeSet<SemanticId>,
) -> Result<()> {
    for expression in derivatives {
        visit_expression_references(
            expression,
            definitions,
            fixed,
            random,
            Some(compartments),
            false,
        )?;
    }
    Ok(())
}

/// The wire `kind` tag of an endpoint likelihood, for error messages.
fn likelihood_kind_name(likelihood: &ObservationLikelihood) -> &'static str {
    match likelihood {
        ObservationLikelihood::AdditiveNormal { .. } => "additive_normal",
        ObservationLikelihood::ProportionalNormal { .. } => "proportional_normal",
        ObservationLikelihood::CombinedNormal { .. } => "combined_normal",
        ObservationLikelihood::PowerNormal { .. } => "power_normal",
        ObservationLikelihood::CombinedSdNormal { .. } => "combined_sd_normal",
        ObservationLikelihood::TransformBothSides { .. } => "transform_both_sides",
        ObservationLikelihood::SampleSizeScaled { .. } => "sample_size_scaled",
        ObservationLikelihood::LogNormal { .. } => "log_normal",
        ObservationLikelihood::Custom { .. } => "custom",
        ObservationLikelihood::Poisson => "poisson",
        ObservationLikelihood::NegativeBinomial { .. } => "negative_binomial",
        ObservationLikelihood::ExponentialTte => "exponential_tte",
        ObservationLikelihood::BernoulliLogit => "bernoulli_logit",
        ObservationLikelihood::Distribution { .. } => "distribution",
        ObservationLikelihood::MixedLikelihood { .. } => "mixed_likelihood",
        ObservationLikelihood::ObservedLagLikelihood { .. } => "observed_lag_likelihood",
        ObservationLikelihood::HiddenMarkovLikelihood { .. } => "hidden_markov_likelihood",
        ObservationLikelihood::AggregateLikelihood { .. } => "aggregate_likelihood",
        ObservationLikelihood::MbmaTruncatedSummary { .. } => "mbma_truncated_summary",
        ObservationLikelihood::MbmaOrderStatisticSummary { .. } => "mbma_order_statistic_summary",
    }
}

/// The residual-error scale parameters one endpoint likelihood references, in the fixed field order
/// `resolve_likelihood` uses to build its `ResidualError`.
pub fn likelihood_residual_parameter_ids(likelihood: &ObservationLikelihood) -> Vec<SemanticId> {
    match likelihood {
        ObservationLikelihood::AdditiveNormal { sigma_add } => vec![sigma_add.clone()],
        ObservationLikelihood::ProportionalNormal { sigma_prop } => vec![sigma_prop.clone()],
        ObservationLikelihood::CombinedNormal {
            sigma_add,
            sigma_prop,
        } => vec![sigma_add.clone(), sigma_prop.clone()],
        ObservationLikelihood::PowerNormal { sigma_prop, power } => {
            vec![sigma_prop.clone(), power.clone()]
        }
        ObservationLikelihood::CombinedSdNormal {
            sigma_add,
            sigma_prop,
        } => vec![sigma_add.clone(), sigma_prop.clone()],
        ObservationLikelihood::TransformBothSides { transform, error } => {
            transform_both_sides_parameter_ids(transform, error)
        }
        ObservationLikelihood::SampleSizeScaled { error, .. } => tbs_error_parameter_ids(error),
        // The union of the terms', in declared term order: the same order `aggregate::combine`
        // builds the desugared `custom` likelihood's parameter list in, so the joint-derivative
        // coordinate ordering matches.
        ObservationLikelihood::MbmaTruncatedSummary { error, .. }
        | ObservationLikelihood::MbmaOrderStatisticSummary { error, .. } => {
            tbs_error_parameter_ids(error)
        }
        ObservationLikelihood::AggregateLikelihood { terms } => {
            let mut ids: Vec<SemanticId> = Vec::new();
            for term in terms {
                for id in likelihood_residual_parameter_ids(&term.likelihood) {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
            }
            ids
        }
        ObservationLikelihood::LogNormal { sigma_log } => vec![sigma_log.clone()],
        ObservationLikelihood::Custom { parameters, .. } => parameters.clone(),
        ObservationLikelihood::Poisson => vec![],
        ObservationLikelihood::NegativeBinomial { alpha } => vec![alpha.clone()],
        ObservationLikelihood::ExponentialTte => vec![],
        ObservationLikelihood::BernoulliLogit => vec![],
        ObservationLikelihood::Distribution { family, parameters } => {
            distributions::residual_ids(*family, parameters)
        }
        ObservationLikelihood::MixedLikelihood { components } => {
            distributions::mixed::residual_ids(components)
        }
        ObservationLikelihood::ObservedLagLikelihood {
            initial,
            transitions,
            otherwise,
        } => distributions::observed_lag::residual_ids(initial, transitions, otherwise.as_ref()),
        ObservationLikelihood::HiddenMarkovLikelihood {
            states,
            initial,
            transitions,
            transition_rates,
        } => distributions::hidden_markov::residual_ids(
            states,
            initial,
            transitions,
            transition_rates,
        ),
    }
}

/// True when `likelihood` reads a lag leaf (`lag`, `has_lag`, `dt`) in any of its expressions.
/// Compile-time only: it walks the serialized expression tree rather than every variant.
fn likelihood_reads_observed_lag(likelihood: &ObservationLikelihood) -> bool {
    fn json_reads_lag(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Object(map) => {
                matches!(
                    map.get("op").and_then(serde_json::Value::as_str),
                    Some("lag" | "has_lag" | "dt")
                ) || map.values().any(json_reads_lag)
            }
            serde_json::Value::Array(items) => items.iter().any(json_reads_lag),
            _ => false,
        }
    }
    match likelihood {
        ObservationLikelihood::ObservedLagLikelihood { .. } => true,
        ObservationLikelihood::Custom {
            observed_nll,
            censored_nll,
            right_censored_nll,
            interval_censored_nll,
            fisher_weight,
            expected_observation,
            ..
        } => {
            let reads = |expression: &Expression| {
                serde_json::to_value(expression)
                    .map(|value| json_reads_lag(&value))
                    .unwrap_or(false)
            };
            reads(observed_nll)
                || censored_nll.as_ref().is_some_and(&reads)
                || right_censored_nll.as_deref().is_some_and(&reads)
                || interval_censored_nll.as_deref().is_some_and(&reads)
                || fisher_weight.as_ref().is_some_and(&reads)
                || expected_observation.as_ref().is_some_and(reads)
        }
        _ => false,
    }
}

/// The declared summary-statistic ids `likelihood` reads through a `summary`/`has_summary` leaf
/// (issue #206). Compile-time only, and walks the serialized expression tree for the same reason
/// [`likelihood_reads_observed_lag`] does: a new likelihood kind that nests expressions is covered
/// without being enumerated here.
fn likelihood_summary_statistic_ids(likelihood: &ObservationLikelihood) -> BTreeSet<SemanticId> {
    fn walk(value: &serde_json::Value, out: &mut BTreeSet<SemanticId>) {
        match value {
            serde_json::Value::Object(map) => {
                if matches!(
                    map.get("op").and_then(serde_json::Value::as_str),
                    Some("summary" | "has_summary")
                ) {
                    if let Some(id) = map.get("id").and_then(serde_json::Value::as_str) {
                        out.insert(SemanticId(id.to_owned()));
                    }
                }
                for nested in map.values() {
                    walk(nested, out);
                }
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    walk(item, out);
                }
            }
            _ => {}
        }
    }
    let mut ids = BTreeSet::new();
    if let Ok(value) = serde_json::to_value(likelihood) {
        walk(&value, &mut ids);
    }
    ids
}

impl ExecutableModelPlan {
    /// Every declared summary statistic any endpoint's likelihood reads (issue #206). Empty unless
    /// the model uses the `summary`/`has_summary` leaves, which is what keeps execution and every
    /// report byte-for-byte unchanged for every other model.
    pub fn summary_statistic_ids(&self) -> BTreeSet<SemanticId> {
        self.endpoints
            .iter()
            .flat_map(|endpoint| endpoint.summary_statistic_ids.iter().cloned())
            .collect()
    }

    /// True when any endpoint's likelihood reads a declared summary statistic.
    pub fn reads_summary_statistics(&self) -> bool {
        self.endpoints
            .iter()
            .any(|endpoint| !endpoint.summary_statistic_ids.is_empty())
    }

    /// True when any endpoint's likelihood conditions on the previous observed value.
    pub fn uses_observed_lag(&self) -> bool {
        self.endpoints
            .iter()
            .any(|endpoint| endpoint.reads_observed_lag)
    }

    /// Every declared covariate id the model transitively reads through a `covariate` leaf (issue
    /// #60, Stage 1): individual-parameter definitions, a `generic_ode` component's `derivatives`,
    /// and every endpoint's likelihood. Empty for every model that doesn't use the leaf, which is
    /// what keeps every other model's execution and reports byte-for-byte unchanged. `compile()`
    /// cannot check these ids against anything — model and data are separate artifacts, exactly
    /// like an `Endpoint` id — so this is what a binding-time check
    /// (`mantra_engine::covariates::validate_plan_against_declarations`) walks.
    pub fn covariate_ids(&self) -> BTreeSet<SemanticId> {
        let mut ids = BTreeSet::new();
        for expression in self.individual_parameter_definitions.values() {
            ids.extend(expression_leaf_ids(expression, "covariate"));
        }
        for component in &self.model.components {
            if let StructuralComponent::GenericOde { derivatives, .. } = component {
                for expression in derivatives {
                    ids.extend(expression_leaf_ids(expression, "covariate"));
                }
            }
        }
        for endpoint in &self.model.endpoints {
            if let Ok(value) = serde_json::to_value(&endpoint.likelihood) {
                let mut raw = BTreeSet::new();
                collect_expression_references(&value, "covariate", &mut raw);
                ids.extend(raw.into_iter().map(SemanticId));
            }
        }
        ids
    }

    /// True when the model reads any declared covariate.
    pub fn uses_covariates(&self) -> bool {
        !self.covariate_ids().is_empty()
    }

    /// Merges `self.resolved_covariates` into a `fixed`-shaped value map, at the same derivative
    /// width the map already carries (issue #60, Stage 1) — every "individual values" entry
    /// point's own `fixed` assembly from `model.parameters` calls this, since
    /// `Expression::Covariate` resolves through that same runtime map (see its doc comment). A
    /// covariate value carries an all-zero derivative row: it is data, never a function of the
    /// parameters, exactly like a `Constant` expression node. A no-op when `fixed` is empty (no
    /// declared parameters to read the width from) or `resolved_covariates` is empty (`eta`-only
    /// evaluation, e.g. compile()'s own zero-point self-check, or a model that reads no
    /// covariate) — a provable no-op for every existing caller until `with_covariates` is used.
    fn extend_fixed_with_covariates<T: DualNumber>(&self, fixed: &mut BTreeMap<SemanticId, T>) {
        if self.resolved_covariates.is_empty() {
            return;
        }
        let dimension = fixed.values().next().map_or(0, DualNumber::dimension);
        fixed.extend(
            self.resolved_covariates
                .iter()
                .map(|(id, value)| (id.clone(), T::constant(*value, dimension))),
        );
    }
}

pub fn resolve_likelihood(
    likelihood: &ObservationLikelihood,
    parameters: &BTreeMap<SemanticId, f64>,
) -> Result<ResidualError> {
    let value = |id: &SemanticId| {
        parameters.get(id).copied().ok_or_else(|| {
            MantraError::Validation(format!(
                "likelihood references unresolved parameter {}",
                id.0
            ))
        })
    };
    let residual = match likelihood {
        ObservationLikelihood::AdditiveNormal { sigma_add } => ResidualError::Additive {
            sigma_add: value(sigma_add)?,
        },
        ObservationLikelihood::ProportionalNormal { sigma_prop } => ResidualError::Proportional {
            sigma_prop: value(sigma_prop)?,
        },
        ObservationLikelihood::CombinedNormal {
            sigma_add,
            sigma_prop,
        } => ResidualError::Combined {
            sigma_add: value(sigma_add)?,
            sigma_prop: value(sigma_prop)?,
        },
        ObservationLikelihood::PowerNormal { sigma_prop, power } => ResidualError::Power {
            sigma_prop: value(sigma_prop)?,
            power: value(power)?,
        },
        ObservationLikelihood::CombinedSdNormal {
            sigma_add,
            sigma_prop,
        } => ResidualError::CombinedSd {
            sigma_add: value(sigma_add)?,
            sigma_prop: value(sigma_prop)?,
        },
        ObservationLikelihood::TransformBothSides { .. } => unreachable!(
            "transform_both_sides is desugared into a custom likelihood \
(desugar_transform_both_sides_likelihoods) before resolve_likelihood ever runs"
        ),
        ObservationLikelihood::SampleSizeScaled { .. } => unreachable!(
            "sample_size_scaled is desugared into a custom likelihood \
(desugar_sample_size_scaled_likelihoods) before resolve_likelihood ever runs"
        ),
        ObservationLikelihood::LogNormal { sigma_log } => ResidualError::LogNormal {
            sigma_log: value(sigma_log)?,
        },
        ObservationLikelihood::Custom {
            parameters: param_ids,
            observed_nll,
            censored_nll,
            right_censored_nll,
            interval_censored_nll,
            fisher_weight,
            expected_observation,
        } => {
            let mut values = Vec::with_capacity(param_ids.len());
            for id in param_ids {
                values.push(value(id)?);
            }
            ResidualError::Custom(Box::new(CompiledCustomLikelihood {
                family: LikelihoodFamily::UserDefined,
                expected_information: if fisher_weight.is_some() {
                    ExpectedInformationSupport::ClosedForm
                } else {
                    ExpectedInformationSupport::UnitWeightDefault
                },
                parameter_ids: param_ids.clone(),
                parameter_values: values,
                observed_nll: observed_nll.clone(),
                censored_nll: censored_nll.clone(),
                right_censored_nll: right_censored_nll.as_deref().cloned(),
                interval_censored_nll: interval_censored_nll.as_deref().cloned(),
                fisher_weight: fisher_weight.clone(),
                expected_observation: expected_observation.clone(),
                bindings: None,
                mixed: None,
                observed_lag: None,
                hidden_markov: None,
                aggregate: None,
            }))
        }
        ObservationLikelihood::Distribution { family, parameters } => {
            let built = distributions::build(*family, parameters)?;
            let mut values = Vec::with_capacity(built.residual_ids.len());
            for id in &built.residual_ids {
                values.push(value(id)?);
            }
            ResidualError::Custom(Box::new(CompiledCustomLikelihood {
                family: LikelihoodFamily::Distribution(*family),
                expected_information: built.expected_information(),
                parameter_ids: built.residual_ids.clone(),
                parameter_values: values,
                observed_nll: built.observed_nll,
                censored_nll: built.censored_nll,
                right_censored_nll: built.right_censored_nll,
                interval_censored_nll: built.interval_censored_nll,
                fisher_weight: built.fisher_weight.ok(),
                expected_observation: built.expected_observation,
                bindings: Some(distributions::compiled_bindings(*family, parameters)),
                mixed: None,
                observed_lag: None,
                hidden_markov: None,
                aggregate: None,
            }))
        }
        ObservationLikelihood::ObservedLagLikelihood {
            initial,
            transitions,
            otherwise,
        } => {
            let built =
                distributions::observed_lag::build(initial, transitions, otherwise.as_ref())?;
            let expected_information = built.expected_information();
            let mut values = Vec::with_capacity(built.built.residual_ids.len());
            for id in &built.built.residual_ids {
                values.push(value(id)?);
            }
            ResidualError::Custom(Box::new(CompiledCustomLikelihood {
                family: LikelihoodFamily::ObservedLagLikelihood,
                expected_information,
                parameter_ids: built.built.residual_ids.clone(),
                parameter_values: values,
                observed_nll: built.built.observed_nll,
                censored_nll: built.built.censored_nll,
                right_censored_nll: built.built.right_censored_nll,
                interval_censored_nll: built.built.interval_censored_nll,
                fisher_weight: built.built.fisher_weight.ok(),
                expected_observation: built.built.expected_observation,
                bindings: None,
                mixed: None,
                observed_lag: Some(built.compiled),
                hidden_markov: None,
                aggregate: None,
            }))
        }
        ObservationLikelihood::HiddenMarkovLikelihood {
            states,
            initial,
            transitions,
            transition_rates,
        } => {
            let built = distributions::hidden_markov::build(
                states,
                initial,
                transitions,
                transition_rates,
                parameters,
            )?;
            let mut values = Vec::with_capacity(built.residual_ids.len());
            for id in &built.residual_ids {
                values.push(value(id)?);
            }
            ResidualError::Custom(Box::new(CompiledCustomLikelihood {
                family: LikelihoodFamily::HiddenMarkovLikelihood,
                expected_information: ExpectedInformationSupport::MonteCarloScore,
                parameter_ids: built.residual_ids.clone(),
                parameter_values: values,
                // A sentinel: scoring one record independently is meaningless for a latent chain,
                // and `ln(-1)` makes any path that tries it fail with a domain error.
                observed_nll: Expression::Log {
                    arg: Box::new(Expression::Constant { value: -1.0 }),
                },
                censored_nll: None,
                right_censored_nll: None,
                interval_censored_nll: None,
                fisher_weight: None,
                expected_observation: None,
                bindings: None,
                mixed: None,
                observed_lag: None,
                hidden_markov: Some(built.compiled),
                aggregate: None,
            }))
        }
        ObservationLikelihood::MixedLikelihood { components } => {
            let built = distributions::mixed::build(components)?;
            let expected_information = built.expected_information();
            let mut values = Vec::with_capacity(built.built.residual_ids.len());
            for id in &built.built.residual_ids {
                values.push(value(id)?);
            }
            ResidualError::Custom(Box::new(CompiledCustomLikelihood {
                family: LikelihoodFamily::MixedLikelihood,
                expected_information,
                parameter_ids: built.built.residual_ids.clone(),
                parameter_values: values,
                observed_nll: built.built.observed_nll,
                censored_nll: built.built.censored_nll,
                right_censored_nll: built.built.right_censored_nll,
                interval_censored_nll: built.built.interval_censored_nll,
                fisher_weight: None,
                expected_observation: built.built.expected_observation,
                bindings: None,
                mixed: Some(built.compiled),
                observed_lag: None,
                hidden_markov: None,
                aggregate: None,
            }))
        }
        ObservationLikelihood::Poisson => {
            ResidualError::Custom(Box::new(CompiledCustomLikelihood {
                family: LikelihoodFamily::Poisson,
                expected_information: ExpectedInformationSupport::ClosedForm,
                parameter_ids: vec![],
                parameter_values: vec![],
                observed_nll: Expression::Add {
                    args: vec![
                        Expression::Subtract {
                            left: Box::new(Expression::Prediction),
                            right: Box::new(Expression::Multiply {
                                args: vec![
                                    Expression::Observation,
                                    Expression::Log {
                                        arg: Box::new(Expression::Prediction),
                                    },
                                ],
                            }),
                        },
                        Expression::Lgamma {
                            arg: Box::new(Expression::Add {
                                args: vec![
                                    Expression::Observation,
                                    Expression::Constant { value: 1.0 },
                                ],
                            }),
                        },
                    ],
                },
                censored_nll: None,
                right_censored_nll: None,
                interval_censored_nll: None,
                fisher_weight: Some(Expression::Divide {
                    numerator: Box::new(Expression::Constant { value: 1.0 }),
                    denominator: Box::new(Expression::Prediction),
                }),
                expected_observation: Some(Expression::Prediction),
                bindings: None,
                mixed: None,
                observed_lag: None,
                hidden_markov: None,
                aggregate: None,
            }))
        }
        ObservationLikelihood::NegativeBinomial { alpha } => {
            let alpha_val = value(alpha)?;
            let alpha_expr = Expression::Fixed { id: alpha.clone() };
            let inv_alpha = Expression::Divide {
                numerator: Box::new(Expression::Constant { value: 1.0 }),
                denominator: Box::new(alpha_expr.clone()),
            };
            let y_plus_inv_alpha = Expression::Add {
                args: vec![Expression::Observation, inv_alpha.clone()],
            };
            let y_plus_one = Expression::Add {
                args: vec![Expression::Observation, Expression::Constant { value: 1.0 }],
            };
            let one_plus_alpha_pred = Expression::Add {
                args: vec![
                    Expression::Constant { value: 1.0 },
                    Expression::Multiply {
                        args: vec![alpha_expr.clone(), Expression::Prediction],
                    },
                ],
            };
            let alpha_pred = Expression::Multiply {
                args: vec![alpha_expr.clone(), Expression::Prediction],
            };
            let observed_nll = Expression::Subtract {
                left: Box::new(Expression::Add {
                    args: vec![
                        Expression::Subtract {
                            left: Box::new(Expression::Lgamma {
                                arg: Box::new(y_plus_one),
                            }),
                            right: Box::new(Expression::Lgamma {
                                arg: Box::new(y_plus_inv_alpha.clone()),
                            }),
                        },
                        Expression::Lgamma {
                            arg: Box::new(inv_alpha),
                        },
                        Expression::Multiply {
                            args: vec![
                                y_plus_inv_alpha,
                                Expression::Log {
                                    arg: Box::new(one_plus_alpha_pred.clone()),
                                },
                            ],
                        },
                    ],
                }),
                right: Box::new(Expression::Multiply {
                    args: vec![
                        Expression::Observation,
                        Expression::Log {
                            arg: Box::new(alpha_pred),
                        },
                    ],
                }),
            };
            let fisher_weight = Some(Expression::Divide {
                numerator: Box::new(Expression::Constant { value: 1.0 }),
                denominator: Box::new(Expression::Multiply {
                    args: vec![Expression::Prediction, one_plus_alpha_pred],
                }),
            });
            ResidualError::Custom(Box::new(CompiledCustomLikelihood {
                family: LikelihoodFamily::NegativeBinomial,
                expected_information: ExpectedInformationSupport::ClosedForm,
                parameter_ids: vec![alpha.clone()],
                parameter_values: vec![alpha_val],
                observed_nll,
                censored_nll: None,
                right_censored_nll: None,
                interval_censored_nll: None,
                fisher_weight,
                expected_observation: Some(Expression::Prediction),
                bindings: None,
                mixed: None,
                observed_lag: None,
                hidden_markov: None,
                aggregate: None,
            }))
        }
        // Desugared into a `custom` likelihood by `desugar_aggregate_likelihoods` before any
        // dispatch runs, exactly like `transform_both_sides`/`sample_size_scaled`.
        ObservationLikelihood::AggregateLikelihood { .. }
        | ObservationLikelihood::MbmaTruncatedSummary { .. }
        | ObservationLikelihood::MbmaOrderStatisticSummary { .. } => {
            unreachable!("aggregate likelihoods are desugared before resolve_likelihood")
        }
        ObservationLikelihood::ExponentialTte => {
            ResidualError::Custom(Box::new(CompiledCustomLikelihood {
                family: LikelihoodFamily::ExponentialTte,
                expected_information: ExpectedInformationSupport::ClosedForm,
                parameter_ids: vec![],
                parameter_values: vec![],
                observed_nll: Expression::Subtract {
                    left: Box::new(Expression::Multiply {
                        args: vec![Expression::Prediction, Expression::Observation],
                    }),
                    right: Box::new(Expression::Log {
                        arg: Box::new(Expression::Prediction),
                    }),
                },
                censored_nll: None,
                right_censored_nll: Some(Expression::Multiply {
                    args: vec![Expression::Prediction, Expression::Uloq],
                }),
                interval_censored_nll: None,
                fisher_weight: Some(Expression::Divide {
                    numerator: Box::new(Expression::Constant { value: 1.0 }),
                    denominator: Box::new(Expression::Multiply {
                        args: vec![Expression::Prediction, Expression::Prediction],
                    }),
                }),
                expected_observation: Some(Expression::Divide {
                    numerator: Box::new(Expression::Constant { value: 1.0 }),
                    denominator: Box::new(Expression::Prediction),
                }),
                bindings: None,
                mixed: None,
                observed_lag: None,
                hidden_markov: None,
                aggregate: None,
            }))
        }
        ObservationLikelihood::BernoulliLogit => {
            ResidualError::Custom(Box::new(CompiledCustomLikelihood {
                family: LikelihoodFamily::BernoulliLogit,
                expected_information: ExpectedInformationSupport::ClosedForm,
                parameter_ids: vec![],
                parameter_values: vec![],
                observed_nll: Expression::Subtract {
                    left: Box::new(Expression::Softplus {
                        arg: Box::new(Expression::Prediction),
                    }),
                    right: Box::new(Expression::Multiply {
                        args: vec![Expression::Observation, Expression::Prediction],
                    }),
                },
                censored_nll: None,
                right_censored_nll: None,
                interval_censored_nll: None,
                fisher_weight: Some(Expression::Multiply {
                    args: vec![
                        Expression::Expit {
                            arg: Box::new(Expression::Prediction),
                        },
                        Expression::Subtract {
                            left: Box::new(Expression::Constant { value: 1.0 }),
                            right: Box::new(Expression::Expit {
                                arg: Box::new(Expression::Prediction),
                            }),
                        },
                    ],
                }),
                expected_observation: Some(Expression::Expit {
                    arg: Box::new(Expression::Prediction),
                }),
                bindings: None,
                mixed: None,
                observed_lag: None,
                hidden_markov: None,
                aggregate: None,
            }))
        }
    };
    match &residual {
        ResidualError::Custom(c) => {
            if c.parameter_values.iter().any(|v| !v.is_finite()) {
                return Err(MantraError::Validation(
                    "custom likelihood parameters must be finite".into(),
                ));
            }
        }
        _ => {
            let scales = match &residual {
                ResidualError::Additive { sigma_add } => vec![*sigma_add],
                ResidualError::Proportional { sigma_prop } => vec![*sigma_prop],
                ResidualError::Combined {
                    sigma_add,
                    sigma_prop,
                } => vec![*sigma_add, *sigma_prop],
                ResidualError::Power { sigma_prop, .. } => vec![*sigma_prop],
                ResidualError::CombinedSd {
                    sigma_add,
                    sigma_prop,
                } => vec![*sigma_add, *sigma_prop],
                ResidualError::LogNormal { sigma_log } => vec![*sigma_log],
                ResidualError::Custom(_) => unreachable!(),
            };
            if scales.iter().any(|v| !v.is_finite() || *v < 0.0) || scales.iter().all(|v| *v == 0.0)
            {
                return Err(MantraError::Validation(
                    "residual-error scales must be finite and positive in combination".into(),
                ));
            }
            if let ResidualError::Power { power, .. } = &residual {
                if !power.is_finite() {
                    return Err(MantraError::Validation(
                        "power_normal's power exponent must be finite".into(),
                    ));
                }
            }
        }
    }
    Ok(residual)
}

pub fn cholesky(matrix: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = matrix.len();
    if n == 0 || matrix.iter().any(|row| row.len() != n) {
        return Err(MantraError::Validation(
            "matrix must be non-empty and square".into(),
        ));
    }
    let mut lower = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let correction: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
            if i == j {
                let pivot = matrix[i][i] - correction;
                if !pivot.is_finite() || pivot <= 1e-14 {
                    return Err(MantraError::Numerical(
                        "matrix is not numerically positive definite".into(),
                    ));
                }
                lower[i][j] = pivot.sqrt();
            } else {
                lower[i][j] = (matrix[i][j] - correction) / lower[j][j];
            }
        }
    }
    Ok(lower)
}

/// Cholesky factorization with a Gershgorin-floor damping fallback (issue #143, generalizing
/// #150/#154's `damped_newton_direction` pattern in `mantra-engine` to any curvature matrix that
/// is mathematically guaranteed positive definite but can lose that property to floating-point
/// error, not just an eta-hat Newton step). Tries `cholesky(matrix + *damping * I)` with the
/// caller-supplied `damping` first — computing a Gershgorin bound unconditionally on every call
/// is "notoriously pessimistic for dense, non-diagonally-dominant curvature" (#154) — and only on
/// failure raises `damping` to the smallest Gershgorin-derived floor that could restore positive-
/// definiteness, retrying with geometric x10 backoff up to 16 attempts. `damping` is caller-owned:
/// pass `&mut 0.0` for a one-shot call with no persistent state, or a persistent field for an
/// iterative search. Leaves `*damping` at whatever value succeeded.
pub fn cholesky_with_damping_floor(
    matrix: &[Vec<f64>],
    damping: &mut f64,
) -> Result<Vec<Vec<f64>>> {
    let mut lower = {
        let mut regularized = matrix.to_vec();
        for (i, row) in regularized.iter_mut().enumerate() {
            row[i] += *damping;
        }
        cholesky(&regularized).ok()
    };
    if lower.is_none() {
        let lower_bound = matrix
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row[i]
                    - row
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != i)
                        .map(|(_, value)| value.abs())
                        .sum::<f64>()
            })
            .fold(f64::INFINITY, f64::min);
        let floor = (-lower_bound).max(0.0) + 1e-8;
        if *damping < floor {
            *damping = floor;
        }
        for _ in 0..16 {
            let mut regularized = matrix.to_vec();
            for (i, row) in regularized.iter_mut().enumerate() {
                row[i] += *damping;
            }
            if let Ok(candidate) = cholesky(&regularized) {
                lower = Some(candidate);
                break;
            }
            *damping = (*damping * 10.0).max(1e-8);
        }
    }
    lower.ok_or_else(|| {
        MantraError::Numerical("matrix is not positive definite after damping".into())
    })
}

/// `allow_zero_variance` is `true` only for the subject-level (Omega) block: the deterministic
/// boundary case (issue #199) has engine support (`mantra_engine::held_zero_eta`) only there.
/// Occasion-level (Pi) blocks pass `false` and keep the strict pre-#199 positive-definite
/// requirement — declaring a zero-variance kappa would compile but has no execution support
/// (`occasion_execution`'s own Cholesky/inversion machinery is untouched by this issue), which
/// would surface as a confusing crash far from the declaration rather than a clear rejection here.
fn validate_covariance(
    matrix: &[Vec<f64>],
    dimension: usize,
    allow_zero_variance: bool,
) -> Result<()> {
    if matrix.len() != dimension || matrix.iter().any(|row| row.len() != dimension) {
        return Err(MantraError::Validation(format!(
            "covariance must be a {dimension}x{dimension} matrix"
        )));
    }
    for (i, row) in matrix.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            if !value.is_finite() || (*value - matrix[j][i]).abs() > 1e-12 {
                return Err(MantraError::Validation(
                    "covariance must be finite and symmetric".into(),
                ));
            }
        }
    }
    if !allow_zero_variance {
        return cholesky(matrix).map(|_| ());
    }
    // A diagonal entry declared exactly zero is a valid boundary case (issue #199): that
    // dimension is deterministic, not merely "small variance," and needs no Cholesky coordinate
    // at all — `ExecutableModelPlan::omega_free_indices` excludes it automatically from here on,
    // independent of any held-parameter request. By Cauchy-Schwarz, a valid covariance matrix's
    // zero-variance row/column must be entirely zero; anything else is an ill-posed declaration,
    // rejected explicitly rather than silently coerced. The remaining (nonzero-diagonal)
    // principal submatrix must still be genuinely positive definite.
    let zero: Vec<usize> = (0..dimension).filter(|&i| matrix[i][i] == 0.0).collect();
    for &i in &zero {
        if matrix[i].iter().any(|&value| value != 0.0) {
            return Err(MantraError::Validation(format!(
                "covariance row/column {i} declares exactly zero variance but a nonzero \
                 covariance with another effect — a zero-variance dimension must have exactly \
                 zero covariance with everything else"
            )));
        }
    }
    if zero.len() == dimension {
        return Ok(());
    }
    let free: Vec<usize> = (0..dimension).filter(|i| !zero.contains(i)).collect();
    let reduced: Vec<Vec<f64>> = free
        .iter()
        .map(|&i| free.iter().map(|&j| matrix[i][j]).collect())
        .collect();
    cholesky(&reduced).map(|_| ())
}

/// Resolves `random_effect_transforms` declarations against a compiled plan's `eta_ids` for
/// presentational reporting only (issue #110) — see `CompiledRandomEffectTransform`'s doc
/// comment for why no evaluator consults this. `desugar_random_effect_transforms` already
/// validated every declaration's effect against the subject-level block `eta_ids` comes from or
/// the occasion block `kappa_ids` comes from (issue #191), so the position lookup here cannot
/// fail in practice; it returns `Result` rather than panicking only to stay consistent with the
/// rest of this module's error-handling convention.
fn resolve_random_effect_transform_reporting(
    model: &ScientificModel,
    eta_ids: &[SemanticId],
    kappa_ids: &[SemanticId],
) -> Result<Vec<CompiledRandomEffectTransform>> {
    model
        .random_effect_transforms
        .iter()
        .map(|declaration| {
            let (level, effect_index) =
                match eta_ids.iter().position(|id| *id == declaration.effect) {
                    Some(index) => (RandomEffectTransformLevel::Subject, index),
                    None => {
                        let index = kappa_ids
                            .iter()
                            .position(|id| *id == declaration.effect)
                            .ok_or_else(|| {
                                MantraError::Validation(format!(
                                "random-effect transform declaration {} references effect {} not \
found in the compiled plan's eta_ids or kappa_ids",
                                declaration.id.0, declaration.effect.0
                            ))
                            })?;
                        (RandomEffectTransformLevel::Occasion, index)
                    }
                };
            Ok(CompiledRandomEffectTransform {
                id: declaration.id.clone(),
                effect: declaration.effect.clone(),
                level,
                effect_index,
                transform: declaration.transform.clone(),
            })
        })
        .collect()
}

/// Validates and compiles `ScientificModel.iov_lumped` declarations into index-space
/// `CompiledIovLumped` entries (issue #183). `block` is the single subject-level
/// `RandomEffectBlock` `compile()` already resolved; `definitions` is the individual-parameter
/// id -> expression map built just before this is called. Each declared id is registered in
/// `identifiers` for the model-wide uniqueness check every other compiled construct participates
/// in.
fn resolve_iov_lumped(
    declarations: &[IovLumpedDeclaration],
    block: &RandomEffectBlock,
    definitions: &BTreeMap<SemanticId, &Expression>,
    identifiers: &mut BTreeSet<SemanticId>,
) -> Result<Vec<CompiledIovLumped>> {
    let index_of: BTreeMap<&SemanticId, usize> = block
        .effects
        .iter()
        .enumerate()
        .map(|(index, id)| (id, index))
        .collect();
    let mut claimed: BTreeSet<SemanticId> = BTreeSet::new();
    let mut compiled = Vec::new();
    for declaration in declarations {
        require_unique(identifiers, &declaration.id, "iov lumped declaration")?;
        if !definitions.contains_key(&declaration.parameter) {
            return Err(MantraError::Validation(format!(
                "iov_lumped declaration {} references unresolved individual parameter {}",
                declaration.id.0, declaration.parameter.0
            )));
        }
        declaration.rule.validate()?;
        if declaration.max_groups == 0 {
            return Err(MantraError::Validation(format!(
                "iov_lumped declaration {} max_groups must be at least 1",
                declaration.id.0
            )));
        }
        if declaration.group_etas.len() != declaration.max_groups {
            return Err(MantraError::Validation(format!(
                "iov_lumped declaration {} declares max_groups={} but lists {} group_etas",
                declaration.id.0,
                declaration.max_groups,
                declaration.group_etas.len()
            )));
        }
        let mut seen = BTreeSet::new();
        let mut eta_indices = Vec::with_capacity(declaration.group_etas.len());
        for id in &declaration.group_etas {
            if !seen.insert(id.clone()) {
                return Err(MantraError::Validation(format!(
                    "iov_lumped declaration {} repeats group eta {}",
                    declaration.id.0, id.0
                )));
            }
            let index = index_of.get(id).copied().ok_or_else(|| {
                MantraError::Validation(format!(
                    "iov_lumped declaration {} group eta {} is not one of the subject-level \
random-effect block's own effects",
                    declaration.id.0, id.0
                ))
            })?;
            eta_indices.push(index);
        }
        if !claimed.is_disjoint(&seen) {
            return Err(MantraError::Validation(format!(
                "iov_lumped declaration {} claims an eta already tagged by another iov_lumped \
declaration — each eta plays at most one IOV role",
                declaration.id.0
            )));
        }
        claimed.extend(seen.iter().cloned());
        // If declared, cross-check consistency with `same`: the first occasion group's eta must
        // not itself be a replica target, and if it is a `same` source, every other declared
        // group must be tied to it as a replica (catches "declared a lumped role but forgot to
        // tie the variance" at authoring time; independent per-group variances remain legal when
        // the first group's eta is not a `same` source at all).
        let first = &declaration.group_etas[0];
        let is_replica_target = block
            .same
            .iter()
            .any(|group| group.replicas.iter().any(|replica| replica.contains(first)));
        if is_replica_target {
            return Err(MantraError::Validation(format!(
                "iov_lumped declaration {}'s first occasion group's eta {} must be a `same` \
source (or untied), not a `same` replica",
                declaration.id.0, first.0
            )));
        }
        if let Some(group) = block.same.iter().find(|group| group.source.contains(first)) {
            for extra in &declaration.group_etas[1..] {
                let tied = group.replicas.iter().any(|replica| replica.contains(extra));
                if !tied {
                    return Err(MantraError::Validation(format!(
                        "iov_lumped declaration {}'s occasion group eta {} is not tied via `same` \
to group eta {}, which is a `same` source — either tie every group eta via `same` or none",
                        declaration.id.0, extra.0, first.0
                    )));
                }
            }
        }
        compiled.push(CompiledIovLumped {
            id: declaration.id.clone(),
            parameter: declaration.parameter.clone(),
            rule: declaration.rule.clone(),
            max_groups: declaration.max_groups,
            eta_indices,
        });
    }
    // Execution (`mantra_engine::iov_lumped`) resolves one occasion schedule from
    // `iov_lumped[0]`'s own rule and reuses it for every declaration's masking, rather than
    // reconciling several independently-boundaried schedules — a spike-scoped simplification
    // (issue #183), not a fundamental limit. Reject the case it doesn't handle instead of
    // silently misapplying one declaration's boundaries to another's etas.
    if let Some(first) = compiled.first() {
        if compiled.iter().any(|decl| decl.rule != first.rule) {
            return Err(MantraError::Unsupported(
                "every iov_lumped declaration on a model must share one identical occasion rule \
(issue #183 research spike does not yet reconcile independently-boundaried schedules)"
                    .into(),
            ));
        }
    }
    Ok(compiled)
}

/// Validates and compiles a `RandomEffectBlock`'s `same` declarations into index-space
/// `CompiledCovarianceReplica` entries (issues #98/#186). Called after `validate_covariance` has
/// already confirmed `block.covariance` is a well-formed, symmetric, positive-definite matrix.
fn resolve_covariance_replication(
    block: &RandomEffectBlock,
) -> Result<Vec<CompiledCovarianceReplica>> {
    let index_of: BTreeMap<&SemanticId, usize> = block
        .effects
        .iter()
        .enumerate()
        .map(|(index, id)| (id, index))
        .collect();
    let resolve = |ids: &[SemanticId], what: &str| -> Result<Vec<usize>> {
        ids.iter()
            .map(|id| {
                index_of.get(id).copied().ok_or_else(|| {
                    MantraError::Validation(format!(
                        "same {what} {} is not one of this random-effect block's own effects",
                        id.0
                    ))
                })
            })
            .collect()
    };
    let mut claimed: BTreeSet<SemanticId> = BTreeSet::new();
    let mut compiled = Vec::new();
    for group in &block.same {
        if group.source.is_empty() {
            return Err(MantraError::Validation(
                "same source sub-block cannot be empty".into(),
            ));
        }
        let mut source_seen = BTreeSet::new();
        for id in &group.source {
            if !source_seen.insert(id.clone()) {
                return Err(MantraError::Validation(format!(
                    "same source sub-block repeats effect {}",
                    id.0
                )));
            }
        }
        if !claimed.is_disjoint(&source_seen) {
            return Err(MantraError::Validation(
                "same source/replica sub-blocks must be pairwise disjoint across all groups in a block".into(),
            ));
        }
        claimed.extend(source_seen.iter().cloned());
        let source_indices = resolve(&group.source, "source")?;
        if group.replicas.is_empty() {
            return Err(MantraError::Validation(
                "same group must declare at least one replica".into(),
            ));
        }
        for replica in &group.replicas {
            if replica.len() != group.source.len() {
                return Err(MantraError::Validation(format!(
                    "same replica sub-block has {} effects but source has {}",
                    replica.len(),
                    group.source.len()
                )));
            }
            let mut replica_seen = BTreeSet::new();
            for id in replica {
                if !replica_seen.insert(id.clone()) {
                    return Err(MantraError::Validation(format!(
                        "same replica sub-block repeats effect {}",
                        id.0
                    )));
                }
            }
            if !claimed.is_disjoint(&replica_seen) {
                return Err(MantraError::Validation(
                    "same source/replica sub-blocks must be pairwise disjoint across all groups in a block".into(),
                ));
            }
            claimed.extend(replica_seen.iter().cloned());
            let replica_indices = resolve(replica, "replica")?;
            for (oi, &ri) in replica_indices.iter().enumerate() {
                for (oj, &rj) in replica_indices.iter().enumerate() {
                    let si = source_indices[oi];
                    let sj = source_indices[oj];
                    if (block.covariance[ri][rj] - block.covariance[si][sj]).abs() > 1e-12 {
                        return Err(MantraError::Validation(format!(
                            "same replica effect {} does not match source's declared covariance value",
                            replica[oi].0
                        )));
                    }
                }
                for (x, _) in block.effects.iter().enumerate() {
                    if replica_indices.contains(&x) {
                        continue;
                    }
                    if block.covariance[ri][x].abs() > 1e-12
                        || block.covariance[x][ri].abs() > 1e-12
                    {
                        return Err(MantraError::Validation(format!(
                            "same replica effect {} must have exactly zero covariance with every effect outside its own replica sub-block",
                            replica[oi].0
                        )));
                    }
                }
            }
            compiled.push(CompiledCovarianceReplica {
                source_indices: source_indices.clone(),
                replica_indices,
            });
        }
    }
    Ok(compiled)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DataBindingProfile {
    pub id: SemanticId,
    pub subject: String,
    pub time: String,
    pub event: String,
    pub amount: String,
    pub observation: String,
    #[serde(default)]
    pub mappings: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnalysisRequest {
    pub task: String,
    pub objective: Option<String>,
    pub information_kind: Option<String>,
}

/// Which curvature (and step mechanism) the per-subject conditional-mode (EBE) search uses.
/// `DampedNewton` (the original, still-default behavior) uses the full exact observed Hessian of
/// the subject's own conditional objective (second-order forward-mode AD, no finite
/// differencing) and a Cholesky-damped Newton direction with backtracking line search.
/// `FisherScoring` uses the expected (Fisher) information instead — a Gauss-Newton
/// Jacobian-outer-product term for the observation model plus the exact `Omega^-1` prior
/// curvature — matching the rigor already applied to the fixed-effect natural-gradient block,
/// paired with the same damped-Newton/backtracking step mechanism as `DampedNewton`.
/// `TrustRegion` keeps `DampedNewton`'s exact observed Hessian but replaces the step mechanism
/// with plain (non-Riemannian) Steihaug-Toint truncated CG on a trust-region subproblem — the
/// same algorithm family as the population-level `OptimizerKind::Rtr`, specialized to the flat,
/// single-chart per-subject eta coordinate (no metric/retraction machinery needed there, since
/// there is no heterogeneous-chart problem to correct for at this scale); it handles indefinite
/// curvature natively via the negative-curvature boundary rule instead of Cholesky damping. Every
/// mode searches for the same conditional mode of the same objective; only the path taken
/// differs, and the post-convergence Laplace log-determinant is always computed from the true
/// exact observed Hessian regardless of mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum EtaOptimizerMode {
    #[default]
    DampedNewton,
    FisherScoring,
    TrustRegion,
}

/// Selects the exact algorithm used when only the population `LaplaceContinuous` gradient is
/// required. Both variants differentiate the same objective and retain the conditional mode's
/// dependence on population parameters. `ImplicitAdjoint` uses the mode equation's adjoint
/// linear solve and does not form `d(eta_hat)/d(theta)` or the population Hessian.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum LaplaceGradientBackend {
    #[default]
    FullImplicitClosure,
    ImplicitAdjoint,
}

/// Selects whether the conditional-mode search's warm-start seed is refined by the IFT
/// predictor-corrector spike (issue #138): a first-order Taylor prediction
/// `eta_hat_accepted + d(eta_hat)/d(theta) * delta_theta` from the last accepted point, used only
/// to *propose* a starting point for the existing exact damped-Newton corrector — the corrector's
/// own stationarity/curvature checks remain the sole authority over convergence, and a non-finite
/// or otherwise unusable prediction always falls back to the plain last-accepted-`eta_hat` seed
/// (or cold start), never to a hard failure. `#[default]` is `Off`: this is an opt-in research
/// spike, not a default-on behavior change, per the issue's own decision-gate framing. Requires
/// `LaplaceGradientBackend::FullImplicitClosure` — `ImplicitAdjoint` deliberately never forms
/// `d(eta_hat)/d(theta)` (that is the entire point of the adjoint trick), so combining it with a
/// non-`Off` predictor mode is rejected rather than silently no-op'd.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum EtaPredictorMode {
    /// No predictor: every conditional-mode search is seeded from the plain last-accepted
    /// `eta_hat` (issue #118), exactly as before this spike.
    #[default]
    Off,
    /// Predict the seed for the next outer iteration's accepted candidate from the last accepted
    /// point's mode sensitivity, but reseed rejected line-search trials from the plain
    /// last-accepted `eta_hat` as before.
    AcceptedStep,
    /// `AcceptedStep`, plus also predict each line-search trial's seed from the same accepted
    /// base and that trial's own `delta_theta` (`alpha * direction`), instead of reseeding every
    /// trial from the same stale last-accepted `eta_hat` regardless of how far it moved.
    AcceptedStepAndLineSearch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UnidentifiableEtaPolicy {
    /// Optimize all random effects unconditionally without identifiability screening.
    #[default]
    Ignore,
    /// Identifies random effect directions with data sensitivity below threshold and projects
    /// them onto the conditional prior mean E[eta_U | eta_A] = Omega_UA * Omega_AA^-1 * eta_A.
    ShrinkToPriorMean,
    /// Strictly fails evaluation if any random effect has data sensitivity below threshold.
    StrictError,
}

/// Which occasion-level latent treatment a pure forward evaluation (e.g. `mantra diagnostics`)
/// uses for a model with an occasion-level random-effect block (issue #52 Stage 4). A named
/// preset, not the raw policy struct: `mantra_engine::composed_latent_treatment`'s own module doc
/// states its policy has no default by design ("the constructor names one policy, it does not
/// impose it"), which would conflict with `RuntimePolicy: Default`. This field is consulted only
/// by forward-evaluation paths — `mantra fit-occasion`'s fitter is fixed to `JointLaplace`
/// regardless of this setting, since its gradient/Hessian closure is mathematically defined only
/// under that exact treatment (the composed policy's screening/carry-over switches make the
/// population objective piecewise in theta, non-differentiable at switch boundaries).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OccasionLatentTreatmentMode {
    /// `mantra_engine::composed_latent_treatment::ComposedLatentTreatmentPolicy::production()` —
    /// Decision Gate 1's chosen defaults (issue #52 Stage 2).
    #[default]
    Production,
    /// Full-width `joint_laplace`: every kappa coordinate searched, no screening, no structural
    /// marginalization, no block-elimination carrier. Exact but expensive at cohort scale
    /// (`validation/iov/README.md`) — a reference/debugging treatment, not the production default.
    JointLaplace,
}

/// Selects the diffsol (or, for `Rodas4`/`Rodas4Jet`, MANTRA-native) time-stepping method used
/// for one `generic_ode` derivative order (issue #137 research spike). `Bdf` is the default and
/// the most thoroughly exercised variant; `Rodas4Jet` (issue #145) is a production-supported
/// opt-in — validated (correctness cross-checks against `bdf`/`rodas4`, an independent
/// closed-form oracle, tolerance convergence, bitwise thread-count determinism) and measurably
/// faster than the existing `Rodas4` on wide-augmented-carrier fixtures, but still not the
/// default: `bdf` remains the conservative, universally-applicable choice.
/// `Tsit45`/`Esdirk34`/`Rodas4` remain experimental research-policy choices for comparing
/// stiffness/derivative-order behavior against `bdf`. This is deliberately distinct from
/// `EtaOptimizerMode`: that selects the outer conditional-mode search algorithm, this selects the
/// inner ODE time-stepper diffsol (or the MANTRA-native steppers) run to evaluate the model
/// itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum GenericOdeSolverMethod {
    #[default]
    Bdf,
    Tsit45,
    Esdirk34,
    Rodas4,
    /// Issue #145: the same Rodas4 tableau as `Rodas4`, but propagated through a
    /// physical-ODE-state-width jet-valued state (`ForwardValue`/`SecondOrderDual`/
    /// `HigherOrderDual`) instead of a widened scalar sensitivity system — the Jacobian needed is
    /// `n_phys x n_phys`, independent of joint (fixed-effect + eta) dimension, avoiding the
    /// widened system's documented Jacobian-cost blowup at high dimension (issue #137). At
    /// `second_order`, the stage-matrix linear solve automatically dispatches to whichever of two
    /// validated formulations is faster for the physical dimension at hand — a direct jet-valued
    /// LU below a measured crossover, primal-factorization reuse above it (see
    /// `mantra_engine::rodas4_jet`/`rodas4_jet_primal`'s own module docs) — with no user-visible
    /// effect beyond wall time. Implemented at `first_order`/`second_order`/`higher_order` — not
    /// `value_only`, a permanent scope boundary: there is no dual/jet content to propagate at
    /// that order. Full decision-gate evidence: `validation/rodas4_jet_comparison/README.md`.
    Rodas4Jet,
}

/// Per-derivative-order `generic_ode` solver selection (issue #137). A single scalar is
/// insufficient because the physical ODE and its forward-over-forward augmented derivative
/// systems need not share the same stiffness characteristics — e.g. a non-stiff physical model's
/// second-order augmented system can still be effectively stiff. Field names mirror
/// `mantra_engine::telemetry::SolveOrder`'s four variants (`Value`/`First`/`Second`/`Higher`) so
/// the mapping from policy to call site is unambiguous. Every field defaults to `Bdf`, so this
/// policy is inert (byte-identical to pre-#137 behavior) unless explicitly overridden — solver
/// choice starts as an explicit research policy, never an automatic default, per the issue's own
/// decision-gate framing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GenericOdeSolverPolicy {
    #[serde(default)]
    pub value_only: GenericOdeSolverMethod,
    #[serde(default)]
    pub first_order: GenericOdeSolverMethod,
    #[serde(default)]
    pub second_order: GenericOdeSolverMethod,
    #[serde(default)]
    pub higher_order: GenericOdeSolverMethod,
}

pub fn default_identifiability_threshold() -> f64 {
    0.01
}

pub fn default_retry_captured_subjects() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RuntimePolicy {
    pub deterministic: bool,
    pub eta_tolerance: f64,
    pub eta_max_iterations: usize,
    #[serde(default)]
    pub eta_optimizer: EtaOptimizerMode,
    #[serde(default)]
    pub laplace_gradient_backend: LaplaceGradientBackend,
    #[serde(default)]
    pub eta_predictor: EtaPredictorMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_threads: Option<usize>,
    #[serde(default)]
    pub capture_subject_failures: bool,
    #[serde(default = "default_retry_captured_subjects")]
    pub retry_captured_subjects: bool,
    #[serde(default)]
    pub unidentifiable_eta_policy: UnidentifiableEtaPolicy,
    #[serde(default = "default_identifiability_threshold")]
    pub identifiability_threshold: f64,
    #[serde(default)]
    pub generic_ode_solver: GenericOdeSolverPolicy,
    /// Which latent treatment a pure forward evaluation uses for an occasion-block model (issue
    /// #52 Stage 4). See [`OccasionLatentTreatmentMode`]'s own doc comment for why this does not
    /// apply to `mantra fit-occasion`.
    #[serde(default)]
    pub occasion_latent_treatment: OccasionLatentTreatmentMode,
}

impl Default for RuntimePolicy {
    fn default() -> Self {
        Self {
            deterministic: true,
            eta_tolerance: 1e-5,
            // 50 was too tight for multi-dimensional eta blocks under realistic (non-eta=0)
            // fixed effects and Omega: the damped-Newton conditional-mode search reaches an
            // essentially converged eta well before this in practice, but its terminal
            // gradient-norm creep can take well over 50 iterations to formally clear the
            // 1e-5 tolerance even though the eta and objective have already stopped moving
            // at floating-point precision (observed while validating population fits that
            // jointly estimate Omega and the residual scales, not just the fixed effects).
            eta_max_iterations: 200,
            eta_optimizer: EtaOptimizerMode::DampedNewton,
            laplace_gradient_backend: LaplaceGradientBackend::FullImplicitClosure,
            eta_predictor: EtaPredictorMode::default(),
            num_threads: None,
            capture_subject_failures: false,
            retry_captured_subjects: default_retry_captured_subjects(),
            unidentifiable_eta_policy: UnidentifiableEtaPolicy::default(),
            identifiability_threshold: default_identifiability_threshold(),
            generic_ode_solver: GenericOdeSolverPolicy::default(),
            occasion_latent_treatment: OccasionLatentTreatmentMode::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelPackage {
    pub schema_version: String,
    pub scientific_model: ScientificModel,
    #[serde(default)]
    pub data_bindings: Vec<DataBindingProfile>,
    #[serde(default)]
    pub capability_requirements: Vec<String>,
    #[serde(default)]
    pub extensions: BTreeMap<String, serde_json::Value>,
}

impl ModelPackage {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != MODEL_PACKAGE_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported schema version {}",
                self.schema_version
            )));
        }
        if !self.data_bindings.is_empty() {
            return Err(MantraError::Unsupported(
                "inline model-package data_bindings are deprecated and non-executable; use a standalone mantra.data-binding/v1alpha2 artifact with `mantra bind-data`"
                    .into(),
            ));
        }
        self.scientific_model.validate()
    }
    pub fn compile(&self) -> Result<ExecutableModelPlan> {
        self.validate()?;
        self.scientific_model.compile()
    }
    pub fn semantic_hash(&self) -> Result<String> {
        self.validate()?;
        let bytes = serde_json_canonicalizer::to_vec(&self.scientific_model)
            .map_err(|e| MantraError::Serialization(e.to_string()))?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }
    pub fn package_hash(&self) -> Result<String> {
        self.validate()?;
        let bytes = serde_json_canonicalizer::to_vec(self)
            .map_err(|e| MantraError::Serialization(e.to_string()))?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelMigration {
    pub from_schema: String,
    pub to_schema: String,
    pub records_dropped: usize,
    pub semantic_changes: Vec<String>,
    pub applied_steps: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelLoadResult {
    pub package: ModelPackage,
    pub migration: Option<ModelMigration>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyModelPackage {
    schema_version: String,
    scientific_model: LegacyScientificModel,
    #[serde(default)]
    data_bindings: Vec<DataBindingProfile>,
    #[serde(default)]
    capability_requirements: Vec<String>,
    #[serde(default)]
    extensions: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyScientificModel {
    id: SemanticId,
    route: AdministrationRoute,
    parameters: LegacyPopulationParameters,
    amount_unit: Unit,
    time_unit: Unit,
    concentration_unit: Unit,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyPopulationParameters {
    cl: f64,
    v: f64,
    ka: Option<f64>,
    omega: Vec<Vec<f64>>,
    residual: LegacyResidualError,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum LegacyResidualError {
    Additive { sigma_add: f64 },
    Proportional { sigma_prop: f64 },
    Combined { sigma_add: f64, sigma_prop: f64 },
    LogNormal { sigma_log: f64 },
}

pub fn load_model_package(bytes: &[u8]) -> Result<ModelLoadResult> {
    let value: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| MantraError::Serialization(e.to_string()))?;
    let version = value
        .get("schema_version")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| MantraError::Validation("model package lacks schema_version".into()))?;
    match version {
        MODEL_PACKAGE_SCHEMA => {
            let package: ModelPackage = serde_json::from_value(value)
                .map_err(|e| MantraError::Serialization(e.to_string()))?;
            package.validate()?;
            Ok(ModelLoadResult {
                package,
                migration: None,
            })
        }
        V1ALPHA4_MODEL_PACKAGE_SCHEMA | PREVIOUS_MODEL_PACKAGE_SCHEMA => {
            let from_schema = version.to_owned();
            let mut migrated = value;
            migrated["schema_version"] = serde_json::Value::String(MODEL_PACKAGE_SCHEMA.into());
            let package: ModelPackage = serde_json::from_value(migrated)
                .map_err(|e| MantraError::Serialization(e.to_string()))?;
            if package
                .scientific_model
                .random_effects
                .iter()
                .any(|block| !block.level.is_subject())
            {
                return Err(MantraError::Validation(format!(
                    "{from_schema} packages cannot declare occasion-level random-effect blocks"
                )));
            }
            if package
                .scientific_model
                .components
                .iter()
                .any(|component| !component.initial_state().is_empty())
            {
                return Err(MantraError::Validation(format!(
                    "{from_schema} packages cannot declare component initial_state (issue #105)"
                )));
            }
            package.validate()?;
            Ok(ModelLoadResult {
                package,
                migration: Some(ModelMigration {
                    from_schema,
                    to_schema: MODEL_PACKAGE_SCHEMA.into(),
                    records_dropped: 0,
                    semantic_changes: Vec::new(),
                    applied_steps: vec!["upgrade_document_version".into()],
                }),
            })
        }
        LEGACY_MODEL_PACKAGE_SCHEMA => {
            let legacy: LegacyModelPackage = serde_json::from_value(value)
                .map_err(|e| MantraError::Serialization(e.to_string()))?;
            let package = migrate_legacy(legacy)?;
            Ok(ModelLoadResult {
                package,
                migration: Some(ModelMigration {
                    from_schema: LEGACY_MODEL_PACKAGE_SCHEMA.into(),
                    to_schema: MODEL_PACKAGE_SCHEMA.into(),
                    records_dropped: 0,
                    semantic_changes: Vec::new(),
                    applied_steps: vec![
                        "expand_v1alpha1_scientific_model".into(),
                        "upgrade_document_version".into(),
                    ],
                }),
            })
        }
        other => Err(MantraError::Validation(format!(
            "unsupported model-package schema {other}"
        ))),
    }
}

fn fixed(id: &str) -> Expression {
    Expression::Fixed {
        id: SemanticId(id.into()),
    }
}
fn random(id: &str) -> Expression {
    Expression::RandomEffect {
        id: SemanticId(id.into()),
    }
}
fn lognormal_individual(fixed_id: &str, eta_id: &str) -> Expression {
    Expression::Multiply {
        args: vec![
            fixed(fixed_id),
            Expression::Exp {
                arg: Box::new(random(eta_id)),
            },
        ],
    }
}

fn migrate_legacy(legacy: LegacyModelPackage) -> Result<ModelPackage> {
    if legacy.schema_version != LEGACY_MODEL_PACKAGE_SCHEMA {
        return Err(MantraError::Validation("legacy schema mismatch".into()));
    }
    let LegacyScientificModel {
        id,
        route,
        parameters,
        amount_unit,
        time_unit,
        concentration_unit,
    } = legacy.scientific_model;
    let volume_symbol = concentration_unit
        .symbol
        .strip_prefix(&format!("{}/", amount_unit.symbol))
        .unwrap_or(concentration_unit.symbol.as_str());
    let volume_unit = Unit::new(volume_symbol)?;
    let clearance_unit = Unit::new(format!("{}/{}", volume_unit.symbol, time_unit.symbol))?;
    let mut population_parameters = vec![
        PopulationParameter {
            id: SemanticId("CL".into()),
            value: parameters.cl,
            unit: clearance_unit.clone(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        },
        PopulationParameter {
            id: SemanticId("V".into()),
            value: parameters.v,
            unit: volume_unit,
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        },
    ];
    let mut individuals = vec![
        IndividualParameter {
            id: SemanticId("CL_i".into()),
            unit: clearance_unit,
            expression: lognormal_individual("CL", "ETA_CL"),
        },
        IndividualParameter {
            id: SemanticId("V_i".into()),
            unit: population_parameters[1].unit.clone(),
            expression: lognormal_individual("V", "ETA_V"),
        },
    ];
    let mut eta_ids = vec![SemanticId("ETA_CL".into()), SemanticId("ETA_V".into())];
    let absorption_rate = if let Some(ka) = parameters.ka {
        population_parameters.push(PopulationParameter {
            id: SemanticId("Ka".into()),
            value: ka,
            unit: Unit::new(format!("1/{}", time_unit.symbol))?,
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        });
        individuals.push(IndividualParameter {
            id: SemanticId("Ka_i".into()),
            unit: population_parameters.last().expect("Ka").unit.clone(),
            expression: lognormal_individual("Ka", "ETA_KA"),
        });
        eta_ids.push(SemanticId("ETA_KA".into()));
        Some(SemanticId("Ka_i".into()))
    } else {
        None
    };
    let likelihood = match parameters.residual {
        LegacyResidualError::Additive { sigma_add } => {
            population_parameters.push(residual_parameter(
                "SIGMA_ADD",
                sigma_add,
                concentration_unit.clone(),
            ));
            ObservationLikelihood::AdditiveNormal {
                sigma_add: SemanticId("SIGMA_ADD".into()),
            }
        }
        LegacyResidualError::Proportional { sigma_prop } => {
            population_parameters.push(residual_parameter(
                "SIGMA_PROP",
                sigma_prop,
                Unit::new("1")?,
            ));
            ObservationLikelihood::ProportionalNormal {
                sigma_prop: SemanticId("SIGMA_PROP".into()),
            }
        }
        LegacyResidualError::Combined {
            sigma_add,
            sigma_prop,
        } => {
            population_parameters.push(residual_parameter(
                "SIGMA_ADD",
                sigma_add,
                concentration_unit,
            ));
            population_parameters.push(residual_parameter(
                "SIGMA_PROP",
                sigma_prop,
                Unit::new("1")?,
            ));
            ObservationLikelihood::CombinedNormal {
                sigma_add: SemanticId("SIGMA_ADD".into()),
                sigma_prop: SemanticId("SIGMA_PROP".into()),
            }
        }
        LegacyResidualError::LogNormal { sigma_log } => {
            population_parameters.push(residual_parameter("SIGMA_LOG", sigma_log, Unit::new("1")?));
            ObservationLikelihood::LogNormal {
                sigma_log: SemanticId("SIGMA_LOG".into()),
            }
        }
    };
    let package = ModelPackage {
        schema_version: MODEL_PACKAGE_SCHEMA.into(),
        scientific_model: ScientificModel {
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            dose_values: None,
            id,
            parameters: population_parameters,
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("IIV".into()),
                effects: eta_ids,
                covariance: parameters.omega,
                same: Vec::new(),
            }],
            individual_parameters: individuals,
            components: vec![StructuralComponent::OneCompartmentLinear {
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                administration: route,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate,
            }],
            endpoints: vec![Endpoint {
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood,
            }],
        },
        data_bindings: legacy.data_bindings,
        capability_requirements: legacy.capability_requirements,
        extensions: legacy.extensions,
    };
    package.validate()?;
    Ok(package)
}

fn residual_parameter(id: &str, value: f64, unit: Unit) -> PopulationParameter {
    PopulationParameter {
        id: SemanticId(id.into()),
        value,
        unit,
        domain: ParameterDomain::Nonnegative,
        role: ParameterRole::Residual,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legacy_fixture() -> &'static [u8] {
        include_bytes!("../../../fixtures/one_compartment_oral.model.v1alpha1.json")
    }

    #[test]
    fn forward_value_embed_scatters_and_zeros_elsewhere() {
        let local = ForwardValue {
            value: 3.5,
            derivatives: vec![1.0, 2.0, 3.0],
        };
        let embedded = local.embed(&[1, 3, 4], 6);
        assert_eq!(embedded.value, 3.5);
        assert_eq!(embedded.derivatives, vec![0.0, 1.0, 0.0, 2.0, 3.0, 0.0]);
    }

    #[test]
    fn second_order_dual_embed_scatters_and_zeros_elsewhere() {
        let local = SecondOrderDual {
            value: 1.0,
            gradient: vec![1.0, 2.0],
            hessian: vec![vec![4.0, 5.0], vec![5.0, 6.0]],
        };
        let embedded = local.embed(&[2, 0], 3);
        assert_eq!(embedded.gradient, vec![2.0, 0.0, 1.0]);
        assert_eq!(
            embedded.hessian,
            vec![
                vec![6.0, 0.0, 5.0],
                vec![0.0, 0.0, 0.0],
                vec![5.0, 0.0, 4.0],
            ]
        );
    }

    #[test]
    fn cholesky_with_damping_floor_leaves_damping_at_zero_for_an_already_pd_matrix() {
        let matrix = vec![vec![2.0, 0.0], vec![0.0, 2.0]];
        let mut damping = 0.0;
        let lower = cholesky_with_damping_floor(&matrix, &mut damping).unwrap();
        assert_eq!(damping, 0.0);
        assert!(cholesky(&matrix).is_ok(), "control: matrix is already PD");
        assert_eq!(lower, cholesky(&matrix).unwrap());
    }

    #[test]
    fn cholesky_with_damping_floor_tries_persistent_damping_before_gershgorin_floor() {
        // Not PD as-is (control, asserted below), but PD once the caller's own damping=5.0 is
        // added — issue #143/#154's point: the Gershgorin floor is not even computed when the
        // caller's current damping already works, so damping must come back unchanged at 5.0,
        // not raised to whatever floor the Gershgorin bound would separately compute.
        let matrix = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
        assert!(cholesky(&matrix).is_err(), "control: matrix is not PD");
        let mut damping = 5.0;
        cholesky_with_damping_floor(&matrix, &mut damping).unwrap();
        assert_eq!(
            damping, 5.0,
            "persistent damping already sufficed; should not be raised"
        );
    }

    #[test]
    fn cholesky_with_damping_floor_falls_back_to_gershgorin_floor_when_undamped_fails() {
        let matrix = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
        assert!(cholesky(&matrix).is_err(), "control: matrix is not PD");
        let mut damping = 0.0;
        let lower = cholesky_with_damping_floor(&matrix, &mut damping).unwrap();
        assert!(
            damping > 0.0,
            "fallback should have raised damping off its 0.0 starting point"
        );
        let mut regularized = matrix.clone();
        for (i, row) in regularized.iter_mut().enumerate() {
            row[i] += damping;
        }
        assert_eq!(lower, cholesky(&regularized).unwrap());
    }

    /// Local central-difference gradient/Hessian oracle, mirroring
    /// `mantra_reference::finite_difference_gradient_hessian`'s stencil exactly — duplicated
    /// (rather than depended on) because `mantra-reference` depends on `mantra-model`, so the
    /// reverse dependency isn't available even as a dev-dependency.
    fn finite_difference_gradient_hessian(
        x: &[f64],
        step: f64,
        f: &dyn Fn(&[f64]) -> f64,
    ) -> (Vec<f64>, Vec<Vec<f64>>) {
        let n = x.len();
        let center = f(x);
        let mut gradient = vec![0.0; n];
        let mut hessian = vec![vec![0.0; n]; n];
        for i in 0..n {
            let h = step * x[i].abs().max(1.0);
            let mut plus = x.to_vec();
            let mut minus = x.to_vec();
            plus[i] += h;
            minus[i] -= h;
            let fp = f(&plus);
            let fm = f(&minus);
            gradient[i] = (fp - fm) / (2.0 * h);
            hessian[i][i] = (fp - 2.0 * center + fm) / (h * h);
            for j in 0..i {
                let hj = step * x[j].abs().max(1.0);
                let mut pp = x.to_vec();
                let mut pm = x.to_vec();
                let mut mp = x.to_vec();
                let mut mm = x.to_vec();
                pp[i] += h;
                pp[j] += hj;
                pm[i] += h;
                pm[j] -= hj;
                mp[i] -= h;
                mp[j] += hj;
                mm[i] -= h;
                mm[j] -= hj;
                let value = (f(&pp) - f(&pm) - f(&mp) + f(&mm)) / (4.0 * h * hj);
                hessian[i][j] = value;
                hessian[j][i] = value;
            }
        }
        (gradient, hessian)
    }

    #[test]
    fn migrates_v1alpha1_without_semantic_loss() {
        let loaded = load_model_package(legacy_fixture()).unwrap();
        let migration = loaded.migration.unwrap();
        assert_eq!(migration.records_dropped, 0);
        assert!(migration.semantic_changes.is_empty());
        let plan = loaded.package.compile().unwrap();
        assert_eq!(
            plan.fixed_parameter_values(),
            vec![("CL".into(), 4.0), ("V".into(), 20.0), ("Ka".into(), 1.2)]
        );
        assert_eq!(plan.eta_dimension(), 3);
    }

    #[test]
    fn migrated_legacy_and_current_packages_have_the_same_semantic_hash() {
        let legacy = load_model_package(legacy_fixture()).unwrap().package;
        let current = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package;
        assert_eq!(legacy.scientific_model, current.scientific_model);
        assert_eq!(
            legacy.semantic_hash().unwrap(),
            current.semantic_hash().unwrap()
        );
    }

    #[test]
    fn previous_schema_migration_is_additive_and_semantically_stable() {
        let current_bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
        let current = load_model_package(current_bytes).unwrap().package;
        let mut previous_value: serde_json::Value = serde_json::from_slice(current_bytes).unwrap();
        previous_value["schema_version"] =
            serde_json::Value::String(PREVIOUS_MODEL_PACKAGE_SCHEMA.into());
        let loaded = load_model_package(&serde_json::to_vec(&previous_value).unwrap()).unwrap();
        let migration = loaded.migration.as_ref().unwrap();
        assert_eq!(migration.records_dropped, 0);
        assert!(migration.semantic_changes.is_empty());
        assert_eq!(migration.applied_steps, ["upgrade_document_version"]);
        assert_eq!(
            loaded.package.semantic_hash().unwrap(),
            current.semantic_hash().unwrap()
        );
    }

    #[test]
    fn v1alpha4_migration_is_a_version_rewrite_and_semantically_stable() {
        let current_bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
        let current = load_model_package(current_bytes).unwrap().package;
        let mut previous: serde_json::Value = serde_json::from_slice(current_bytes).unwrap();
        previous["schema_version"] = V1ALPHA4_MODEL_PACKAGE_SCHEMA.into();
        let loaded = load_model_package(&serde_json::to_vec(&previous).unwrap()).unwrap();
        let migration = loaded.migration.as_ref().unwrap();
        assert_eq!(migration.from_schema, V1ALPHA4_MODEL_PACKAGE_SCHEMA);
        assert_eq!(migration.applied_steps, ["upgrade_document_version"]);
        assert_eq!(loaded.package, current);
        assert_eq!(
            loaded.package.semantic_hash().unwrap(),
            current.semantic_hash().unwrap()
        );
    }

    /// Subject-level blocks omit `level`, so every checked-in IIV-only package re-serializes its
    /// random-effect blocks exactly: semantic hashes cannot move with the v1alpha5 grammar.
    #[test]
    fn subject_level_blocks_serialize_without_level_for_every_fixture() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let mut checked = 0;
        for entry in std::fs::read_dir(root).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if !name.ends_with(".model.json") || name.contains("iov") {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            let raw: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            if raw["schema_version"] != MODEL_PACKAGE_SCHEMA {
                continue;
            }
            let package = load_model_package(&bytes).unwrap().package;
            let reserialized = serde_json::to_value(&package.scientific_model).unwrap();
            assert_eq!(
                reserialized["random_effects"], raw["scientific_model"]["random_effects"],
                "{name}"
            );
            assert!(reserialized["random_effects"]
                .as_array()
                .unwrap()
                .iter()
                .all(|block| block.get("level").is_none()));
            checked += 1;
        }
        assert!(checked >= 15, "only {checked} fixtures checked");
    }

    fn iov_fixture() -> serde_json::Value {
        serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap()
    }

    fn load_value(value: &serde_json::Value) -> Result<ModelLoadResult> {
        load_model_package(&serde_json::to_vec(value).unwrap())
    }

    #[test]
    fn occasion_level_block_on_a_supported_kernel_compiles_and_populates_the_plan() {
        let loaded = load_value(&iov_fixture()).unwrap();
        let package = loaded.package;
        let block = package.scientific_model.occasion_block().unwrap().unwrap();
        assert_eq!(block.effects, [SemanticId("KAPPA_CL".into())]);
        assert!(package.semantic_hash().is_ok());
        // one_compartment_linear is a Stage 2-supported kernel: compile() now succeeds and
        // populates occasion_block, rather than the blanket rejection Stage 1 shipped.
        let plan = package.compile().unwrap();
        let occasion_block = plan.occasion_block.as_ref().unwrap();
        assert_eq!(occasion_block.kappa_ids, [SemanticId("KAPPA_CL".into())]);
        assert_eq!(occasion_block.pi, vec![vec![0.04]]);
        assert_eq!(plan.kappa_dimension(), 1);
        // The level is part of the canonical scientific model.
        let serialized = serde_json::to_value(&package.scientific_model).unwrap();
        assert_eq!(
            serialized["random_effects"][1]["level"]["occasion"]["sharing"]["mode"],
            "pooled_by_key"
        );
        let mut previous = iov_fixture();
        previous["schema_version"] = V1ALPHA4_MODEL_PACKAGE_SCHEMA.into();
        assert!(load_value(&previous)
            .unwrap_err()
            .to_string()
            .contains("cannot declare occasion-level random-effect blocks"));
    }

    /// Splices a fresh, unused occasion-level block into an existing fixture's scientific model,
    /// to exercise the kernel-capability rejection independent of any fixture-specific kappa
    /// usage (issue #52 Stage 2). The block references no individual parameter, which is fine:
    /// the capability gate fires purely on kernel kind once an occasion block is present at all.
    fn with_synthetic_occasion_block(fixture_bytes: &[u8]) -> serde_json::Value {
        let mut value: serde_json::Value = serde_json::from_slice(fixture_bytes).unwrap();
        value["scientific_model"]["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOV_SYNTHETIC",
                "effects": ["KAPPA_SYNTHETIC"],
                "covariance": [[0.01]],
                "level": {
                    "occasion": {
                        "trigger": {"kind": "dose"},
                        "sharing": {"mode": "independent"},
                        "before_first_boundary": "own_occasion"
                    }
                }
            }));
        value
    }

    #[test]
    fn occasion_level_block_is_rejected_for_every_unsupported_kernel() {
        let unsupported: [(&str, &[u8]); 5] = [
            (
                "mammillary_linear",
                include_bytes!("../../../fixtures/mammillary_two_compartment.model.json"),
            ),
            (
                "one_compartment_michaelis_menten",
                include_bytes!(
                    "../../../fixtures/one_compartment_michaelis_menten_multi_dose.model.json"
                ),
            ),
            (
                "one_compartment_zero_order_elimination",
                include_bytes!(
                    "../../../fixtures/one_compartment_zero_order_elimination_multi_dose.model.json"
                ),
            ),
            (
                "transit_absorption_linear",
                include_bytes!("../../../fixtures/one_compartment_transit_fixed_n.model.json"),
            ),
            (
                "matrix_exponential",
                include_bytes!("../../../fixtures/parent_metabolite_enterohepatic.model.json"),
            ),
        ];
        for (expected_kernel, fixture_bytes) in unsupported {
            let value = with_synthetic_occasion_block(fixture_bytes);
            let package = load_value(&value).unwrap().package;
            // The package still validates — only execution is rejected.
            assert!(
                package.validate().is_ok(),
                "{expected_kernel} should validate"
            );
            let error = package.compile().unwrap_err().to_string();
            assert!(
                error.contains(
                    "only supported for the one-compartment analytical and generic_ode kernels"
                ) && error.contains(expected_kernel),
                "{expected_kernel}: {error}"
            );
        }
        // generic_ode is the other Stage 2-supported kernel: the synthetic block compiles.
        let ode_value = with_synthetic_occasion_block(include_bytes!(
            "../../../fixtures/one_compartment_iv_bolus_michaelis_menten.model.json"
        ));
        let plan = load_value(&ode_value).unwrap().package.compile().unwrap();
        assert_eq!(plan.kappa_dimension(), 1);
    }

    #[test]
    fn second_order_individual_values_with_kappa_matches_finite_differences() {
        let plan = load_value(&iov_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let eta = [0.1, -0.2, 0.05];
        let kappa = [0.15];
        let dual = plan
            .second_order_individual_values_with_kappa(&eta, &kappa)
            .unwrap();
        // dimension = q(3) + r(1) = 4; last coordinate is the kappa slot.
        assert_eq!(dual.clearance.eta_gradient.len(), 4);
        let step = 1e-6;
        let clearance_at = |eta: &[f64], kappa: &[f64]| {
            plan.individual_values_with_kappa(eta, kappa)
                .unwrap()
                .clearance
        };
        // Finite-difference the joint [eta; kappa] gradient against the (much simpler) plain
        // f64 evaluator, an independent check that never touches SecondOrderDual at all.
        let coordinates: Vec<(usize, bool)> = vec![(0, false), (1, false), (2, false), (0, true)];
        for (i, (index, is_kappa)) in coordinates.iter().enumerate() {
            let mut eta_plus = eta;
            let mut eta_minus = eta;
            let mut kappa_plus = kappa;
            let mut kappa_minus = kappa;
            if *is_kappa {
                kappa_plus[*index] += step;
                kappa_minus[*index] -= step;
            } else {
                eta_plus[*index] += step;
                eta_minus[*index] -= step;
            }
            let fd = (clearance_at(&eta_plus, &kappa_plus)
                - clearance_at(&eta_minus, &kappa_minus))
                / (2.0 * step);
            assert!(
                (dual.clearance.eta_gradient[i] - fd).abs() < 1e-4,
                "coordinate {i}: {} vs fd {fd}",
                dual.clearance.eta_gradient[i]
            );
        }
        // CL_i = CL*exp(eta_cl + kappa), so d2/d(kappa)^2 = CL_i itself (exponential fixed point).
        assert!((dual.clearance.eta_hessian[3][3] - dual.clearance.value).abs() < 1e-9);
        // Rejects the wrong kappa shape, exactly like the plain (f64) sibling.
        assert!(plan
            .second_order_individual_values_with_kappa(&eta, &[])
            .is_err());
    }

    #[test]
    fn individual_values_with_kappa_folds_kappa_into_the_expression_and_rejects_the_wrong_shape() {
        let plan = load_value(&iov_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap();
        // CL_i = CL * exp(ETA_CL + KAPPA_CL), CL = 4.0; eta order is [ETA_CL, ETA_V, ETA_KA].
        let eta = [0.1, -0.2, 0.05];
        let kappa = [0.2];
        let values = plan.individual_values_with_kappa(&eta, &kappa).unwrap();
        assert!((values.clearance - 4.0 * (0.1_f64 + 0.2).exp()).abs() < 1e-12);
        // Zero kappa reproduces the plain exp(eta) value CL_i would have with no occasion effect.
        let zero_kappa = plan.individual_values_with_kappa(&eta, &[0.0]).unwrap();
        assert!((zero_kappa.clearance - 4.0 * 0.1_f64.exp()).abs() < 1e-12);
        // individual_values itself cannot evaluate CL_i at all here, since CL_i references
        // KAPPA_CL and individual_values never puts kappa in scope — the occasion-aware sibling
        // exists precisely because eta-only evaluation is not merely incomplete but outright
        // fails once an individual parameter reaches an occasion effect.
        assert!(plan.individual_values(&eta).is_err());
        // Wrong-shaped kappa is rejected explicitly, not silently truncated or padded.
        assert!(plan.individual_values_with_kappa(&eta, &[]).is_err());
        assert!(plan
            .individual_values_with_kappa(&eta, &[0.1, 0.2])
            .is_err());
        // A model with no occasion block requires an empty kappa slice.
        let no_occasion = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let no_occasion_eta = [0.1, -0.2, 0.05];
        assert!(no_occasion
            .individual_values_with_kappa(&no_occasion_eta, &[])
            .is_ok());
        assert!(no_occasion
            .individual_values_with_kappa(&no_occasion_eta, &[0.1])
            .is_err());
    }

    #[test]
    fn with_pi_replaces_the_occasion_covariance_and_revalidates_it() {
        let plan = load_value(&iov_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap();
        assert_eq!(plan.occasion_block.as_ref().unwrap().pi, vec![vec![0.04]]);
        let updated = plan.with_pi(&[vec![0.09]]).unwrap();
        assert_eq!(
            updated.occasion_block.as_ref().unwrap().pi,
            vec![vec![0.09]]
        );
        assert_eq!(updated.omega, plan.omega, "with_pi must not touch omega");
        assert!(plan.with_pi(&[vec![0.09], vec![0.0, 0.09]]).is_err());
        assert!(plan.with_pi(&[vec![-0.09]]).is_err(), "must revalidate SPD");
        // A model with no occasion block has no Pi to replace.
        let no_occasion = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        assert!(no_occasion.with_pi(&[vec![0.09]]).is_err());
    }

    #[test]
    fn occasion_rules_reject_inconsistent_or_unsupported_structure() {
        let level = "/scientific_model/random_effects/1/level/occasion";
        let cases: Vec<(&str, serde_json::Value, &str)> = vec![
            (
                "/trigger",
                serde_json::json!({"kind": "dose", "every_nth": 1}),
                "every_nth must be at least 2",
            ),
            (
                "/trigger",
                serde_json::json!({"kind": "dose", "every_nth": 2, "administration_change": true}),
                "at most one of every_nth",
            ),
            (
                "/trigger",
                serde_json::json!({"kind": "dose", "every_nth": 2}),
                "ordinal dose triggers cannot pool",
            ),
            (
                "/sharing",
                serde_json::json!({"mode": "pooled_by_key", "key": {"source": "dose_tag", "tag": "site"}}),
                "trigger's own source",
            ),
            (
                "/sharing",
                serde_json::json!({"mode": "pooled_by_key", "key": {"source": "administration"}}),
                "trigger's own source",
            ),
        ];
        for (pointer, replacement, expected) in cases {
            let mut value = iov_fixture();
            *value.pointer_mut(&format!("{level}{pointer}")).unwrap() = replacement;
            let error = load_value(&value).unwrap_err().to_string();
            assert!(error.contains(expected), "{pointer}: {error}");
        }

        let mut missing_on_ordinal = iov_fixture();
        *missing_on_ordinal
            .pointer_mut(&format!("{level}/trigger"))
            .unwrap() = serde_json::json!({"kind": "dose"});
        *missing_on_ordinal
            .pointer_mut(&format!("{level}/sharing"))
            .unwrap() = serde_json::json!({"mode": "independent"});
        missing_on_ordinal
            .pointer_mut(level)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("missing_value".into(), "as_level".into());
        assert!(load_value(&missing_on_ordinal)
            .unwrap_err()
            .to_string()
            .contains("missing_value applies only"));

        let mut no_policy = iov_fixture();
        no_policy
            .pointer_mut(level)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove("before_first_boundary");
        assert!(load_value(&no_policy)
            .unwrap_err()
            .to_string()
            .contains("before_first_boundary"));

        let mut two_blocks = iov_fixture();
        let mut second = two_blocks["scientific_model"]["random_effects"][1].clone();
        second["id"] = "IOV2".into();
        second["effects"] = serde_json::json!(["KAPPA_V"]);
        two_blocks["scientific_model"]["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(second);
        assert!(load_value(&two_blocks)
            .unwrap_err()
            .to_string()
            .contains("at most one occasion-level"));

        let mut colliding = iov_fixture();
        colliding["scientific_model"]["random_effects"][1]["effects"] =
            serde_json::json!(["ETA_CL"]);
        assert!(load_value(&colliding)
            .unwrap_err()
            .to_string()
            .contains("ETA_CL"));

        let mut no_subject = iov_fixture();
        no_subject["scientific_model"]["random_effects"]
            .as_array_mut()
            .unwrap()
            .remove(0);
        assert!(load_value(&no_subject)
            .unwrap_err()
            .to_string()
            .contains("requires exactly one subject-level block"));

        let mut indefinite = iov_fixture();
        indefinite["scientific_model"]["random_effects"][1]["covariance"] =
            serde_json::json!([[-0.04]]);
        assert!(load_value(&indefinite).is_err());

        let mut unresolved = iov_fixture();
        unresolved["scientific_model"]["random_effects"][1]["effects"] =
            serde_json::json!(["KAPPA_V"]);
        assert!(load_value(&unresolved)
            .unwrap_err()
            .to_string()
            .contains("KAPPA_CL"));
    }

    #[test]
    fn likelihood_expressions_cannot_reach_occasion_effects() {
        let mut value = iov_fixture();
        // Transitively: DV likelihood -> CL_REPORT -> CL_i -> KAPPA_CL.
        value["scientific_model"]["individual_parameters"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "CL_REPORT",
                "unit": {"symbol": "L/h"},
                "expression": {"op": "individual", "id": "CL_i"}
            }));
        value["scientific_model"]["endpoints"][0]["likelihood"] = serde_json::json!({
            "kind": "custom",
            "parameters": ["SIGMA_ADD"],
            "observed_nll": {"op": "multiply", "args": [
                {"op": "individual", "id": "CL_REPORT"},
                {"op": "subtract", "left": {"op": "observation"}, "right": {"op": "prediction"}}
            ]}
        });
        let error = load_value(&value).unwrap_err().to_string();
        assert!(
            error.contains("likelihood reaches occasion-level random effect through CL_REPORT"),
            "{error}"
        );
    }

    #[test]
    fn detects_individual_expression_cycles() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Individual {
            id: SemanticId("CL_i".into()),
        };
        assert!(package
            .validate()
            .unwrap_err()
            .to_string()
            .contains("cycle"));
    }

    /// A two-compartment `generic_ode` model whose `Depot` and `Central` derivatives both
    /// reference the same `Individual{KA_i}` parameter — issue #136's motivating cross-compartment
    /// sharing example (`Ka_i`, shared by `Depot` and `Central` in the real Tier 6 fixture).
    fn two_compartment_generic_ode_model_sharing_ka(
        ka: f64,
        cl: f64,
        v: f64,
    ) -> ExecutableModelPlan {
        let model = ScientificModel {
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            dose_values: None,
            id: SemanticId("M".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("KA".into()),
                    value: ka,
                    unit: Unit::new("1/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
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
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("KA_i".into()),
                    unit: Unit::new("1/h").unwrap(),
                    expression: fixed("KA"),
                },
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            fixed("CL"),
                            Expression::Exp {
                                arg: Box::new(random("ETA_CL")),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: fixed("V"),
                },
            ],
            components: vec![StructuralComponent::GenericOde {
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                compartments: vec![SemanticId("Depot".into()), SemanticId("Central".into())],
                derivatives: vec![
                    // dDepot/dt = -Ka_i * Depot
                    Expression::Negate {
                        arg: Box::new(Expression::Multiply {
                            args: vec![
                                Expression::Individual {
                                    id: SemanticId("KA_i".into()),
                                },
                                Expression::State {
                                    id: SemanticId("Depot".into()),
                                },
                            ],
                        }),
                    },
                    // dCentral/dt = Ka_i * Depot - (CL_i / V_i) * Central
                    Expression::Subtract {
                        left: Box::new(Expression::Multiply {
                            args: vec![
                                Expression::Individual {
                                    id: SemanticId("KA_i".into()),
                                },
                                Expression::State {
                                    id: SemanticId("Depot".into()),
                                },
                            ],
                        }),
                        right: Box::new(Expression::Multiply {
                            args: vec![
                                Expression::Divide {
                                    numerator: Box::new(Expression::Individual {
                                        id: SemanticId("CL_i".into()),
                                    }),
                                    denominator: Box::new(Expression::Individual {
                                        id: SemanticId("V_i".into()),
                                    }),
                                },
                                Expression::State {
                                    id: SemanticId("Central".into()),
                                },
                            ],
                        }),
                    },
                ],
                dose_compartment: SemanticId("Depot".into()),
            }],
            endpoints: vec![Endpoint {
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::Compartment {
                    id: SemanticId("Central".into()),
                },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
        };
        model.compile().unwrap()
    }

    #[test]
    fn generic_ode_tape_shares_a_common_individual_parameter_across_compartments() {
        // Issue #136 item 3: cross-compartment CSE falls out of `build_generic_ode_tape` threading
        // one shared set of accumulators across every compartment's derivative rather than
        // resetting them per compartment. This fails under exactly that plausible-wrong-
        // implementation (reset per compartment): lowering `Depot` and `Central` independently
        // would re-lower `Ka_i` (and the `Depot` state leaf it multiplies) twice, producing more
        // ops than the shared tape actually has.
        let plan = two_compartment_generic_ode_model_sharing_ka(1.5, 4.0, 20.0);
        let CompiledComponent::GenericOde(ode) = &plan.kernel else {
            panic!("expected a generic_ode component");
        };
        let shared_op_count = ode.tape.ops.len();

        let definitions: BTreeMap<SemanticId, &Expression> = plan
            .individual_parameter_definitions
            .iter()
            .map(|(id, expression)| (id.clone(), expression))
            .collect();
        let depot_alone = build_generic_ode_tape(&ode.derivatives[..1], &definitions).unwrap();
        let central_alone = build_generic_ode_tape(&ode.derivatives[1..], &definitions).unwrap();
        let independent_op_count = depot_alone.ops.len() + central_alone.ops.len();

        assert!(
            shared_op_count < independent_op_count,
            "shared tape should reuse Ka_i's (and Depot's state leaf's) slot across \
             compartments: shared={shared_op_count} independent={independent_op_count}"
        );
    }

    #[test]
    fn generic_ode_tape_min_preserves_the_documented_tie_convention() {
        // Mirrors `min_max_use_the_documented_tie_convention_at_the_grammar_level`, but routed
        // through a `generic_ode` component so it exercises `execute_tape_op`'s `Min` arm (the
        // analytical-kernel test above never touches the tape at all). Both `Min` branches are
        // `Individual{KA_i}` (structurally different expressions, identical value and
        // derivative), so they tie everywhere; the compile-time tape/tree-walk cross-check in
        // `ScientificModel::compile()` already verified bit-identical agreement when this model
        // compiled below, so a mismatched convention would have failed to compile at all.
        let ka = 1.5;
        let model = ScientificModel {
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            dose_values: None,
            id: SemanticId("M".into()),
            parameters: vec![PopulationParameter {
                id: SemanticId("KA".into()),
                value: ka,
                unit: Unit::new("1/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            }],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_KA".into())],
                covariance: vec![vec![0.09]],
                same: Vec::new(),
            }],
            individual_parameters: vec![IndividualParameter {
                id: SemanticId("KA_i".into()),
                unit: Unit::new("1/h").unwrap(),
                expression: Expression::Multiply {
                    args: vec![
                        fixed("KA"),
                        Expression::Exp {
                            arg: Box::new(random("ETA_KA")),
                        },
                    ],
                },
            }],
            components: vec![StructuralComponent::GenericOde {
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                compartments: vec![SemanticId("Central".into())],
                derivatives: vec![Expression::Negate {
                    arg: Box::new(Expression::Min {
                        left: Box::new(Expression::Individual {
                            id: SemanticId("KA_i".into()),
                        }),
                        right: Box::new(add_expr(
                            Expression::Individual {
                                id: SemanticId("KA_i".into()),
                            },
                            const_expr(0.0),
                        )),
                    }),
                }],
                dose_compartment: SemanticId("Central".into()),
            }],
            endpoints: vec![Endpoint {
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::Compartment {
                    id: SemanticId("Central".into()),
                },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("KA".into()),
                },
            }],
        };
        let plan = model.compile().unwrap();

        let fixed_map: BTreeMap<SemanticId, ForwardValue> = [(
            SemanticId("KA".into()),
            ForwardValue {
                value: ka,
                derivatives: vec![ka],
            },
        )]
        .into_iter()
        .collect();
        let random_map: BTreeMap<SemanticId, ForwardValue> =
            [(SemanticId("ETA_KA".into()), ForwardValue::constant(0.0, 1))]
                .into_iter()
                .collect();
        let state_map: BTreeMap<SemanticId, ForwardValue> =
            [(SemanticId("Central".into()), ForwardValue::constant(0.0, 1))]
                .into_iter()
                .collect();
        let mut scratch = Vec::new();
        plan.ode_tape_forward(&fixed_map, &random_map, &state_map, &mut scratch)
            .unwrap();
        let derivative = plan.ode_tape_compartment(&scratch, 0).unwrap();
        assert_eq!(derivative.value, -ka);
        assert_eq!(derivative.derivatives[0], -ka);
    }

    #[test]
    fn transformed_eta_expression_is_executable() {
        let plan = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let values = plan.individual_values(&[0.1, -0.2, 0.3]).unwrap();
        assert!((values.clearance - 4.0 * 0.1_f64.exp()).abs() < 1e-12);
        assert!((values.volume - 20.0 * (-0.2_f64).exp()).abs() < 1e-12);
        assert!((values.absorption_rate.unwrap() - 1.2 * 0.3_f64.exp()).abs() < 1e-12);
    }

    #[test]
    fn compiled_expression_sensitivities_follow_semantic_coordinate_orders() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Exp {
            arg: Box::new(Expression::Add {
                args: vec![
                    Expression::Log {
                        arg: Box::new(fixed("CL")),
                    },
                    random("ETA_CL"),
                ],
            }),
        };
        package.scientific_model.individual_parameters[1].expression = Expression::Subtract {
            left: Box::new(Expression::Add {
                args: vec![
                    fixed("V"),
                    Expression::Divide {
                        numerator: Box::new(Expression::Individual {
                            id: SemanticId("CL_i".into()),
                        }),
                        denominator: Box::new(Expression::Constant { value: 2.0 }),
                    },
                ],
            }),
            right: Box::new(Expression::Constant { value: 1.0 }),
        };
        let plan = package.compile().unwrap();
        let values = plan
            .differentiated_individual_values(&[0.1, -0.2, 0.3])
            .unwrap();
        let clearance = 4.0 * 0.1_f64.exp();
        assert!((values.clearance.value - clearance).abs() < 1e-12);
        assert_eq!(values.clearance.fixed_log_derivatives.len(), 3);
        assert!((values.clearance.fixed_log_derivatives[0] - clearance).abs() < 1e-12);
        assert_eq!(values.clearance.fixed_log_derivatives[1], 0.0);
        assert!((values.clearance.eta_derivatives[0] - clearance).abs() < 1e-12);

        assert!((values.volume.value - (19.0 + clearance / 2.0)).abs() < 1e-12);
        assert!((values.volume.fixed_log_derivatives[0] - clearance / 2.0).abs() < 1e-12);
        assert!((values.volume.fixed_log_derivatives[1] - 20.0).abs() < 1e-12);
        assert!((values.volume.eta_derivatives[0] - clearance / 2.0).abs() < 1e-12);
        assert_eq!(values.volume.eta_derivatives[1], 0.0);
    }

    #[test]
    fn second_order_individual_sensitivities_match_hand_derived_eta_hessian() {
        // Same fixture as `compiled_expression_sensitivities_follow_semantic_coordinate_orders`:
        // CL_i = CL * exp(eta_CL) (only depends on eta[0]), V_i = V + CL_i/2 - 1.
        // Both are elementary enough to hand-differentiate twice as a closed-form oracle,
        // independent of the generic `SecondOrderDual` evaluator under test.
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Exp {
            arg: Box::new(Expression::Add {
                args: vec![
                    Expression::Log {
                        arg: Box::new(fixed("CL")),
                    },
                    random("ETA_CL"),
                ],
            }),
        };
        package.scientific_model.individual_parameters[1].expression = Expression::Subtract {
            left: Box::new(Expression::Add {
                args: vec![
                    fixed("V"),
                    Expression::Divide {
                        numerator: Box::new(Expression::Individual {
                            id: SemanticId("CL_i".into()),
                        }),
                        denominator: Box::new(Expression::Constant { value: 2.0 }),
                    },
                ],
            }),
            right: Box::new(Expression::Constant { value: 1.0 }),
        };
        let plan = package.compile().unwrap();
        let eta = [0.1, -0.2, 0.3];
        let values = plan.second_order_individual_values(&eta).unwrap();

        let clearance = 4.0 * eta[0].exp();
        assert!((values.clearance.value - clearance).abs() < 1e-12);
        assert_eq!(values.clearance.eta_gradient.len(), 3);
        assert!((values.clearance.eta_gradient[0] - clearance).abs() < 1e-12);
        assert_eq!(values.clearance.eta_gradient[1], 0.0);
        assert_eq!(values.clearance.eta_gradient[2], 0.0);
        // d^2(CL*exp(eta0))/d(eta0)^2 = CL*exp(eta0) = clearance; every cross/other term is zero.
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == 0 && j == 0 { clearance } else { 0.0 };
                assert!(
                    (values.clearance.eta_hessian[i][j] - expected).abs() < 1e-12,
                    "clearance hessian[{i}][{j}] = {}, expected {expected}",
                    values.clearance.eta_hessian[i][j]
                );
            }
        }

        assert!((values.volume.value - (19.0 + clearance / 2.0)).abs() < 1e-12);
        assert!((values.volume.eta_gradient[0] - clearance / 2.0).abs() < 1e-12);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == 0 && j == 0 {
                    clearance / 2.0
                } else {
                    0.0
                };
                assert!(
                    (values.volume.eta_hessian[i][j] - expected).abs() < 1e-12,
                    "volume hessian[{i}][{j}] = {}, expected {expected}",
                    values.volume.eta_hessian[i][j]
                );
            }
        }
    }

    #[test]
    fn joint_second_order_individual_values_decomposes_into_first_and_eta_only_second_order() {
        // Same escalated fixture as `second_order_individual_sensitivities_match_hand_derived_eta_hessian`:
        // CL_i = CL * exp(eta_CL), V_i = V + CL_i/2 - 1. Rather than re-deriving a closed form for
        // the joint [fixed_log; eta] Hessian by hand, this cross-checks the joint evaluator against
        // the two narrower, already-validated evaluators it must agree with by construction: its
        // value and first-order slices must match `differentiated_individual_values`, and its
        // eta-eta Hessian block must match `second_order_individual_values`'s eta-only Hessian.
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Exp {
            arg: Box::new(Expression::Add {
                args: vec![
                    Expression::Log {
                        arg: Box::new(fixed("CL")),
                    },
                    random("ETA_CL"),
                ],
            }),
        };
        package.scientific_model.individual_parameters[1].expression = Expression::Subtract {
            left: Box::new(Expression::Add {
                args: vec![
                    fixed("V"),
                    Expression::Divide {
                        numerator: Box::new(Expression::Individual {
                            id: SemanticId("CL_i".into()),
                        }),
                        denominator: Box::new(Expression::Constant { value: 2.0 }),
                    },
                ],
            }),
            right: Box::new(Expression::Constant { value: 1.0 }),
        };
        let plan = package.compile().unwrap();
        let eta = [0.1, -0.2, 0.3];
        let p = plan.fixed_parameter_ids.len();
        let q = eta.len();

        let differentiated = plan.differentiated_individual_values(&eta).unwrap();
        let second_order = plan.second_order_individual_values(&eta).unwrap();
        let joint = plan.joint_second_order_individual_values(&eta).unwrap();

        let check = |joint_value: &JointSecondOrderIndividualValue,
                     differentiated_value: &DifferentiatedValue,
                     second_order_value: &SecondOrderIndividualValue,
                     name: &str| {
            assert!(
                (joint_value.value - differentiated_value.value).abs() < 1e-12,
                "{name}: value mismatch"
            );
            assert_eq!(joint_value.gradient.len(), p + q);
            for i in 0..p {
                assert!(
                    (joint_value.gradient[i] - differentiated_value.fixed_log_derivatives[i]).abs()
                        < 1e-10,
                    "{name}: fixed gradient[{i}] = {}, differentiated = {}",
                    joint_value.gradient[i],
                    differentiated_value.fixed_log_derivatives[i]
                );
            }
            for k in 0..q {
                assert!(
                    (joint_value.gradient[p + k] - differentiated_value.eta_derivatives[k]).abs()
                        < 1e-10,
                    "{name}: eta gradient[{k}] mismatch vs differentiated"
                );
                assert!(
                    (joint_value.gradient[p + k] - second_order_value.eta_gradient[k]).abs()
                        < 1e-10,
                    "{name}: eta gradient[{k}] mismatch vs second_order"
                );
                for l in 0..q {
                    assert!(
                        (joint_value.hessian[p + k][p + l] - second_order_value.eta_hessian[k][l])
                            .abs()
                            < 1e-10,
                        "{name}: eta-eta hessian[{k}][{l}] = {}, second_order = {}",
                        joint_value.hessian[p + k][p + l],
                        second_order_value.eta_hessian[k][l]
                    );
                }
            }
        };
        check(
            &joint.clearance,
            &differentiated.clearance,
            &second_order.clearance,
            "clearance",
        );
        check(
            &joint.volume,
            &differentiated.volume,
            &second_order.volume,
            "volume",
        );
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn joint_second_order_individual_values_matches_finite_differences() {
        // Independent FD oracle over the full joint [fixed_log; eta] coordinate, complementing
        // the structural decomposition check above (which only pins down the fixed-only and
        // eta-only sub-blocks, not the fixed/eta cross Hessian).
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Exp {
            arg: Box::new(Expression::Add {
                args: vec![
                    Expression::Log {
                        arg: Box::new(fixed("CL")),
                    },
                    random("ETA_CL"),
                ],
            }),
        };
        let plan = package.compile().unwrap();
        let p = plan.fixed_parameter_ids.len();
        let eta = [0.1, -0.2, 0.3];
        let q = eta.len();
        let n = p + q;

        let fixed_log0: Vec<f64> = plan.fixed_log_coordinates();
        let objective = |x: &[f64]| -> f64 {
            let (fixed_log, eta) = x.split_at(p);
            let perturbed = plan.with_fixed_log_coordinates(fixed_log).unwrap();
            perturbed
                .joint_second_order_individual_values(eta)
                .unwrap()
                .clearance
                .value
        };
        let mut x0 = fixed_log0.clone();
        x0.extend_from_slice(&eta);
        let (fd_gradient, fd_hessian) = finite_difference_gradient_hessian(&x0, 1e-4, &objective);

        let joint = plan
            .joint_second_order_individual_values(&eta)
            .unwrap()
            .clearance;
        for i in 0..n {
            assert!(
                (joint.gradient[i] - fd_gradient[i]).abs() < 1e-5 * fd_gradient[i].abs().max(1.0),
                "gradient[{i}] = {}, fd = {}",
                joint.gradient[i],
                fd_gradient[i]
            );
            for j in 0..n {
                assert!(
                    (joint.hessian[i][j] - fd_hessian[i][j]).abs()
                        < 1e-3 * fd_hessian[i][j].abs().max(1.0),
                    "hessian[{i}][{j}] = {}, fd = {}",
                    joint.hessian[i][j],
                    fd_hessian[i][j]
                );
            }
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn joint_higher_order_individual_values_matches_second_order_at_orders_zero_one_two() {
        // Regression/structural check (mirrors `joint_second_order_individual_values_decomposes_into_first_and_eta_only_second_order`):
        // `HigherOrderDual`'s value/gradient/Hessian must agree bit-for-bit with the already-shipped,
        // already-validated `SecondOrderDual` result — the new fourth-order machinery must not
        // silently perturb the orders `#25` already closed.
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Exp {
            arg: Box::new(Expression::Add {
                args: vec![
                    Expression::Log {
                        arg: Box::new(fixed("CL")),
                    },
                    random("ETA_CL"),
                ],
            }),
        };
        let plan = package.compile().unwrap();
        let eta = [0.1, -0.2, 0.3];
        let p = plan.fixed_parameter_ids.len();
        let q = eta.len();
        let n = p + q;

        let joint2 = plan.joint_second_order_individual_values(&eta).unwrap();
        let higher = plan.joint_higher_order_individual_values(&eta).unwrap();

        let check = |higher_value: &HigherOrderDual,
                     joint2_value: &JointSecondOrderIndividualValue| {
            assert!((higher_value.value - joint2_value.value).abs() < 1e-12);
            for i in 0..n {
                assert!(
                    (higher_value.d1[i] - joint2_value.gradient[i]).abs() < 1e-10,
                    "d1[{i}]={}, second_order gradient={}",
                    higher_value.d1[i],
                    joint2_value.gradient[i]
                );
                for j in 0..n {
                    assert!(
                        (higher_value.d2[i][j] - joint2_value.hessian[i][j]).abs() < 1e-10,
                        "d2[{i}][{j}]={}, second_order hessian={}",
                        higher_value.d2[i][j],
                        joint2_value.hessian[i][j]
                    );
                }
            }
        };
        check(&higher.clearance, &joint2.clearance);
        check(&higher.volume, &joint2.volume);
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn joint_higher_order_individual_values_third_derivative_matches_finite_differences() {
        // Independent FD oracle on the *third*-order tensor, complementing the order-0/1/2
        // regression check above. Uses the same nonlinear (non-quadratic-in-log) expression as
        // `joint_second_order_individual_values_matches_finite_differences` so the third
        // derivative is genuinely nonzero, not a trivial identity.
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Exp {
            arg: Box::new(Expression::Add {
                args: vec![
                    Expression::Log {
                        arg: Box::new(fixed("CL")),
                    },
                    random("ETA_CL"),
                ],
            }),
        };
        let plan = package.compile().unwrap();
        let p = plan.fixed_parameter_ids.len();
        let eta = [0.1, -0.2, 0.3];
        let q = eta.len();
        let n = p + q;

        let fixed_log0: Vec<f64> = plan.fixed_log_coordinates();
        let value_at = |x: &[f64]| -> f64 {
            let (fixed_log, eta) = x.split_at(p);
            let perturbed = plan.with_fixed_log_coordinates(fixed_log).unwrap();
            perturbed
                .joint_higher_order_individual_values(eta)
                .unwrap()
                .clearance
                .value
        };
        let mut x0 = fixed_log0.clone();
        x0.extend_from_slice(&eta);

        let higher = plan
            .joint_higher_order_individual_values(&eta)
            .unwrap()
            .clearance;

        // Third mixed partial via an 8-point central-difference stencil, for a spread of index
        // triples (full n^3 would be redundant given the Clairaut symmetry already validated at
        // the arithmetic-core level in `higher_order_dual`).
        let h = 2e-3;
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
            (0, p, p),
            (p, p, p),
            (0, p, p + 1),
            (p, p + 1, p + 2),
        ] {
            if i >= n || j >= n || k >= n {
                continue;
            }
            let fd = third_fd(i, j, k);
            assert!(
                (higher.d3[[i, j, k]] - fd).abs() < 1e-2 * fd.abs().max(1.0),
                "d3[{i}][{j}][{k}]={}, fd={fd}",
                higher.d3[[i, j, k]]
            );
        }
    }

    #[test]
    fn joint_higher_order_seeds_direction_column_contracts_the_dense_jet_at_every_retained_slot() {
        // Issue #129 research question 3: `JointJetSeeding::fixed_direction` appends one
        // eta-typed direction column `t` seeded as `x_j(theta_j + t * v_j)`. Since each seeded
        // coordinate is then a function of the single scalar `theta_j + t*v_j`, every mixed
        // partial involving `t` must equal the contraction of the *same* mixed partial (with `t`
        // replaced by an extra `j`) against `v`. This checks that identity directly against the
        // dense (ungraded, undirected) jet at every retained `HessianVector`-graded slot, for a
        // 2-fixed/3-eta plan, independent of any particular structural kernel.
        let package = load_model_package(legacy_fixture()).unwrap().package;
        let plan = package.compile().unwrap();
        let p = plan.fixed_parameter_ids.len();
        let q = plan.eta_ids.len();
        assert!(p >= 2, "fixture must have at least 2 fixed effects");
        let eta = vec![0.05; q];
        let direction: Vec<f64> = (0..p).map(|i| 0.3 + 0.1 * i as f64).collect();

        let dense = plan
            .joint_higher_order_seeds(&eta, &JointJetSeeding::default())
            .unwrap();
        let directed = plan
            .joint_higher_order_seeds(
                &eta,
                &JointJetSeeding {
                    policy: GradingPolicy::HessianVector,
                    fixed_direction: Some(&direction),
                    max_order: 4,
                },
            )
            .unwrap();
        let n = p + q;
        let t = n; // trailing direction column
                   // Sample one fixed-effect dual's directed seed (any parameter with a fixed_parameter_ids
                   // slot works identically, since the seeding contract is per-coordinate).
        let id = plan.fixed_parameter_ids[0].clone();
        let dense_dual = &dense.0[&id];
        let directed_dual = &directed.0[&id];
        assert_eq!(directed_dual.dimension(), n + 1);

        // d/dt = sum_j v_j * d/d(theta_j) at every order, restricted to the structural indices
        // (0..n) that both a dense and a HessianVector-graded jet retain (theta-degree <= 1).
        let d1_dt = (0..p).map(|j| direction[j] * dense_dual.d1[j]).sum::<f64>();
        assert!((directed_dual.d1[t] - d1_dt).abs() < 1e-12);

        for i in 0..n {
            let d2_dt = (0..p)
                .map(|j| direction[j] * dense_dual.d2[i][j])
                .sum::<f64>();
            assert!(
                (directed_dual.d2[i][t] - d2_dt).abs() < 1e-12,
                "d2[{i}][t] mismatch"
            );
        }
        // `d3[[i, j, t]]`/`d4[[i, j, k, t]]` are only retained under `HessianVector` grading
        // (cap: at most 1 theta-typed index) when `(i, j)`/`(i, j, k)` themselves have at most 1
        // theta-typed (fixed-effect) index — `t` is eta-typed, so it never raises the count.
        for &[i, j] in &[[0usize, p], [p, p], [p, p + 1]] {
            if i >= n || j >= n {
                continue;
            }
            let d3_dt = (0..p)
                .map(|k| direction[k] * dense_dual.d3[[i, j, k]])
                .sum::<f64>();
            assert!(
                (directed_dual.d3[[i, j, t]] - d3_dt).abs() < 1e-12,
                "d3[{i}][{j}][t] mismatch"
            );
        }
        for &[i, j, k] in &[[0usize, p, p + 1], [p, p + 1, p]] {
            if i >= n || j >= n || k >= n {
                continue;
            }
            let d4_dt = (0..p)
                .map(|l| direction[l] * dense_dual.d4[[i, j, k, l]])
                .sum::<f64>();
            assert!(
                (directed_dual.d4[[i, j, k, t]] - d4_dt).abs() < 1e-12,
                "d4[{i}][{j}][{k}][t] mismatch"
            );
        }

        // Every non-direction slot with theta-degree <= 1 (what `HessianVector` retains) is
        // otherwise unchanged from the dense seed.
        for i in 0..n {
            assert_eq!(directed_dual.d1[i], dense_dual.d1[i]);
            for j in 0..n {
                assert_eq!(directed_dual.d2[i][j], dense_dual.d2[i][j]);
            }
        }
    }

    #[test]
    fn joint_higher_order_individual_values_seeded_direction_column_matches_dense_contraction() {
        // End-to-end sibling of the direct `joint_higher_order_seeds` check above, through the
        // compiled analytical one-compartment-oral kernel's own evaluator.
        let package = load_model_package(legacy_fixture()).unwrap().package;
        let plan = package.compile().unwrap();
        let p = plan.fixed_parameter_ids.len();
        let q = plan.eta_ids.len();
        let eta = vec![0.02; q];
        let direction: Vec<f64> = (0..p).map(|i| 0.2 - 0.05 * i as f64).collect();

        let dense = plan
            .joint_higher_order_individual_values(&eta)
            .unwrap()
            .clearance;
        let directed = plan
            .joint_higher_order_individual_values_seeded(
                &eta,
                &JointJetSeeding {
                    policy: GradingPolicy::HessianVector,
                    fixed_direction: Some(&direction),
                    max_order: 4,
                },
            )
            .unwrap()
            .clearance;
        let n = p + q;
        let t = n;
        assert_eq!(directed.dimension(), n + 1);
        let d1_dt = (0..p).map(|j| direction[j] * dense.d1[j]).sum::<f64>();
        assert!(
            (directed.d1[t] - d1_dt).abs() < 1e-9,
            "d1[t]={}",
            directed.d1[t]
        );
        for i in 0..n {
            let d2_dt = (0..p).map(|j| direction[j] * dense.d2[i][j]).sum::<f64>();
            assert!(
                (directed.d2[i][t] - d2_dt).abs() < 1e-9,
                "d2[{i}][t] mismatch"
            );
        }
    }

    // --- issue #28: grammar-level Tier-A validation for every new operator ---
    //
    // Each new operator (primitive or pure composition, see `docs/model-ir.md`) gets its own
    // test here, exercised through the *compiled* model path (not raw dual-number arithmetic —
    // that's already covered per-primitive in `higher_order_dual`'s own test module) and checked
    // against an independent finite-difference oracle over the full joint `[fixed_log; eta]`
    // coordinate, complementing `HigherOrderDual`'s d1/d2 structurally reducing to
    // `SecondOrderDual`'s already-FD-validated gradient/Hessian for the same expression — so one
    // FD computation validates both dual types used by the generic evaluator. A composed
    // operator's correctness is a design argument about the primitives it's built from, not a
    // substitute for its own test — see issue #28's plan.

    fn scale_expr(factor: f64, e: Expression) -> Expression {
        Expression::Multiply {
            args: vec![Expression::Constant { value: factor }, e],
        }
    }
    fn add_expr(a: Expression, b: Expression) -> Expression {
        Expression::Add { args: vec![a, b] }
    }
    fn const_expr(v: f64) -> Expression {
        Expression::Constant { value: v }
    }
    fn covariate(id: &str) -> Expression {
        Expression::Covariate {
            id: SemanticId(id.into()),
        }
    }

    /// Overwrites `individual_parameters[0]`'s expression, compiles, and checks the resulting
    /// `clearance` component's gradient/Hessian (joint `[fixed_log; eta]` coordinate, `eta =
    /// [0.11, -0.07, 0.05]`) against a finite-difference oracle, then cross-checks that
    /// `HigherOrderDual`'s d1/d2 exactly reproduce the FD-validated gradient/Hessian. Returns the
    /// full `JointHigherOrderIndividualValues` so a caller needing a third-order check, a domain
    /// boundary check, or a non-smoothness convention check can build on the same compiled plan.
    #[allow(clippy::needless_range_loop)]
    fn assert_new_operator_matches_finite_differences(
        expression: Expression,
    ) -> JointHigherOrderIndividualValues {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = expression;
        let plan = package.compile().unwrap();
        let p = plan.fixed_parameter_ids.len();
        let eta = [0.11, -0.07, 0.05];
        let q = eta.len();
        let n = p + q;

        let fixed_log0: Vec<f64> = plan.fixed_log_coordinates();
        let objective = |x: &[f64]| -> f64 {
            let (fixed_log, eta) = x.split_at(p);
            let perturbed = plan.with_fixed_log_coordinates(fixed_log).unwrap();
            perturbed
                .joint_second_order_individual_values(eta)
                .unwrap()
                .clearance
                .value
        };
        let mut x0 = fixed_log0.clone();
        x0.extend_from_slice(&eta);
        let (fd_gradient, fd_hessian) = finite_difference_gradient_hessian(&x0, 1e-4, &objective);

        let second_order = plan
            .joint_second_order_individual_values(&eta)
            .unwrap()
            .clearance;
        for i in 0..n {
            assert!(
                (second_order.gradient[i] - fd_gradient[i]).abs()
                    < 1e-4 * fd_gradient[i].abs().max(1.0),
                "gradient[{i}] = {}, fd = {}",
                second_order.gradient[i],
                fd_gradient[i]
            );
            for j in 0..n {
                assert!(
                    (second_order.hessian[i][j] - fd_hessian[i][j]).abs()
                        < 5e-3 * fd_hessian[i][j].abs().max(1.0),
                    "hessian[{i}][{j}] = {}, fd = {}",
                    second_order.hessian[i][j],
                    fd_hessian[i][j]
                );
            }
        }

        let higher = plan.joint_higher_order_individual_values(&eta).unwrap();
        for i in 0..n {
            assert!((higher.clearance.d1[i] - second_order.gradient[i]).abs() < 1e-9);
            for j in 0..n {
                assert!((higher.clearance.d2[i][j] - second_order.hessian[i][j]).abs() < 1e-9);
            }
        }
        higher
    }

    /// Asserts compiling and evaluating `individual_parameters[0]` with the given expression at
    /// the nominal fixed/eta point fails — used for domain-boundary coverage at the grammar
    /// level (`compile()` itself runs a live evaluation pass, see `validate_expression_references`).
    fn assert_expression_is_a_domain_error(expression: Expression) {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = expression;
        assert!(
            package.compile().is_err(),
            "expected a domain error at compile time"
        );
    }

    /// Issue #60, Stage 1: `Expression::Covariate` is legal in an individual-parameter expression,
    /// resolves an unbound id as an explicit error (never a silent default), and — once resolved
    /// via `with_covariates` — behaves as a pure multiplicative constant: it scales the value
    /// exactly, contributes zero to every fixed/eta derivative order (proven by finite-difference
    /// agreement over the *unchanged* `[fixed_log; eta]` coordinate — a wrong implementation that
    /// accidentally gave the covariate a live coordinate slot would shift `p`/`q` and break this),
    /// and is rejected by declaration when it would collide with a declared parameter id.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn covariate_leaf_is_an_unseeded_multiplicative_constant() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        // CL_i = fixed(CL) * covariate(WT) * exp(eta_CL) — a real allometric-style covariate term.
        package.scientific_model.individual_parameters[0].expression = Expression::Multiply {
            args: vec![
                fixed("CL"),
                covariate("WT"),
                Expression::Exp {
                    arg: Box::new(random("ETA_CL")),
                },
            ],
        };
        let plan = package.compile().unwrap();
        assert_eq!(
            plan.covariate_ids(),
            BTreeSet::from([SemanticId("WT".into())])
        );
        assert!(plan.uses_covariates());

        let eta = [0.11, -0.07, 0.05];
        // Reading an unbound covariate is an explicit error, never a silent default.
        assert!(plan
            .individual_values(&eta)
            .unwrap_err()
            .to_string()
            .contains("unresolved fixed parameter or covariate"));

        // A covariate id colliding with a declared parameter id is rejected explicitly, since both
        // resolve through the same runtime map.
        assert!(plan
            .with_covariates(&BTreeMap::from([(SemanticId("CL".into()), 1.0)]))
            .is_err());

        let bound = plan
            .with_covariates(&BTreeMap::from([(SemanticId("WT".into()), 1.4)]))
            .unwrap();

        // Doubling the covariate exactly doubles the value (it enters by multiplication) — a
        // simple, index-independent correctness check.
        let value_1x = bound.individual_values(&eta).unwrap().clearance;
        let doubled = bound
            .with_covariates(&BTreeMap::from([(SemanticId("WT".into()), 2.8)]))
            .unwrap();
        let value_2x = doubled.individual_values(&eta).unwrap().clearance;
        assert!(
            (value_2x - 2.0 * value_1x).abs() < 1e-9 * value_1x.abs().max(1.0),
            "value_1x={value_1x}, value_2x={value_2x}"
        );

        // Finite-difference the *unchanged* [fixed_log; eta] coordinate: a covariate that
        // accidentally gained a live coordinate index would shift p/q and this would fail (either
        // a dimension mismatch or a spurious nonzero gradient/hessian entry).
        let p = bound.fixed_parameter_ids.len();
        let q = eta.len();
        let n = p + q;
        let fixed_log0: Vec<f64> = bound.fixed_log_coordinates();
        let objective = |x: &[f64]| -> f64 {
            let (fixed_log, eta) = x.split_at(p);
            let perturbed = bound.with_fixed_log_coordinates(fixed_log).unwrap();
            perturbed
                .joint_second_order_individual_values(eta)
                .unwrap()
                .clearance
                .value
        };
        let mut x0 = fixed_log0.clone();
        x0.extend_from_slice(&eta);
        let (fd_gradient, fd_hessian) = finite_difference_gradient_hessian(&x0, 1e-4, &objective);

        let second_order = bound
            .joint_second_order_individual_values(&eta)
            .unwrap()
            .clearance;
        assert_eq!(second_order.gradient.len(), n);
        for i in 0..n {
            assert!(
                (second_order.gradient[i] - fd_gradient[i]).abs()
                    < 1e-4 * fd_gradient[i].abs().max(1.0),
                "gradient[{i}] = {}, fd = {}",
                second_order.gradient[i],
                fd_gradient[i]
            );
            for j in 0..n {
                assert!(
                    (second_order.hessian[i][j] - fd_hessian[i][j]).abs()
                        < 5e-3 * fd_hessian[i][j].abs().max(1.0),
                    "hessian[{i}][{j}] = {}, fd = {}",
                    second_order.hessian[i][j],
                    fd_hessian[i][j]
                );
            }
        }

        // The generic_ode tape (issue #136) shares the same `fixed`-map resolution as the
        // tree-walk evaluator — assert the two agree byte-for-byte for a covariate-scaled
        // derivative, exactly like `two_compartment_generic_ode_model_sharing_ka`'s own fixture
        // shape, with `CL_i` additionally scaled by `covariate("WT")`.
        let generic_model = ScientificModel {
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            dose_values: None,
            id: SemanticId("M2".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 5.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 1.0,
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
            }],
            individual_parameters: vec![IndividualParameter {
                id: SemanticId("CL_i".into()),
                unit: Unit::new("L/h").unwrap(),
                expression: Expression::Multiply {
                    args: vec![
                        fixed("CL"),
                        covariate("WT"),
                        Expression::Exp {
                            arg: Box::new(random("ETA_CL")),
                        },
                    ],
                },
            }],
            components: vec![StructuralComponent::GenericOde {
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                compartments: vec![SemanticId("Central".into())],
                derivatives: vec![Expression::Negate {
                    arg: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Individual {
                                id: SemanticId("CL_i".into()),
                            },
                            Expression::State {
                                id: SemanticId("Central".into()),
                            },
                        ],
                    }),
                }],
                dose_compartment: SemanticId("Central".into()),
            }],
            endpoints: vec![Endpoint {
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::Compartment {
                    id: SemanticId("Central".into()),
                },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
        };
        let generic_plan = generic_model.compile().unwrap();
        let generic_bound = generic_plan
            .with_covariates(&BTreeMap::from([(SemanticId("WT".into()), 1.4)]))
            .unwrap();
        let mut fixed_values: BTreeMap<_, _> = generic_bound
            .model
            .parameters
            .iter()
            .map(|parameter| {
                (
                    parameter.id.clone(),
                    ForwardValue::constant(parameter.value, 0),
                )
            })
            .collect();
        // Every mantra-engine call site that builds its own `fixed` map for `ode_derivative_forward`/
        // `ode_tape_forward` directly (rather than through a convenience "individual values"
        // function) must merge `resolved_covariates` in itself, the same way this test does here.
        generic_bound.extend_fixed_with_covariates(&mut fixed_values);
        let random_values: BTreeMap<SemanticId, ForwardValue> =
            BTreeMap::from([(SemanticId("ETA_CL".into()), ForwardValue::constant(0.0, 0))]);
        let state: BTreeMap<_, _> = [(
            SemanticId("Central".into()),
            ForwardValue::constant(10.0, 0),
        )]
        .into_iter()
        .collect();
        let tree_walk = generic_bound
            .ode_derivative_forward(0, &fixed_values, &random_values, &state)
            .unwrap();
        let mut scratch = Vec::new();
        generic_bound
            .ode_tape_forward(&fixed_values, &random_values, &state, &mut scratch)
            .unwrap();
        let tape = generic_bound.ode_tape_compartment(&scratch, 0).unwrap();
        assert_eq!(tree_walk.value, tape.value);
        assert_eq!(tree_walk.derivatives, tape.derivatives);
        // dCentral/dt = -CL_i * Central = -(CL * WT) * Central.
        assert!((tree_walk.value - (-5.0 * 1.4 * 10.0)).abs() < 1e-9);
    }

    #[test]
    fn sin_cos_tan_match_finite_differences() {
        let arg = || add_expr(scale_expr(0.3, fixed("CL")), random("ETA_CL"));
        assert_new_operator_matches_finite_differences(Expression::Sin {
            arg: Box::new(arg()),
        });
        assert_new_operator_matches_finite_differences(Expression::Cos {
            arg: Box::new(arg()),
        });
        assert_new_operator_matches_finite_differences(Expression::Tan {
            arg: Box::new(arg()),
        });
    }

    #[test]
    fn asin_acos_match_finite_differences_and_respect_the_boundary() {
        // fixed("CL") = 4.0 nominal; scaled to land near 0.8, safely inside [-1, 1].
        let arg = || {
            add_expr(
                scale_expr(0.2, fixed("CL")),
                scale_expr(0.02, random("ETA_CL")),
            )
        };
        assert_new_operator_matches_finite_differences(Expression::Asin {
            arg: Box::new(arg()),
        });
        assert_new_operator_matches_finite_differences(Expression::Acos {
            arg: Box::new(arg()),
        });
        assert_expression_is_a_domain_error(Expression::Asin {
            arg: Box::new(const_expr(1.5)),
        });
        assert_expression_is_a_domain_error(Expression::Acos {
            arg: Box::new(const_expr(-1.5)),
        });
    }

    #[test]
    fn atan_matches_finite_differences() {
        let arg = add_expr(scale_expr(0.3, fixed("CL")), random("ETA_CL"));
        assert_new_operator_matches_finite_differences(Expression::Atan { arg: Box::new(arg) });
    }

    #[test]
    fn sinh_cosh_tanh_match_finite_differences() {
        let arg = || {
            add_expr(
                scale_expr(0.2, fixed("CL")),
                scale_expr(0.1, random("ETA_CL")),
            )
        };
        assert_new_operator_matches_finite_differences(Expression::Sinh {
            arg: Box::new(arg()),
        });
        assert_new_operator_matches_finite_differences(Expression::Cosh {
            arg: Box::new(arg()),
        });
        assert_new_operator_matches_finite_differences(Expression::Tanh {
            arg: Box::new(arg()),
        });
    }

    #[test]
    fn asinh_matches_finite_differences() {
        let arg = add_expr(scale_expr(0.2, fixed("CL")), random("ETA_CL"));
        assert_new_operator_matches_finite_differences(Expression::Asinh { arg: Box::new(arg) });
    }

    #[test]
    fn acosh_matches_finite_differences_and_respects_the_boundary() {
        // fixed("CL") = 4.0 nominal, comfortably above the x >= 1 boundary.
        let arg = add_expr(
            scale_expr(0.5, fixed("CL")),
            scale_expr(0.1, random("ETA_CL")),
        );
        assert_new_operator_matches_finite_differences(Expression::Acosh { arg: Box::new(arg) });
        assert_expression_is_a_domain_error(Expression::Acosh {
            arg: Box::new(const_expr(0.5)),
        });
    }

    #[test]
    fn atanh_matches_finite_differences_and_respects_the_boundary() {
        let arg = add_expr(
            scale_expr(0.2, fixed("CL")),
            scale_expr(0.02, random("ETA_CL")),
        );
        assert_new_operator_matches_finite_differences(Expression::Atanh { arg: Box::new(arg) });
        assert_expression_is_a_domain_error(Expression::Atanh {
            arg: Box::new(const_expr(1.5)),
        });
        assert_expression_is_a_domain_error(Expression::Atanh {
            arg: Box::new(const_expr(1.0)),
        });
    }

    #[test]
    fn logit_matches_finite_differences_and_respects_the_boundary() {
        let arg = add_expr(
            scale_expr(0.15, fixed("CL")),
            scale_expr(0.02, random("ETA_CL")),
        );
        assert_new_operator_matches_finite_differences(Expression::Logit { arg: Box::new(arg) });
        assert_expression_is_a_domain_error(Expression::Logit {
            arg: Box::new(const_expr(-0.5)),
        });
        assert_expression_is_a_domain_error(Expression::Logit {
            arg: Box::new(const_expr(1.5)),
        });
    }

    #[test]
    fn expit_matches_finite_differences() {
        let arg = add_expr(scale_expr(0.3, fixed("CL")), random("ETA_CL"));
        assert_new_operator_matches_finite_differences(Expression::Expit { arg: Box::new(arg) });
    }

    #[test]
    fn lgamma_digamma_match_finite_differences_and_respect_the_boundary() {
        let arg = || add_expr(fixed("CL"), scale_expr(0.1, random("ETA_CL")));
        assert_new_operator_matches_finite_differences(Expression::Lgamma {
            arg: Box::new(arg()),
        });
        assert_new_operator_matches_finite_differences(Expression::Digamma {
            arg: Box::new(arg()),
        });
        assert_expression_is_a_domain_error(Expression::Lgamma {
            arg: Box::new(const_expr(0.0)),
        });
        assert_expression_is_a_domain_error(Expression::Digamma {
            arg: Box::new(const_expr(-1.0)),
        });
    }

    #[test]
    fn trigamma_matches_finite_differences_and_respects_the_boundary() {
        let arg = add_expr(fixed("CL"), scale_expr(0.1, random("ETA_CL")));
        assert_new_operator_matches_finite_differences(Expression::Trigamma { arg: Box::new(arg) });
        assert_expression_is_a_domain_error(Expression::Trigamma {
            arg: Box::new(const_expr(-1.0)),
        });
    }

    /// `LgammaP`/`LgammaQ`/`LgammaIx` are likelihood-only (like `Lbeta`), so they cannot compile as
    /// an `individual_parameters` expression the way `assert_new_operator_matches_finite_differences`
    /// exercises other new operators; see `select_compiles_only_on_data_and_only_in_likelihoods`
    /// for that rejection. Their own FD coverage is `regularized_gamma_p_q_match_finite_differences_of_the_plain_f64_kernel_on_both_branches`
    /// and `incomplete_beta_ix_matches_finite_differences_of_the_plain_f64_kernel_on_both_branches`
    /// below, which call `regularized_gamma_p_dual`/`regularized_gamma_q_dual`/
    /// `incomplete_beta_ix_dual` directly against a finite-difference oracle built on the
    /// already-tested plain-`f64` kernels in `special_functions` — the primitive-level tier of the
    /// two-tier pattern `docs/model-ir.md` describes, appropriate here since these primitives are
    /// defined by differentiating through their own numerical algorithm rather than by a
    /// hand-derived closed form (see `regularized_gamma_p_dual`'s doc comment), so there is no
    /// separate closed-form derivative to state independently of that algorithm the way `lbeta`'s
    /// test states its closed form against `lgamma`/`digamma`.
    #[test]
    fn lgamma_p_q_ix_are_rejected_outside_likelihood_expressions() {
        let base = load_model_package(legacy_fixture()).unwrap().package;
        for expression in [
            Expression::LgammaP {
                a: Box::new(fixed("CL")),
                x: Box::new(fixed("CL")),
            },
            Expression::LgammaQ {
                a: Box::new(fixed("CL")),
                x: Box::new(fixed("CL")),
            },
            Expression::LgammaIx {
                x: Box::new(fixed("CL")),
                a: Box::new(fixed("CL")),
                b: Box::new(fixed("CL")),
            },
        ] {
            let mut package = base.clone();
            package.scientific_model.individual_parameters[0].expression = expression;
            assert!(package.compile().is_err());
        }
    }

    /// Central finite differences of `f` at `x0` (each dimension independently), for a plain
    /// scalar function of several `f64` arguments — the primitive-level FD oracle for
    /// `regularized_gamma_p_dual`/`regularized_gamma_q_dual`/`incomplete_beta_ix_dual`, whose
    /// derivatives are defined by an iterative algorithm rather than a closed form (see their doc
    /// comments), so there is no separate formula to check them against.
    fn fd_gradient_hessian_of<F: Fn(&[f64]) -> f64>(
        x0: &[f64],
        h: f64,
        f: &F,
    ) -> (Vec<f64>, Vec<Vec<f64>>) {
        let n = x0.len();
        let mut gradient = vec![0.0; n];
        let mut hessian = vec![vec![0.0; n]; n];
        let f0 = f(x0);
        for i in 0..n {
            let mut plus = x0.to_vec();
            plus[i] += h;
            let mut minus = x0.to_vec();
            minus[i] -= h;
            gradient[i] = (f(&plus) - f(&minus)) / (2.0 * h);
            hessian[i][i] = (f(&plus) - 2.0 * f0 + f(&minus)) / (h * h);
            for j in (i + 1)..n {
                let mut pp = x0.to_vec();
                pp[i] += h;
                pp[j] += h;
                let mut pm = x0.to_vec();
                pm[i] += h;
                pm[j] -= h;
                let mut mp = x0.to_vec();
                mp[i] -= h;
                mp[j] += h;
                let mut mm = x0.to_vec();
                mm[i] -= h;
                mm[j] -= h;
                let value = (f(&pp) - f(&pm) - f(&mp) + f(&mm)) / (4.0 * h * h);
                hessian[i][j] = value;
                hessian[j][i] = value;
            }
        }
        (gradient, hessian)
    }

    /// Seeds a `HigherOrderDual` at `x0` (dimension `n`) with a unit derivative in coordinate
    /// `index` — one dual number per argument of a multivariate primitive under test.
    fn dual_arg(x0: f64, n: usize, index: usize) -> HigherOrderDual {
        let mut dual = HigherOrderDual::constant(x0, n);
        dual.d1[index] = 1.0;
        dual
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn regularized_gamma_p_q_match_finite_differences_of_the_plain_f64_kernel_on_both_branches() {
        // (a, x) on the series branch (x < a+1) and on the continued-fraction branch (x >= a+1),
        // both away from the switch by a wide margin relative to the FD step.
        for &(a0, x0) in &[(2.0, 1.5), (2.0, 6.0), (0.4, 0.3), (0.4, 3.0)] {
            let a = dual_arg(a0, 2, 0);
            let x = dual_arg(x0, 2, 1);
            let p = regularized_gamma_p_dual(&a, &x).unwrap();
            let q = regularized_gamma_q_dual(&a, &x).unwrap();
            assert!((p.value - special_functions::regularized_gamma_p(a0, x0)).abs() < 1e-13);
            assert!((q.value - special_functions::regularized_gamma_q(a0, x0)).abs() < 1e-13);
            // Exact identity at every order: P + Q = 1, so d(P)/d. = -d(Q)/d. throughout.
            assert!((p.value + q.value - 1.0).abs() < 1e-12);
            for i in 0..2 {
                assert!((p.d1[i] + q.d1[i]).abs() < 1e-9);
            }

            let (fd_gradient, fd_hessian) =
                fd_gradient_hessian_of(&[a0, x0], 1e-4, &|v: &[f64]| {
                    special_functions::regularized_gamma_p(v[0], v[1])
                });
            for i in 0..2 {
                assert!(
                    (p.d1[i] - fd_gradient[i]).abs() < 1e-5 * fd_gradient[i].abs().max(1.0),
                    "d1[{i}] = {}, fd = {} at (a={a0}, x={x0})",
                    p.d1[i],
                    fd_gradient[i]
                );
                for j in 0..2 {
                    assert!(
                        (p.d2[i][j] - fd_hessian[i][j]).abs()
                            < 5e-3 * fd_hessian[i][j].abs().max(1.0),
                        "d2[{i}][{j}] = {}, fd = {} at (a={a0}, x={x0})",
                        p.d2[i][j],
                        fd_hessian[i][j]
                    );
                }
            }
        }

        assert!(regularized_gamma_p_dual(&dual_arg(0.0, 1, 0), &dual_arg(1.0, 1, 0)).is_err());
        assert!(regularized_gamma_p_dual(&dual_arg(1.0, 1, 0), &dual_arg(-1.0, 1, 0)).is_err());
        // x = 0 exactly is a defined value (0/1, not a domain error), for every a > 0 — see
        // `regularized_gamma_p_dual`'s doc comment on this narrow boundary.
        let at_zero = regularized_gamma_p_dual(&dual_arg(2.0, 1, 0), &dual_arg(0.0, 1, 0)).unwrap();
        assert_eq!(at_zero.value, 0.0);
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn incomplete_beta_ix_matches_finite_differences_of_the_plain_f64_kernel_on_both_branches() {
        // (x, a, b) below and above the continued fraction's switch x = (a+1)/(a+b+2).
        for &(x0, a0, b0) in &[
            (0.2, 2.0, 5.0),
            (0.6, 2.0, 5.0),
            (0.1, 0.5, 0.5),
            (0.9, 0.5, 0.5),
        ] {
            let x = dual_arg(x0, 3, 0);
            let a = dual_arg(a0, 3, 1);
            let b = dual_arg(b0, 3, 2);
            let ix = incomplete_beta_ix_dual(&x, &a, &b).unwrap();
            assert!(
                (ix.value - special_functions::regularized_incomplete_beta(x0, a0, b0)).abs()
                    < 1e-13
            );

            let (fd_gradient, fd_hessian) =
                fd_gradient_hessian_of(&[x0, a0, b0], 1e-4, &|v: &[f64]| {
                    special_functions::regularized_incomplete_beta(v[0], v[1], v[2])
                });
            for i in 0..3 {
                assert!(
                    (ix.d1[i] - fd_gradient[i]).abs() < 1e-5 * fd_gradient[i].abs().max(1.0),
                    "d1[{i}] = {}, fd = {} at (x={x0}, a={a0}, b={b0})",
                    ix.d1[i],
                    fd_gradient[i]
                );
                for j in 0..3 {
                    assert!(
                        (ix.d2[i][j] - fd_hessian[i][j]).abs()
                            < 5e-3 * fd_hessian[i][j].abs().max(1.0),
                        "d2[{i}][{j}] = {}, fd = {} at (x={x0}, a={a0}, b={b0})",
                        ix.d2[i][j],
                        fd_hessian[i][j]
                    );
                }
            }
        }

        assert!(incomplete_beta_ix_dual(
            &dual_arg(0.5, 1, 0),
            &dual_arg(0.0, 1, 0),
            &dual_arg(1.0, 1, 0)
        )
        .is_err());
        assert!(incomplete_beta_ix_dual(
            &dual_arg(1.5, 1, 0),
            &dual_arg(1.0, 1, 0),
            &dual_arg(1.0, 1, 0)
        )
        .is_err());
    }

    /// Issue #82, stage 8e: `ln_regularized_gamma_p_dual`/`ln_regularized_gamma_q_dual` must (a)
    /// agree with `regularized_gamma_p_dual(...).log()`/`regularized_gamma_q_dual(...).log()` where
    /// those are safe, through second-order derivatives, and (b) stay finite (value and
    /// derivatives) in a regime where the linear-scale value underflows to an exact `0.0` and the
    /// composed `.log()` would hit a domain error -- the bug this stage fixes (found via hidden-
    /// Markov decoding's pseudo-residuals, `hidden_markov_decoding.rs`, an ordinary discrete
    /// emission observation, not a manufactured pathology).
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn ln_regularized_gamma_p_q_match_the_composed_log_where_safe_and_stay_finite_where_it_underflows(
    ) {
        for &(a0, x0) in &[(2.0, 1.5), (2.0, 6.0), (0.4, 0.3), (0.4, 3.0)] {
            let a = dual_arg(a0, 2, 0);
            let x = dual_arg(x0, 2, 1);
            let ln_p = ln_regularized_gamma_p_dual(&a, &x).unwrap();
            let ln_q = ln_regularized_gamma_q_dual(&a, &x).unwrap();
            let composed_ln_p = regularized_gamma_p_dual(&a, &x).unwrap().log().unwrap();
            let composed_ln_q = regularized_gamma_q_dual(&a, &x).unwrap().log().unwrap();
            assert!((ln_p.value - composed_ln_p.value).abs() < 1e-9);
            assert!((ln_q.value - composed_ln_q.value).abs() < 1e-9);
            for i in 0..2 {
                assert!((ln_p.d1[i] - composed_ln_p.d1[i]).abs() < 1e-6);
                assert!((ln_q.d1[i] - composed_ln_q.d1[i]).abs() < 1e-6);
                for j in 0..2 {
                    assert!((ln_p.d2[i][j] - composed_ln_p.d2[i][j]).abs() < 1e-4);
                    assert!((ln_q.d2[i][j] - composed_ln_q.d2[i][j]).abs() < 1e-4);
                }
            }
        }

        // Q(1, 800): Exponential(1)'s survival function, exp(-800), underflows the linear path.
        let a = dual_arg(1.0, 2, 0);
        let x = dual_arg(800.0, 2, 1);
        assert_eq!(regularized_gamma_q_dual(&a, &x).unwrap().value, 0.0);
        assert!(regularized_gamma_q_dual(&a, &x).unwrap().log().is_err());
        let ln_q = ln_regularized_gamma_q_dual(&a, &x).unwrap();
        assert!((ln_q.value - (-800.0)).abs() < 1e-9);
        assert!(ln_q.d1.iter().all(|v| v.is_finite()));

        // The complementary underflow: P(800, 1).
        let a = dual_arg(800.0, 1, 0);
        let x = dual_arg(1.0, 1, 0);
        assert_eq!(regularized_gamma_p_dual(&a, &x).unwrap().value, 0.0);
        let ln_p = ln_regularized_gamma_p_dual(&a, &x).unwrap();
        assert!(ln_p.value.is_finite());
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn ln_incomplete_beta_ix_matches_the_composed_log_where_safe_and_stays_finite_where_it_underflows(
    ) {
        for &(x0, a0, b0) in &[
            (0.2, 2.0, 5.0),
            (0.6, 2.0, 5.0),
            (0.1, 0.5, 0.5),
            (0.9, 0.5, 0.5),
        ] {
            let x = dual_arg(x0, 3, 0);
            let a = dual_arg(a0, 3, 1);
            let b = dual_arg(b0, 3, 2);
            let ln_ix = ln_incomplete_beta_ix_dual(&x, &a, &b).unwrap();
            let composed = incomplete_beta_ix_dual(&x, &a, &b).unwrap().log().unwrap();
            assert!((ln_ix.value - composed.value).abs() < 1e-9);
            for i in 0..3 {
                assert!((ln_ix.d1[i] - composed.d1[i]).abs() < 1e-6);
            }
        }

        // I_x(a,b) far in its own vanishing tail: a tiny x with a large a underflows the linear path.
        let x = dual_arg(1e-8, 3, 0);
        let a = dual_arg(50.0, 3, 1);
        let b = dual_arg(2.0, 3, 2);
        assert_eq!(incomplete_beta_ix_dual(&x, &a, &b).unwrap().value, 0.0);
        let ln_ix = ln_incomplete_beta_ix_dual(&x, &a, &b).unwrap();
        assert!(ln_ix.value.is_finite());
    }

    #[test]
    fn sqrt_matches_finite_differences_and_allows_zero() {
        let arg = add_expr(fixed("CL"), scale_expr(0.1, random("ETA_CL")));
        assert_new_operator_matches_finite_differences(Expression::Sqrt { arg: Box::new(arg) });
        assert_expression_is_a_domain_error(Expression::Sqrt {
            arg: Box::new(const_expr(-1.0)),
        });
        // sqrt(0) is a defined *value* (not a domain error) — checked directly against the
        // plain-f64 evaluator, the layer that actually owns this rule, rather than through the
        // full compiled model (whose `clearance > 0` physical constraint would reject an
        // exactly-zero value for an unrelated reason before this rule is even reached).
        let empty_defs = BTreeMap::new();
        let empty_fixed = BTreeMap::new();
        let empty_random = BTreeMap::new();
        let zero = evaluate_expression(
            &Expression::Sqrt {
                arg: Box::new(const_expr(0.0)),
            },
            &empty_defs,
            &empty_fixed,
            &empty_random,
            &mut BTreeMap::new(),
            &mut BTreeSet::new(),
            None,
        );
        assert_eq!(zero.unwrap(), 0.0, "sqrt(0) should be a defined value");
    }

    #[test]
    fn negate_matches_finite_differences() {
        // `clearance` must stay strictly positive, so `negate` can't be the top-level op here —
        // wrap it in `exp` (as the `sinh`/`cosh`/`tanh`/`expit` compositions already do
        // internally) to exercise its sign-flipping derivative inside a positive result.
        let arg = scale_expr(0.2, add_expr(fixed("CL"), random("ETA_CL")));
        assert_new_operator_matches_finite_differences(Expression::Exp {
            arg: Box::new(Expression::Negate { arg: Box::new(arg) }),
        });
    }

    #[test]
    fn pow_matches_finite_differences_and_respects_the_base_boundary() {
        let expr = Expression::Pow {
            base: Box::new(fixed("CL")),
            exponent: Box::new(add_expr(
                const_expr(1.3),
                scale_expr(0.05, random("ETA_CL")),
            )),
        };
        assert_new_operator_matches_finite_differences(expr);
        assert_expression_is_a_domain_error(Expression::Pow {
            base: Box::new(const_expr(-1.0)),
            exponent: Box::new(const_expr(2.0)),
        });
    }

    #[test]
    fn softplus_matches_finite_differences() {
        let arg = add_expr(scale_expr(0.2, fixed("CL")), random("ETA_CL"));
        assert_new_operator_matches_finite_differences(Expression::Softplus { arg: Box::new(arg) });
    }

    #[test]
    fn abs_relu_match_finite_differences_away_from_the_kink() {
        // fixed("CL") - 2.0 = 2.0 nominal: positive (clearance must stay > 0) and well away from
        // the kink at zero, so both abs and relu take their identity branch here.
        let arg = || {
            add_expr(
                add_expr(fixed("CL"), const_expr(-2.0)),
                scale_expr(0.05, random("ETA_CL")),
            )
        };
        assert_new_operator_matches_finite_differences(Expression::Abs {
            arg: Box::new(arg()),
        });
        assert_new_operator_matches_finite_differences(Expression::Relu {
            arg: Box::new(arg()),
        });
    }

    #[test]
    fn min_max_use_the_documented_tie_convention_at_the_grammar_level() {
        // At an exact tie, FD is unreliable — assert the documented averaging convention by
        // direct value comparison instead (see `docs/model-ir.md`). `abs`'s kink-at-zero
        // convention is covered directly on `HigherOrderDual` in
        // `higher_order_dual::tests::abs_kink_convention_is_zero_derivative_at_zero` — clearance
        // must stay strictly positive, so driving it to exactly the kink isn't possible through
        // this compiled model.
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Min {
            left: Box::new(fixed("CL")),
            right: Box::new(add_expr(fixed("CL"), const_expr(0.0))),
        };
        let plan = package.compile().unwrap();
        let higher = plan
            .joint_higher_order_individual_values(&[0.0, 0.0, 0.0])
            .unwrap();
        // Both operands are literally the same expression, so they tie everywhere; the averaged
        // derivative must equal that shared derivative — `d(CL)/d(log CL) = CL` (fixed effects
        // are seeded on the log chart, see `joint_higher_order_individual_values`), a
        // self-consistency check on the convention rather than a hand-picked number.
        assert_eq!(higher.clearance.d1[0], 4.0);
    }

    #[test]
    fn min_max_match_finite_differences_away_from_the_tie() {
        let expr = |op: fn(Box<Expression>, Box<Expression>) -> Expression| {
            op(
                Box::new(fixed("CL")),
                Box::new(add_expr(const_expr(3.0), random("ETA_CL"))),
            )
        };
        assert_new_operator_matches_finite_differences(expr(|left, right| Expression::Min {
            left,
            right,
        }));
        assert_new_operator_matches_finite_differences(expr(|left, right| Expression::Max {
            left,
            right,
        }));
    }

    #[test]
    fn composite_expression_chaining_several_new_operators_matches_finite_differences() {
        // exp(sin(cos(0.1*CL) + tanh(0.2*eta))) — catches cross-op interaction bugs a single-op
        // test cannot (e.g. an outer op reading a composed inner op's dimension/coordinate wrong).
        let inner = add_expr(
            Expression::Cos {
                arg: Box::new(scale_expr(0.1, fixed("CL"))),
            },
            Expression::Tanh {
                arg: Box::new(scale_expr(0.2, random("ETA_CL"))),
            },
        );
        let expr = Expression::Exp {
            arg: Box::new(Expression::Sin {
                arg: Box::new(inner),
            }),
        };
        assert_new_operator_matches_finite_differences(expr);
    }

    #[test]
    fn composite_pow_softplus_expit_matches_finite_differences() {
        let expr = Expression::Pow {
            base: Box::new(Expression::Softplus {
                arg: Box::new(scale_expr(0.2, fixed("CL"))),
            }),
            exponent: Box::new(Expression::Expit {
                arg: Box::new(random("ETA_CL")),
            }),
        };
        assert_new_operator_matches_finite_differences(expr);
    }

    #[test]
    fn rejects_unresolved_and_duplicate_ids() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.parameters[1].id =
            package.scientific_model.parameters[0].id.clone();
        assert!(package.validate().is_err());
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = fixed("UNKNOWN");
        assert!(package.validate().is_err());
    }

    #[test]
    fn rejects_bad_expression_arity_covariance_and_log_domain() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Add {
            args: vec![fixed("CL")],
        };
        assert!(package.validate().is_err());

        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.random_effects[0].covariance.pop();
        assert!(package.validate().is_err());

        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Log {
            arg: Box::new(Expression::Constant { value: -1.0 }),
        };
        assert!(package.validate().is_err());
    }

    #[test]
    fn unsupported_composition_and_route_mismatches_fail_explicitly() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package
            .scientific_model
            .components
            .push(package.scientific_model.components[0].clone());
        assert!(matches!(
            package.validate(),
            Err(MantraError::Unsupported(_))
        ));

        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        let StructuralComponent::OneCompartmentLinear { administration, .. } =
            &mut package.scientific_model.components[0]
        else {
            unreachable!()
        };
        *administration = AdministrationRoute::IvBolus;
        assert!(package.validate().is_err());
    }

    /// The hand-derived closed-form `ln|dg/dz|` this file's `tbs_transform_log_abs_derivative_expr`
    /// builds for each `TbsTransform` family must agree with an independent central-difference of
    /// that same family's own forward map (`tbs_transform_value_expr`) — the correctness check
    /// `docs/likelihood-library.md`'s "Transform-both-sides (dTBS)" section promises, since a
    /// wrong Jacobian formula would otherwise only show up as a subtle bias in fitted parameters,
    /// not a crash or an FD-vs-analytic *self*-consistency failure (the Jacobian term is constant
    /// in `pred`, so a joint-derivative FD check against `pred` alone can't catch it).
    #[test]
    fn transform_both_sides_jacobian_matches_finite_difference_of_each_forward_map() {
        let mut params = BTreeMap::new();
        params.insert(SemanticId("LAMBDA".into()), 0.4);
        params.insert(SemanticId("G".into()), 0.3);
        params.insert(SemanticId("H".into()), 0.15);
        params.insert(SemanticId("S".into()), 1.1);
        params.insert(SemanticId("DF".into()), 8.0);

        let g_at = |transform: &TbsTransform, z: f64| -> f64 {
            let expr = tbs_transform_value_expr(transform, Expression::Constant { value: z });
            evaluate_likelihood_expression(
                &expr,
                &BTreeMap::new(),
                &params,
                0.0,
                None,
                CensoringLimits::NONE,
            )
            .unwrap()
        };
        let check = |name: &str, transform: &TbsTransform, z0: f64| {
            let h = 1e-5;
            let fd_derivative = (g_at(transform, z0 + h) - g_at(transform, z0 - h)) / (2.0 * h);
            let ln_abs_derivative_expr = tbs_transform_log_abs_derivative_expr(
                transform,
                Expression::Constant { value: z0 },
            );
            let ln_abs_derivative = evaluate_likelihood_expression(
                &ln_abs_derivative_expr,
                &BTreeMap::new(),
                &params,
                0.0,
                None,
                CensoringLimits::NONE,
            )
            .unwrap();
            let expected = fd_derivative.abs().ln();
            assert!(
                (ln_abs_derivative - expected).abs() < 1e-4,
                "{name} at z={z0}: analytic ln|g'|={ln_abs_derivative}, fd-based={expected}"
            );
        };

        // box_cox needs y > 0 (it composes through Log).
        let box_cox = TbsTransform::BoxCox {
            lambda: SemanticId("LAMBDA".into()),
        };
        for z0 in [0.2, 0.7, 2.1, 5.5] {
            check("box_cox", &box_cox, z0);
        }

        // tukey_gh and heavy_tail_t_dist are defined for any real z.
        let cases: Vec<(&str, TbsTransform)> = vec![
            (
                "tukey_gh",
                TbsTransform::TukeyGh {
                    g: SemanticId("G".into()),
                    h: SemanticId("H".into()),
                    s: None,
                },
            ),
            (
                "tukey_gh_with_s",
                TbsTransform::TukeyGh {
                    g: SemanticId("G".into()),
                    h: SemanticId("H".into()),
                    s: Some(SemanticId("S".into())),
                },
            ),
            (
                "heavy_tail_t_dist",
                TbsTransform::HeavyTailTDist {
                    df: SemanticId("DF".into()),
                },
            ),
        ];
        for (name, transform) in &cases {
            for z0 in [-1.5, -0.3, 0.0, 0.7, 2.1] {
                check(name, transform, z0);
            }
        }
    }

    /// `transform_both_sides` (dTBS, issue #188) compiles by desugaring into a `custom`
    /// likelihood, and its NLL matches a value computed by hand from the documented formula
    /// (not by delegating to the same expression-building code under test).
    #[test]
    fn transform_both_sides_box_cox_compiles_and_matches_a_hand_computed_nll() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        let mut model = serde_json::to_value(&package.scientific_model).unwrap();
        model["parameters"].as_array_mut().unwrap().extend([
            serde_json::json!({"id": "LAMBDA", "value": 0.4, "unit": {"symbol": "1"},
                "domain": "real", "role": "residual"}),
            serde_json::json!({"id": "SIGMA_TBS", "value": 0.2, "unit": {"symbol": "1"},
                "domain": "nonnegative", "role": "residual"}),
        ]);
        model["endpoints"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!(
                {"id": "DV_TBS", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "transform_both_sides",
                     "transform": {"kind": "box_cox", "lambda": "LAMBDA"},
                     "error": {"kind": "additive_normal", "sigma_add": "SIGMA_TBS"}}}
            ));
        package.scientific_model = serde_json::from_value(model).unwrap();
        let plan = package.compile().unwrap();
        assert_eq!(plan.endpoint_count(), 2);
        // Desugars into a `custom` likelihood — no native `ResidualError::TransformBothSides`
        // variant exists.
        assert!(matches!(
            plan.endpoint_residual(1),
            ResidualError::Custom(_)
        ));
        // `plan.model` (restored, undesugared) still reports `transform_both_sides` and its
        // correct residual-parameter order (`sigma_add` then the transform's own shape params).
        let ids = plan.residual_parameter_ids();
        assert_eq!(
            &ids[ids.len() - 2..],
            &[SemanticId("SIGMA_TBS".into()), SemanticId("LAMBDA".into()),]
        );

        let (pred, obs, lambda, sigma) = (2.0_f64, 2.3_f64, 0.4_f64, 0.2_f64);
        let ResidualError::Custom(custom) = plan.endpoint_residual(1) else {
            unreachable!("checked above")
        };
        let mut params = BTreeMap::new();
        for (id, value) in custom.parameter_ids.iter().zip(&custom.parameter_values) {
            params.insert(id.clone(), *value);
        }
        let nll = evaluate_likelihood_expression(
            &custom.observed_nll,
            &BTreeMap::new(),
            &params,
            pred,
            Some(obs),
            CensoringLimits::NONE,
        )
        .unwrap();
        // g(y) = (y^lambda - 1)/lambda (the classical Box-Cox power transform); g'(y) =
        // y^(lambda-1) > 0 for y > 0, so the Jacobian term is exactly (lambda-1)*ln(y).
        let g = |z: f64| (z.powf(lambda) - 1.0) / lambda;
        let diff = g(obs) - g(pred);
        let variance = sigma * sigma;
        let expected = 0.5
            * ((2.0 * std::f64::consts::PI * variance).ln() + diff * diff / variance)
            - (lambda - 1.0) * obs.ln();
        assert!(
            (nll - expected).abs() < 1e-9,
            "nll={nll}, expected={expected}"
        );
    }

    /// `transform_both_sides`'s *overall* Fisher weight (issue #188) — not just
    /// `tbs_error_fisher_weight_expr`'s inner-kind formula in isolation
    /// (`transform_both_sides_fisher_weight_matches_native_kind_fisher_weight`, which this test
    /// complements) — must equal `I(g(pred)) * g'(pred)^2`, the reparametrization identity, where
    /// `g'(pred)` is evaluated *at the raw prediction*, not at `g(pred)`. An earlier version of
    /// `desugar_transform_both_sides_likelihoods` passed the wrong leaf to
    /// `tbs_transform_log_abs_derivative_expr` here (`g_pred` instead of `Expression::Prediction`),
    /// which `transform_both_sides_fisher_weight_matches_native_kind_fisher_weight` could not
    /// catch since it never exercises the *composed* Fisher weight, only the inner-kind builder —
    /// caught instead by `crates/mantra-fit/examples/tbs_likelihood_evidence.rs`'s independent
    /// grid, which is why this regression test exists at this level too.
    #[test]
    fn transform_both_sides_fisher_weight_uses_the_transform_derivative_at_the_raw_prediction() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        let mut model = serde_json::to_value(&package.scientific_model).unwrap();
        model["parameters"].as_array_mut().unwrap().extend([
            serde_json::json!({"id": "LAMBDA", "value": 0.4, "unit": {"symbol": "1"},
                "domain": "real", "role": "residual"}),
            serde_json::json!({"id": "SIGMA_TBS", "value": 0.2, "unit": {"symbol": "1"},
                "domain": "nonnegative", "role": "residual"}),
        ]);
        model["endpoints"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!(
                {"id": "DV_TBS", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "transform_both_sides",
                     "transform": {"kind": "box_cox", "lambda": "LAMBDA"},
                     "error": {"kind": "additive_normal", "sigma_add": "SIGMA_TBS"}}}
            ));
        package.scientific_model = serde_json::from_value(model).unwrap();
        let plan = package.compile().unwrap();
        let ResidualError::Custom(custom) = plan.endpoint_residual(1) else {
            unreachable!("transform_both_sides desugars into a custom likelihood")
        };
        let mut params = BTreeMap::new();
        for (id, value) in custom.parameter_ids.iter().zip(&custom.parameter_values) {
            params.insert(id.clone(), *value);
        }
        let (pred, lambda, sigma) = (2.0_f64, 0.4_f64, 0.2_f64);
        let production = evaluate_likelihood_expression(
            custom.fisher_weight.as_ref().unwrap(),
            &BTreeMap::new(),
            &params,
            pred,
            None,
            CensoringLimits::NONE,
        )
        .unwrap();
        // g'(pred) = pred^(lambda-1) (box_cox); additive_normal's variance doesn't depend on the
        // (transformed) prediction at all, so I(g(pred)) = 1/sigma^2 exactly.
        let g_prime_pred = pred.powf(lambda - 1.0);
        let expected = g_prime_pred * g_prime_pred / (sigma * sigma);
        assert!(
            (production - expected).abs() < 1e-9 * expected.abs(),
            "production={production}, expected={expected}"
        );
    }

    /// The error model is not constrained to additive: `transform_both_sides` with
    /// `proportional_normal` (issue #188) has the residual variance scale with the *transformed*
    /// prediction `g(pred)`, not the raw one — checked against a value computed by hand from the
    /// documented formula (not by delegating to the same expression-building code under test).
    #[test]
    fn transform_both_sides_proportional_error_scales_with_the_transformed_prediction() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        let mut model = serde_json::to_value(&package.scientific_model).unwrap();
        model["parameters"].as_array_mut().unwrap().extend([
            serde_json::json!({"id": "LAMBDA", "value": 0.4, "unit": {"symbol": "1"},
                "domain": "real", "role": "residual"}),
            serde_json::json!({"id": "SIGMA_TBS_PROP", "value": 0.15, "unit": {"symbol": "1"},
                "domain": "nonnegative", "role": "residual"}),
        ]);
        model["endpoints"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!(
                {"id": "DV_TBS", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "transform_both_sides",
                     "transform": {"kind": "box_cox", "lambda": "LAMBDA"},
                     "error": {"kind": "proportional_normal", "sigma_prop": "SIGMA_TBS_PROP"}}}
            ));
        package.scientific_model = serde_json::from_value(model).unwrap();
        let plan = package.compile().unwrap();

        let (pred, obs, lambda, sigma_prop) = (2.0_f64, 2.3_f64, 0.4_f64, 0.15_f64);
        let ResidualError::Custom(custom) = plan.endpoint_residual(1) else {
            unreachable!("transform_both_sides desugars into a custom likelihood")
        };
        let mut params = BTreeMap::new();
        for (id, value) in custom.parameter_ids.iter().zip(&custom.parameter_values) {
            params.insert(id.clone(), *value);
        }
        let nll = evaluate_likelihood_expression(
            &custom.observed_nll,
            &BTreeMap::new(),
            &params,
            pred,
            Some(obs),
            CensoringLimits::NONE,
        )
        .unwrap();
        let g = |z: f64| (z.powf(lambda) - 1.0) / lambda;
        let diff = g(obs) - g(pred);
        // Variance scales with g(pred), NOT pred — the point of the test.
        let variance = (sigma_prop * g(pred)).powi(2);
        let expected = 0.5
            * ((2.0 * std::f64::consts::PI * variance).ln() + diff * diff / variance)
            - (lambda - 1.0) * obs.ln();
        assert!(
            (nll - expected).abs() < 1e-9,
            "nll={nll}, expected={expected}"
        );
    }

    /// `sample_size_scaled` (MBMA, issue #188) compiles by desugaring into a `custom` likelihood
    /// whose variance is `error`'s own variance divided by the declared `n` — checked against a
    /// value computed by hand from the documented formula (not by delegating to the same
    /// expression-building code under test), with a heteroscedastic (`proportional_normal`)
    /// error model so the test cannot pass by accident on a constant-variance special case.
    #[test]
    fn sample_size_scaled_compiles_and_matches_a_hand_computed_nll() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        let mut model = serde_json::to_value(&package.scientific_model).unwrap();
        model["parameters"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!(
                {"id": "SIGMA_MBMA_PROP", "value": 0.15, "unit": {"symbol": "1"},
                 "domain": "nonnegative", "role": "residual"}
            ));
        model["endpoints"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!(
                {"id": "DV_MBMA", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "sample_size_scaled",
                     "n": {"kind": "event", "statistic": "n"},
                     "error": {"kind": "proportional_normal", "sigma_prop": "SIGMA_MBMA_PROP"}}}
            ));
        package.scientific_model = serde_json::from_value(model).unwrap();
        let plan = package.compile().unwrap();
        assert_eq!(plan.endpoint_count(), 2);
        assert!(matches!(
            plan.endpoint_residual(1),
            ResidualError::Custom(_)
        ));
        // `plan.model` (restored, undesugared) still reports `sample_size_scaled` and its
        // correct residual-parameter order.
        let ids = plan.residual_parameter_ids();
        assert_eq!(ids.last().unwrap(), &SemanticId("SIGMA_MBMA_PROP".into()));

        let (pred, obs, sigma_prop, n) = (2.0_f64, 2.3_f64, 0.15_f64, 12.0_f64);
        let ResidualError::Custom(custom) = plan.endpoint_residual(1) else {
            unreachable!("checked above")
        };
        let mut params = BTreeMap::new();
        for (id, value) in custom.parameter_ids.iter().zip(&custom.parameter_values) {
            params.insert(id.clone(), *value);
        }
        let summary = BTreeMap::from([(SemanticId("n".into()), n)]);
        let nll = evaluate_likelihood_expression_for_record(
            &custom.observed_nll,
            &BTreeMap::new(),
            &params,
            pred,
            &LikelihoodRecord::new(Some(obs), CensoringLimits::NONE).with_summary(Some(&summary)),
        )
        .unwrap();
        let variance = (sigma_prop * pred).powi(2) / n;
        let r = obs - pred;
        let expected = 0.5 * ((2.0 * std::f64::consts::PI * variance).ln() + r * r / variance);
        assert!(
            (nll - expected).abs() < 1e-9,
            "nll={nll}, expected={expected}"
        );
    }

    /// The `(n-1)/V(pred)` Fisher-weight correction `desugar_sample_size_scaled_likelihoods`
    /// documents (not the naive `n * I(pred)`, which is wrong for every heteroscedastic error
    /// model) must agree with an independent finite-difference check: at `y = pred` exactly, a
    /// Gaussian-shaped NLL's observed curvature in `pred` equals its own closed-form expected
    /// (Fisher) information — the innovation-proportional terms that otherwise separate observed
    /// from expected curvature vanish at `r = 0`. `combined_normal` is used since it is the one
    /// `TbsErrorModel` kind whose Fisher weight has no algebraic simplification (built directly
    /// from `dV/dpred`), the least likely to hide a sign error. The check is against the general
    /// heteroscedastic-Gaussian Fisher-information identity `1/V_eff + 0.5*(V_eff'/V_eff)^2`
    /// (the same one `tbs_error_fisher_weight_expr`'s own doc comment cites), with `V_eff'`
    /// obtained by finite-differencing `V_eff` directly — not by finite-differencing the whole
    /// NLL surface at `r = 0`, which is a different, generally *unequal* quantity: the extra
    /// `0.5*V_eff''/V_eff - (V_eff'/V_eff)^2` gap only vanishes after averaging over `Y`'s actual
    /// distribution (`E[r] = 0`, `E[r^2] = V_eff`), not at the single point `r = 0`.
    #[test]
    fn sample_size_scaled_fisher_weight_matches_finite_difference_hessian() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        let mut model = serde_json::to_value(&package.scientific_model).unwrap();
        model["parameters"].as_array_mut().unwrap().extend([
            serde_json::json!({"id": "SIGMA_MBMA_ADD", "value": 0.3, "unit": {"symbol": "mg/L"},
                "domain": "nonnegative", "role": "residual"}),
            serde_json::json!({"id": "SIGMA_MBMA_PROP", "value": 0.15, "unit": {"symbol": "1"},
                "domain": "nonnegative", "role": "residual"}),
        ]);
        let error = TbsErrorModel::CombinedNormal {
            sigma_add: SemanticId("SIGMA_MBMA_ADD".into()),
            sigma_prop: SemanticId("SIGMA_MBMA_PROP".into()),
        };
        let n = 7.0_f64;
        model["endpoints"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!(
                {"id": "DV_MBMA", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "sample_size_scaled",
                     "n": {"kind": "event", "statistic": "n"},
                     "error": {"kind": "combined_normal", "sigma_add": "SIGMA_MBMA_ADD",
                               "sigma_prop": "SIGMA_MBMA_PROP"}}}
            ));
        package.scientific_model = serde_json::from_value(model).unwrap();
        let plan = package.compile().unwrap();
        let ResidualError::Custom(custom) = plan.endpoint_residual(1) else {
            unreachable!("sample_size_scaled desugars into a custom likelihood")
        };
        let mut params = BTreeMap::new();
        for (id, value) in custom.parameter_ids.iter().zip(&custom.parameter_values) {
            params.insert(id.clone(), *value);
        }

        let mut error_params = BTreeMap::new();
        error_params.insert(SemanticId("SIGMA_MBMA_ADD".into()), 0.3);
        error_params.insert(SemanticId("SIGMA_MBMA_PROP".into()), 0.15);
        let v_eff_at = |pred: f64| -> f64 {
            let expr = tbs_error_variance_expr(&error, Expression::Constant { value: pred });
            evaluate_likelihood_expression(
                &expr,
                &BTreeMap::new(),
                &error_params,
                0.0,
                None,
                CensoringLimits::NONE,
            )
            .unwrap()
                / n
        };
        let pred0 = 2.0_f64;
        let h = 1e-4;
        let v_eff = v_eff_at(pred0);
        let v_eff_prime = (v_eff_at(pred0 + h) - v_eff_at(pred0 - h)) / (2.0 * h);
        let expected_fisher_weight = 1.0 / v_eff + 0.5 * (v_eff_prime / v_eff).powi(2);

        let fisher_weight_expr = custom.fisher_weight.as_ref().unwrap();
        let summary = BTreeMap::from([(SemanticId("n".into()), n)]);
        let fisher_weight = evaluate_likelihood_expression_for_record(
            fisher_weight_expr,
            &BTreeMap::new(),
            &params,
            pred0,
            &LikelihoodRecord::new(None, CensoringLimits::NONE).with_summary(Some(&summary)),
        )
        .unwrap();
        assert!(
            (fisher_weight - expected_fisher_weight).abs() < 1e-6 * expected_fisher_weight.abs(),
            "fisher_weight={fisher_weight}, expected={expected_fisher_weight}"
        );
    }

    /// `tbs_error_fisher_weight_expr`'s per-kind simplifications (issue #188, which cancel a
    /// `sign(u)` the general reparametrization formula would otherwise need) must agree with the
    /// corresponding native `ResidualError::fisher_weight` (Stage A, already independently
    /// tested), evaluated with `u` in `prediction`'s place — the cross-check this file's
    /// `tbs_error_fisher_weight_expr` doc comment promises.
    #[test]
    fn transform_both_sides_fisher_weight_matches_native_kind_fisher_weight() {
        let mut params = BTreeMap::new();
        params.insert(SemanticId("SIGMA_ADD".into()), 0.3);
        params.insert(SemanticId("SIGMA_PROP".into()), 0.15);
        params.insert(SemanticId("POWER".into()), 1.3);

        let cases: Vec<(&str, TbsErrorModel, ResidualError)> = vec![
            (
                "additive_normal",
                TbsErrorModel::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
                ResidualError::Additive { sigma_add: 0.3 },
            ),
            (
                "proportional_normal",
                TbsErrorModel::ProportionalNormal {
                    sigma_prop: SemanticId("SIGMA_PROP".into()),
                },
                ResidualError::Proportional { sigma_prop: 0.15 },
            ),
            (
                "combined_normal",
                TbsErrorModel::CombinedNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                    sigma_prop: SemanticId("SIGMA_PROP".into()),
                },
                ResidualError::Combined {
                    sigma_add: 0.3,
                    sigma_prop: 0.15,
                },
            ),
            (
                "power_normal",
                TbsErrorModel::PowerNormal {
                    sigma_prop: SemanticId("SIGMA_PROP".into()),
                    power: SemanticId("POWER".into()),
                },
                ResidualError::Power {
                    sigma_prop: 0.15,
                    power: 1.3,
                },
            ),
            (
                "combined_sd_normal",
                TbsErrorModel::CombinedSdNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                    sigma_prop: SemanticId("SIGMA_PROP".into()),
                },
                ResidualError::CombinedSd {
                    sigma_add: 0.3,
                    sigma_prop: 0.15,
                },
            ),
        ];
        for (name, tbs_error, native) in &cases {
            for u in [0.5, 1.2, 3.0, -0.8, -2.5] {
                let expr =
                    tbs_error_fisher_weight_expr(tbs_error, Expression::Constant { value: u });
                let actual = evaluate_likelihood_expression(
                    &expr,
                    &BTreeMap::new(),
                    &params,
                    0.0,
                    None,
                    CensoringLimits::NONE,
                )
                .unwrap();
                let expected = native.fisher_weight(u, None);
                assert!(
                    (actual - expected).abs() < 1e-9 * expected.abs().max(1.0),
                    "{name} at u={u}: tbs expr={actual}, native={expected}"
                );
            }
        }
    }

    /// `power_normal`/`combined_sd_normal` (issue #188) compile with the declared field order,
    /// resolve to the expected `ResidualError`, and the domain check treats `power` as an
    /// unrestricted shape parameter (not a scale) while `sigma_prop`/`sigma_add` stay
    /// nonnegative-scale-checked like every other built-in Gaussian kind.
    #[test]
    fn power_normal_and_combined_sd_normal_compile_with_correct_residual_order_and_resolve() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        let mut model = serde_json::to_value(&package.scientific_model).unwrap();
        model["parameters"].as_array_mut().unwrap().extend([
            serde_json::json!({"id": "POWER", "value": 1.3, "unit": {"symbol": "1"},
                "domain": "real", "role": "residual"}),
            serde_json::json!({"id": "SIGMA_B", "value": 0.2, "unit": {"symbol": "mg/L"},
                "domain": "nonnegative", "role": "residual"}),
            serde_json::json!({"id": "SIGMA_C", "value": 0.3, "unit": {"symbol": "mg/L"},
                "domain": "nonnegative", "role": "residual"}),
            serde_json::json!({"id": "SIGMA_D", "value": 0.1, "unit": {"symbol": "1"},
                "domain": "nonnegative", "role": "residual"}),
        ]);
        model["endpoints"].as_array_mut().unwrap().extend([
            serde_json::json!({"id": "DV_POWER", "component": "PK", "prediction": "central_concentration",
                "likelihood": {"kind": "power_normal", "sigma_prop": "SIGMA_B", "power": "POWER"}}),
            serde_json::json!({"id": "DV_COMBINED_SD", "component": "PK", "prediction": "central_concentration",
                "likelihood": {"kind": "combined_sd_normal", "sigma_add": "SIGMA_C", "sigma_prop": "SIGMA_D"}}),
        ]);
        package.scientific_model = serde_json::from_value(model).unwrap();
        let plan = package.compile().unwrap();
        assert_eq!(plan.endpoint_count(), 3);
        assert_eq!(
            plan.endpoint_residual(1),
            &ResidualError::Power {
                sigma_prop: 0.2,
                power: 1.3
            }
        );
        assert_eq!(
            plan.endpoint_residual(2),
            &ResidualError::CombinedSd {
                sigma_add: 0.3,
                sigma_prop: 0.1
            }
        );
        // Declared field order: power_normal is [sigma_prop, power], combined_sd_normal is
        // [sigma_add, sigma_prop].
        let ids = plan.residual_parameter_ids();
        assert_eq!(
            &ids[ids.len() - 4..],
            &[
                SemanticId("SIGMA_B".into()),
                SemanticId("POWER".into()),
                SemanticId("SIGMA_C".into()),
                SemanticId("SIGMA_D".into()),
            ]
        );
    }

    /// `power`'s domain is unrestricted (it may be negative or fractional), unlike every other
    /// residual scale in the built-in normal family, which must declare a domain inside `[0,
    /// inf)` — `sigma_prop` still must.
    #[test]
    fn power_normal_domain_check_ignores_power_but_still_requires_sigma_prop_nonnegative() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        let mut model = serde_json::to_value(&package.scientific_model).unwrap();
        model["parameters"].as_array_mut().unwrap().extend([
            serde_json::json!({"id": "POWER", "value": -1.5, "unit": {"symbol": "1"},
                "domain": "real", "role": "residual"}),
            serde_json::json!({"id": "SIGMA_B", "value": 0.2, "unit": {"symbol": "mg/L"},
                "domain": "nonnegative", "role": "residual"}),
        ]);
        model["endpoints"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!(
                {"id": "DV_POWER", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "power_normal", "sigma_prop": "SIGMA_B", "power": "POWER"}}
            ));
        package.scientific_model = serde_json::from_value(model.clone()).unwrap();
        assert!(
            package.compile().is_ok(),
            "power's real domain (including negative values) is legal"
        );

        model["parameters"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .for_each(|p| {
                if p["id"] == "SIGMA_B" {
                    p["domain"] = serde_json::json!("real");
                }
            });
        package.scientific_model = serde_json::from_value(model).unwrap();
        assert!(
            package.compile().is_err(),
            "sigma_prop must still declare a domain inside [0, inf)"
        );
    }

    fn two_endpoint_package(second: serde_json::Value) -> ModelPackage {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        let mut model = serde_json::to_value(&package.scientific_model).unwrap();
        model["parameters"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!(
                {"id": "SIGMA_B", "value": 0.2, "unit": {"symbol": "mg/L"},
                 "domain": "nonnegative", "role": "residual"}
            ));
        model["endpoints"].as_array_mut().unwrap().push(second);
        package.scientific_model = serde_json::from_value(model).unwrap();
        package
    }

    fn second_endpoint(id: &str, sigma: &str) -> serde_json::Value {
        serde_json::json!({
            "id": id, "component": "PK", "prediction": "central_concentration",
            "likelihood": {"kind": "additive_normal", "sigma_add": sigma}
        })
    }

    #[test]
    fn multiple_endpoints_compile_with_ordered_disjoint_residual_blocks() {
        let single = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let first_ids = single.residual_parameter_ids();
        assert_eq!(single.endpoint_count(), 1);
        assert_eq!(single.endpoints[0].residual_range, 0..first_ids.len());

        let plan = two_endpoint_package(second_endpoint("DV_B", "SIGMA_B"))
            .compile()
            .unwrap();
        assert_eq!(plan.endpoint_count(), 2);
        // Endpoint order is declaration order, and each endpoint owns a contiguous slice.
        assert_eq!(plan.endpoints[0].residual_range, 0..first_ids.len());
        assert_eq!(
            plan.endpoints[1].residual_range,
            first_ids.len()..first_ids.len() + 1
        );
        let ids = plan.residual_parameter_ids();
        assert_eq!(&ids[..first_ids.len()], first_ids.as_slice());
        assert_eq!(ids.last().unwrap().0, "SIGMA_B");
        assert_eq!(
            plan.residual_log_coordinates().len(),
            plan.endpoints
                .iter()
                .map(|e| e.residual_range.len())
                .sum::<usize>()
        );
        // The per-endpoint error models resolve from their own parameters.
        assert_eq!(
            plan.endpoint_residual(1),
            &ResidualError::Additive { sigma_add: 0.2 }
        );
        // Round trip: rewriting the residual block moves only the intended endpoint.
        let mut coordinates = plan.residual_log_coordinates();
        *coordinates.last_mut().unwrap() = 0.5_f64.ln();
        let moved = plan.with_residual_log_coordinates(&coordinates).unwrap();
        // Log/exp round trips to within rounding, so compare values rather than bit patterns.
        let values = |p: &ExecutableModelPlan| {
            p.residual_parameter_values()
                .into_iter()
                .map(|(_, v)| v)
                .collect::<Vec<_>>()
        };
        for (a, b) in values(&moved)
            .iter()
            .zip(values(&plan))
            .take(first_ids.len())
        {
            assert!((a - b).abs() < 1e-12);
        }
        assert_eq!(
            moved.endpoint_residual(1),
            &ResidualError::Additive { sigma_add: 0.5 }
        );
    }

    #[test]
    fn multi_endpoint_resolution_rejects_ambiguity_instead_of_guessing() {
        let plan = two_endpoint_package(second_endpoint("DV_B", "SIGMA_B"))
            .compile()
            .unwrap();
        assert_eq!(
            plan.endpoint_index(Some(&SemanticId("DV_B".into())))
                .unwrap(),
            1
        );
        assert!(plan.endpoint_index(None).is_err());
        assert!(plan
            .endpoint_index(Some(&SemanticId("nope".into())))
            .is_err());
        let single = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap();
        assert_eq!(single.endpoint_index(None).unwrap(), 0);
        assert!(single
            .endpoint_index(Some(&SemanticId("nope".into())))
            .is_err());
    }

    #[test]
    fn multi_endpoint_composition_errors_are_explicit() {
        // Two endpoints sharing one residual parameter.
        let shared_id = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap()
            .residual_parameter_ids()[0]
            .0
            .clone();
        let error = two_endpoint_package(second_endpoint("DV_B", &shared_id))
            .compile()
            .unwrap_err();
        assert!(
            matches!(&error, MantraError::Unsupported(message)
                if message.contains("disjoint residual parameters")),
            "{error:?}"
        );
        // A duplicate endpoint id.
        let first_id = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .scientific_model
            .endpoints[0]
            .id
            .0
            .clone();
        assert!(two_endpoint_package(second_endpoint(&first_id, "SIGMA_B"))
            .compile()
            .is_err());
        // An endpoint naming a component the model does not declare.
        let mut orphan = second_endpoint("DV_B", "SIGMA_B");
        orphan["component"] = "OTHER".into();
        assert!(two_endpoint_package(orphan).compile().is_err());
    }

    /// A minimal `mammillary_linear` model package with `peripheral_count` peripheral
    /// compartments (IV bolus into central), used to exercise the 1-3-peripheral compile-time
    /// bound (see `StructuralComponent::MammillaryLinear`'s doc comment).
    fn mammillary_model_json(peripheral_count: usize) -> serde_json::Value {
        let mut parameters = serde_json::json!([
            {"id": "CL", "value": 1.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
            {"id": "V", "value": 10.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
            {"id": "SIGMA_ADD", "value": 0.05, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
        ]);
        let mut individual_parameters = serde_json::json!([
            {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "fixed", "id": "CL"}},
            {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
        ]);
        let mut peripherals = Vec::new();
        for index in 0..peripheral_count {
            let (cl_id, v_id) = (format!("Q{index}"), format!("VP{index}"));
            parameters.as_array_mut().unwrap().push(serde_json::json!(
                {"id": cl_id, "value": 1.0 + index as f64, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"}
            ));
            parameters.as_array_mut().unwrap().push(serde_json::json!(
                {"id": v_id, "value": 5.0 + index as f64, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}
            ));
            let (cl_i_id, v_i_id) = (format!("Q{index}_i"), format!("VP{index}_i"));
            individual_parameters.as_array_mut().unwrap().push(serde_json::json!(
                {"id": cl_i_id, "unit": {"symbol": "L/h"}, "expression": {"op": "fixed", "id": cl_id}}
            ));
            individual_parameters.as_array_mut().unwrap().push(serde_json::json!(
                {"id": v_i_id, "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": v_id}}
            ));
            peripherals.push(serde_json::json!({"clearance": cl_i_id, "volume": v_i_id}));
        }
        serde_json::json!({
            "schema_version": MODEL_PACKAGE_SCHEMA,
            "scientific_model": {
                "id": "mammillary-test",
                "parameters": parameters,
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}
                ],
                "individual_parameters": individual_parameters,
                "components": [
                    {
                        "kind": "mammillary_linear",
                        "id": "PK",
                        "dosing": {"mode": "direct", "route": "iv_bolus"},
                        "central_clearance": "CL_i",
                        "central_volume": "V_i",
                        "peripherals": peripherals
                    }
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
                ]
            },
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        })
    }

    #[test]
    fn mammillary_linear_rejects_zero_peripherals() {
        let bytes = serde_json::to_vec(&mammillary_model_json(0)).unwrap();
        let error = load_model_package(&bytes).unwrap_err().to_string();
        assert!(error.contains("one_compartment_linear"), "{error}");
    }

    #[test]
    fn mammillary_linear_rejects_more_than_three_peripherals() {
        let bytes = serde_json::to_vec(&mammillary_model_json(4)).unwrap();
        let error = load_model_package(&bytes).unwrap_err().to_string();
        assert!(error.contains("generic_ode"), "{error}");
        assert!(
            error.contains("Abel-Ruffini") || error.contains("radical"),
            "{error}"
        );
    }

    #[test]
    fn mammillary_linear_accepts_one_to_three_peripherals() {
        for peripheral_count in 1..=3 {
            let bytes = serde_json::to_vec(&mammillary_model_json(peripheral_count)).unwrap();
            let package = load_model_package(&bytes).unwrap().package;
            let plan = package.compile().unwrap_or_else(|error| {
                panic!("{peripheral_count} peripherals should compile: {error}")
            });
            assert!(
                matches!(&plan.kernel, CompiledComponent::MammillaryLinear(kernel) if kernel.peripherals.len() == peripheral_count)
            );
            let values = plan.mammillary_values(&[0.0]).unwrap();
            assert_eq!(values.len(), 2 + 2 * peripheral_count);
            assert!(values.iter().all(|value| value.is_finite() && *value > 0.0));
        }
    }

    #[test]
    fn loader_rejects_unknown_fields_and_versions() {
        let mut value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        value["scientific_model"]["unexpected"] = serde_json::json!(true);
        assert!(load_model_package(&serde_json::to_vec(&value).unwrap()).is_err());
        value["scientific_model"]
            .as_object_mut()
            .unwrap()
            .remove("unexpected");
        value["schema_version"] = serde_json::json!("mantra.model-package/v99");
        assert!(load_model_package(&serde_json::to_vec(&value).unwrap()).is_err());
    }

    #[test]
    fn rejects_deprecated_inline_data_bindings_without_changing_empty_binding_hashes() {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
        let package = load_model_package(bytes).unwrap().package;
        let empty_hash = package.semantic_hash().unwrap();
        let mut value: serde_json::Value = serde_json::from_slice(bytes).unwrap();
        value["data_bindings"] = serde_json::json!([{
            "id": "legacy-inline",
            "subject": "ID",
            "time": "TIME",
            "event": "EVID",
            "amount": "AMT",
            "observation": "DV"
        }]);
        let error = load_model_package(&serde_json::to_vec(&value).unwrap())
            .unwrap_err()
            .to_string();
        assert!(error.contains("standalone mantra.data-binding/v1alpha2"));
        assert_eq!(empty_hash, package.semantic_hash().unwrap());
    }

    #[test]
    fn semantic_hash_is_invariant_to_rebinding_and_runtime_policy() {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
        let package = load_model_package(bytes).unwrap().package;
        let baseline_semantic_hash = package.semantic_hash().unwrap();

        // 1. Rebinding invariance: different runtime policies or detached data-binding profiles
        // never mutate the scientific model or its canonical hash.
        let default_policy = RuntimePolicy::default();
        let custom_policy = RuntimePolicy {
            deterministic: false,
            eta_tolerance: 1e-8,
            eta_max_iterations: 500,
            eta_optimizer: EtaOptimizerMode::FisherScoring,
            laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
            eta_predictor: EtaPredictorMode::Off,
            num_threads: Some(4),
            capture_subject_failures: true,
            retry_captured_subjects: false,
            unidentifiable_eta_policy: UnidentifiableEtaPolicy::ShrinkToPriorMean,
            identifiability_threshold: 1e-6,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
            occasion_latent_treatment: OccasionLatentTreatmentMode::JointLaplace,
        };
        assert_ne!(
            serde_json::to_string(&default_policy).unwrap(),
            serde_json::to_string(&custom_policy).unwrap()
        );
        // The package's semantic hash depends solely on ScientificModel
        assert_eq!(package.semantic_hash().unwrap(), baseline_semantic_hash);

        // 2. Extensions/metadata invariance of scientific hash vs package hash
        let mut mutated_package = package.clone();
        mutated_package.extensions.insert(
            "study_id".to_string(),
            serde_json::json!("STUDY-300-POOLED"),
        );
        // Semantic hash remains identical
        assert_eq!(
            mutated_package.semantic_hash().unwrap(),
            baseline_semantic_hash
        );
        // Package hash reflects extensions addition
        assert_ne!(
            mutated_package.package_hash().unwrap(),
            package.package_hash().unwrap()
        );
    }

    #[test]
    fn loads_and_compiles_bounded_parameter_fixture() {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral_bounded.model.json");
        let package = load_model_package(bytes).unwrap().package;
        let plan = package.compile().unwrap();
        let ka = plan
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "Ka")
            .unwrap();
        assert_eq!(
            ka.domain,
            ParameterDomain::Bounded {
                lower: 0.01,
                upper: 10.0
            }
        );
        let coords = plan.fixed_coordinates();
        let perturbed = plan.with_fixed_coordinates(&coords).unwrap();
        assert_eq!(perturbed.fixed_coordinates(), coords);
    }

    #[test]
    fn residual_parameter_ids_follow_the_endpoint_likelihood_field_order() {
        let plan = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap();
        assert_eq!(
            plan.residual_parameter_ids(),
            vec![
                SemanticId("SIGMA_ADD".into()),
                SemanticId("SIGMA_PROP".into())
            ]
        );
        assert_eq!(
            plan.residual_parameter_values(),
            vec![("SIGMA_ADD".into(), 0.05), ("SIGMA_PROP".into(), 0.1)]
        );
    }

    #[test]
    fn residual_log_coordinates_round_trip_and_reject_dimension_mismatch() {
        let plan = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let coordinates = plan.residual_log_coordinates();
        assert_eq!(coordinates.len(), 2);
        let updated = plan
            .with_residual_log_coordinates(&[0.2_f64.ln(), 0.3_f64.ln()])
            .unwrap();
        assert_eq!(
            updated.residual_parameter_values(),
            vec![("SIGMA_ADD".into(), 0.2), ("SIGMA_PROP".into(), 0.3)]
        );
        assert!(plan.with_residual_log_coordinates(&[0.0]).is_err());
    }

    #[test]
    fn with_omega_replaces_the_random_effect_block_and_revalidates_it() {
        let plan = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let updated = plan
            .with_omega(&[
                vec![0.2, 0.0, 0.0],
                vec![0.0, 0.25, 0.0],
                vec![0.0, 0.0, 0.3],
            ])
            .unwrap();
        assert_eq!(updated.omega[1][1], 0.25);
        assert_eq!(updated.model.random_effects[0].covariance[1][1], 0.25);
        // Wrong dimension is rejected before compile() ever sees a malformed block.
        assert!(plan.with_omega(&[vec![0.2, 0.0], vec![0.0, 0.25]]).is_err());
        // Not-SPD (broken symmetry/positive-definiteness) is rejected by the same `compile()`
        // validation every other mutator goes through.
        assert!(plan
            .with_omega(&[
                vec![0.2, 0.0, 0.0],
                vec![0.0, -0.25, 0.0],
                vec![0.0, 0.0, 0.3],
            ])
            .is_err());
    }

    /// A 4-eta subject-level block for covariance-replication tests (issues #98/#186): `ETA_V` is
    /// an ordinary free IIV effect, and `ETA_CL_OCC1`/`ETA_CL_OCC2`/`ETA_CL_OCC3` model a K=3
    /// IOV-lumped-into-IIV parameter where occasions 2 and 3 are declared `same` as occasion 1 —
    /// the exact shape issue #183 needs. `same` is passed in verbatim so callers can build both
    /// valid and deliberately-invalid declarations against the identical base model.
    fn model_with_covariance_replication(same: Vec<CovarianceReplicationGroup>) -> ScientificModel {
        ScientificModel {
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            dose_values: None,
            id: SemanticId("M".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 4.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_PROP".into()),
                    value: 0.1,
                    unit: Unit::new("1").unwrap(),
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
                same,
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
                administration: AdministrationRoute::IvBolus,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
            }],
            endpoints: vec![Endpoint {
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::ProportionalNormal {
                    sigma_prop: SemanticId("SIGMA_PROP".into()),
                },
            }],
        }
    }

    fn valid_replication() -> Vec<CovarianceReplicationGroup> {
        vec![CovarianceReplicationGroup {
            source: vec![SemanticId("ETA_CL_OCC1".into())],
            replicas: vec![
                vec![SemanticId("ETA_CL_OCC2".into())],
                vec![SemanticId("ETA_CL_OCC3".into())],
            ],
        }]
    }

    #[test]
    fn covariance_replication_reduces_the_free_omega_coordinate_dimension() {
        let plan = model_with_covariance_replication(valid_replication())
            .compile()
            .unwrap();
        assert_eq!(plan.eta_dimension(), 4);
        // Free indices are ETA_V (0) and ETA_CL_OCC1 (1) only — 2 free etas, not 4, so the
        // coordinate count must be 2*3/2 = 3, not the wrong-implementation answer 4*5/2 = 10.
        assert_eq!(plan.omega_free_dimension(), 2);
        assert_eq!(plan.omega_coordinate_dimension(), 3);
    }

    #[test]
    fn covariance_replication_expand_omega_like_round_trips_free_matrix() {
        let plan = model_with_covariance_replication(valid_replication())
            .compile()
            .unwrap();
        let free = plan.free_omega_matrix();
        let expanded = plan.expand_omega_like(&free);
        assert_eq!(expanded, plan.omega);
        // Cross-terms between the tied occasion etas and everything else stay exactly zero even
        // when the free sub-matrix is perturbed away from the fitted value.
        let perturbed_free = vec![vec![0.5, 0.0], vec![0.0, 0.3]];
        let perturbed = plan.expand_omega_like(&perturbed_free);
        assert_eq!(perturbed[0][0], 0.5); // ETA_V
        assert_eq!(perturbed[1][1], 0.3); // ETA_CL_OCC1 (source)
        assert_eq!(perturbed[2][2], 0.3); // ETA_CL_OCC2 (replica mirrors source)
        assert_eq!(perturbed[3][3], 0.3); // ETA_CL_OCC3 (replica mirrors source)
        for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
            assert_eq!(
                perturbed[i][j], 0.0,
                "cross-term ({i},{j}) must stay exactly zero"
            );
            assert_eq!(
                perturbed[j][i], 0.0,
                "cross-term ({j},{i}) must stay exactly zero"
            );
        }
    }

    #[test]
    fn covariance_replication_rejects_a_replica_whose_literal_value_disagrees_with_source() {
        let mut model = model_with_covariance_replication(valid_replication());
        model.random_effects[0].covariance[2][2] = 0.03; // ETA_CL_OCC2 no longer matches source
        assert!(model.compile().is_err());
    }

    #[test]
    fn covariance_replication_rejects_a_nonzero_declared_cross_term() {
        let mut model = model_with_covariance_replication(valid_replication());
        model.random_effects[0].covariance[1][2] = 0.005; // ETA_CL_OCC1 x ETA_CL_OCC2
        model.random_effects[0].covariance[2][1] = 0.005;
        assert!(model.compile().is_err());
    }

    #[test]
    fn covariance_replication_rejects_an_id_used_in_two_groups() {
        // ETA_CL_OCC2 named as a replica of ETA_CL_OCC1 *and* as its own group's source — the
        // disjointness rule that makes replica-of-a-replica chains unrepresentable by construction.
        let same = vec![
            CovarianceReplicationGroup {
                source: vec![SemanticId("ETA_CL_OCC1".into())],
                replicas: vec![vec![SemanticId("ETA_CL_OCC2".into())]],
            },
            CovarianceReplicationGroup {
                source: vec![SemanticId("ETA_CL_OCC2".into())],
                replicas: vec![vec![SemanticId("ETA_CL_OCC3".into())]],
            },
        ];
        let model = model_with_covariance_replication(same);
        assert!(model.compile().is_err());
    }

    #[test]
    fn covariance_replication_is_rejected_on_an_occasion_level_block() {
        let mut model = model_with_covariance_replication(Vec::new());
        model.random_effects[0].level = RandomEffectLevel::Occasion(OccasionRule {
            trigger: OccasionTrigger::Dose {
                every_nth: None,
                administration_change: false,
                tag_change: None,
            },
            sharing: OccasionSharing::Independent,
            before_first_boundary: PreBoundaryPolicy::OwnOccasion,
            missing_value: None,
        });
        model.random_effects[0].same = valid_replication();
        // An occasion-level block also requires a subject-level block; add a trivial one so the
        // failure under test is specifically the `same`-on-occasion-block rejection, not the
        // unrelated "missing subject-level block" error.
        model.random_effects.push(RandomEffectBlock {
            id: SemanticId("IIV".into()),
            effects: vec![SemanticId("ETA_BASE".into())],
            covariance: vec![vec![0.01]],
            level: RandomEffectLevel::Subject,
            same: Vec::new(),
        });
        let error = model.compile().unwrap_err();
        assert!(
            matches!(error, MantraError::Unsupported(_)),
            "expected Unsupported, got {error:?}"
        );
    }

    fn every_dose_rule() -> OccasionRule {
        OccasionRule {
            trigger: OccasionTrigger::Dose {
                every_nth: None,
                administration_change: false,
                tag_change: None,
            },
            sharing: OccasionSharing::Independent,
            before_first_boundary: PreBoundaryPolicy::OwnOccasion,
            missing_value: None,
        }
    }

    fn valid_iov_lumped() -> Vec<IovLumpedDeclaration> {
        vec![IovLumpedDeclaration {
            id: SemanticId("CL_IOV".into()),
            parameter: SemanticId("CL_i".into()),
            rule: every_dose_rule(),
            max_groups: 3,
            group_etas: vec![
                SemanticId("ETA_CL_OCC1".into()),
                SemanticId("ETA_CL_OCC2".into()),
                SemanticId("ETA_CL_OCC3".into()),
            ],
        }]
    }

    fn model_with_iov_lumped(
        iov_lumped: Vec<IovLumpedDeclaration>,
        same: Vec<CovarianceReplicationGroup>,
    ) -> ScientificModel {
        let mut model = model_with_covariance_replication(same);
        model.iov_lumped = iov_lumped;
        model
    }

    #[test]
    fn iov_lumped_compiles_and_resolves_eta_indices_in_the_blocks_own_coordinate_space() {
        let plan = model_with_iov_lumped(valid_iov_lumped(), Vec::new())
            .compile()
            .unwrap();
        assert_eq!(plan.iov_lumped.len(), 1);
        // ETA_V=0, ETA_CL_OCC1=1, ETA_CL_OCC2=2, ETA_CL_OCC3=3 in `block.effects` order.
        assert_eq!(plan.iov_lumped[0].eta_indices, vec![1, 2, 3]);
        assert_eq!(plan.iov_lumped[0].max_groups, 3);
        assert_eq!(plan.iov_lumped[0].parameter, SemanticId("CL_i".into()));
    }

    #[test]
    fn iov_lumped_pairs_with_same_when_the_tie_is_declared_consistently() {
        let plan = model_with_iov_lumped(valid_iov_lumped(), valid_replication())
            .compile()
            .unwrap();
        assert_eq!(plan.iov_lumped.len(), 1);
        assert_eq!(plan.omega_free_dimension(), 2);
    }

    #[test]
    fn iov_lumped_rejects_group_etas_length_mismatch_with_max_groups() {
        let mut declarations = valid_iov_lumped();
        declarations[0].max_groups = 2;
        let model = model_with_iov_lumped(declarations, Vec::new());
        assert!(model.compile().is_err());
    }

    #[test]
    fn iov_lumped_rejects_duplicate_group_eta() {
        let mut declarations = valid_iov_lumped();
        declarations[0].group_etas[2] = declarations[0].group_etas[0].clone();
        let model = model_with_iov_lumped(declarations, Vec::new());
        assert!(model.compile().is_err());
    }

    #[test]
    fn iov_lumped_rejects_an_eta_claimed_by_two_declarations() {
        let mut declarations = valid_iov_lumped();
        let mut second = declarations[0].clone();
        second.id = SemanticId("CL_IOV_2".into());
        declarations.push(second);
        let model = model_with_iov_lumped(declarations, Vec::new());
        assert!(model.compile().is_err());
    }

    #[test]
    fn iov_lumped_rejects_an_unresolved_parameter() {
        let mut declarations = valid_iov_lumped();
        declarations[0].parameter = SemanticId("NOT_A_PARAMETER".into());
        let model = model_with_iov_lumped(declarations, Vec::new());
        assert!(model.compile().is_err());
    }

    #[test]
    fn iov_lumped_rejects_a_group_eta_outside_the_subject_level_block() {
        let mut declarations = valid_iov_lumped();
        declarations[0].group_etas[2] = SemanticId("NOT_AN_EFFECT".into());
        let model = model_with_iov_lumped(declarations, Vec::new());
        assert!(model.compile().is_err());
    }

    #[test]
    fn iov_lumped_rejects_when_first_group_eta_is_a_same_replica() {
        // ETA_CL_OCC1 (group_etas[0]) named as a *replica* elsewhere, not the source — the
        // convention requires the first occasion group's eta to be free (a `same` source or
        // untied), never itself a mirrored replica.
        let same = vec![CovarianceReplicationGroup {
            source: vec![SemanticId("ETA_V".into())],
            replicas: vec![vec![SemanticId("ETA_CL_OCC1".into())]],
        }];
        let mut model = model_with_iov_lumped(valid_iov_lumped(), Vec::new());
        model.random_effects[0].covariance = vec![
            vec![0.04, 0.00, 0.00, 0.00],
            vec![0.00, 0.04, 0.00, 0.00],
            vec![0.00, 0.00, 0.02, 0.00],
            vec![0.00, 0.00, 0.00, 0.02],
        ];
        model.random_effects[0].same = same;
        assert!(model.compile().is_err());
    }

    #[test]
    fn iov_lumped_rejects_a_partial_same_tie() {
        // ETA_CL_OCC2 tied to ETA_CL_OCC1 via `same`, but ETA_CL_OCC3 left untied — exactly the
        // "declared a lumped role but forgot to tie the variance" authoring mistake this check
        // catches.
        let same = vec![CovarianceReplicationGroup {
            source: vec![SemanticId("ETA_CL_OCC1".into())],
            replicas: vec![vec![SemanticId("ETA_CL_OCC2".into())]],
        }];
        let mut model = model_with_iov_lumped(valid_iov_lumped(), Vec::new());
        model.random_effects[0].covariance = vec![
            vec![0.04, 0.00, 0.00, 0.00],
            vec![0.00, 0.02, 0.00, 0.00],
            vec![0.00, 0.00, 0.02, 0.00],
            vec![0.00, 0.00, 0.00, 0.02],
        ];
        model.random_effects[0].same = same;
        assert!(model.compile().is_err());
    }

    #[test]
    fn iov_lumped_allows_independent_variances_when_the_first_group_eta_is_not_a_same_source() {
        // No `same` at all: each occasion group's eta keeps its own independently-fit variance.
        // Legal — `same` is a convenience, not a requirement.
        let plan = model_with_iov_lumped(valid_iov_lumped(), Vec::new())
            .compile()
            .unwrap();
        assert_eq!(plan.omega_free_dimension(), 4);
    }

    #[test]
    fn iov_lumped_rejects_declarations_with_different_rules() {
        let mut declarations = valid_iov_lumped();
        let mut second = declarations[0].clone();
        second.id = SemanticId("V_IOV".into());
        second.parameter = SemanticId("V_i".into());
        // A single-group declaration over the one eta the first declaration doesn't claim
        // (ETA_V), so this test isolates the "different rule" rejection from the unrelated
        // duplicate-eta / cross-declaration-claim checks.
        second.max_groups = 1;
        second.group_etas = vec![SemanticId("ETA_V".into())];
        second.rule.trigger = OccasionTrigger::Dose {
            every_nth: Some(2),
            administration_change: false,
            tag_change: None,
        };
        declarations.push(second);
        let model = model_with_iov_lumped(declarations, Vec::new());
        let error = model.compile().unwrap_err();
        assert!(
            matches!(error, MantraError::Unsupported(_)),
            "expected Unsupported, got {error:?}"
        );
    }

    #[test]
    fn iov_lumped_and_an_occasion_level_block_are_mutually_exclusive() {
        // A model declaring both `iov_lumped` (on the subject-level "OMEGA" block) and a separate
        // occasion-level kappa block (issue #183 RQ-b): the occasion-aware execution path has no
        // `iov_lumped` awareness and would silently sum every declared group's eta across every
        // occasion instead of masking to the active one, so this combination must be rejected at
        // compile time rather than reaching a strange, unsound plan.
        let mut model = model_with_iov_lumped(valid_iov_lumped(), Vec::new());
        model.random_effects.push(RandomEffectBlock {
            id: SemanticId("KAPPA".into()),
            effects: vec![SemanticId("KAPPA_V".into())],
            covariance: vec![vec![0.01]],
            level: RandomEffectLevel::Occasion(every_dose_rule()),
            same: Vec::new(),
        });
        let error = model.compile().unwrap_err();
        assert!(
            matches!(error, MantraError::Unsupported(_)),
            "expected Unsupported, got {error:?}"
        );
    }

    fn model_with_shash_on_eta_v(epsilon_value: f64, delta_value: f64) -> ScientificModel {
        let mut model = model_with_covariance_replication(Vec::new());
        model.parameters.push(PopulationParameter {
            id: SemanticId("ETA_V_EPSILON".into()),
            value: epsilon_value,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Real,
            role: ParameterRole::Structural,
        });
        model.parameters.push(PopulationParameter {
            id: SemanticId("ETA_V_DELTA".into()),
            value: delta_value,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        });
        model.random_effect_transforms = vec![RandomEffectTransformDeclaration {
            id: SemanticId("ETA_V_SHASH".into()),
            effect: SemanticId("ETA_V".into()),
            transform: RandomEffectTransform::Shash {
                epsilon: SemanticId("ETA_V_EPSILON".into()),
                delta: SemanticId("ETA_V_DELTA".into()),
                mu: None,
                sigma: None,
            },
        }];
        model
    }

    #[test]
    fn shash_transform_compiles_and_preserves_omega_and_eta_ids() {
        let untransformed = model_with_covariance_replication(Vec::new())
            .compile()
            .unwrap();
        let plan = model_with_shash_on_eta_v(0.3, 1.2).compile().unwrap();
        // Omega/eta_ids are untouched by the transform — same subject-level block, same raw
        // pre-transform latent, exactly as issue #110's design requires.
        assert_eq!(plan.eta_ids, untransformed.eta_ids);
        assert_eq!(plan.omega, untransformed.omega);
        // The ORIGINAL, undesugared model (with the declaration intact) is what's stored on the
        // plan, not the desugared expansion — same precedent as `iov_lumped`/`same`.
        assert_eq!(plan.model.random_effect_transforms.len(), 1);
        assert_eq!(
            plan.model.individual_parameters[1].expression,
            model_with_covariance_replication(Vec::new()).individual_parameters[1].expression
        );
        // The compiled reporting side-table resolves the effect to its index in `eta_ids`.
        assert_eq!(plan.random_effect_transforms.len(), 1);
        assert_eq!(
            plan.random_effect_transforms[0].effect,
            SemanticId("ETA_V".into())
        );
        let expected_index = plan
            .eta_ids
            .iter()
            .position(|id| *id == SemanticId("ETA_V".into()))
            .unwrap();
        assert_eq!(
            plan.random_effect_transforms[0].effect_index,
            expected_index
        );
    }

    #[test]
    fn shash_transform_at_zero_eta_matches_the_closed_form_forward_map() {
        // V_i = V * exp(eta_transformed), eta_transformed = sinh((asinh(z)+epsilon)/delta). At
        // z=0 (mu=0, sigma=1 defaults): eta_transformed = sinh(epsilon/delta) — a direct
        // closed-form check that desugaring produced the correct composition, not merely
        // "compiles."
        let epsilon = 0.3_f64;
        let delta = 1.2_f64;
        let v_pop = 20.0_f64; // `model_with_covariance_replication`'s declared V value.
        let plan = model_with_shash_on_eta_v(epsilon, delta).compile().unwrap();
        let eta = vec![0.0; plan.eta_ids.len()]; // z=0 for every random effect.
        let values = plan.individual_values(&eta).unwrap();
        let expected_transformed_eta = (epsilon / delta).sinh();
        assert!(
            (values.volume / v_pop - expected_transformed_eta.exp()).abs() < 1e-10,
            "V_i/V = {}, expected exp({expected_transformed_eta})",
            values.volume / v_pop
        );
    }

    #[test]
    fn shash_transform_rejects_unresolved_effect() {
        let mut model = model_with_shash_on_eta_v(0.3, 1.2);
        model.random_effect_transforms[0].effect = SemanticId("NOT_AN_EFFECT".into());
        assert!(model.compile().is_err());
    }

    #[test]
    fn hand_authored_transformed_random_effect_is_rejected() {
        // `TransformedRandomEffect` is an internal, compiler-produced-only representation (issue
        // #110) — a model that hand-authors it directly (bypassing `random_effect_transforms`)
        // must be rejected, not silently accepted as an inert passthrough.
        let mut model = model_with_covariance_replication(Vec::new());
        model.individual_parameters[1].expression = Expression::TransformedRandomEffect {
            effect: SemanticId("ETA_V".into()),
            transformed: Box::new(random("ETA_V")),
        };
        assert!(model.compile().is_err());
    }

    #[test]
    fn shash_transform_rejects_unresolved_shape_parameter() {
        let mut model = model_with_shash_on_eta_v(0.3, 1.2);
        let RandomEffectTransform::Shash { epsilon, .. } =
            &mut model.random_effect_transforms[0].transform
        else {
            unreachable!()
        };
        *epsilon = SemanticId("NOT_A_PARAMETER".into());
        assert!(model.compile().is_err());
    }

    #[test]
    fn shash_transform_rejects_non_positive_domain_for_delta() {
        let mut model = model_with_shash_on_eta_v(0.3, 1.2);
        model
            .parameters
            .iter_mut()
            .find(|p| p.id == SemanticId("ETA_V_DELTA".into()))
            .unwrap()
            .domain = ParameterDomain::Real;
        assert!(model.compile().is_err());
    }

    #[test]
    fn shash_transform_rejects_residual_role_shape_parameter() {
        let mut model = model_with_shash_on_eta_v(0.3, 1.2);
        model
            .parameters
            .iter_mut()
            .find(|p| p.id == SemanticId("ETA_V_DELTA".into()))
            .unwrap()
            .role = ParameterRole::Residual;
        assert!(model.compile().is_err());
    }

    #[test]
    fn shash_transform_rejects_a_second_declaration_on_an_already_claimed_effect() {
        let mut model = model_with_shash_on_eta_v(0.3, 1.2);
        let mut second = model.random_effect_transforms[0].clone();
        second.id = SemanticId("ETA_V_SHASH_2".into());
        model.random_effect_transforms.push(second);
        assert!(model.compile().is_err());
    }

    /// `one_compartment_oral_iov_formulation` (`CL_i = CL * exp(ETA_CL + KAPPA_CL)`) with `kind`
    /// declared on `KAPPA_CL`; shape parameters are appended as structural `params`.
    fn iov_model_with_transform_on_kappa_cl(
        transform: RandomEffectTransform,
        params: Vec<PopulationParameter>,
    ) -> ScientificModel {
        let mut model = load_value(&iov_fixture()).unwrap().package.scientific_model;
        model.parameters.extend(params);
        model.random_effect_transforms = vec![RandomEffectTransformDeclaration {
            id: SemanticId("KAPPA_CL_TRANSFORM".into()),
            effect: SemanticId("KAPPA_CL".into()),
            transform,
        }];
        model
    }

    fn shash_on_kappa_cl(epsilon: f64, delta: f64) -> ScientificModel {
        iov_model_with_transform_on_kappa_cl(
            RandomEffectTransform::Shash {
                epsilon: SemanticId("P0".into()),
                delta: SemanticId("P1".into()),
                mu: None,
                sigma: None,
            },
            vec![real_param("P0", epsilon), positive_param("P1", delta)],
        )
    }

    #[test]
    fn transform_on_an_occasion_level_effect_compiles_and_resolves_its_kappa_index() {
        // Issue #191: a kappa is transformed like an eta. Pi/kappa_ids/eta_ids stay the raw
        // pre-transform latent's, exactly as for a subject-level declaration.
        let untransformed = load_value(&iov_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let plan = shash_on_kappa_cl(0.3, 1.2).compile().unwrap();
        assert_eq!(plan.eta_ids, untransformed.eta_ids);
        assert_eq!(
            plan.occasion_block.as_ref().unwrap().kappa_ids,
            untransformed.occasion_block.as_ref().unwrap().kappa_ids
        );
        assert_eq!(
            plan.occasion_block.as_ref().unwrap().pi,
            untransformed.occasion_block.as_ref().unwrap().pi
        );
        assert_eq!(plan.random_effect_transforms.len(), 1);
        let resolved = &plan.random_effect_transforms[0];
        assert_eq!(resolved.effect, SemanticId("KAPPA_CL".into()));
        assert_eq!(resolved.level, RandomEffectTransformLevel::Occasion);
        assert_eq!(resolved.effect_index, 0);
        // The reporting table must never let a kappa index masquerade as an eta index: the
        // `iov_lumped` masking entry point filters on subject-level declarations only.
        assert!(matches!(
            plan.with_transform_masked_definitions(&[0]),
            Cow::Borrowed(_)
        ));
    }

    #[test]
    fn transform_on_an_occasion_level_effect_passes_validate_and_compile_identically() {
        // `validate()` runs an occasion model through a merged subject-block view, so a kappa
        // declaration once passed there and failed only in the real `compile()`.
        assert!(shash_on_kappa_cl(0.3, 1.2).validate().is_ok());
        let mut unresolved = shash_on_kappa_cl(0.3, 1.2);
        unresolved.random_effect_transforms[0].effect = SemanticId("NOT_AN_EFFECT".into());
        assert!(matches!(
            unresolved.validate().unwrap_err(),
            MantraError::Validation(_)
        ));
        assert!(matches!(
            unresolved.compile().unwrap_err(),
            MantraError::Validation(_)
        ));
        // At most one declaration per effect, kappa included.
        let mut doubled = shash_on_kappa_cl(0.3, 1.2);
        let second = doubled.random_effect_transforms[0].clone();
        doubled
            .random_effect_transforms
            .push(RandomEffectTransformDeclaration {
                id: SemanticId("KAPPA_CL_TRANSFORM_2".into()),
                ..second
            });
        assert!(doubled.compile().is_err());
        assert!(doubled.validate().is_err());
    }

    #[test]
    fn kappa_transform_enters_the_individual_parameter_at_the_kappa_leaf_only() {
        // CL_i = CL * exp(ETA_CL + T(KAPPA_CL)); eta order is [ETA_CL, ETA_V, ETA_KA], CL = 4.
        // A wrong implementation that dropped the transform, applied it to ETA_CL instead, or
        // applied it to the sum ETA_CL + KAPPA_CL would each give a different CL_i here.
        let transforms: Vec<(RandomEffectTransform, Vec<PopulationParameter>)> = vec![
            (
                RandomEffectTransform::Shash {
                    epsilon: SemanticId("P0".into()),
                    delta: SemanticId("P1".into()),
                    mu: None,
                    sigma: None,
                },
                vec![real_param("P0", 0.3), positive_param("P1", 1.2)],
            ),
            (
                RandomEffectTransform::BoxCox {
                    lambda: SemanticId("P0".into()),
                },
                vec![real_param("P0", 0.4)],
            ),
            (
                RandomEffectTransform::HeavyTailTDist {
                    df: SemanticId("P0".into()),
                },
                vec![greater_than_param("P0", 6.0, 0.25)],
            ),
            (
                RandomEffectTransform::TukeyGH {
                    g: SemanticId("P0".into()),
                    h: SemanticId("P1".into()),
                    s: None,
                },
                vec![real_param("P0", 0.3), positive_param("P1", 0.2)],
            ),
        ];
        let eta = [0.1, -0.2, 0.05];
        for (transform, params) in transforms {
            let fixed: BTreeMap<SemanticId, f64> =
                params.iter().map(|p| (p.id.clone(), p.value)).collect();
            let plan = iov_model_with_transform_on_kappa_cl(transform.clone(), params)
                .compile()
                .unwrap();
            for kappa in [-0.9, -0.2, 0.0, 0.35, 1.1] {
                let transformed =
                    evaluate_random_effect_transform_value(&transform, &fixed, kappa).unwrap();
                let values = plan.individual_values_with_kappa(&eta, &[kappa]).unwrap();
                let expected = 4.0 * (eta[0] + transformed).exp();
                assert!(
                    (values.clearance - expected).abs() <= 1e-12 * expected,
                    "{transform:?} kappa={kappa}: {} vs {expected}",
                    values.clearance
                );
            }
        }
    }

    #[test]
    fn kappa_transform_derivatives_flow_through_the_second_order_kappa_path() {
        // d CL_i / d kappa = CL_i * T'(kappa) and d2 CL_i / d kappa2 = CL_i (T'^2 + T''), checked
        // against central differences of the plain value path at a nonzero-at-origin SHASH.
        let plan = shash_on_kappa_cl(0.3, 1.2).compile().unwrap();
        let eta = [0.1, -0.2, 0.05];
        let kappa = 0.4;
        let value = |k: f64| {
            plan.individual_values_with_kappa(&eta, &[k])
                .unwrap()
                .clearance
        };
        let h = 1e-4;
        let fd1 = (value(kappa + h) - value(kappa - h)) / (2.0 * h);
        let fd2 = (value(kappa + h) - 2.0 * value(kappa) + value(kappa - h)) / (h * h);
        let dual = plan
            .second_order_individual_values_with_kappa(&eta, &[kappa])
            .unwrap();
        let kappa_index = eta.len();
        let d1 = dual.clearance.eta_gradient[kappa_index];
        let d2 = dual.clearance.eta_hessian[kappa_index][kappa_index];
        assert!(
            (d1 - fd1).abs() < 1e-6 * fd1.abs().max(1.0),
            "{d1} vs {fd1}"
        );
        assert!(
            (d2 - fd2).abs() < 1e-4 * fd2.abs().max(1.0),
            "{d2} vs {fd2}"
        );
        // The transform's own contribution is visible: an untransformed kappa has CL_i'' = CL_i.
        assert!((d2 - dual.clearance.value).abs() > 1e-3);
    }

    fn model_with_shash_on_an_iov_lumped_group_eta(
        epsilon_value: f64,
        delta_value: f64,
    ) -> ScientificModel {
        let mut model = model_with_iov_lumped(valid_iov_lumped(), Vec::new());
        model.parameters.push(PopulationParameter {
            id: SemanticId("ETA_CL_OCC1_EPSILON".into()),
            value: epsilon_value,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Real,
            role: ParameterRole::Structural,
        });
        model.parameters.push(PopulationParameter {
            id: SemanticId("ETA_CL_OCC1_DELTA".into()),
            value: delta_value,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        });
        model.random_effect_transforms = vec![RandomEffectTransformDeclaration {
            id: SemanticId("ETA_CL_OCC1_SHASH".into()),
            effect: SemanticId("ETA_CL_OCC1".into()),
            transform: RandomEffectTransform::Shash {
                epsilon: SemanticId("ETA_CL_OCC1_EPSILON".into()),
                delta: SemanticId("ETA_CL_OCC1_DELTA".into()),
                mu: None,
                sigma: None,
            },
        }];
        model
    }

    #[test]
    fn shash_transform_on_an_iov_lumped_group_eta_compiles() {
        // A declared transform on an iov_lumped group eta is legal (issue #110): masking is
        // handled by `with_transform_masked_definitions`, not by rejecting the combination.
        assert!(model_with_shash_on_an_iov_lumped_group_eta(0.3, 1.2)
            .compile()
            .is_ok());
    }

    #[test]
    fn transform_masked_definitions_hard_zero_a_nonzero_at_origin_transform() {
        // ETA_CL_OCC1 has a SHASH transform with epsilon=0.3 != 0, so sinh(epsilon/delta) != 0:
        // naively seeding the raw leaf to zero and letting it flow through the transform (the
        // *old* masking convention, still correct for a plain untransformed eta) would leak that
        // nonzero constant into CL_i whenever OCC1 is the *inactive* group. With
        // `with_transform_masked_definitions`, it must contribute exactly zero instead.
        let epsilon = 0.3_f64;
        let delta = 1.2_f64;
        assert!(
            (epsilon / delta).sinh().abs() > 1e-6,
            "test is only meaningful if sinh(epsilon/delta) is nonzero"
        );
        let plan = model_with_shash_on_an_iov_lumped_group_eta(epsilon, delta)
            .compile()
            .unwrap();
        let occ1_index = plan
            .eta_ids
            .iter()
            .position(|id| *id == SemanticId("ETA_CL_OCC1".into()))
            .unwrap();
        let occ2_index = plan
            .eta_ids
            .iter()
            .position(|id| *id == SemanticId("ETA_CL_OCC2".into()))
            .unwrap();
        let mut eta = vec![0.0; plan.eta_ids.len()];
        eta[occ2_index] = 0.1; // OCC2 is the "active" group for this check.
        let masked_plan = plan.with_transform_masked_definitions(&[occ1_index]);
        let values = masked_plan.individual_values(&eta).unwrap();
        let cl_pop = plan
            .model
            .parameters
            .iter()
            .find(|p| p.id == SemanticId("CL".into()))
            .unwrap()
            .value;
        // CL_i = CL * exp(OCC1_masked_to_zero + OCC2 + OCC3_zero) = CL * exp(0.1) exactly — no
        // leaked sinh(epsilon/delta) contribution from the masked OCC1.
        assert!(
            (values.clearance / cl_pop - 0.1_f64.exp()).abs() < 1e-10,
            "CL_i/CL = {}, expected exp(0.1) with the masked SHASH-transformed OCC1 contributing \
exactly zero",
            values.clearance / cl_pop
        );
    }

    #[test]
    fn shash_transform_with_mu_and_sigma_composes_correctly() {
        let mut model = model_with_shash_on_eta_v(0.3, 1.2);
        model.parameters.push(PopulationParameter {
            id: SemanticId("ETA_V_MU".into()),
            value: 0.05,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Real,
            role: ParameterRole::Structural,
        });
        model.parameters.push(PopulationParameter {
            id: SemanticId("ETA_V_SIGMA".into()),
            value: 0.8,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        });
        let RandomEffectTransform::Shash { mu, sigma, .. } =
            &mut model.random_effect_transforms[0].transform
        else {
            unreachable!()
        };
        *mu = Some(SemanticId("ETA_V_MU".into()));
        *sigma = Some(SemanticId("ETA_V_SIGMA".into()));
        assert!(model.compile().is_ok());
    }

    fn real_param(id: &str, value: f64) -> PopulationParameter {
        PopulationParameter {
            id: SemanticId(id.into()),
            value,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Real,
            role: ParameterRole::Structural,
        }
    }

    fn positive_param(id: &str, value: f64) -> PopulationParameter {
        PopulationParameter {
            id: SemanticId(id.into()),
            value,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        }
    }

    fn greater_than_param(id: &str, value: f64, lower: f64) -> PopulationParameter {
        PopulationParameter {
            domain: ParameterDomain::GreaterThan { lower },
            ..real_param(id, value)
        }
    }

    fn model_with_transform_on_eta_v(
        transform: RandomEffectTransform,
        extra_params: Vec<PopulationParameter>,
    ) -> ScientificModel {
        let mut model = model_with_covariance_replication(Vec::new());
        model.parameters.extend(extra_params);
        model.random_effect_transforms = vec![RandomEffectTransformDeclaration {
            id: SemanticId("ETA_V_TRANSFORM".into()),
            effect: SemanticId("ETA_V".into()),
            transform,
        }];
        model
    }

    /// Compiles `model` and returns `V_i/V` at `z` for `ETA_V` with every other eta at zero —
    /// the shared evaluation shape every new-primitive closed-form test below uses.
    fn transformed_v_ratio(model: &ScientificModel, z: f64) -> f64 {
        let plan = model.compile().unwrap();
        let v_index = plan
            .eta_ids
            .iter()
            .position(|id| *id == SemanticId("ETA_V".into()))
            .unwrap();
        let mut eta = vec![0.0; plan.eta_ids.len()];
        eta[v_index] = z;
        let values = plan.individual_values(&eta).unwrap();
        let v_pop = plan
            .model
            .parameters
            .iter()
            .find(|p| p.id == SemanticId("V".into()))
            .unwrap()
            .value;
        values.volume / v_pop
    }

    #[test]
    fn box_cox_transform_matches_closed_form_away_from_the_switch() {
        let (lambda, z) = (0.4_f64, 0.5_f64);
        let model = model_with_transform_on_eta_v(
            RandomEffectTransform::BoxCox {
                lambda: SemanticId("LAMBDA".into()),
            },
            vec![real_param("LAMBDA", lambda)],
        );
        let expected = ((lambda * z).exp() - 1.0) / lambda;
        assert!(
            (transformed_v_ratio(&model, z).ln() - expected).abs() < 1e-10,
            "away from lambda=0, the direct formula and the stable composition must agree tightly"
        );
    }

    #[test]
    fn box_cox_transform_at_small_lambda_approaches_the_identity_limit() {
        let (lambda, z) = (1e-3_f64, 0.5_f64);
        let model = model_with_transform_on_eta_v(
            RandomEffectTransform::BoxCox {
                lambda: SemanticId("LAMBDA".into()),
            },
            vec![real_param("LAMBDA", lambda)],
        );
        // The analytic limit as lambda -> 0 is exactly `z`; at lambda=1e-3 the correction is
        // O(lambda) ~ 1e-3, so this must land within a generous but discriminating tolerance —
        // catastrophic cancellation in a naive (exp(lambda*z)-1)/lambda would instead lose most
        // or all precision here, not merely drift by ~1e-3.
        assert!(
            (transformed_v_ratio(&model, z).ln() - z).abs() < 5e-3,
            "small-lambda Box-Cox should be close to the identity, not corrupted by cancellation"
        );
    }

    #[test]
    fn box_cox_matches_finite_differences_straddling_the_switch_threshold() {
        // BOX_COX_SWITCH = 1e-2 on `x = lambda*z`; probe both branches (direct-formula and
        // Taylor-series) and confirm the value is continuous and the derivative w.r.t. lambda
        // matches a central finite difference on each side, not just at the boundary itself.
        let z = 1.0_f64;
        for lambda in [0.005_f64, 0.009, 0.011, 0.02] {
            let model = model_with_transform_on_eta_v(
                RandomEffectTransform::BoxCox {
                    lambda: SemanticId("LAMBDA".into()),
                },
                vec![real_param("LAMBDA", lambda)],
            );
            let h = 1e-6;
            let plus = model_with_transform_on_eta_v(
                RandomEffectTransform::BoxCox {
                    lambda: SemanticId("LAMBDA".into()),
                },
                vec![real_param("LAMBDA", lambda + h)],
            );
            let minus = model_with_transform_on_eta_v(
                RandomEffectTransform::BoxCox {
                    lambda: SemanticId("LAMBDA".into()),
                },
                vec![real_param("LAMBDA", lambda - h)],
            );
            let central = (transformed_v_ratio(&plus, z).ln()
                - transformed_v_ratio(&minus, z).ln())
                / (2.0 * h);
            // Exact d/dlambda[(exp(lambda*z)-1)/lambda] at fixed z, closed form via quotient rule.
            let exact =
                (z * (lambda * z).exp() * lambda - ((lambda * z).exp() - 1.0)) / lambda.powi(2);
            assert!(
                (central - exact).abs() < 1e-4,
                "lambda={lambda}: finite-difference {central} vs exact {exact}"
            );
            let _ = model; // compiled above only to exercise the ordinary (non-perturbed) path too
        }
    }

    /// Issue #190 RQ3: `heavy_tail` is rejected with its explanation, for every `nu` and domain
    /// (a declaration that would otherwise be valid is still refused).
    #[test]
    fn heavy_tail_transform_is_rejected() {
        for nu in [0.0, 0.36, 1.5] {
            let model = model_with_transform_on_eta_v(
                RandomEffectTransform::HeavyTail {
                    nu: SemanticId("NU".into()),
                },
                vec![greater_than_param("NU", nu, -1.0)],
            );
            match model.compile() {
                Err(MantraError::Unsupported(message)) => {
                    assert!(message.contains("heavy_tail_t_dist or shash"), "{message}")
                }
                other => panic!("heavy_tail must be rejected, got {other:?}"),
            }
        }
        let fixed = BTreeMap::from([(SemanticId("NU".into()), 0.36)]);
        assert!(evaluate_random_effect_transform_value(
            &RandomEffectTransform::HeavyTail {
                nu: SemanticId("NU".into())
            },
            &fixed,
            0.3
        )
        .is_err());
    }

    /// Issue #190: each shape parameter's declared domain must lie inside the set on which its
    /// transform is monotone in z. Pairs of (transform, rejected domain, accepted domain) around
    /// each tight bound: a check that still compared domains for exact equality, or that used
    /// `df > 0` / real `h`, fails here.
    #[test]
    fn transform_shape_domains_must_lie_inside_the_monotone_set() {
        let with_domain = |transform: RandomEffectTransform, id: &str, value, domain| {
            let parameter = PopulationParameter {
                domain,
                ..real_param(id, value)
            };
            let mut others = Vec::new();
            if let RandomEffectTransform::TukeyGH { .. } = transform {
                if id != "G" {
                    others.push(real_param("G", 0.3));
                }
                if id != "H" {
                    others.push(positive_param("H", 0.2));
                }
            }
            others.push(parameter);
            model_with_transform_on_eta_v(transform, others).compile()
        };
        let tukey = || RandomEffectTransform::TukeyGH {
            g: SemanticId("G".into()),
            h: SemanticId("H".into()),
            s: None,
        };
        let df = || RandomEffectTransform::HeavyTailTDist {
            df: SemanticId("DF".into()),
        };
        let rejected = [
            (tukey(), "H", 0.2, ParameterDomain::Real),
            (
                tukey(),
                "H",
                0.2,
                ParameterDomain::GreaterThan { lower: -0.1 },
            ),
            (df(), "DF", 5.0, ParameterDomain::Positive),
            (df(), "DF", 5.0, ParameterDomain::GreaterThan { lower: 0.1 }),
            (
                df(),
                "DF",
                5.0,
                ParameterDomain::Bounded {
                    lower: 0.2,
                    upper: 100.0,
                },
            ),
        ];
        for (transform, id, value, domain) in rejected {
            match with_domain(transform, id, value, domain) {
                Err(MantraError::Validation(message)) => {
                    assert!(message.contains("admissible set"), "{message}")
                }
                other => panic!("{id} with {domain:?} must be rejected, got {other:?}"),
            }
        }
        let accepted = [
            (tukey(), "H", 0.2, ParameterDomain::Positive),
            (tukey(), "H", 0.0, ParameterDomain::Nonnegative),
            (tukey(), "G", -0.3, ParameterDomain::Real),
            (
                df(),
                "DF",
                5.0,
                ParameterDomain::GreaterThan { lower: 0.25 },
            ),
            (
                df(),
                "DF",
                5.0,
                ParameterDomain::Bounded {
                    lower: 3.0,
                    upper: 100.0,
                },
            ),
        ];
        for (transform, id, value, domain) in accepted {
            with_domain(transform, id, value, domain)
                .unwrap_or_else(|e| panic!("{id} with {domain:?} must compile: {e}"));
        }
        // `nonnegative` contains its end point, so it fits only a closed bound (h's), never an
        // open one (delta's, s's).
        let nonnegative = ParameterDomain::Nonnegative;
        assert!(domain_lies_within(&nonnegative, Some(0.0), true));
        assert!(!domain_lies_within(&nonnegative, Some(0.0), false));
        assert!(domain_lies_within(
            &ParameterDomain::Positive,
            Some(0.0),
            false
        ));
        assert!(!domain_lies_within(
            &ParameterDomain::Real,
            Some(-1.0),
            false
        ));
        assert!(domain_lies_within(&ParameterDomain::Real, None, false));
    }

    #[test]
    fn heavy_tail_tdist_transform_matches_closed_form() {
        let (df, z) = (50.0_f64, 0.5_f64);
        let model = model_with_transform_on_eta_v(
            RandomEffectTransform::HeavyTailTDist {
                df: SemanticId("DF".into()),
            },
            vec![greater_than_param("DF", df, 0.25)],
        );
        let expected = z
            * (1.0
                + (z.powi(2) + 1.0) / (4.0 * df)
                + (5.0 * z.powi(4) + 16.0 * z.powi(2) + 3.0) / (96.0 * df.powi(2))
                + (3.0 * z.powi(6) + 19.0 * z.powi(4) + 17.0 * z.powi(2) - 15.0)
                    / (384.0 * df.powi(3)));
        assert!(
            (transformed_v_ratio(&model, z).ln() - expected).abs() < 1e-10,
            "heavy_tail_t_dist must match Pharmpy's Cornish-Fisher polynomial exactly"
        );
    }

    #[test]
    fn tukey_gh_transform_matches_closed_form() {
        let (g, h, s, z) = (0.3_f64, 0.2_f64, 1.5_f64, 0.4_f64);
        let model = model_with_transform_on_eta_v(
            RandomEffectTransform::TukeyGH {
                g: SemanticId("G".into()),
                h: SemanticId("H".into()),
                s: Some(SemanticId("S".into())),
            },
            vec![
                real_param("G", g),
                positive_param("H", h),
                positive_param("S", s),
            ],
        );
        let expected = s * ((g * z).exp() - 1.0) / g * (h * z * z / 2.0).exp();
        assert!(
            (transformed_v_ratio(&model, z).ln() - expected).abs() < 1e-10,
            "tukey_gh must match s*((exp(g*z)-1)/g)*exp(h*z^2/2) exactly"
        );
    }

    #[test]
    fn tukey_gh_transform_without_s_defaults_to_scale_one() {
        let (g, h, z) = (0.3_f64, 0.2_f64, 0.4_f64);
        let model = model_with_transform_on_eta_v(
            RandomEffectTransform::TukeyGH {
                g: SemanticId("G".into()),
                h: SemanticId("H".into()),
                s: None,
            },
            vec![real_param("G", g), positive_param("H", h)],
        );
        let expected = ((g * z).exp() - 1.0) / g * (h * z * z / 2.0).exp();
        assert!(
            (transformed_v_ratio(&model, z).ln() - expected).abs() < 1e-10,
            "omitted s must behave exactly as s=1, not appear as a literal multiply-by-1 node"
        );
    }

    #[test]
    fn evaluate_random_effect_transform_value_matches_the_expression_graph_desugaring() {
        // `evaluate_random_effect_transform_value` (used for diagnostics reporting) is a
        // separate, independently-written implementation of the same five formulas the
        // Expression-graph desugaring uses for fitting — this cross-checks the two agree, for
        // every transform kind, rather than trusting the reporting path by inspection alone.
        let z = 0.37_f64;
        let cases: Vec<(RandomEffectTransform, Vec<PopulationParameter>)> = vec![
            (
                RandomEffectTransform::Shash {
                    epsilon: SemanticId("P0".into()),
                    delta: SemanticId("P1".into()),
                    mu: None,
                    sigma: None,
                },
                vec![real_param("P0", 0.3), positive_param("P1", 1.2)],
            ),
            (
                RandomEffectTransform::BoxCox {
                    lambda: SemanticId("P0".into()),
                },
                vec![real_param("P0", 0.4)],
            ),
            (
                RandomEffectTransform::HeavyTailTDist {
                    df: SemanticId("P0".into()),
                },
                vec![greater_than_param("P0", 50.0, 0.25)],
            ),
            (
                RandomEffectTransform::TukeyGH {
                    g: SemanticId("P0".into()),
                    h: SemanticId("P1".into()),
                    s: Some(SemanticId("P2".into())),
                },
                vec![
                    real_param("P0", 0.3),
                    positive_param("P1", 0.2),
                    positive_param("P2", 1.5),
                ],
            ),
        ];
        for (transform, params) in cases {
            let fixed: BTreeMap<SemanticId, f64> =
                params.iter().map(|p| (p.id.clone(), p.value)).collect();
            let model = model_with_transform_on_eta_v(transform.clone(), params);
            let from_graph = transformed_v_ratio(&model, z).ln();
            let from_direct =
                evaluate_random_effect_transform_value(&transform, &fixed, z).unwrap();
            assert!(
                (from_graph - from_direct).abs() < 1e-10,
                "{transform:?}: graph={from_graph}, direct={from_direct}"
            );
        }
    }

    #[test]
    fn parameter_domain_validation_and_coordinate_round_trip() {
        let positive = ParameterDomain::Positive;
        assert!(positive.validate_value(1.5).is_ok());
        assert!(positive.validate_value(0.0).is_err());
        assert!(positive.validate_value(-1.0).is_err());
        let coord = positive.to_coordinate(1.5).unwrap();
        assert!((positive.from_coordinate(coord).unwrap() - 1.5).abs() < 1e-12);

        let real = ParameterDomain::Real;
        assert!(real.validate_value(0.0).is_ok());
        assert!(real.validate_value(-5.2).is_ok());
        let coord_real = real.to_coordinate(-5.2).unwrap();
        assert_eq!(real.from_coordinate(coord_real).unwrap(), -5.2);

        let bounded = ParameterDomain::Bounded {
            lower: 0.0,
            upper: 1.0,
        };
        assert!(bounded.validate_value(0.5).is_ok());
        assert!(bounded.validate_value(0.0).is_err());
        assert!(bounded.validate_value(1.0).is_err());
        assert!(bounded.validate_value(1.5).is_err());
        assert!(bounded.validate_value(-0.5).is_err());

        // Round-trip across several interior values
        for &val in &[0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99] {
            let c = bounded.to_coordinate(val).unwrap();
            let recovered = bounded.from_coordinate(c).unwrap();
            assert!(
                (recovered - val).abs() < 1e-12,
                "val {val} recovered as {recovered}"
            );
        }

        // Invalid bounds
        let invalid_bnd = ParameterDomain::Bounded {
            lower: 5.0,
            upper: 2.0,
        };
        assert!(invalid_bnd.validate_value(3.0).is_err());

        let greater_than = ParameterDomain::GreaterThan { lower: -1.0 };
        assert!(greater_than.validate_value(-0.999).is_ok());
        assert!(greater_than.validate_value(0.0).is_ok());
        assert!(greater_than.validate_value(-1.0).is_err());
        assert!(greater_than.validate_value(-2.0).is_err());
        assert!(ParameterDomain::GreaterThan { lower: f64::NAN }
            .validate_value(0.0)
            .is_err());
        for &val in &[-0.99, -0.5, 0.0, 0.36, 3.0, 1e3] {
            let c = greater_than.to_coordinate(val).unwrap();
            assert!(((c.exp() - 1.0) - val).abs() < 1e-12 * val.abs().max(1.0));
            let recovered = greater_than.from_coordinate(c).unwrap();
            assert!(
                (recovered - val).abs() < 1e-12 * val.abs().max(1.0),
                "val {val} recovered as {recovered}"
            );
        }
        // A coordinate far enough below zero that `lower + exp(c)` rounds to `lower` must still
        // land strictly inside the open domain.
        let deep = greater_than.from_coordinate(-60.0).unwrap();
        assert!(greater_than.validate_value(deep).is_ok());
        assert_eq!(greater_than.chart_name(), "shifted_log_greater_than");
        assert_eq!(greater_than.coordinate_label("NU"), "log_shifted_NU");

        // Square chart (issue #190): p = 0 is the finite coordinate 0; theta and -theta are the
        // same point, with theta >= 0 canonical.
        let nonnegative = ParameterDomain::Nonnegative;
        assert!(nonnegative.validate_value(0.0).is_ok());
        assert!(nonnegative.validate_value(-1e-12).is_err());
        assert_eq!(nonnegative.to_coordinate(0.0).unwrap(), 0.0);
        for &val in &[0.0, 1e-8, 0.075, 1.0, 25.0] {
            let c = nonnegative.to_coordinate(val).unwrap();
            assert!(c >= 0.0);
            assert!((nonnegative.from_coordinate(c).unwrap() - val).abs() < 1e-12 * val.max(1.0));
            assert_eq!(
                nonnegative.from_coordinate(-c).unwrap(),
                nonnegative.from_coordinate(c).unwrap()
            );
        }
        assert_eq!(nonnegative.canonical_fixed_coordinate(-0.3), 0.3);
        assert_eq!(ParameterDomain::Real.canonical_fixed_coordinate(-0.3), -0.3);
        assert_eq!(
            nonnegative.coordinate_derivatives(0.09),
            (0.6, 2.0, 0.0, 0.0)
        );
        assert_eq!(nonnegative.chart_name(), "square_nonnegative");
        assert_eq!(nonnegative.coordinate_label("H"), "sqrt_H");
    }

    #[test]
    fn parameter_domain_derivatives_match_finite_differences() {
        let bounded = ParameterDomain::Bounded {
            lower: 2.0,
            upper: 10.0,
        };
        for &val in &[2.5, 5.0, 6.0, 8.5, 9.5] {
            let (d1, d2, d3, d4) = bounded.coordinate_derivatives(val);
            let theta = bounded.to_coordinate(val).unwrap();
            let h = 1e-4;

            // 1st derivative via central difference of from_coordinate
            let f_plus = bounded.from_coordinate(theta + h).unwrap();
            let f_minus = bounded.from_coordinate(theta - h).unwrap();
            let fd_d1 = (f_plus - f_minus) / (2.0 * h);
            assert!(
                (d1 - fd_d1).abs() < 1e-6,
                "d1 mismatch: exact {d1} vs fd {fd_d1}"
            );

            // 2nd derivative via central difference of 1st derivative
            let d1_plus = bounded.coordinate_derivatives(f_plus).0;
            let d1_minus = bounded.coordinate_derivatives(f_minus).0;
            let fd_d2 = (d1_plus - d1_minus) / (2.0 * h);
            assert!(
                (d2 - fd_d2).abs() < 1e-5,
                "d2 mismatch: exact {d2} vs fd {fd_d2}"
            );

            // 3rd derivative via central difference of 2nd derivative
            let d2_plus = bounded.coordinate_derivatives(f_plus).1;
            let d2_minus = bounded.coordinate_derivatives(f_minus).1;
            let fd_d3 = (d2_plus - d2_minus) / (2.0 * h);
            assert!(
                (d3 - fd_d3).abs() < 1e-4,
                "d3 mismatch: exact {d3} vs fd {fd_d3}"
            );

            // 4th derivative via central difference of 3rd derivative
            let d3_plus = bounded.coordinate_derivatives(f_plus).2;
            let d3_minus = bounded.coordinate_derivatives(f_minus).2;
            let fd_d4 = (d3_plus - d3_minus) / (2.0 * h);
            assert!(
                (d4 - fd_d4).abs() < 1e-3,
                "d4 mismatch: exact {d4} vs fd {fd_d4}"
            );
        }
    }

    #[test]
    fn greater_than_derivatives_match_finite_differences() {
        let domain = ParameterDomain::GreaterThan { lower: 0.25 };
        for &val in &[0.26, 0.5, 4.0, 30.0] {
            let theta = domain.to_coordinate(val).unwrap();
            let h = 1e-4;
            let at = |t: f64| domain.from_coordinate(t).unwrap();
            let (d1, d2, d3, d4) = domain.coordinate_derivatives(val);
            let fd = |order: usize| {
                let select = |v: f64| match order {
                    0 => v,
                    1 => domain.coordinate_derivatives(v).0,
                    2 => domain.coordinate_derivatives(v).1,
                    _ => domain.coordinate_derivatives(v).2,
                };
                (select(at(theta + h)) - select(at(theta - h))) / (2.0 * h)
            };
            let scale = (val - 0.25).max(1.0);
            for (order, exact) in [(0, d1), (1, d2), (2, d3), (3, d4)] {
                let numeric = fd(order);
                assert!(
                    (exact - numeric).abs() < 1e-6 * scale,
                    "order {} at {val}: exact {exact} vs fd {numeric}",
                    order + 1
                );
            }
        }
    }

    #[test]
    fn model_compiles_and_fits_with_greater_than_parameter() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        // CL_i = CL * exp(eta) * (1 + SHIFT) with SHIFT in (-1, inf): the shifted chart must
        // round-trip SHIFT's value through the fixed coordinates and carry sensitivities.
        package
            .scientific_model
            .parameters
            .push(PopulationParameter {
                id: SemanticId("SHIFT".into()),
                value: -0.4,
                unit: Unit { symbol: "1".into() },
                domain: ParameterDomain::GreaterThan { lower: -1.0 },
                role: ParameterRole::Structural,
            });
        package.scientific_model.individual_parameters[0].expression = Expression::Multiply {
            args: vec![
                package.scientific_model.individual_parameters[0]
                    .expression
                    .clone(),
                Expression::Add {
                    args: vec![
                        Expression::Constant { value: 1.0 },
                        Expression::Fixed {
                            id: SemanticId("SHIFT".into()),
                        },
                    ],
                },
            ],
        };
        let plan = package
            .compile()
            .expect("model with greater_than parameter should compile");
        let coords = plan.fixed_coordinates();
        assert_eq!(coords.len(), 4);
        assert!((coords[3] - 0.6_f64.ln()).abs() < 1e-12);
        let labels = plan.fixed_coordinate_labels();
        assert_eq!(labels[3], "log_shifted_SHIFT");
        let perturbed = plan.with_fixed_coordinates(&coords).unwrap();
        assert!(
            (perturbed
                .parameter_value(&SemanticId("SHIFT".into()))
                .unwrap()
                + 0.4)
                .abs()
                < 1e-12
        );

        // d CL_i / d coordinate = CL_i / (1 + SHIFT) * (SHIFT - lower) = CL_i on this chart at
        // any SHIFT (since 1 + SHIFT == SHIFT - (-1)); a plain log chart would give
        // CL_i * SHIFT / (1 + SHIFT) instead.
        let eta = vec![0.0; plan.eta_dimension()];
        let diff = plan.differentiated_individual_values(&eta).unwrap();
        let clearance = diff.clearance.value;
        assert!((diff.clearance.fixed_log_derivatives[3] - clearance).abs() < 1e-10 * clearance);
        let higher = plan.joint_higher_order_individual_values(&eta).unwrap();
        assert_eq!(higher.clearance.d1.len(), 4 + plan.eta_dimension());
    }

    #[test]
    fn nonnegative_structural_parameter_uses_the_square_chart_and_residuals_stay_log() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        // CL_i = CL * exp(eta) * (1 + H) with H >= 0: H = 0 must compile and be reachable.
        package
            .scientific_model
            .parameters
            .push(PopulationParameter {
                id: SemanticId("H".into()),
                value: 0.0,
                unit: Unit { symbol: "1".into() },
                domain: ParameterDomain::Nonnegative,
                role: ParameterRole::Structural,
            });
        package.scientific_model.individual_parameters[0].expression = Expression::Multiply {
            args: vec![
                package.scientific_model.individual_parameters[0]
                    .expression
                    .clone(),
                Expression::Add {
                    args: vec![
                        Expression::Constant { value: 1.0 },
                        Expression::Fixed {
                            id: SemanticId("H".into()),
                        },
                    ],
                },
            ],
        };
        let plan = package.compile().expect("structural nonnegative compiles");
        assert_eq!(plan.fixed_coordinates()[3], 0.0);
        assert_eq!(plan.fixed_coordinate_labels()[3], "sqrt_H");
        let moved = plan.with_fixed_coordinates(&[
            plan.fixed_coordinates()[0],
            plan.fixed_coordinates()[1],
            plan.fixed_coordinates()[2],
            -0.5,
        ]);
        let moved = moved.unwrap();
        assert!((moved.parameter_value(&SemanticId("H".into())).unwrap() - 0.25).abs() < 1e-15);
        // d CL_i / d theta_H = CL_i / (1 + H) * 2 sqrt(H) at the canonical theta = 0.5.
        let eta = vec![0.0; moved.eta_dimension()];
        let diff = moved.differentiated_individual_values(&eta).unwrap();
        let clearance = diff.clearance.value;
        let expected = clearance / 1.25 * 1.0;
        assert!((diff.clearance.fixed_log_derivatives[3] - expected).abs() < 1e-10 * clearance);
        // The legacy fixture's residual scales are declared nonnegative: they stay log-charted.
        assert!(plan
            .residual_coordinate_labels()
            .iter()
            .all(|label| label.starts_with("log_")));
        assert_eq!(plan.residual_chart_description(), "log-positive");
    }

    #[test]
    fn built_in_scale_residuals_must_declare_a_nonnegative_domain() {
        // The legacy fixture's residual scales feed built-in normal likelihoods, which are
        // undefined for a negative scale: a `real` or negative-reaching `bounded` declaration is
        // an explicit error, not a NaN at the first record.
        for domain in [
            ParameterDomain::Real,
            ParameterDomain::Bounded {
                lower: -1.0,
                upper: 1.0,
            },
            ParameterDomain::GreaterThan { lower: -0.5 },
        ] {
            let mut package = load_model_package(legacy_fixture()).unwrap().package;
            let residual = package
                .scientific_model
                .parameters
                .iter_mut()
                .find(|p| p.role == ParameterRole::Residual)
                .unwrap();
            residual.domain = domain;
            match package.compile() {
                Err(MantraError::Validation(message)) => {
                    assert!(message.contains("not contained in [0, inf)"), "{message}")
                }
                other => panic!("expected Validation for {domain:?}, got {other:?}"),
            }
        }
        // A scale that is nonnegative everywhere on a non-log chart is accepted.
        for domain in [
            ParameterDomain::Bounded {
                lower: 0.0,
                upper: 2.0,
            },
            ParameterDomain::GreaterThan { lower: 0.0 },
        ] {
            let mut package = load_model_package(legacy_fixture()).unwrap().package;
            for p in package
                .scientific_model
                .parameters
                .iter_mut()
                .filter(|p| p.role == ParameterRole::Residual)
            {
                p.domain = domain;
                p.value = 0.7;
            }
            package
                .compile()
                .unwrap_or_else(|e| panic!("{domain:?}: {e}"));
        }
    }

    /// A `custom` endpoint whose single residual parameter `SHAPE` has the given `domain`/`value`.
    fn custom_residual_package(domain: ParameterDomain, value: f64) -> ModelPackage {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        let residual = package
            .scientific_model
            .parameters
            .iter_mut()
            .filter(|p| p.role == ParameterRole::Residual)
            .collect::<Vec<_>>();
        let keep = residual[0].id.clone();
        drop(residual);
        package
            .scientific_model
            .parameters
            .retain(|p| p.role != ParameterRole::Residual || p.id == keep);
        let parameter = package
            .scientific_model
            .parameters
            .iter_mut()
            .find(|p| p.id == keep)
            .unwrap();
        parameter.domain = domain;
        parameter.value = value;
        package.scientific_model.endpoints[0].likelihood = ObservationLikelihood::Custom {
            parameters: vec![keep.clone()],
            observed_nll: Expression::Multiply {
                args: vec![
                    Expression::Fixed { id: keep },
                    Expression::Add {
                        args: vec![Expression::Prediction, Expression::Observation],
                    },
                ],
            },
            censored_nll: None,
            right_censored_nll: None,
            interval_censored_nll: None,
            fisher_weight: None,
            expected_observation: None,
        };
        package
    }

    #[test]
    fn residual_chart_derivatives_match_finite_differences_on_every_declared_domain() {
        // `residual_chart_derivatives` must be the derivatives of the map coordinate -> natural
        // value that `with_residual_log_coordinates` actually applies. A log-chart Jacobian
        // (`sigma`) reused for a bounded/real/shifted parameter fails every case but the first.
        let cases = [
            (ParameterDomain::Positive, 0.8, "log_"),
            (
                ParameterDomain::Bounded {
                    lower: -1.0,
                    upper: 3.0,
                },
                0.4,
                "logit_",
            ),
            (ParameterDomain::Real, -1.3, ""),
            (
                ParameterDomain::GreaterThan { lower: -2.0 },
                0.5,
                "log_shifted_",
            ),
        ];
        for (domain, value, label_prefix) in cases {
            let plan = custom_residual_package(domain, value)
                .compile()
                .unwrap_or_else(|e| panic!("{domain:?}: {e}"));
            let chart = plan.residual_chart_derivatives();
            assert_eq!(chart.len(), 1);
            let coordinate = plan.residual_log_coordinates()[0];
            assert!(
                plan.residual_coordinate_labels()[0].starts_with(label_prefix),
                "{domain:?}: {:?}",
                plan.residual_coordinate_labels()
            );
            let natural = |theta: f64| {
                plan.with_residual_log_coordinates(&[theta])
                    .unwrap()
                    .residual_parameter_values()[0]
                    .1
            };
            let h = 1e-3;
            let d1 = (natural(coordinate + h) - natural(coordinate - h)) / (2.0 * h);
            let d2 = (natural(coordinate + h) - 2.0 * natural(coordinate)
                + natural(coordinate - h))
                / (h * h);
            assert!((natural(coordinate) - value).abs() < 1e-12, "{domain:?}");
            assert!(
                (chart[0].0 - d1).abs() < 1e-6 * d1.abs().max(1.0),
                "{domain:?}: d1 {} vs finite difference {d1}",
                chart[0].0
            );
            assert!(
                (chart[0].1 - d2).abs() < 1e-4 * d2.abs().max(1.0),
                "{domain:?}: d2 {} vs finite difference {d2}",
                chart[0].1
            );
        }
        // A non-log chart is genuinely different from `sigma`, so the finite-difference checks
        // above discriminate: the bounded chart's Jacobian is not the parameter value.
        let bounded = custom_residual_package(
            ParameterDomain::Bounded {
                lower: -1.0,
                upper: 3.0,
            },
            0.4,
        )
        .compile()
        .unwrap();
        assert!((bounded.residual_chart_derivatives()[0].0 - 0.4).abs() > 0.1);
    }

    #[test]
    fn log_charted_residual_parameter_domains_compile() {
        for domain in [ParameterDomain::Positive, ParameterDomain::Nonnegative] {
            let mut package = load_model_package(legacy_fixture()).unwrap().package;
            for p in package
                .scientific_model
                .parameters
                .iter_mut()
                .filter(|p| p.role == ParameterRole::Residual)
            {
                p.domain = domain;
            }
            package.compile().unwrap();
        }
    }

    #[test]
    fn model_compiles_and_fits_with_bounded_parameter() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        // Introduce a bounded bioavailability parameter F in (0, 1)
        package
            .scientific_model
            .parameters
            .push(PopulationParameter {
                id: SemanticId("F1".into()),
                value: 0.8,
                unit: Unit { symbol: "1".into() },
                domain: ParameterDomain::Bounded {
                    lower: 0.0,
                    upper: 1.0,
                },
                role: ParameterRole::Structural,
            });
        // Multiply clearance by F1 to ensure it flows through the expression graph
        package.scientific_model.individual_parameters[0].expression = Expression::Multiply {
            args: vec![
                package.scientific_model.individual_parameters[0]
                    .expression
                    .clone(),
                Expression::Fixed {
                    id: SemanticId("F1".into()),
                },
            ],
        };

        let plan = package
            .compile()
            .expect("model with bounded parameter should compile");
        let coords = plan.fixed_coordinates();
        assert_eq!(coords.len(), 4); // CL, V, Ka, F1

        let perturbed = plan.with_fixed_coordinates(&coords).unwrap();
        assert!((perturbed.parameter_value(&SemanticId("F1".into())).unwrap() - 0.8).abs() < 1e-12);

        // Sensitivities through 4th order execute cleanly
        let eta = vec![0.0; plan.eta_dimension()];
        let diff = plan.differentiated_individual_values(&eta).unwrap();
        assert_eq!(diff.clearance.fixed_log_derivatives.len(), 4);

        let second = plan.joint_second_order_individual_values(&eta).unwrap();
        assert_eq!(second.clearance.gradient.len(), 4 + plan.eta_dimension());

        let higher = plan.joint_higher_order_individual_values(&eta).unwrap();
        assert_eq!(higher.clearance.d1.len(), 4 + plan.eta_dimension());
    }

    #[test]
    fn custom_and_convenience_likelihood_compilation_and_validation() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        // Poisson
        package.scientific_model.endpoints[0].likelihood = ObservationLikelihood::Poisson;
        let plan_poisson = package.compile().expect("Poisson likelihood compiles");
        assert!(plan_poisson.residual_parameter_ids().is_empty());
        assert!(plan_poisson.residual_log_coordinates().is_empty());
        match &plan_poisson.endpoints[0].residual {
            ResidualError::Custom(c) => {
                assert_eq!(c.family, LikelihoodFamily::Poisson);
                assert_eq!(c.parameter_ids.len(), 0);
            }
            _ => panic!("expected Custom residual error"),
        }

        // Negative Binomial
        package.scientific_model.endpoints[0].likelihood =
            ObservationLikelihood::NegativeBinomial {
                alpha: SemanticId("SIGMA_PROP".into()),
            };
        let plan_nb = package
            .compile()
            .expect("NegativeBinomial likelihood compiles");
        assert_eq!(
            plan_nb.residual_parameter_ids(),
            vec![SemanticId("SIGMA_PROP".into())]
        );
        match &plan_nb.endpoints[0].residual {
            ResidualError::Custom(c) => {
                assert_eq!(c.family, LikelihoodFamily::NegativeBinomial);
                assert_eq!(c.parameter_ids.len(), 1);
            }
            _ => panic!("expected Custom residual error"),
        }

        // Invalid leaf in individual parameter
        let mut bad_package = package.clone();
        bad_package.scientific_model.individual_parameters[0].expression = Expression::Prediction;
        assert!(bad_package.compile().is_err());

        // Invalid random effect in custom likelihood
        let mut bad_custom = package.clone();
        bad_custom.scientific_model.endpoints[0].likelihood = ObservationLikelihood::Custom {
            parameters: vec![],
            observed_nll: Expression::RandomEffect {
                id: SemanticId("ETA_CL".into()),
            },
            censored_nll: None,
            right_censored_nll: None,
            interval_censored_nll: None,
            fisher_weight: None,
            expected_observation: None,
        };
        assert!(bad_custom.compile().is_err());
    }

    #[test]
    fn likelihood_families_are_typed_and_declare_their_expected_information_support() {
        let base = load_model_package(legacy_fixture()).unwrap().package;
        let compile_with = |likelihood: ObservationLikelihood| {
            let mut package = base.clone();
            package.scientific_model.endpoints[0].likelihood = likelihood;
            package.compile().unwrap()
        };
        let custom = |fisher_weight: Option<Expression>| ObservationLikelihood::Custom {
            parameters: vec![],
            observed_nll: Expression::Prediction,
            censored_nll: None,
            right_censored_nll: None,
            interval_censored_nll: None,
            fisher_weight,
            expected_observation: None,
        };
        let family_of = |plan: &ExecutableModelPlan| match &plan.endpoints[0].residual {
            ResidualError::Custom(c) => (c.family, c.expected_information),
            other => panic!("expected a custom residual, got {other:?}"),
        };
        for (likelihood, family) in [
            (ObservationLikelihood::Poisson, LikelihoodFamily::Poisson),
            (
                ObservationLikelihood::ExponentialTte,
                LikelihoodFamily::ExponentialTte,
            ),
            (
                ObservationLikelihood::BernoulliLogit,
                LikelihoodFamily::BernoulliLogit,
            ),
        ] {
            assert_eq!(
                family_of(&compile_with(likelihood)),
                (family, ExpectedInformationSupport::ClosedForm)
            );
        }
        // A plain `custom` is `UserDefined`, and its expected-information status follows what it
        // supplied: an explicit `fisher_weight` is a closed form, its absence is the legacy unit
        // weight — declared, not inherited silently.
        assert_eq!(
            family_of(&compile_with(custom(Some(const_expr(2.0))))),
            (
                LikelihoodFamily::UserDefined,
                ExpectedInformationSupport::ClosedForm
            )
        );
        let unit = compile_with(custom(None));
        assert_eq!(
            family_of(&unit),
            (
                LikelihoodFamily::UserDefined,
                ExpectedInformationSupport::UnitWeightDefault
            )
        );
        unit.require_expected_information("test").unwrap();

        // `require_expected_information` names the endpoint and the reason for an unsupported one.
        let mut unsupported = unit.clone();
        if let ResidualError::Custom(c) = &mut unsupported.endpoints[0].residual {
            c.expected_information = ExpectedInformationSupport::Unsupported("no closed form");
        }
        match unsupported.require_expected_information("residual information") {
            Err(MantraError::Unsupported(message)) => {
                assert!(message.contains("residual information"), "{message}");
                assert!(message.contains("no closed form"), "{message}");
                assert!(
                    message.contains(&unsupported.endpoints[0].id.0),
                    "{message}"
                );
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
        // The Gaussian kinds always have a closed form.
        let gaussian = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap();
        assert_eq!(
            gaussian.endpoints[0]
                .residual
                .expected_information_support(),
            ExpectedInformationSupport::ClosedForm
        );
    }

    /// The legacy fixture's endpoint given a `distribution` likelihood parsed from wire JSON, with
    /// the fixture's two residual parameters reshaped by `reshape`.
    fn distribution_package(
        likelihood: serde_json::Value,
        reshape: impl Fn(&mut PopulationParameter),
    ) -> ModelPackage {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.endpoints[0].likelihood =
            serde_json::from_value(likelihood).expect("distribution wire form parses");
        for parameter in package
            .scientific_model
            .parameters
            .iter_mut()
            .filter(|p| p.role == ParameterRole::Residual)
        {
            reshape(parameter);
        }
        package
    }

    fn residual_ids_of(package: &ModelPackage) -> Vec<String> {
        package
            .compile()
            .unwrap()
            .residual_parameter_ids()
            .into_iter()
            .map(|id| id.0)
            .collect()
    }

    #[test]
    fn distribution_likelihoods_compile_with_canonical_residual_order() {
        let residual_names: Vec<String> = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .scientific_model
            .parameters
            .iter()
            .filter(|p| p.role == ParameterRole::Residual)
            .map(|p| p.id.0.clone())
            .collect();
        let (a, b) = (residual_names[0].clone(), residual_names[1].clone());
        // `student_t(nu, mu, sigma)`: residual coordinates follow the family's parameter order
        // (nu, then sigma), not the alphabetical order of the JSON keys or the declaration order.
        let package = distribution_package(
            serde_json::json!({
                "kind": "distribution", "family": "student_t",
                "parameters": {
                    "sigma": {"residual": {"id": a}},
                    "mu": {"prediction": {}},
                    "nu": {"residual": {"id": b}},
                }
            }),
            |_| {},
        );
        assert_eq!(residual_ids_of(&package), vec![b.clone(), a.clone()]);
        let plan = package.compile().unwrap();
        let ResidualError::Custom(custom) = &plan.endpoints[0].residual else {
            panic!("expected a library likelihood")
        };
        assert_eq!(
            custom.family,
            LikelihoodFamily::Distribution(DistributionFamily::StudentT)
        );
        assert_eq!(
            custom.expected_information,
            ExpectedInformationSupport::ClosedForm
        );
        // Canonical order (nu, mu, sigma): nu and sigma resolve to the residual values, mu to the
        // prediction (identity link by default).
        let values = plan.residual_parameter_values();
        let (nu, sigma) = (values[0].1, values[1].1);
        assert_eq!(
            custom.distribution_parameters(3.5),
            Some(vec![nu, 3.5, sigma])
        );
    }

    #[test]
    fn distribution_links_and_probability_residuals_compile() {
        let residual = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .scientific_model
            .parameters
            .iter()
            .find(|p| p.role == ParameterRole::Residual)
            .unwrap()
            .id
            .0
            .clone();
        // beta_proportion: mu through a logit link, kappa a residual.
        let package = distribution_package(
            serde_json::json!({
                "kind": "distribution", "family": "beta_proportion",
                "parameters": {
                    "mu": {"prediction": {"link": "logit"}},
                    "kappa": {"residual": {"id": residual}},
                }
            }),
            |_| {},
        );
        let plan = package.compile().unwrap();
        let ResidualError::Custom(custom) = &plan.endpoints[0].residual else {
            panic!()
        };
        let parameters = custom.distribution_parameters(0.0).unwrap();
        assert!((parameters[0] - 0.5).abs() < 1e-15, "expit(0) = 1/2");
        // A probability as a residual parameter: bounded(0, 1) on a real chart (Stage 1). Bernoulli
        // theta is a residual and the prediction drives nothing, so it is rejected; binding the
        // prediction to a `mu`-like parameter elsewhere is what makes a likelihood well posed.
        let no_prediction = distribution_package(
            serde_json::json!({
                "kind": "distribution", "family": "bernoulli",
                "parameters": {"theta": {"residual": {"id": residual}}}
            }),
            |p| {
                p.domain = ParameterDomain::Bounded {
                    lower: 0.0,
                    upper: 1.0,
                };
                p.value = 0.4;
            },
        );
        match no_prediction.compile() {
            Err(MantraError::Validation(message)) => {
                assert!(
                    message.contains("binds no parameter to the prediction"),
                    "{message}"
                )
            }
            other => panic!("expected Validation, got {other:?}"),
        }
        // A real-domain residual is legal as a location shift (identity chart).
        let shift = distribution_package(
            serde_json::json!({
                "kind": "distribution", "family": "normal",
                "parameters": {
                    "mu": {"residual": {"id": residual}},
                    "sigma": {"prediction": {"link": "log"}},
                }
            }),
            |p| {
                p.domain = ParameterDomain::Real;
                p.value = -0.2;
            },
        );
        let plan = shift.compile().unwrap();
        assert_eq!(plan.residual_chart_derivatives()[0], (1.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn distribution_bindings_are_validated() {
        let names: Vec<String> = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .scientific_model
            .parameters
            .iter()
            .filter(|p| p.role == ParameterRole::Residual)
            .map(|p| p.id.0.clone())
            .collect();
        let r = names[0].clone();
        let cases: Vec<(&str, serde_json::Value, &str)> = vec![
            (
                "unknown parameter",
                serde_json::json!({"kind": "distribution", "family": "normal", "parameters": {
                    "mu": {"prediction": {}}, "sigma": {"residual": {"id": r}}, "tau": {"constant": {"value": 1.0}}}}),
                "unknown parameter tau",
            ),
            (
                "missing parameter",
                serde_json::json!({"kind": "distribution", "family": "normal", "parameters": {
                    "mu": {"prediction": {}}}}),
                "parameter sigma is not bound",
            ),
            (
                "log link on a real parameter",
                serde_json::json!({"kind": "distribution", "family": "normal", "parameters": {
                    "mu": {"prediction": {"link": "log"}}, "sigma": {"residual": {"id": r}}}}),
                "link cannot bind parameter mu",
            ),
            (
                "logit link on a positive parameter",
                serde_json::json!({"kind": "distribution", "family": "normal", "parameters": {
                    "mu": {"prediction": {}}, "sigma": {"prediction": {"link": "logit"}}}}),
                "link cannot bind parameter sigma",
            ),
            (
                "support parameter must be constant",
                serde_json::json!({"kind": "distribution", "family": "binomial", "parameters": {
                    "n": {"residual": {"id": r}}, "theta": {"prediction": {"link": "logit"}}}}),
                "must be a constant",
            ),
            (
                "non-integer trial count",
                serde_json::json!({"kind": "distribution", "family": "binomial", "parameters": {
                    "n": {"constant": {"value": 2.5}}, "theta": {"prediction": {"link": "logit"}}}}),
                "must be a positive integer",
            ),
            (
                "unbound ordinal cutpoint increments",
                serde_json::json!({"kind": "distribution", "family": "ordered_logistic", "parameters": {
                    "eta": {"prediction": {}}, "c1": {"constant": {"value": 0.0}}}}),
                "at least three categories",
            ),
        ];
        for (label, likelihood, expected) in cases {
            match distribution_package(likelihood, |_| {}).compile() {
                Err(MantraError::Validation(message)) => {
                    assert!(message.contains(expected), "{label}: {message}")
                }
                other => panic!("{label}: expected Validation, got {other:?}"),
            }
        }
        // A residual parameter must declare a domain inside the family parameter's admissible set:
        // a `real` sigma, and a probability outside (0, 1), are rejected at compile time.
        let real_sigma = distribution_package(
            serde_json::json!({"kind": "distribution", "family": "normal", "parameters": {
                "mu": {"prediction": {}}, "sigma": {"residual": {"id": r}}}}),
            |p| {
                p.domain = ParameterDomain::Real;
                p.value = 0.5;
            },
        );
        match real_sigma.compile() {
            Err(MantraError::Validation(message)) => {
                assert!(message.contains("must be positive"), "{message}")
            }
            other => panic!("expected Validation, got {other:?}"),
        }
        let wide_probability = distribution_package(
            serde_json::json!({"kind": "distribution", "family": "binomial", "parameters": {
                "n": {"constant": {"value": 5.0}}, "theta": {"residual": {"id": r}}}}),
            |p| {
                p.domain = ParameterDomain::Bounded {
                    lower: 0.0,
                    upper: 2.0,
                };
                p.value = 0.5;
            },
        );
        assert!(wide_probability.compile().is_err());
        // A structural parameter cannot back a residual binding.
        let structural = distribution_package(
            serde_json::json!({"kind": "distribution", "family": "normal", "parameters": {
                "mu": {"prediction": {}}, "sigma": {"residual": {"id": "CL"}}}}),
            |_| {},
        );
        match structural.compile() {
            Err(MantraError::Validation(message)) => {
                assert!(message.contains("role 'residual'"), "{message}")
            }
            other => panic!("expected Validation, got {other:?}"),
        }
    }

    #[test]
    fn distribution_information_support_follows_the_prediction_binding() {
        let r = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .scientific_model
            .parameters
            .iter()
            .find(|p| p.role == ParameterRole::Residual)
            .unwrap()
            .id
            .0
            .clone();
        let support = |family: &str, parameters: serde_json::Value| {
            let plan = distribution_package(
                serde_json::json!({"kind": "distribution", "family": family, "parameters": parameters}),
                |_| {},
            )
            .compile()
            .unwrap();
            plan.endpoints[0].residual.expected_information_support()
        };
        // Poisson through a log link has a closed-form weight (as does beta's alpha/beta, via
        // trigamma, since issue #82 stage 8d); skew_normal has none (a structurally different
        // derivation, not closed by that trigamma gap -- see docs/likelihood-library.md), and a
        // mixed binding of the prediction to two parameters has none either.
        assert_eq!(
            support(
                "poisson",
                serde_json::json!({"lambda": {"prediction": {"link": "log"}}})
            ),
            ExpectedInformationSupport::ClosedForm
        );
        assert_eq!(
            support(
                "beta",
                serde_json::json!({"alpha": {"prediction": {"link": "log"}}, "beta": {"residual": {"id": r}}})
            ),
            ExpectedInformationSupport::ClosedForm
        );
        assert!(matches!(
            support(
                "skew_normal",
                serde_json::json!({"xi": {"prediction": {}}, "omega": {"residual": {"id": r}}, "alpha": {"constant": {"value": 0.0}}})
            ),
            ExpectedInformationSupport::Unsupported(reason) if reason.contains("no closed-form")
        ));
        assert!(matches!(
            support(
                "normal",
                serde_json::json!({"mu": {"prediction": {}}, "sigma": {"prediction": {"link": "log"}}})
            ),
            ExpectedInformationSupport::Unsupported(reason) if reason.contains("more than one")
        ));
    }

    #[test]
    fn special_unary_outer_sequences_are_successive_derivatives() {
        // Each entry of a derivative sequence must be the derivative of the entry before it: a
        // sign or coefficient slip at any order breaks exactly one link of this chain.
        let cases: [(SpecialUnary, &[f64]); 4] = [
            (SpecialUnary::Log1p, &[-0.9, -0.3, 0.0, 0.7, 5.0]),
            (SpecialUnary::Expm1, &[-3.0, -0.2, 0.0, 0.4, 2.5]),
            (SpecialUnary::Erf, &[-2.5, -0.6, 0.0, 0.3, 1.7, 3.0]),
            (
                SpecialUnary::LogNdtr,
                &[-30.0, -8.0, -2.0, -0.4, 0.0, 1.5, 6.0],
            ),
        ];
        for (op, points) in cases {
            for &x in points {
                let h = 1e-5 * x.abs().max(1.0);
                let here = special_unary_outer(op, x).unwrap();
                let up = special_unary_outer(op, x + h).unwrap();
                let down = special_unary_outer(op, x - h).unwrap();
                for k in 0..4 {
                    let finite_difference = (up[k] - down[k]) / (2.0 * h);
                    let scale = here[k + 1].abs().max(here[k].abs()).max(1.0);
                    assert!(
                        (finite_difference - here[k + 1]).abs() < 1e-6 * scale,
                        "{op:?} at {x}: d/dx of order-{k} entry is {finite_difference}, \
but the order-{} entry is {}",
                        k + 1,
                        here[k + 1]
                    );
                }
            }
        }
    }

    #[test]
    fn log1p_expm1_erf_log_ndtr_match_finite_differences_and_respect_the_boundary() {
        let arg = || add_expr(scale_expr(0.3, fixed("CL")), random("ETA_CL"));
        assert_new_operator_matches_finite_differences(Expression::Log1p {
            arg: Box::new(arg()),
        });
        assert_new_operator_matches_finite_differences(Expression::Expm1 {
            arg: Box::new(arg()),
        });
        assert_new_operator_matches_finite_differences(Expression::Erf {
            arg: Box::new(arg()),
        });
        // `ln Phi` is negative, so it goes through `exp` to satisfy the positive-clearance rule
        // (this checks `Phi = exp(log_ndtr)` and the composition's chain rule).
        assert_new_operator_matches_finite_differences(Expression::Exp {
            arg: Box::new(Expression::LogNdtr {
                arg: Box::new(arg()),
            }),
        });
        assert_expression_is_a_domain_error(Expression::Log1p {
            arg: Box::new(const_expr(-1.0)),
        });
        assert_expression_is_a_domain_error(Expression::Log1p {
            arg: Box::new(const_expr(-2.0)),
        });
    }

    fn likelihood_dual(value: f64, dimension: usize, index: usize) -> HigherOrderDual {
        let mut dual = HigherOrderDual::constant(value, dimension);
        dual.d1[index] = 1.0;
        dual
    }

    fn eval_likelihood_dual(
        expression: &Expression,
        prediction: f64,
        parameter: f64,
        observation: Option<f64>,
    ) -> HigherOrderDual {
        let parameters =
            BTreeMap::from([(SemanticId("A".into()), likelihood_dual(parameter, 2, 1))]);
        evaluate_likelihood_expression_forward(
            expression,
            &BTreeMap::new(),
            &parameters,
            &likelihood_dual(prediction, 2, 0),
            observation,
            CensoringLimits::NONE,
        )
        .unwrap()
    }

    #[test]
    fn logsumexp_has_softmax_derivatives_and_does_not_overflow() {
        let expression = Expression::Logsumexp {
            args: vec![Expression::Prediction, fixed("A"), const_expr(0.3)],
        };
        let (p, a) = (0.4, -0.7);
        let dual = eval_likelihood_dual(&expression, p, a, None);
        let total = p.exp() + a.exp() + 0.3_f64.exp();
        assert!((dual.value - total.ln()).abs() < 1e-14);
        let (wp, wa) = (p.exp() / total, a.exp() / total);
        assert!((dual.d1[0] - wp).abs() < 1e-14);
        assert!((dual.d1[1] - wa).abs() < 1e-14);
        // The Hessian of logsumexp is diag(w) - w w^T.
        assert!((dual.d2[0][0] - wp * (1.0 - wp)).abs() < 1e-14);
        assert!((dual.d2[0][1] + wp * wa).abs() < 1e-14);
        // A naive `ln(sum(exp(x)))` overflows here; the shifted form does not.
        let large = eval_likelihood_dual(&expression, 1000.0, 1001.0, None);
        assert!((large.value - (1001.0 + (-1.0_f64).exp().ln_1p())).abs() < 1e-12);
        assert!((large.d1[0] + large.d1[1] - 1.0).abs() < 1e-12);
        // The plain-f64 evaluator agrees with the dual evaluator.
        let plain = evaluate_likelihood_expression(
            &expression,
            &BTreeMap::new(),
            &BTreeMap::from([(SemanticId("A".into()), a)]),
            p,
            None,
            CensoringLimits::NONE,
        )
        .unwrap();
        assert!((plain - dual.value).abs() < 1e-14);
        // An empty argument list is rejected, not treated as `-inf`.
        assert!(evaluate_likelihood_expression(
            &Expression::Logsumexp { args: vec![] },
            &BTreeMap::new(),
            &BTreeMap::new(),
            0.0,
            None,
            CensoringLimits::NONE,
        )
        .is_err());
    }

    #[test]
    fn lbeta_matches_lgamma_composition_and_digamma_derivatives() {
        let expression = Expression::Lbeta {
            left: Box::new(Expression::Prediction),
            right: Box::new(fixed("A")),
        };
        let (a, b) = (2.3, 4.1);
        let dual = eval_likelihood_dual(&expression, a, b, None);
        let expected = special_functions::ln_gamma(a) + special_functions::ln_gamma(b)
            - special_functions::ln_gamma(a + b);
        assert!((dual.value - expected).abs() < 1e-13);
        let psi_sum = special_functions::polygamma(0, a + b);
        assert!((dual.d1[0] - (special_functions::polygamma(0, a) - psi_sum)).abs() < 1e-12);
        assert!((dual.d1[1] - (special_functions::polygamma(0, b) - psi_sum)).abs() < 1e-12);
        assert!(evaluate_likelihood_expression(
            &expression,
            &BTreeMap::new(),
            &BTreeMap::from([(SemanticId("A".into()), 0.0)]),
            1.0,
            None,
            CensoringLimits::NONE,
        )
        .is_err());
    }

    #[test]
    fn select_chooses_by_data_value_and_evaluates_only_the_chosen_branch() {
        // `select(observation == 0, prediction, log(-1))`: the `otherwise` branch is a domain
        // error, so it must never be evaluated while the condition holds.
        let expression = Expression::Select {
            cmp: SelectComparison::Eq,
            lhs: Box::new(Expression::Observation),
            rhs: Box::new(const_expr(0.0)),
            then: Box::new(Expression::Prediction),
            otherwise: Box::new(Expression::Log {
                arg: Box::new(const_expr(-1.0)),
            }),
        };
        let chosen = eval_likelihood_dual(&expression, 3.5, 1.0, Some(0.0));
        assert_eq!(chosen.value, 3.5);
        assert_eq!(chosen.d1[0], 1.0);
        let parameters = BTreeMap::from([(SemanticId("A".into()), likelihood_dual(1.0, 2, 1))]);
        assert!(evaluate_likelihood_expression_forward(
            &expression,
            &BTreeMap::new(),
            &parameters,
            &likelihood_dual(3.5, 2, 0),
            Some(2.0),
            CensoringLimits::NONE,
        )
        .is_err());
        // Each comparison, checked at equality and on either side of it.
        for (cmp, on_equal, on_greater, on_less) in [
            (SelectComparison::Eq, 1.0, 0.0, 0.0),
            (SelectComparison::Gt, 0.0, 1.0, 0.0),
            (SelectComparison::Ge, 1.0, 1.0, 0.0),
        ] {
            let select = Expression::Select {
                cmp,
                lhs: Box::new(Expression::Observation),
                rhs: Box::new(const_expr(2.0)),
                then: Box::new(const_expr(1.0)),
                otherwise: Box::new(const_expr(0.0)),
            };
            for (observation, expected) in [(2.0, on_equal), (3.0, on_greater), (1.0, on_less)] {
                let value = evaluate_likelihood_expression(
                    &select,
                    &BTreeMap::new(),
                    &BTreeMap::new(),
                    0.0,
                    Some(observation),
                    CensoringLimits::NONE,
                )
                .unwrap();
                assert_eq!(value, expected, "{cmp:?} at observation {observation}");
            }
        }
    }

    #[test]
    fn select_compiles_only_on_data_and_only_in_likelihoods() {
        let base = load_model_package(legacy_fixture()).unwrap().package;
        let select_on = |lhs: Expression| Expression::Select {
            cmp: SelectComparison::Eq,
            lhs: Box::new(lhs),
            rhs: Box::new(const_expr(0.0)),
            then: Box::new(Expression::Prediction),
            otherwise: Box::new(Expression::Multiply {
                args: vec![Expression::Prediction, Expression::Prediction],
            }),
        };
        let custom = |observed_nll: Expression| ObservationLikelihood::Custom {
            parameters: vec![],
            observed_nll,
            censored_nll: None,
            right_censored_nll: None,
            interval_censored_nll: None,
            fisher_weight: None,
            expected_observation: None,
        };
        let mut good = base.clone();
        good.scientific_model.endpoints[0].likelihood = custom(select_on(Expression::Observation));
        good.compile().expect("a data-only select compiles");

        // A comparison on the prediction would make the branch a discontinuous function of the
        // parameters: rejected rather than given a subgradient convention.
        let mut on_prediction = base.clone();
        on_prediction.scientific_model.endpoints[0].likelihood =
            custom(select_on(Expression::Prediction));
        assert!(on_prediction.compile().is_err());
        let mut on_parameter = base.clone();
        on_parameter.scientific_model.endpoints[0].likelihood = custom(select_on(fixed("CL")));
        assert!(on_parameter.compile().is_err());

        // Likelihood-only operators are rejected in individual-parameter definitions.
        for expression in [
            select_on(Expression::Observation),
            Expression::Logsumexp {
                args: vec![fixed("CL")],
            },
            Expression::Lbeta {
                left: Box::new(fixed("CL")),
                right: Box::new(fixed("CL")),
            },
        ] {
            let mut package = base.clone();
            package.scientific_model.individual_parameters[0].expression = expression;
            assert!(package.compile().is_err());
        }
    }

    #[test]
    fn transit_absorption_linear_compilation_and_values() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        // Modify package to use transit absorption with fixed N = 3
        package.scientific_model.components = vec![StructuralComponent::TransitAbsorptionLinear {
            initial_state: Default::default(),
            id: SemanticId("PK".into()),
            central_clearance: SemanticId("CL_i".into()),
            central_volume: SemanticId("V_i".into()),
            peripherals: vec![],
            absorption: AbsorptionModel::Transit {
                rate: SemanticId("Ka_i".into()),
                n: TransitShape::Fixed(3.0),
                bioavailability: None,
            },
        }];

        let plan_fixed = package.compile().expect("fixed N transit compiles");
        // N = 3 is fixed, so it must NOT be in fixed_parameter_ids
        assert!(!plan_fixed
            .fixed_parameter_ids
            .contains(&SemanticId("N".into())));

        let values_fixed = plan_fixed
            .transit_absorption_values(&[0.0, 0.0, 0.0])
            .unwrap();
        assert_eq!(values_fixed.transit_shape, 3.0);
        assert_eq!(values_fixed.peripherals.len(), 0);

        // Now test with continuous N as a parameter
        package
            .scientific_model
            .parameters
            .push(PopulationParameter {
                id: SemanticId("N_TR".into()),
                value: 2.5,
                domain: ParameterDomain::Positive,
                unit: Unit::new("1").unwrap(),
                role: ParameterRole::Structural,
            });
        package
            .scientific_model
            .individual_parameters
            .push(IndividualParameter {
                id: SemanticId("NN".into()),
                unit: Unit::new("1").unwrap(),
                expression: fixed("N_TR"),
            });
        package.scientific_model.components = vec![StructuralComponent::TransitAbsorptionLinear {
            initial_state: Default::default(),
            id: SemanticId("PK".into()),
            central_clearance: SemanticId("CL_i".into()),
            central_volume: SemanticId("V_i".into()),
            peripherals: vec![],
            absorption: AbsorptionModel::Transit {
                rate: SemanticId("Ka_i".into()),
                n: TransitShape::Parameter(SemanticId("NN".into())),
                bioavailability: None,
            },
        }];

        let plan_param = package.compile().expect("parameter N transit compiles");
        assert!(plan_param
            .fixed_parameter_ids
            .contains(&SemanticId("N_TR".into())));

        let eta = vec![0.0, 0.0, 0.0];
        let values_param = plan_param.transit_absorption_values(&eta).unwrap();
        assert_eq!(values_param.transit_shape, 2.5);

        let diff_values = plan_param
            .differentiated_transit_absorption_values(&eta)
            .unwrap();
        assert_eq!(diff_values.transit_shape.value, 2.5);

        let second_values = plan_param
            .second_order_transit_absorption_values(&eta)
            .unwrap();
        assert_eq!(second_values.transit_shape.value, 2.5);

        let joint_values = plan_param
            .joint_second_order_transit_absorption_values(&eta)
            .unwrap();
        assert_eq!(joint_values.transit_shape.value, 2.5);

        let higher_values = plan_param
            .higher_order_dual_transit_absorption_values(&eta)
            .unwrap();
        assert_eq!(higher_values.transit_shape.value, 2.5);
    }

    #[test]
    fn runtime_policy_retry_captured_subjects_serde() {
        let default_policy = RuntimePolicy::default();
        assert!(default_policy.retry_captured_subjects);

        // Deserializing without the field defaults to true
        let json_without =
            r#"{"deterministic":true,"eta_tolerance":1e-5,"eta_max_iterations":200}"#;
        let parsed: RuntimePolicy = serde_json::from_str(json_without).unwrap();
        assert!(parsed.retry_captured_subjects);

        // Deserializing with explicit false is respected
        let json_with_false = r#"{"deterministic":true,"eta_tolerance":1e-5,"eta_max_iterations":200,"retry_captured_subjects":false}"#;
        let parsed_false: RuntimePolicy = serde_json::from_str(json_with_false).unwrap();
        assert!(!parsed_false.retry_captured_subjects);
    }

    #[test]
    fn matrix_exponential_compilation_and_values() {
        let json = r#"{
            "schema_version": "mantra.model-package/v1alpha3",
            "scientific_model": {
                "id": "two-compartment-matrix-exponential",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V1", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "Q", "value": 8.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V2", "value": 40.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": 0.5, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                    {"id": "V1_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V1"}},
                    {"id": "Q_i", "unit": {"symbol": "L/h"}, "expression": {"op": "fixed", "id": "Q"}},
                    {"id": "V2_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V2"}},
                    {"id": "K10_i", "unit": {"symbol": "1/h"}, "expression": {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"}, "denominator": {"op": "individual", "id": "V1_i"}}},
                    {"id": "K12_i", "unit": {"symbol": "1/h"}, "expression": {"op": "divide", "numerator": {"op": "individual", "id": "Q_i"}, "denominator": {"op": "individual", "id": "V1_i"}}},
                    {"id": "K21_i", "unit": {"symbol": "1/h"}, "expression": {"op": "divide", "numerator": {"op": "individual", "id": "Q_i"}, "denominator": {"op": "individual", "id": "V2_i"}}}
                ],
                "components": [
                    {
                        "kind": "matrix_exponential",
                        "id": "PK",
                        "compartments": ["Central", "Peripheral"],
                        "transfers": [
                            {"from": "Central", "to": "Peripheral", "rate": "K12_i"},
                            {"from": "Peripheral", "to": "Central", "rate": "K21_i"}
                        ],
                        "eliminations": [
                            {"compartment": "Central", "rate": "K10_i"}
                        ],
                        "dose_compartment": "Central"
                    }
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}}, "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
                ]
            },
            "data_bindings": [],
            "capability_requirements": ["pk.matrix_exponential", "route.iv_bolus", "iiv.lognormal"],
            "extensions": {}
        }"#;

        let parsed = load_model_package(json.as_bytes()).expect("load package");
        let plan = parsed.package.compile().expect("compile plan");
        assert_eq!(plan.eta_dimension(), 1);

        let values = plan.matrix_exponential_values(&[0.0]).expect("values");
        assert_eq!(values.transfers.len(), 2);
        assert_eq!(values.eliminations.len(), 1);

        // K12 = 8 / 20 = 0.4
        // K21 = 8 / 40 = 0.2
        // K10 = 4 / 20 = 0.2
        assert_eq!(values.transfers[0], (0, 1, 0.4));
        assert_eq!(values.transfers[1], (1, 0, 0.2));
        assert_eq!(values.eliminations[0], (0, 0.2));
    }
}
