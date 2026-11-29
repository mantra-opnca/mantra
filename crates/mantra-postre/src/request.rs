//! The PostRe analysis request (`mantra.postre-request/v1alpha1`): what the bank holds and how
//! its points are placed. Later stages (surfaces, candidates, references, selection) add their
//! own sections; none of it is part of a model package.

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const POSTRE_REQUEST_SCHEMA: &str = "mantra.postre-request/v1alpha1";

/// The most bank axes this release accepts (`docs/postre.md` section 3).
pub const MAX_AXES: usize = 6;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PostreRequest {
    pub schema_version: String,
    pub bank: BankRequest,
    /// How the bank's subject surfaces are fitted (`mantra postre surface`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface: Option<crate::surface::SurfaceRequest>,
    /// The covariate–parameter groups (`mantra postre select`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidates: Option<crate::candidates::CandidatesRequest>,
    /// The reference fit (`mantra postre select`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<crate::reference::ReferenceRequest>,
    /// Projection, search and selection (`mantra postre select`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<crate::projection::SelectionRequest>,
    /// Extend the bank where the reference leaves support, then select again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub augmentation_loop: Option<crate::augment::AugmentationLoop>,
    /// Which structures `mantra postre refit` fits (default: at most
    /// `refit::DEFAULT_MAX_NEAR_EQUIVALENT_REFITS` near-equivalent ones).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refit: Option<crate::refit::RefitRequest>,
    /// Recycled stepwise selection (`mantra postre stepwise`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stepwise: Option<crate::methods::StepwiseRequest>,
    /// Recycled group LASSO (`mantra postre lasso`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lasso: Option<crate::methods::LassoRequest>,
}

/// What a bank holds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankRequest {
    /// The population parameters whose chart coordinates are the bank's axes, each proved
    /// mu-referenced by the plan. Named, never inferred.
    pub axes: Vec<String>,
    pub design: BankDesign,
    /// The seed every scramble's key is derived from.
    pub seed: u64,
    /// Points appended to a parent bank (`mantra postre bank --parent`); requires a parent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub augmentation: Option<Augmentation>,
    #[serde(default)]
    pub tolerances: BankTolerances,
    /// A subject's conditional Hessian is flagged where a prior-whitened eigenvalue is below this
    /// (the conditional-Hessian audit's threshold, issue #271).
    #[serde(default = "default_flag_below")]
    pub conditional_hessian_flag_below: f64,
    /// How many of the first design points are evaluated a second time with no warm start, to
    /// show that the base fit's modes only start the searches.
    #[serde(default)]
    pub cold_start_control_points: usize,
}

fn default_flag_below() -> f64 {
    0.3
}

/// How the points other than the anchor are placed, in chart coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum BankDesign {
    /// Scrambled Sobol' points through the normal quantile, scaled by the Cholesky factor of the
    /// base fit's own coordinate covariance restricted to the axes, times `inflation`.
    SobolCovariance {
        points_per_scramble: usize,
        scrambles: usize,
        /// Further scrambles held out of every surface's tuning, as diagnostics.
        diagnostic_scrambles: usize,
        inflation: f64,
    },
    /// Scrambled Sobol' points mapped linearly onto a box of chart coordinates.
    SobolBox {
        points_per_scramble: usize,
        scrambles: usize,
        diagnostic_scrambles: usize,
        lower: Vec<f64>,
        upper: Vec<f64>,
    },
    /// Scrambled Sobol' points on the box that holds every subject's location at the base fit's
    /// conditional mode (`base + eta_i` on each axis), each side widened by `margin` times the
    /// box's width: where a covariate map can move a subject, which the base fit's coordinate
    /// covariance (the population location's own uncertainty) does not reach.
    SobolModeBox {
        points_per_scramble: usize,
        scrambles: usize,
        diagnostic_scrambles: usize,
        margin: f64,
    },
}

impl BankDesign {
    pub fn points_per_scramble(&self) -> usize {
        match self {
            Self::SobolCovariance {
                points_per_scramble,
                ..
            }
            | Self::SobolBox {
                points_per_scramble,
                ..
            }
            | Self::SobolModeBox {
                points_per_scramble,
                ..
            } => *points_per_scramble,
        }
    }

    /// `(training scrambles, diagnostic scrambles)`.
    pub fn scrambles(&self) -> (usize, usize) {
        match self {
            Self::SobolCovariance {
                scrambles,
                diagnostic_scrambles,
                ..
            }
            | Self::SobolBox {
                scrambles,
                diagnostic_scrambles,
                ..
            }
            | Self::SobolModeBox {
                scrambles,
                diagnostic_scrambles,
                ..
            } => (*scrambles, *diagnostic_scrambles),
        }
    }
}

/// Points appended to a parent bank: further training scrambles, keyed after the parent's, and
/// declared target points (say, where a surface asked for augmentation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Augmentation {
    #[serde(default)]
    pub scrambles: usize,
    #[serde(default)]
    pub points: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankTolerances {
    /// The anchor's population objective against the base fit's, in nats.
    pub anchor_abs: f64,
    /// The canonical sum of a point's subject terms against its population objective, relative.
    pub reconciliation_rel: f64,
}

impl Default for BankTolerances {
    fn default() -> Self {
        Self {
            anchor_abs: 1e-6,
            reconciliation_rel: 1e-12,
        }
    }
}

impl PostreRequest {
    pub fn validate(&self) -> Result<()> {
        let refuse = |message: String| Err(MantraError::Validation(message));
        if self.schema_version != POSTRE_REQUEST_SCHEMA {
            return refuse(format!(
                "a PostRe request is {POSTRE_REQUEST_SCHEMA}, not {}",
                self.schema_version
            ));
        }
        let bank = &self.bank;
        if bank.axes.is_empty() || bank.axes.len() > MAX_AXES {
            return refuse(format!(
                "a bank has 1 to {MAX_AXES} axes, not {}",
                bank.axes.len()
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for axis in &bank.axes {
            if !seen.insert(axis) {
                return refuse(format!("bank axis `{axis}` is named twice"));
            }
        }
        if bank.design.points_per_scramble() == 0 {
            return refuse("a bank design needs at least one point per scramble".into());
        }
        if bank.design.scrambles().0 == 0 {
            return refuse("a bank design needs at least one training scramble".into());
        }
        match &bank.design {
            BankDesign::SobolCovariance { inflation, .. } => {
                if !(inflation.is_finite() && *inflation > 0.0) {
                    return refuse(format!(
                        "the design's inflation must be positive, not {inflation}"
                    ));
                }
            }
            BankDesign::SobolBox { lower, upper, .. } => {
                if lower.len() != bank.axes.len() || upper.len() != bank.axes.len() {
                    return refuse(
                        "a box design gives one lower and one upper limit per axis".into(),
                    );
                }
                if lower
                    .iter()
                    .zip(upper)
                    .any(|(lo, hi)| !(lo.is_finite() && hi.is_finite() && lo < hi))
                {
                    return refuse(
                        "a box design's limits must be finite with lower < upper".into(),
                    );
                }
            }
            BankDesign::SobolModeBox { margin, .. } => {
                if !(margin.is_finite() && *margin >= 0.0) {
                    return refuse(format!(
                        "the mode box's margin must be finite and non-negative, not {margin}"
                    ));
                }
            }
        }
        if let Some(augmentation) = &bank.augmentation {
            if augmentation.scrambles == 0 && augmentation.points.is_empty() {
                return refuse("an augmentation adds scrambles or points".into());
            }
            if augmentation
                .points
                .iter()
                .any(|point| point.len() != bank.axes.len() || point.iter().any(|x| !x.is_finite()))
            {
                return refuse(
                    "an augmentation point gives one finite chart coordinate per axis".into(),
                );
            }
        }
        if !(bank.tolerances.anchor_abs >= 0.0 && bank.tolerances.reconciliation_rel >= 0.0) {
            return refuse("bank tolerances are nonnegative".into());
        }
        if let Some(surface) = &self.surface {
            surface.validate()?;
        }
        if let Some(selection) = &self.selection {
            selection.validate()?;
        }
        if let Some(rule) = &self.augmentation_loop {
            rule.validate()?;
        }
        if !(bank.conditional_hessian_flag_below.is_finite()
            && bank.conditional_hessian_flag_below >= 0.0)
        {
            return refuse("the conditional-Hessian threshold is nonnegative and finite".into());
        }
        Ok(())
    }
}
