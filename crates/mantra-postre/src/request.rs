//! The PostRe analysis request (`mantra.postre-request/v1alpha1`): what the bank holds and how
//! its points are placed. Later stages (surfaces, candidates, references, selection) add their
//! own sections; none of it is part of a model package.

use mantra_model::chart_coordinate::{CoordinateRange, CoordinateTarget};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const POSTRE_REQUEST_SCHEMA: &str = "mantra.postre-request/v1alpha1";

/// The unit-cube sequence a design's points come from. Scrambled Sobol' (the default) covers at
/// most `mantra_engine::sobol::MAX_DIMENSIONS` axes, the size of its direction-number table; a
/// Latin hypercube has no limit on the number of axes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PointSequence {
    #[default]
    Sobol,
    /// Each axis's `n` points one per stratum `[k/n, (k+1)/n)`, the strata keyed-permuted per axis
    /// and each point uniform in its stratum, on streams keyed `(seed, scramble, axis)`.
    LatinHypercube,
}

impl PointSequence {
    pub fn is_sobol(&self) -> bool {
        *self == PointSequence::Sobol
    }
}

/// The full quadratic trend's size over `d` axes, `(d + 1)(d + 2) / 2`: the fewest training points
/// a subject surface can be fitted from.
pub fn trend_terms(d: usize) -> usize {
    (d + 1) * (d + 2) / 2
}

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
    /// The full model read as an effect-size estimator (`mantra postre full-model`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_model: Option<crate::full_model::FullModelRequest>,
    /// FREM on a draw bank (`mantra postre frem`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frem: Option<crate::frem_bank::FremBankRequest>,
    /// A sample-based search on a draw bank, by `method` (`mantra postre search`): COSSAC-like or
    /// SAMBA-like selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search: Option<mantra_screening::covariate_search::search::SearchRequest>,
    /// Projection predictive selection on a draw bank (`mantra postre projpred`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projpred: Option<crate::projpred::ProjpredRequest>,
    /// A sparse-library effect search on a draw bank (`mantra postre library`, issue #377).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub library: Option<crate::library_search::LibrarySearchRequest>,
    /// The export of a structure for a direct Bayesian fit (`mantra postre export`, issue #379).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export: Option<crate::export::ExportRequest>,
    /// The declared decision read from posterior draws (`mantra postre decide`, issue #379).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<crate::decide::DecisionRequest>,
}

/// What a bank holds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankRequest {
    /// The population parameters whose chart coordinates are the bank's axes, each proved
    /// mu-referenced by the plan. Named, never inferred.
    pub axes: Vec<String>,
    /// Population chart coordinates every subject shares (Omega's free entries, residual
    /// parameters, fixed effects that are not axes), banked as further axes after `axes` so that
    /// every method on the bank re-estimates them beside the covariate effects. Without it they
    /// are held at the base fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared: Option<SharedAxes>,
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

/// The shared axes of a bank and, for a box design, how far each reaches.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SharedAxes {
    pub coordinates: SharedSelection,
    /// A box design places a shared axis at its base value plus and minus this many of the base
    /// fit's standard errors of the coordinate.
    #[serde(default = "default_shared_standard_errors")]
    pub standard_errors: f64,
    /// A box design takes an Omega diagonal coordinate (`ln sd`) down far enough for covariates
    /// to explain this share of the effect's variance, `ln(1 - share) / 2` below its base value,
    /// where that is further than the standard-error rule reaches.
    #[serde(default = "default_explained_variance")]
    pub explained_variance: f64,
    /// Declared limits, each of a named shared axis, in place of both rules.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "declared_limits"
    )]
    pub limits: Vec<SharedLimit>,
}

/// How far one shared axis reaches: a parameter or a random effect's variance, and a range that
/// states its scale.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SharedLimit {
    pub target: CoordinateTarget,
    pub range: CoordinateRange,
}

/// The limits as a list, or an older request's map from coordinate labels to chart limits: it
/// opens, and each label is refused where it is resolved, with what to write in its place.
fn declared_limits<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Vec<SharedLimit>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Written {
        Listed(Vec<SharedLimit>),
        ByLabel(std::collections::BTreeMap<String, [f64; 2]>),
    }
    Ok(match Written::deserialize(deserializer)? {
        Written::Listed(limits) => limits,
        Written::ByLabel(limits) => limits
            .into_iter()
            .map(|(label, [low, high])| SharedLimit {
                target: CoordinateTarget::Label(label),
                range: CoordinateRange::chart(low, high),
            })
            .collect(),
    })
}

fn default_shared_standard_errors() -> f64 {
    4.0
}

fn default_explained_variance() -> f64 {
    0.9
}

/// Which chart coordinates are shared axes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SharedSelection {
    /// Every free population chart coordinate of the base fit that is not an axis.
    All,
    /// These parameters, and these random effects' variances or factor entries.
    Named {
        #[serde(alias = "labels")]
        targets: Vec<CoordinateTarget>,
    },
}

impl SharedAxes {
    pub fn validate(&self) -> Result<()> {
        let refuse = |message: String| Err(MantraError::Validation(message));
        if !(self.standard_errors.is_finite() && self.standard_errors > 0.0) {
            return refuse(format!(
                "the shared axes' standard-error multiple must be positive, not {}",
                self.standard_errors
            ));
        }
        if !(self.explained_variance >= 0.0 && self.explained_variance < 1.0) {
            return refuse(format!(
                "the shared axes' explained variance share is in [0, 1), not {}",
                self.explained_variance
            ));
        }
        for limit in &self.limits {
            let finite = |side: Option<f64>| side.filter(|v| v.is_finite());
            let [lower, upper] = limit.range.declared().map(finite);
            if !lower.zip(upper).is_some_and(|(lower, upper)| lower < upper) {
                return refuse(format!(
                    "the shared axis {}'s limits must be finite with lower < upper",
                    limit.target
                ));
            }
        }
        if let SharedSelection::Named { targets } = &self.coordinates {
            if targets.is_empty() {
                return refuse("named shared axes name at least one coordinate".into());
            }
            let mut seen = std::collections::BTreeSet::new();
            for target in targets {
                if !seen.insert(target) {
                    return refuse(format!("shared axis {target} is named twice"));
                }
            }
        }
        Ok(())
    }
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
        #[serde(default, skip_serializing_if = "PointSequence::is_sobol")]
        sequence: PointSequence,
    },
    /// Scrambled Sobol' points mapped linearly onto a box of chart coordinates.
    SobolBox {
        points_per_scramble: usize,
        scrambles: usize,
        diagnostic_scrambles: usize,
        lower: Vec<f64>,
        upper: Vec<f64>,
        #[serde(default, skip_serializing_if = "PointSequence::is_sobol")]
        sequence: PointSequence,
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
        /// An axis whose parameter carries no random effect has no modes to span: its box is the
        /// base value plus and minus this half-width (chart units), named per axis.
        #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
        fixed_axis_half_widths: std::collections::BTreeMap<String, f64>,
        #[serde(default, skip_serializing_if = "PointSequence::is_sobol")]
        sequence: PointSequence,
    },
    /// A bank of importance draws of each subject's individual parameters (`docs/postre.md`
    /// section 5b, `individual.rs`): `draws` per subject from a proposal at its base-fit
    /// conditional mode with its conditional covariance scaled by `proposal_scale`, each with its
    /// exact observation term. Every location, Omega and the covariate effects are then estimated
    /// by reweighting the same draws; fixed effects without a random effect and residual
    /// parameters are held at the base fit.
    ImportanceDraws {
        draws: usize,
        #[serde(default = "crate::individual::default_proposal")]
        proposal: mantra_engine::importance_sampling::ImportanceProposal,
        #[serde(default = "default_proposal_scale")]
        proposal_scale: f64,
        /// How many times stepwise or the LASSO may redraw the subjects whose Pareto `k` ends
        /// above the threshold at a fit and run again on the redrawn bank (0: never).
        #[serde(
            default = "crate::individual::default_redraw_rounds",
            skip_serializing_if = "crate::individual::is_default_redraw_rounds"
        )]
        redraw_rounds: usize,
        /// How many rounds a fit that leaves support may be followed for: where it stops, the
        /// subjects that blocked it are redrawn at their posteriors there and the fit continues
        /// (`crate::follow`; 0: never). Read by the methods that fit the full model.
        #[serde(
            default = "crate::individual::default_follow_rounds",
            skip_serializing_if = "crate::individual::is_default_follow_rounds"
        )]
        follow_rounds: usize,
    },
}

fn default_proposal_scale() -> f64 {
    1.0
}

impl BankDesign {
    pub fn sequence(&self) -> PointSequence {
        match self {
            Self::SobolCovariance { sequence, .. }
            | Self::SobolBox { sequence, .. }
            | Self::SobolModeBox { sequence, .. } => *sequence,
            Self::ImportanceDraws { .. } => PointSequence::Sobol,
        }
    }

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
            Self::ImportanceDraws { draws, .. } => *draws,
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
            Self::ImportanceDraws { .. } => (1, 0),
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

impl BankRequest {
    /// Whether the bank is of importance draws (`BankDesign::ImportanceDraws`).
    pub fn is_individual(&self) -> bool {
        matches!(self.design, BankDesign::ImportanceDraws { .. })
    }

    /// The redraw rounds a method on a draw bank may run; zero for any other design.
    pub fn redraw_rounds(&self) -> usize {
        match self.design {
            BankDesign::ImportanceDraws { redraw_rounds, .. } => redraw_rounds,
            _ => 0,
        }
    }

    /// The rounds a fit leaving support may be followed for; zero for any other design.
    pub fn follow_rounds(&self) -> usize {
        match self.design {
            BankDesign::ImportanceDraws { follow_rounds, .. } => follow_rounds,
            _ => 0,
        }
    }

    /// Whether the design gives the surfaces' full quadratic trend enough training points: checked
    /// where a bank is built (a request read for a selection on an existing bank declares no
    /// design of its own).
    pub fn check_trend(&self) -> Result<()> {
        self.check_trend_over(self.axes.len())
    }

    /// The same over `d` axes (the location axes and the shared ones a plan resolves).
    pub fn check_trend_over(&self, d: usize) -> Result<()> {
        let training = self.design.points_per_scramble() * self.design.scrambles().0 + 1;
        if training < trend_terms(d) {
            return Err(MantraError::Validation(format!(
                "the full quadratic trend over {d} axes has {} terms, and the design gives \
                 {training} training points (anchor included): a subject surface needs at least \
                 as many",
                trend_terms(d)
            )));
        }
        Ok(())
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
        if bank.axes.is_empty() {
            return refuse("a bank has at least one axis".into());
        }
        let d = bank.axes.len();
        if bank.design.sequence().is_sobol() && d > mantra_engine::sobol::MAX_DIMENSIONS {
            return refuse(format!(
                "scrambled Sobol' points cover at most {} axes (its direction-number table), not \
                 {d}; declare the design's `sequence: latin_hypercube`",
                mantra_engine::sobol::MAX_DIMENSIONS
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
            BankDesign::ImportanceDraws {
                draws,
                proposal,
                proposal_scale,
                ..
            } => mantra_engine::importance_sampling::ImportanceSettings {
                draws: *draws,
                proposal: *proposal,
                proposal_scale: *proposal_scale,
            }
            .validate()?,
            BankDesign::SobolModeBox {
                margin,
                fixed_axis_half_widths,
                ..
            } => {
                if !(margin.is_finite() && *margin >= 0.0) {
                    return refuse(format!(
                        "the mode box's margin must be finite and non-negative, not {margin}"
                    ));
                }
                for (axis, width) in fixed_axis_half_widths {
                    if !bank.axes.contains(axis) {
                        return refuse(format!(
                            "the mode box names a half-width for `{axis}`, which is not a bank axis"
                        ));
                    }
                    if !(width.is_finite() && *width > 0.0) {
                        return refuse(format!(
                            "the mode box's half-width for `{axis}` must be positive, not {width}"
                        ));
                    }
                }
            }
        }
        if let Some(shared) = &bank.shared {
            shared.validate()?;
        }
        if let Some(augmentation) = &bank.augmentation {
            if augmentation.scrambles == 0 && augmentation.points.is_empty() {
                return refuse("an augmentation adds scrambles or points".into());
            }
            // With shared axes a point's length is checked where the plan resolves them.
            let length_ok =
                |point: &Vec<f64>| bank.shared.is_some() || point.len() == bank.axes.len();
            if augmentation
                .points
                .iter()
                .any(|point| !length_ok(point) || point.iter().any(|x| !x.is_finite()))
            {
                return refuse(
                    "an augmentation point gives one finite chart coordinate per axis (location \
                     axes, then shared ones)"
                        .into(),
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
        if let Some(decision) = &self.decision {
            decision.validate()?;
        }
        if let Some(projpred) = &self.projpred {
            projpred.validate()?;
        }
        if !(bank.conditional_hessian_flag_below.is_finite()
            && bank.conditional_hessian_flag_below >= 0.0)
        {
            return refuse("the conditional-Hessian threshold is nonnegative and finite".into());
        }
        Ok(())
    }
}
